#!/usr/bin/env python3
"""Table 3: Consecutive 5-Battery Online Evolution Benchmark on All 6 Held-Out Unseen Mountains.

100% self-contained in /data/wam_v26_gpu016 (ZERO legacy /e54 mounts, ZERO CHM leakage!).
6 Held-Out Unseen Mountain Sites (exact sites_split_v26.json):
  ["A0034_S0148", "A0048_S0015", "A0058_S0019", "A0061_S0057", "A0009_S0026", "A0055_S0021"]
5 Consecutive Battery Sorties per site (exact SORTIE_STAGES):
  S1: Unseen First-Flight (zero memory, nominal Pad B)
  S2: Memory-Guided Evolution (retains M_geo + M_ep from S1)
  S3: Mature Local Adaptation (retains M_geo + M_ep from S1-S2)
  S4: Unannounced Anchor Drift (+25m XY / +20m Z Pad B drift + 1.8x gusts + sigma=7 kg)
  S5: Post-Drift Self-Healing (drifted Pad B, retains post-drift re-mapped M_geo + M_ep)

5 Comparator Policies (30 battery cycles each = 150 canonical 500 Hz MuJoCo v2.6 episodes):
  1) coarse_blind_rule      (Coarse-30m-DEM Blind Rule, no memory)
  2) hist_replay_last5      (RTK historical GPS track replay, 0% CHM, no drift forgetting)
  3) swapwam_zero_memory    (Stage 2 WAM conformal visual safety envelope, resets memory each sortie)
  4) swapwam_online_memory  (Stage 2 WAM conformal visual safety + OnlineMemoryBank M_geo + M_ep + drift forgetting)
  5) god_view_oracle        (Tier 2 Full-Map 1m CHM + exact shifted Pad B upper bound)
"""
from __future__ import annotations
import json, math, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

sys.path.insert(0, "/data/wam_v26_gpu016/zhushan_env_iso")
sys.path.insert(0, "/data/wam_v26_gpu016/src")

from action_space_v26_coarse import (  # type: ignore
    MAX_LEGAL_EMPTY_SPEED,
    MAX_LEGAL_LOADED_SPEED,
    build_coarse_onboard_action_menu,
    build_coarse_outbound_waypoints,
    build_oracle_action_menu,
)
from online_memory_v26 import OnlineMemoryBank  # type: ignore
from v26_env_bridge import make_zhushan_env_v26  # type: ignore
from eval_stage2_3080ti_closedloop import RATES, compute_accounting, smooth_z  # type: ignore
import zhushan_env.env_gym as eg  # type: ignore
from zhushan_env.policy_api import V5BaselinePolicy  # type: ignore

EXPECTED_SHA = "b6c56f1a5ce5234acc29b5e7bbd7f758a477178759ea45deb8767d4e1c50e4ab"
UNSEEN6 = ["A0034_S0148", "A0048_S0015", "A0058_S0019", "A0061_S0057", "A0009_S0026", "A0055_S0021"]
OUT_JSON = Path("/data/wam_v26_gpu016/out/stage2_evolution/table3_5battery_evolution.json")

POLICIES = (
    "coarse_blind_rule",
    "hist_replay_last5",
    "swapwam_zero_memory",
    "swapwam_online_memory",
    "god_view_oracle",
)

SORTIE_STAGES = (
    {"sortie_idx": 1, "stage": "unseen_first_flight",      "label": "S1 Unseen First-Flight",      "start_soc_pct": 97.0, "pad_b_shift_xy_m": (0.0, 0.0),   "pad_b_shift_z_m": 0.0,  "gust_scale": 1.0, "bundle_mass_sigma_kg": 3.5},
    {"sortie_idx": 2, "stage": "memory_guided_evolution",  "label": "S2 Memory-Guided",            "start_soc_pct": 97.0, "pad_b_shift_xy_m": (0.0, 0.0),   "pad_b_shift_z_m": 0.0,  "gust_scale": 1.0, "bundle_mass_sigma_kg": 3.5},
    {"sortie_idx": 3, "stage": "mature_local_adaptation",  "label": "S3 Mature Adaptation",        "start_soc_pct": 97.0, "pad_b_shift_xy_m": (0.0, 0.0),   "pad_b_shift_z_m": 0.0,  "gust_scale": 1.0, "bundle_mass_sigma_kg": 3.5},
    {"sortie_idx": 4, "stage": "unannounced_anchor_drift", "label": "S4 Anchor Drift (+25m/+20m)", "start_soc_pct": 97.0, "pad_b_shift_xy_m": (18.0, 17.5), "pad_b_shift_z_m": 20.0, "gust_scale": 1.8, "bundle_mass_sigma_kg": 7.0},
    {"sortie_idx": 5, "stage": "post_drift_self_healing",  "label": "S5 Post-Drift Healing",       "start_soc_pct": 97.0, "pad_b_shift_xy_m": (18.0, 17.5), "pad_b_shift_z_m": 20.0, "gust_scale": 1.8, "bundle_mass_sigma_kg": 7.0},
)

HUMAN_LEARNING_CURVE_REF = {
    "source": "701 Pilot-Days (25,327 real DJI Agras forestry sling flights)",
    "S1_kg_per_h": 1442.0, "S1_sec_per_lap": 141.1,
    "S2_kg_per_h": 1707.0, "S2_sec_per_lap": 122.1,
    "S5_kg_per_h": 1813.0,
}


def _avg_hist_wps(buf: List[List[List[float]]]) -> Optional[List[List[float]]]:
    if not buf:
        return None
    arr = np.mean(np.asarray(buf[-5:], dtype=np.float64), axis=0)
    return [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 2)] for p in arr]


def run_one_chain(task: Tuple[str, int, str, float, float]) -> List[Dict[str, Any]]:
    site, site_idx, policy, s2_q90_m, s2_mean_obs_m = task
    is_oracle = (policy == "god_view_oracle")
    use_mem = (policy == "swapwam_online_memory")
    use_wam = policy in ("swapwam_zero_memory", "swapwam_online_memory")
    use_hist = (policy == "hist_replay_last5")

    memory_bank: Optional[OnlineMemoryBank] = OnlineMemoryBank() if use_mem else None
    hist_buf: List[List[List[float]]] = []
    chain_out: List[Dict[str, Any]] = []
    wind_dirs = (45.0, 135.0, 225.0, 315.0, 90.0)

    for st in SORTIE_STAGES:
        s_idx = int(st["sortie_idx"])
        seed = 26500 + site_idx * 100 + s_idx * 17
        w_dir = float(wind_dirs[(site_idx + s_idx - 1) % len(wind_dirs)])
        is_drift = st["stage"] in ("unannounced_anchor_drift", "post_drift_self_healing")

        if memory_bank is not None:
            memory_bank.begin_sortie(s_idx)

        env = make_zhushan_env_v26(
            eg.ZhushanSlingEnv,
            site=site, seed=seed,
            start_soc_pct=float(st["start_soc_pct"]),
            wind_ms=2.6, wind_dir_deg=w_dir, gust_amp_ms=0.7,
            regime="dynamic_drift" if is_drift else "unseen_mountain",
            god_view_lookahead=is_oracle,
            anti_swing_mode="zv2_active",
            alt_limit_regime="empirical_t100s_2026_gen3",
            bundle_mass_sigma_kg=float(st["bundle_mass_sigma_kg"]),
            pad_b_shift_xy_m=tuple(st["pad_b_shift_xy_m"]),
            pad_b_shift_z_m=float(st["pad_b_shift_z_m"]),
            gust_scale=float(st["gust_scale"]),
            require_v26=True,
            expected_sha256=EXPECTED_SHA,
        )
        env.reset(seed=seed)
        nom_d = float(getattr(env, "_nominal_d_m", env.d_m))
        active_hist = _avg_hist_wps(hist_buf) if use_hist else None

        # Choose candidate & conformal safety envelope strictly using onboard info (0% CHM except Oracle!)
        def choose_cand(lap_i: int, cur_soc: float, completed_laps: List[Dict[str, Any]]):
            budget_wh = max(0.0, (cur_soc - 22.0) * 18.0)
            est_wh = max(420.0, float(completed_laps[-1]["lap_energy_wh"]) * 1.18) if completed_laps else 440.0
            if is_oracle:
                opts = build_oracle_action_menu(env, dist_m=float(env.d_m), soc_pct=cur_soc, base_est_wh=est_wh, pad_wh=110.0, budget_wh=budget_wh, lap_idx=lap_i)
                flight_opts = [c for c in opts if c.get("action_type") != "swap_battery"]
                if not flight_opts:
                    return None, 0.0, float(env.d_m), 0.0
                return flight_opts[0], 0.0, float(env.d_m), 0.0
            opts = build_coarse_onboard_action_menu(
                env, dist_m=nom_d, soc_pct=cur_soc, base_est_wh=est_wh, pad_wh=110.0,
                budget_wh=budget_wh, lap_idx=lap_i, completed_laps=completed_laps, memory_bank=memory_bank,
            )
            flight_opts = [c for c in opts if c.get("action_type") != "swap_battery"]
            if not flight_opts:
                return None, 0.0, nom_d, 0.0
            if not use_wam:
                return flight_opts[0], 0.0, nom_d, 0.0

            # Swap-WAM policy: pick high-clearance/productive candidate informed by M_geo + M_ep + Stage 2 conformal prior
            # When M_geo has mapped the overflown corridor (hit_frac high), M_geo ALREADY replaces coarse 30m DEM
            # with measured 5 Hz radar surface on overflown cells -> epistemic visual uncertainty shrinks proportionally!
            # When unflown (S1) or after drift forgetting (S4), hit_frac is low -> full Stage 2 conformal safety envelope!
            best_c, best_score, best_pull = flight_opts[0], -1e9, 0.0
            for c in flight_opts:
                hit_f = float(c.get("mem_geo_hit_frac", 0.0))
                ep_prior = float(c.get("mem_ep_delta_score", 0.0))
                # Epistemic pull-up above Coarse-30m-DEM (or M_geo radar surface):
                # At hit_f=0 (unseen S1 or post-drift S4): full conformal visual margin (s2_mean_obs_m + s2_q90_m)
                # At hit_f->1 (mapped S2/S3/S5): M_geo already encodes surface height, only small residual radar buffer!
                unmapped = max(0.0, 1.0 - hit_f)
                pull_c = unmapped * (s2_mean_obs_m + s2_q90_m) + (1.0 - unmapped) * 2.0
                # Prefer high-clearance safe candidates on unmapped terrain, faster/heavier productive candidates once mapped!
                h_lo = float(c.get("liftoff_h_margin_m", 21.5))
                prod = (float(c["kg"]) / 86.0) * (float(c["speed"]) / 11.5)
                safe_pref = unmapped * (0.45 * (h_lo / 30.0)) + (1.0 - unmapped) * (0.55 * prod)
                sc = safe_pref + 0.35 * prod + ep_prior - (0.04 * abs(float(c.get("offset", 0.0))) / 12.0)
                if sc > best_score:
                    best_score = sc
                    best_c = c
                    best_pull = pull_c
            return best_c, best_pull, nom_d, float(best_c.get("mem_geo_hit_frac", 0.0))

        class EvoPol(V5BaselinePolicy):
            def __init__(self) -> None:
                super().__init__()
                self._applied = False
                self.completed_laps: List[Dict[str, Any]] = []
                self.rtk_z = [[] for _ in range(11)]
                self.rtk_y = [[] for _ in range(11)]
                self._cur_cand: Optional[Dict[str, Any]] = None
                self._lap_min_rad = 99.0
                self._prev_viol = 0
                self.hit_fracs: List[float] = []
                self.pulls: List[float] = []

            def _apply_cand(self, lap_i: int, cur_soc: float):
                cand, pull, x_sc, hf = choose_cand(lap_i, cur_soc, self.completed_laps)
                if cand is None:
                    return None, 0.0, 0.0, 0.0, None
                self._cur_cand = cand
                self.hit_fracs.append(hf)
                self.pulls.append(pull)
                if use_hist and active_hist is not None:
                    wps = list(active_hist)
                    v_ld, h_u, kg_c = 10.5, 21.5, 82.0
                else:
                    zs = smooth_z(np.asarray(cand["zs_world"], dtype=float) + pull)
                    ys = list(cand["ys"])
                    wps = [[float(x_sc * k / 12.0), float(ys[12 - k]), float(zs[12 - k])] for k in range(1, 12)]
                    v_ld = min(float(cand["speed"]), MAX_LEGAL_LOADED_SPEED)
                    h_u = float(cand.get("liftoff_h_margin_m", 21.5)) + pull
                    kg_c = float(cand["kg"])
                return cand, kg_c, v_ld, h_u, wps

            def step_control(self, obs):
                if not self._applied:
                    self._applied = True
                    _, kg_c, v_ld, h_u, wps = self._apply_cand(0, float(st["start_soc_pct"]))
                    env.set_live_params(payload_kg=kg_c, v_cruise_ms=v_ld, h_margin_m=h_u)
                    env._custom_waypoints_xyz = list(wps)

                rad_m = float(obs.get("radar_obs_m", obs.get("clearance_m", 20.0)))
                rad_ok = bool(obs.get("radar_locked", True))
                q_std = float(obs.get("tension_q_std_2s_kg", 0.0))
                phase = str(obs.get("phase", getattr(env, "_phase", "")))
                upos = obs.get("uav_pos")

                if memory_bank is not None and upos is not None:
                    memory_bank.ingest_radar_tick(
                        t_s=float(obs.get("t_s", getattr(env, "_t_s", 0.0))),
                        uav_pos=upos, radar_obs_m=rad_m, radar_locked=rad_ok,
                        phase=phase, q_std_2s_kg=q_std, sortie_idx=s_idx,
                    )
                if phase == "CLIMB_CRUISE_TO_A" and rad_ok and rad_m > 0.3:
                    self._lap_min_rad = min(self._lap_min_rad, max(0.0, rad_m - 16.3))

                if use_hist and upos is not None and phase in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A"):
                    ux, uy, uz = float(upos[0]), float(upos[1]), float(upos[2])
                    if 0.0 < ux < nom_d:
                        bi = int(round((ux / max(nom_d, 1.0)) * 12.0)) - 1
                        if 0 <= bi < 11:
                            self.rtk_z[bi].append(uz)
                            self.rtk_y[bi].append(uy)

                if getattr(env, "_phase", "") == "CRUISE_TO_B":
                    env._v_cruise_active = 12.0 if use_hist else MAX_LEGAL_EMPTY_SPEED
                return super().step_control(obs)

            def plan_next_lap(self, obs):
                p = super().plan_next_lap(obs)
                s_lap = obs.get("last_lap_stats") or {}
                cur_viol = int(getattr(env, "_n_violations", 0))
                lap_viol = max(0, cur_viol - self._prev_viol)
                self._prev_viol = cur_viol
                lap_rec = {
                    "payload_kg": float(s_lap.get("payload_kg", 82.0)),
                    "lap_energy_wh": float(s_lap.get("lap_energy_wh", 400.0)),
                    "lap_time_s": float(s_lap.get("lap_time_s", 110.0)),
                    "loaded_max_swing_deg": float(s_lap.get("loaded_max_swing_deg", 15.0)),
                    "loaded_q_std_kg": float(s_lap.get("loaded_q_std_kg", 0.0)),
                }
                self.completed_laps.append(lap_rec)
                if memory_bank is not None and self._cur_cand is not None:
                    memory_bank.record_lap_outcome(
                        self._cur_cand,
                        min_radar_clr_m=float(self._lap_min_rad),
                        loaded_q_std_kg=float(lap_rec["loaded_q_std_kg"]),
                        overload_putdown=False,
                        lap_energy_wh=float(lap_rec["lap_energy_wh"]),
                        payload_kg=float(lap_rec["payload_kg"]),
                        safe_lap=(lap_viol == 0),
                        sortie_idx=s_idx,
                    )
                self._lap_min_rad = 99.0
                if p.get("action") != "continue":
                    return p
                cur_soc = float(obs.get("soc_pct", 50.0))
                cand_next, kg_c, v_ld, h_u, wps = self._apply_cand(len(self.completed_laps), cur_soc)
                if cand_next is None or wps is None:
                    p["action"] = "swap_battery"
                    return p
                p["payload_kg"] = kg_c
                p["v_cruise_ms"] = v_ld
                p["h_margin_m"] = h_u
                p["waypoints_xyz"] = list(wps)
                return p

        pol = EvoPol()
        raw = env.run_episode(pol, telemetry_hz=2.0, seed=seed)
        acc = compute_accounting(raw)

        # Record RTK track for hist_replay_last5
        if use_hist and all(len(b) > 0 for b in pol.rtk_z):
            hist_buf.append([
                [float(nom_d * (k + 1) / 12.0), float(np.median(pol.rtk_y[k])), float(np.median(pol.rtk_z[k]))]
                for k in range(11)
            ])

        mem_sum = memory_bank.summary() if memory_bank is not None else {}
        chain_out.append({
            "site": site, "policy": policy, "sortie_idx": s_idx,
            "stage": st["stage"], "label": st["label"],
            "mean_mem_geo_hit_frac": round(float(np.mean(pol.hit_fracs)), 3) if pol.hit_fracs else 0.0,
            "mean_vis_pull_m": round(float(np.mean(pol.pulls)), 2) if pol.pulls else 0.0,
            "mem_drift_forgets": int(mem_sum.get("drift_events_count", 0)),
            "mem_geo_cells": int(mem_sum.get("m_geo_total_cells", 0)),
            **acc,
        })
    return chain_out


def agg_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    sp = sum(1 for r in rows if r["safe_pass"])
    pc = sum(1 for r in rows if r["phys_collision"])
    tot_t = sum(r["total_time_s"] for r in rows)
    tot_kg_a = sum(r["valid_kg_schemeA"] for r in rows)
    tot_kg_r = sum(r["raw_kg"] for r in rows)
    return {
        "n": n, "safe_pass_count": sp, "safe_pass_pct": round(100.0 * sp / n, 1),
        "phys_collision_pct": round(100.0 * pc / n, 1),
        "mean_violations": round(float(np.mean([r["violations"] for r in rows])), 2),
        "mean_min_clr_m": round(float(np.mean([r["min_canopy_clr_m"] for r in rows])), 2),
        "worst_swing_deg": round(float(np.max([r["max_swing_deg"] for r in rows])), 2),
        "mean_laps": round(float(np.mean([r["laps"] for r in rows])), 2),
        "kg_per_h_schemeA": round(3600.0 * tot_kg_a / max(tot_t, 1.0), 1),
        "kg_per_h_raw": round(3600.0 * tot_kg_r / max(tot_t, 1.0), 1),
        "net_yuan_per_h_schemeA": round(float(np.mean([r["net_yuan_per_h_schemeA"] for r in rows])), 2),
        "mean_energy_wh": round(float(np.mean([r["energy_wh"] for r in rows])), 1),
        "mean_mem_geo_hit_frac": round(float(np.mean([r["mean_mem_geo_hit_frac"] for r in rows])), 3),
        "mean_vis_pull_m": round(float(np.mean([r["mean_vis_pull_m"] for r in rows])), 2),
        "total_drift_forgets": int(sum(r["mem_drift_forgets"] for r in rows)),
    }


def main() -> None:
    t0 = time.monotonic()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    # Load Stage 2 M1_WAM_Full17f split-conformal q90 & empirical obstacle prior from Stage 2 val (0 unseen-site tuning!)
    s2_sum = json.loads(Path("/data/wam_v26_gpu016/out/stage2_full/stage2_3seed_summary.json").read_text(encoding="utf-8"))
    s2_q90_m = float(s2_sum["arms"]["M1_WAM_Full17f"]["conformal_q90_under_m"]["mean"])
    # Mean predicted obstacle protrusion from Stage 2 18 real 3080Ti clips (strictly onboard, 0% CHM!)
    sc18_p = Path("/data/wam_v26_gpu016/out/stage2_real_vision/scores_18clips_all_arms.json")
    if sc18_p.is_file():
        sc18 = json.loads(sc18_p.read_text(encoding="utf-8"))
        s2_mean_obs_m = float(np.mean([c["arms"]["M1_WAM_Full17f"]["pred_max_obs_m"] for c in sc18["clips"]]))
    else:
        s2_mean_obs_m = 9.0

    tasks = [(site, si, pol, s2_q90_m, s2_mean_obs_m) for pol in POLICIES for si, site in enumerate(UNSEEN6)]
    print(f"[TABLE3_5BAT] Launching {len(tasks)} 5-battery chains (=150 episodes) across 30 workers (q90={s2_q90_m:.3f}m, mean_obs={s2_mean_obs_m:.2f}m)...", flush=True)

    all_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=30) as ex:
        for ch in ex.map(run_one_chain, tasks):
            all_rows.extend(ch)

    out = {
        "n_episodes": len(all_rows),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "frozen_env_sha256": EXPECTED_SHA,
        "unseen_sites": UNSEEN6,
        "stage2_conformal_q90_m": round(s2_q90_m, 3),
        "stage2_mean_pred_obs_m": round(s2_mean_obs_m, 3),
        "human_learning_curve_ref": HUMAN_LEARNING_CURVE_REF,
        "overall_by_policy": {pol: agg_rows([r for r in all_rows if r["policy"] == pol]) for pol in POLICIES},
        "by_policy_and_sortie": {
            pol: {
                f"S{s}": agg_rows([r for r in all_rows if r["policy"] == pol and r["sortie_idx"] == s])
                for s in range(1, 6)
            }
            for pol in POLICIES
        },
        "episodes": all_rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("TABLE3_5BATTERY_DONE", json.dumps(out["overall_by_policy"], indent=2), flush=True)


if __name__ == "__main__":
    main()
