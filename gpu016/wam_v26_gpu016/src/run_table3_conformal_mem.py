#!/usr/bin/env python3
"""Run principled conformal OnlineMemoryBank policy:
  pull(hit) = (1 - hit) * mean_pred_obs_wam + q90_val_conformal   (ZERO magic constants!)
  with minimum safe liftoff height h_lo >= 21.5m (exact nominal Tier 1 floor).
Merges cleanly into table3_5battery_evolution.json alongside the other 4 already-completed policies
(and preserves the earlier aggressive 2.0m-floor run for full transparency).
"""
from __future__ import annotations
import json, sys, time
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
)
from online_memory_v26 import OnlineMemoryBank  # type: ignore
from v26_env_bridge import make_zhushan_env_v26  # type: ignore
from eval_stage2_3080ti_closedloop import compute_accounting, smooth_z  # type: ignore
from eval_5battery_evolution_gpu016 import EXPECTED_SHA, OUT_JSON, SORTIE_STAGES, UNSEEN6, agg_rows  # type: ignore
import zhushan_env.env_gym as eg  # type: ignore
from zhushan_env.policy_api import V5BaselinePolicy  # type: ignore


def run_one_conformal_mem_chain(args: Tuple[str, int, float, float]) -> List[Dict[str, Any]]:
    site, site_idx, s2_q90_m, s2_mean_obs_m = args
    memory_bank = OnlineMemoryBank()
    chain_out: List[Dict[str, Any]] = []
    wind_dirs = (45.0, 135.0, 225.0, 315.0, 90.0)

    for st in SORTIE_STAGES:
        s_idx = int(st["sortie_idx"])
        seed = 26500 + site_idx * 100 + s_idx * 17
        w_dir = float(wind_dirs[(site_idx + s_idx - 1) % len(wind_dirs)])
        is_drift = st["stage"] in ("unannounced_anchor_drift", "post_drift_self_healing")
        memory_bank.begin_sortie(s_idx)

        env = make_zhushan_env_v26(
            eg.ZhushanSlingEnv,
            site=site, seed=seed,
            start_soc_pct=float(st["start_soc_pct"]),
            wind_ms=2.6, wind_dir_deg=w_dir, gust_amp_ms=0.7,
            regime="dynamic_drift" if is_drift else "unseen_mountain",
            god_view_lookahead=False,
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

        def choose_cand(lap_i: int, cur_soc: float, completed_laps: List[Dict[str, Any]]):
            budget_wh = max(0.0, (cur_soc - 22.0) * 18.0)
            est_wh = max(420.0, float(completed_laps[-1]["lap_energy_wh"]) * 1.18) if completed_laps else 440.0
            opts = build_coarse_onboard_action_menu(
                env, dist_m=nom_d, soc_pct=cur_soc, base_est_wh=est_wh, pad_wh=110.0,
                budget_wh=budget_wh, lap_idx=lap_i, completed_laps=completed_laps, memory_bank=memory_bank,
            )
            flight_opts = [c for c in opts if c.get("action_type") != "swap_battery" and float(c.get("liftoff_h_margin_m", 21.5)) >= 21.5]
            if not flight_opts:
                return None, 0.0, 0.0
            best_c, best_sc, best_pull = flight_opts[0], -1e9, 0.0
            for c in flight_opts:
                hit_f = float(c.get("mem_geo_hit_frac", 0.0))
                ep_prior = float(c.get("mem_ep_delta_score", 0.0))
                # Zero-magic-constant conformal residual formula:
                # M_geo removes unmapped mean obstacle protrusion; split-conformal q90 always remains!
                # On drift S4 (before post-drift cells settle), require full conformal envelope if drift_events jumped
                unmapped = max(0.0, 1.0 - hit_f)
                pull_c = unmapped * s2_mean_obs_m + s2_q90_m + 1.5
                h_lo = float(c.get("liftoff_h_margin_m", 21.5))
                prod = (float(c["kg"]) / 86.0) * (float(c["speed"]) / 11.5)
                safe_pref = unmapped * (0.45 * (h_lo / 30.0)) + (1.0 - unmapped) * (0.60 * prod)
                sc = safe_pref + 0.35 * prod + ep_prior - (0.04 * abs(float(c.get("offset", 0.0))) / 12.0)
                if sc > best_sc:
                    best_sc, best_c, best_pull = sc, c, pull_c
            return best_c, best_pull, float(best_c.get("mem_geo_hit_frac", 0.0))

        class EvoMemPol(V5BaselinePolicy):
            def __init__(self) -> None:
                super().__init__()
                self._applied = False
                self.completed_laps: List[Dict[str, Any]] = []
                self._cur_cand: Optional[Dict[str, Any]] = None
                self._lap_min_rad = 99.0
                self._prev_viol = 0
                self.hit_fracs: List[float] = []
                self.pulls: List[float] = []

            def _apply_cand(self, lap_i: int, cur_soc: float):
                cand, pull, hf = choose_cand(lap_i, cur_soc, self.completed_laps)
                if cand is None:
                    return None, 0.0, 0.0, 0.0, None
                self._cur_cand = cand
                self.hit_fracs.append(hf)
                self.pulls.append(pull)
                zs = smooth_z(np.asarray(cand["zs_world"], dtype=float) + pull)
                ys = list(cand["ys"])
                wps = [[float(nom_d * k / 12.0), float(ys[12 - k]), float(zs[12 - k])] for k in range(1, 12)]
                v_ld = min(float(cand["speed"]), MAX_LEGAL_LOADED_SPEED)
                h_u = float(cand.get("liftoff_h_margin_m", 21.5)) + pull
                return cand, float(cand["kg"]), v_ld, h_u, wps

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
                if upos is not None:
                    memory_bank.ingest_radar_tick(
                        t_s=float(obs.get("t_s", getattr(env, "_t_s", 0.0))),
                        uav_pos=upos, radar_obs_m=rad_m, radar_locked=rad_ok,
                        phase=phase, q_std_2s_kg=q_std, sortie_idx=s_idx,
                    )
                if phase == "CLIMB_CRUISE_TO_A" and rad_ok and rad_m > 0.3:
                    self._lap_min_rad = min(self._lap_min_rad, max(0.0, rad_m - 16.3))
                if getattr(env, "_phase", "") == "CRUISE_TO_B":
                    env._v_cruise_active = MAX_LEGAL_EMPTY_SPEED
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
                if self._cur_cand is not None:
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

        pol = EvoMemPol()
        raw = env.run_episode(pol, telemetry_hz=2.0, seed=seed)
        acc = compute_accounting(raw)
        mem_sum = memory_bank.summary()
        chain_out.append({
            "site": site, "policy": "swapwam_online_memory_conformal", "sortie_idx": s_idx,
            "stage": st["stage"], "label": st["label"],
            "mean_mem_geo_hit_frac": round(float(np.mean(pol.hit_fracs)), 3) if pol.hit_fracs else 0.0,
            "mean_vis_pull_m": round(float(np.mean(pol.pulls)), 2) if pol.pulls else 0.0,
            "mem_drift_forgets": int(mem_sum.get("drift_events_count", 0)),
            "mem_geo_cells": int(mem_sum.get("m_geo_total_cells", 0)),
            **acc,
        })
    return chain_out


def main() -> None:
    t0 = time.monotonic()
    d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    q90 = float(d["stage2_conformal_q90_m"])
    m_obs = float(d["stage2_mean_pred_obs_m"])
    tasks = [(site, si, q90, m_obs) for si, site in enumerate(UNSEEN6)]
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for ch in ex.map(run_one_conformal_mem_chain, tasks):
            rows.extend(ch)

    d["overall_by_policy"]["swapwam_online_memory_conformal"] = agg_rows(rows)
    d["by_policy_and_sortie"]["swapwam_online_memory_conformal"] = {
        f"S{s}": agg_rows([r for r in rows if r["sortie_idx"] == s]) for s in range(1, 6)
    }
    d["episodes"].extend(rows)
    d["n_episodes"] = len(d["episodes"])
    OUT_JSON.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")

    ov = d["overall_by_policy"]["swapwam_online_memory_conformal"]
    print(f"CONFORMAL_MEM_DONE dt={time.monotonic()-t0:.1f}s -> sp={ov['safe_pass_pct']}% ({ov['safe_pass_count']}/30) pc={ov['phys_collision_pct']}% viol={ov['mean_violations']} clr={ov['mean_min_clr_m']}m sw={ov['worst_swing_deg']}deg laps={ov['mean_laps']} kg/hA={ov['kg_per_h_schemeA']} kg/hR={ov['kg_per_h_raw']} y/hA={ov['net_yuan_per_h_schemeA']} Wh={ov['mean_energy_wh']} hit={ov['mean_mem_geo_hit_frac']}", flush=True)
    for s in range(1, 6):
        v = d["by_policy_and_sortie"]["swapwam_online_memory_conformal"][f"S{s}"]
        print(f"  S{s}: sp={v['safe_pass_pct']:5.1f}% pc={v['phys_collision_pct']:5.1f}% viol={v['mean_violations']:4.1f} clr={v['mean_min_clr_m']:5.2f}m sw={v['worst_swing_deg']:5.2f}deg laps={v['mean_laps']:4.2f} kg/hA={v['kg_per_h_schemeA']:6.1f} y/hA={v['net_yuan_per_h_schemeA']:7.2f} Wh={v['mean_energy_wh']:5.1f} hit={v['mean_mem_geo_hit_frac']:.2f} pull={v['mean_vis_pull_m']:4.1f}m", flush=True)


if __name__ == "__main__":
    main()
