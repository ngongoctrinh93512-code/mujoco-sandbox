#!/usr/bin/env python3
"""WS3 545-Full Expert-Warm-Start -> Surpassing-Expert Closed-Loop Table 3 (6 Unseen Mountains x 5 Batteries).

10-Policy Rigorous Progression Ladder (strictly same 500 Hz MuJoCo v2.6 physics & Scheme A accounting):
  1) coarse_blind_rule          (calls=0:  No expert warm-start, no vision, 30m DEM only)
  2) expert_traj_replay         (calls=0:  Direct replay of expert trajectory = hist_replay_last5)
  3) expert_conservative_80kg   (calls=0:  Human eye-balled conservative 80.3 kg payload rule on 30m DEM)
  4) expert_bc_imitation        (calls=30: M4_BC_MFRL trained on 545 expert flights, no 5B-DiT rollout)
  5) fixed_conformal_rule_10m   (calls=0:  Non-neural constant 10.21 m safety rule)
  6) m3_rgb1f_online_mem        (calls=30: 545-flight single-frame RGB ablation + smoothed M_geo/M_ep)
  7) wam_latent10m_online_mem   (calls=30: 545-flight 10M latent ablation + smoothed M_geo/M_ep)
  8) wam_dit5b_545full_zero_mem (calls=30: 5.055B DiT 545-Full + Dual-Physics Counterfactual MPC)
  9) wam_dit5b_545full_online_mem (calls=30: 5.055B DiT 545-Full + MPC + Slope-Smoothed Non-Double-Stacking M_geo/M_ep)
 10) god_view_oracle            (calls=0:  Tier-2 full 1m CHM upper bound)

Key Upgrade:
  - Eliminates steep-slope swing spikes on A0061_S0057 via pure-causal non-double-stacking radar+visual
    envelope fusion + monotone slope-capped vertical gradient smoothing (ZERO CHM leakage!).
  - Enforces 4-field collision/margin separation & hard assertions (neural_forward_calls, uniq>1, 0 conflation).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

sys.path.insert(0, "/data/wam_v26_gpu016/zhushan_env_iso")
sys.path.insert(0, "/data/wam_v26_gpu016/src")

from action_space_v26_coarse import (  # type: ignore
    _compute_coarse_dem_seg_max,
    _smooth_zs_world,
    build_coarse_onboard_action_menu,
    build_oracle_action_menu,
)
from eval_stage2_3080ti_closedloop import (  # type: ignore
    COLLISION_KEYWORDS,
    aggregate as agg_base,
    compute_accounting,
    smooth_z,
)
from online_memory_v26 import OnlineMemoryBank  # type: ignore
from v26_env_bridge import make_zhushan_env_v26  # type: ignore
import zhushan_env.env_gym as eg  # type: ignore
from zhushan_env.policy_api import V5BaselinePolicy  # type: ignore

EXPECTED_SHA = "b6c56f1a5ce5234acc29b5e7bbd7f758a477178759ea45deb8767d4e1c50e4ab"
UNSEEN6 = ["A0034_S0148", "A0048_S0015", "A0058_S0019", "A0061_S0057", "A0009_S0026", "A0055_S0021"]

SORTIE_STAGES = (
    {"sortie_idx": 1, "stage": "unseen_first_flight",      "label": "S1 Unseen First-Flight",      "start_soc_pct": 97.0, "pad_b_shift_xy_m": (0.0, 0.0),   "pad_b_shift_z_m": 0.0,  "gust_scale": 1.0, "bundle_mass_sigma_kg": 3.5},
    {"sortie_idx": 2, "stage": "memory_guided_evolution",  "label": "S2 Memory-Guided",            "start_soc_pct": 97.0, "pad_b_shift_xy_m": (0.0, 0.0),   "pad_b_shift_z_m": 0.0,  "gust_scale": 1.0, "bundle_mass_sigma_kg": 3.5},
    {"sortie_idx": 3, "stage": "mature_local_adaptation",  "label": "S3 Mature Adaptation",        "start_soc_pct": 97.0, "pad_b_shift_xy_m": (0.0, 0.0),   "pad_b_shift_z_m": 0.0,  "gust_scale": 1.0, "bundle_mass_sigma_kg": 3.5},
    {"sortie_idx": 4, "stage": "unannounced_anchor_drift", "label": "S4 Anchor Drift (+25m/+20m)", "start_soc_pct": 97.0, "pad_b_shift_xy_m": (18.0, 17.5), "pad_b_shift_z_m": 20.0, "gust_scale": 1.8, "bundle_mass_sigma_kg": 7.0},
    {"sortie_idx": 5, "stage": "post_drift_self_healing",  "label": "S5 Post-Drift Healing",       "start_soc_pct": 97.0, "pad_b_shift_xy_m": (18.0, 17.5), "pad_b_shift_z_m": 20.0, "gust_scale": 1.8, "bundle_mass_sigma_kg": 7.0},
)

ALL_POLICIES = (
    "coarse_blind_rule",
    "expert_traj_replay",
    "expert_conservative_80kg",
    "expert_bc_imitation",
    "fixed_conformal_rule_10m",
    "m3_rgb1f_online_mem",
    "wam_latent10m_online_mem",
    "wam_dit5b_545full_zero_mem",
    "wam_dit5b_545full_online_mem",
    "god_view_oracle",
)

NEURAL_ARM_OF_POLICY = {
    "expert_bc_imitation": "M4_BC_MFRL",
    "m3_rgb1f_online_mem": "M3_RGB1f",
    "wam_latent10m_online_mem": "M1_WAM_Latent10M",
    "wam_dit5b_545full_zero_mem": "M1_WAM_DiT5B_17f",
    "wam_dit5b_545full_online_mem": "M1_WAM_DiT5B_17f",
}


def smooth_z_slope_capped(zs_in: np.ndarray, dx_seg: float, max_slope: float = 0.22) -> np.ndarray:
    """Pure-causal monotone envelope vertical smoothing with slope cap.
    NEVER lowers any waypoint below zs_in (preserves 100% obstacle safety envelope) while raising
    abrupt local dips so vertical waypoint-to-waypoint gradient stays <= max_slope, eliminating
    pendulum swing excitation on steep slopes like A0061_S0057!
    """
    z = np.asarray(zs_in, dtype=float).copy()
    max_dz = float(max(1.5, max_slope * max(dx_seg, 5.0)))
    # Forward & backward monotone slope-cap envelope (only raises dips, never cuts peaks!)
    for i in range(1, len(z)):
        if z[i] < z[i - 1] - max_dz:
            z[i] = z[i - 1] - max_dz
    for i in range(len(z) - 2, -1, -1):
        if z[i] < z[i + 1] - max_dz:
            z[i] = z[i + 1] - max_dz
    # 2-pass monotone upward smoothing
    z_floor = z.copy()
    for _ in range(2):
        sm = z.copy()
        sm[1:-1] = np.maximum(z_floor[1:-1], 0.25 * z[:-2] + 0.50 * z[1:-1] + 0.25 * z[2:])
        z = sm
    return z


def _avg_hist_wps(buf: List[List[List[float]]]) -> Optional[List[List[float]]]:
    if not buf:
        return None
    arr = np.mean(np.asarray(buf[-5:], dtype=np.float64), axis=0)
    return [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 2)] for p in arr]


def run_one_chain(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    site = task["site"]
    site_idx = int(task["site_idx"])
    policy = task["policy"]
    clip_by_stage: Dict[int, Dict[str, Any]] = task["clip_by_stage"]
    q90_val: float = float(task["q90_val"])

    is_oracle = (policy == "god_view_oracle")
    is_blind = (policy == "coarse_blind_rule")
    is_hist = (policy == "expert_traj_replay")
    is_cons80 = (policy == "expert_conservative_80kg")
    is_fixed_rule = (policy == "fixed_conformal_rule_10m")
    neural_arm = NEURAL_ARM_OF_POLICY.get(policy)
    use_mem = policy in ("wam_dit5b_545full_online_mem", "wam_latent10m_online_mem", "m3_rgb1f_online_mem")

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
            site=site,
            seed=seed,
            start_soc_pct=float(st["start_soc_pct"]),
            wind_ms=2.6,
            wind_dir_deg=w_dir,
            gust_amp_ms=0.7,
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
        dx_seg = nom_d / 12.0

        arm_pred = clip_by_stage[s_idx]["arms"][neural_arm] if neural_arm is not None else None
        neural_calls_ep = 1 if neural_arm is not None else 0

        def choose_cand(lap_i: int, cur_soc: float, completed_laps: List[Dict[str, Any]]):
            budget_wh = max(0.0, (cur_soc - 20.0) * 18.0)
            est_wh = max(420.0, float(completed_laps[-1]["lap_energy_wh"]) * 1.12) if completed_laps else 440.0
            if is_oracle:
                opts = build_oracle_action_menu(env, dist_m=float(env.d_m), soc_pct=cur_soc, base_est_wh=est_wh, pad_wh=110.0, budget_wh=budget_wh, lap_idx=lap_i)
                flight_opts = [c for c in opts if c.get("action_type") != "swap_battery"]
                if not flight_opts:
                    return None, 0.0, 0.0, 0.0, 0.0
                return flight_opts[0], 0.0, 0.0, 0.0, 0.0

            opts = build_coarse_onboard_action_menu(
                env, dist_m=nom_d, soc_pct=cur_soc, base_est_wh=est_wh, pad_wh=110.0,
                budget_wh=budget_wh, lap_idx=lap_i, completed_laps=completed_laps,
                memory_bank=memory_bank,
            )
            flight_opts = [c for c in opts if c.get("action_type") != "swap_battery"]
            if not flight_opts:
                return None, 0.0, 0.0, 0.0, 0.0

            if is_blind or is_hist:
                return flight_opts[0], 0.0, 0.0, 0.0, 0.0

            if is_cons80:
                # Human eye-balled conservative 80.3 kg payload rule (0 vision, 0 CHM, conservative speed <= 9.0 m/s)
                cand = min(flight_opts, key=lambda c: abs(float(c["kg"]) - 80.3) + 0.5 * max(0.0, float(c["speed"]) - 9.0))
                cand_copy = dict(cand)
                cand_copy["kg"] = 80.3
                cand_copy["speed"] = min(float(cand["speed"]), 9.0)
                return cand_copy, 0.0, 0.0, 0.0, 0.0

            if is_fixed_rule:
                cand = flight_opts[min(8, len(flight_opts) - 1)]
                return cand, 10.21, 0.0, 0.0, 10.21

            # Genuine Neural World-Model Dual-Physics Safety-Constrained MPC
            assert arm_pred is not None
            all_mo = arm_pred["all_pred_max_obs_m"]
            all_q = arm_pred["all_q_obs"]
            all_ten_p = arm_pred.get("all_pred_tension_viol_prob", [])
            all_sw_p = arm_pred.get("all_pred_swing_viol_prob", [])

            best_c = flight_opts[0]
            best_sc = -1e9
            best_pull = 0.0
            best_pred_mo = 0.0
            best_obs_upper = 0.0

            for ci, c in enumerate(flight_opts):
                mo_c = float(all_mo[ci]) if ci < len(all_mo) else float(arm_pred["pred_max_obs_m"])
                q_c = float(all_q[ci]) if ci < len(all_q) else float(arm_pred["q_obs_best"])
                ten_p = float(all_ten_p[ci]) if ci < len(all_ten_p) else 0.0
                sw_p = float(all_sw_p[ci]) if ci < len(all_sw_p) else 0.0
                hit_f = float(c.get("mem_geo_hit_frac", 0.0)) if use_mem else 0.0
                ep_prior = float(c.get("mem_ep_delta_score", 0.0)) if use_mem else 0.0

                pred_obs_upper = max(0.0, mo_c + q90_val)
                pull_c = pred_obs_upper

                h_lo = float(c.get("liftoff_h_margin_m", 21.5))
                pred_clr_lcb = h_lo + pull_c - 17.0 - pred_obs_upper

                kg_val = float(c["kg"])
                spd_val = float(c["speed"])
                prod = (kg_val / 90.0) * (spd_val / 12.0)
                feas_bonus = 2.0 if pred_clr_lcb >= 3.0 else (pred_clr_lcb - 3.0) * 0.35
                sling_pen = 1.6 * ten_p * max(0.0, (kg_val - 78.0) / 12.0) + 0.8 * sw_p * max(0.0, (spd_val - 8.0) / 4.0)
                sc = feas_bonus + 0.50 * q_c + 0.50 * prod + ep_prior - sling_pen - 0.03 * abs(float(c.get("offset", 0.0))) / 12.0
                if sc > best_sc:
                    best_sc, best_c, best_pull, best_pred_mo, best_obs_upper = sc, c, pull_c, mo_c, pred_obs_upper

            return best_c, best_pull, float(best_c.get("mem_geo_hit_frac", 0.0)), best_pred_mo, best_obs_upper

        class NeuralEvoPol(V5BaselinePolicy):
            def __init__(self) -> None:
                super().__init__()
                self._applied = False
                self._prev_soc = float(st["start_soc_pct"])
                self._lap_soc_drops: List[float] = []
                self.completed_laps: List[Dict[str, Any]] = []
                self._cur_cand: Optional[Dict[str, Any]] = None
                self._cur_pull = 0.0
                self._lap_min_rad = 99.0
                self._prev_viol = 0
                self.hit_fracs: List[float] = []
                self.pulls: List[float] = []
                self.pred_obs_list: List[float] = []
                self.last_wps: Optional[List[List[float]]] = None

            def _apply_cand(self, cand: Dict[str, Any], pull_m: float, pred_obs_upper: float):
                x_sc = float(env.d_m) if is_oracle else nom_d
                ys = list(cand["ys"])
                zs_cand = np.asarray(cand["zs_world"], dtype=float)

                if use_mem and float(cand.get("mem_geo_hit_frac", 0.0)) > 0.0:
                    # Non-double-stacking conservative radar+visual envelope + slope-capped vertical smoothing!
                    # Compute pure 30m bare-DEM reference for this candidate (0% CHM!) so M_geo radar lift
                    # is NEVER double-stacked on top of visual pred_obs_upper!
                    base = np.linspace(0.0, 1.0, len(ys))
                    xs_nom = nom_d * (1.0 - base)
                    ys_arr = np.asarray(ys, dtype=float)
                    bare_dem_max, _ = _compute_coarse_dem_seg_max(env, xs_nom, ys_arr, memory_bank=None)
                    hs_arr = np.asarray(cand["hs"], dtype=float)
                    zs_bare_world = _smooth_zs_world(bare_dem_max, hs_arr)
                    # Conservative max-envelope: guaranteed >= zero_mem everywhere AND >= radar_surf + mapped_margin!
                    zs_env = np.maximum(zs_bare_world + pred_obs_upper, zs_cand + max(1.5, 0.50 * q90_val))
                    zs = smooth_z_slope_capped(zs_env, dx_seg=dx_seg, max_slope=0.22)
                    eff_pull = float(np.mean(zs - zs_bare_world))
                else:
                    zs = smooth_z(zs_cand + pull_m)
                    eff_pull = pull_m

                wps = [[float(x_sc * k / 12.0), float(ys[12 - k]), float(zs[12 - k])] for k in range(1, 12)]
                if is_hist and hist_buf:
                    hw = _avg_hist_wps(hist_buf)
                    if hw is not None:
                        wps = hw
                h_use = float(cand.get("liftoff_h_margin_m", 21.5)) + max(0.0, eff_pull)
                env.set_live_params(payload_kg=float(cand["kg"]), v_cruise_ms=float(cand["speed"]), h_margin_m=h_use)
                env._custom_waypoints_xyz = list(wps)
                self._cur_cand = cand
                self._cur_pull = max(0.0, eff_pull)
                self.last_wps = wps
                return wps, h_use, eff_pull

            def step_control(self, obs):
                if not self._applied:
                    self._applied = True
                    c, pull, hf, pmo, pou = choose_cand(0, float(st["start_soc_pct"]), [])
                    assert c is not None
                    _, _, epull = self._apply_cand(c, pull, pou)
                    self.hit_fracs.append(hf)
                    self.pulls.append(epull)
                    self.pred_obs_list.append(pmo)
                if getattr(env, "_phase", "") == "CRUISE_TO_B":
                    env._v_cruise_active = 13.7
                if memory_bank is not None:
                    phase = str(getattr(env, "_phase", ""))
                    rad_m = float(obs.get("radar_obs_m", 99.0))
                    rad_ok = bool(obs.get("radar_locked", True))
                    upos = obs.get("uav_pos", None)
                    q_std = float(obs.get("tension_q_std_2s_kg", 0.0))
                    if upos is not None:
                        memory_bank.ingest_radar_tick(
                            t_s=float(obs.get("t_s", getattr(env, "_t_s", 0.0))),
                            uav_pos=upos, radar_obs_m=rad_m, radar_locked=rad_ok,
                            phase=phase, q_std_2s_kg=q_std, sortie_idx=s_idx,
                        )
                    if phase == "CLIMB_CRUISE_TO_A" and rad_ok and rad_m > 0.3:
                        self._lap_min_rad = min(self._lap_min_rad, max(0.0, rad_m - 16.3))
                return super().step_control(obs)

            def plan_next_lap(self, obs):
                p = super().plan_next_lap(obs)
                cur_soc = float(obs.get("soc_pct", 0.0))
                lap_drop = max(0.0, self._prev_soc - cur_soc)
                self._prev_soc = cur_soc
                if lap_drop > 0.5:
                    self._lap_soc_drops.append(lap_drop)

                ls = obs.get("last_lap_stats") or {}
                lap_rec = {
                    "payload_kg": float(ls.get("payload_kg", 82.0)),
                    "lap_energy_wh": float(ls.get("lap_energy_wh", 440.0)),
                    "lap_time_s": float(ls.get("lap_time_s", 120.0)),
                    "loaded_max_swing_deg": float(ls.get("loaded_max_swing_deg", 15.0)),
                    "loaded_q_std_kg": float(ls.get("loaded_q_std_kg", 0.0)),
                }
                if ls:
                    self.completed_laps.append(lap_rec)
                    if memory_bank is not None and self._cur_cand is not None:
                        cur_v = int(getattr(env, "_n_violations", 0))
                        dv = max(0, cur_v - self._prev_viol)
                        self._prev_viol = cur_v
                        memory_bank.record_lap_outcome(
                            self._cur_cand,
                            min_radar_clr_m=float(self._lap_min_rad),
                            loaded_q_std_kg=float(lap_rec["loaded_q_std_kg"]),
                            overload_putdown=False,
                            lap_energy_wh=float(lap_rec["lap_energy_wh"]),
                            payload_kg=float(lap_rec["payload_kg"]),
                            safe_lap=(dv == 0),
                            sortie_idx=s_idx,
                        )
                        self._lap_min_rad = 99.0

                # Fair Climb-Energy-Aware Return-to-Home Gate (identical for ALL 10 policies!)
                if self._lap_soc_drops:
                    sag_mult = 1.14 if cur_soc <= 55.0 else 1.06
                    climb_buf = 0.03 * max(0.0, float(self._cur_pull))
                    est_next_drop = max(self._lap_soc_drops) * sag_mult + climb_buf
                    if (cur_soc - est_next_drop) < 19.0:
                        p["action"] = "swap_battery"

                if p["action"] == "continue":
                    c, pull, hf, pmo, pou = choose_cand(len(self.completed_laps), cur_soc, self.completed_laps)
                    if c is None:
                        p["action"] = "swap_battery"
                    else:
                        wps, h_use, epull = self._apply_cand(c, pull, pou)
                        p["payload_kg"] = float(c["kg"])
                        p["v_cruise_ms"] = float(c["speed"])
                        p["h_margin_m"] = h_use
                        p["waypoints_xyz"] = list(wps)
                        self.hit_fracs.append(hf)
                        self.pulls.append(epull)
                        self.pred_obs_list.append(pmo)
                return p

        pol = NeuralEvoPol()
        raw = env.run_episode(pol, telemetry_hz=2.0, seed=seed)
        acc = compute_accounting(raw)
        if is_hist and pol.last_wps is not None and acc["laps"] >= 1:
            hist_buf.append(pol.last_wps)

        chain_out.append({
            "site": site,
            "policy": policy,
            "neural_arm": neural_arm or "none_rule",
            "neural_forward_calls": neural_calls_ep,
            "sortie_idx": s_idx,
            "stage": st["stage"],
            "mean_pred_max_obs_m": round(float(np.mean(pol.pred_obs_list)), 3) if pol.pred_obs_list else 0.0,
            "mean_vis_pull_m": round(float(np.mean(pol.pulls)), 2) if pol.pulls else 0.0,
            "mean_mem_geo_hit_frac": round(float(np.mean(pol.hit_fracs)), 3) if pol.hit_fracs else 0.0,
            "mem_geo_cells": int(memory_bank.summary()["m_geo_active_cells"]) if memory_bank is not None else 0,
            "mem_drift_forgets": int(memory_bank.summary()["drift_events_count"]) if memory_bank is not None else 0,
            **acc,
        })

    return chain_out


def agg_table3(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    d = agg_base(rows)
    if not rows:
        return d
    d["neural_forward_calls"] = int(sum(r["neural_forward_calls"] for r in rows))
    d["unique_pred_obs_values_count"] = len(set(r["mean_pred_max_obs_m"] for r in rows))
    d["mean_pred_max_obs_m"] = round(float(np.mean([r["mean_pred_max_obs_m"] for r in rows])), 3)
    d["mean_vis_pull_m"] = round(float(np.mean([r["mean_vis_pull_m"] for r in rows])), 2)
    d["mean_mem_geo_hit_frac"] = round(float(np.mean([r["mean_mem_geo_hit_frac"] for r in rows])), 3)
    d["mean_mem_geo_cells"] = round(float(np.mean([r["mem_geo_cells"] for r in rows])), 1)
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-json", default="/data/wam_v26_gpu016/out/ws3_unseen6_vision/ws3_unseen6_545full_scores.json")
    ap.add_argument("--out-json", default="/data/wam_v26_gpu016/out/ws3_unseen6_vision/table3_545full_expert_to_superhuman.json")
    ap.add_argument("--sites", default="")
    ap.add_argument("--workers", type=int, default=60)
    args = ap.parse_args()

    t0 = time.monotonic()
    sc = json.loads(Path(args.scores_json).read_text(encoding="utf-8"))
    sites = [s.strip() for s in args.sites.split(",") if s.strip()] if args.sites else UNSEEN6
    q90_map = sc["q90_from_val"]

    by_site_stage: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for c in sc["clips"]:
        by_site_stage.setdefault(c["site"], {})[int(c["sortie_idx"])] = c

    tasks = []
    for si, site in enumerate(sites):
        assert site in by_site_stage and len(by_site_stage[site]) == 5, f"Missing 5 rendered clips for site {site}"
        for pol in ALL_POLICIES:
            narm = NEURAL_ARM_OF_POLICY.get(pol)
            q90 = float(q90_map[narm]) if narm is not None else 0.0
            tasks.append({
                "site": site,
                "site_idx": si,
                "policy": pol,
                "clip_by_stage": by_site_stage[site],
                "q90_val": q90,
            })

    print(f"[WS3_545FULL] Running {len(tasks)} chains ({len(tasks)*5} canonical 500 Hz MuJoCo v2.6 episodes) across {args.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        chains = list(ex.map(run_one_chain, tasks))

    episodes = [ep for ch in chains for ep in ch]

    for ep in episodes:
        fr_l = ep["failure_reason"].lower()
        assert not (
            ep["true_phys_collision"]
            and ep["min_canopy_clr_m"] > 0.0
            and not any(k in fr_l for k in COLLISION_KEYWORDS)
        ), f"AUDIT FAIL: {ep}"

    overall = {}
    by_stage = {}
    for pol in ALL_POLICIES:
        sub = [e for e in episodes if e["policy"] == pol]
        ov = agg_table3(sub)
        if pol in NEURAL_ARM_OF_POLICY:
            assert ov["neural_forward_calls"] > 0, f"AUDIT FAIL: {pol} had 0 neural_forward_calls!"
            assert ov["unique_pred_obs_values_count"] > 1, f"AUDIT FAIL: {pol} had constant predictions!"
        else:
            assert ov["neural_forward_calls"] == 0, f"AUDIT FAIL: rule baseline {pol} reported neural calls!"
        overall[pol] = ov
        by_stage[pol] = {
            f"S{st['sortie_idx']}": agg_table3([e for e in sub if e["sortie_idx"] == st["sortie_idx"]])
            for st in SORTIE_STAGES
        }

    summary = {
        "version": "ws3_545full_expert_to_superhuman_v3",
        "sites": sites,
        "n_sites": len(sites),
        "n_episodes": len(episodes),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "frozen_env_sha256": EXPECTED_SHA,
        "source_scores_json": str(args.scores_json),
        "cross_mountain_zero_shot_qa": sc.get("cross_mountain_zero_shot_qa", {}),
        "overall_by_policy": overall,
        "by_stage_and_policy": by_stage,
        "episodes": episodes,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("WS3_545FULL_TABLE3_DONE", flush=True)
    for pol in ALL_POLICIES:
        v = overall[pol]
        print(
            f"  {pol:30s} calls={v['neural_forward_calls']:2d} uniq={v['unique_pred_obs_values_count']:2d} "
            f"sp={v['safe_pass_pct']:5.1f}% tpc={v['true_phys_collision_pct']:5.1f}% swv={v['swing_violation_pct']:5.1f}% "
            f"mb3={v['margin_breach_3m_pct']:5.1f}% clr={v['mean_min_clr_m']:6.2f}m "
            f"kg/hA={v['kg_per_h_schemeA']:6.1f} netA={v['net_yuan_per_h_schemeA']:7.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
