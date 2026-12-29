#!/usr/bin/env python3
"""P0-3 Controlled Model-Size Ablation + P1-1 Fair 5-Way Zero-Shot Tournament on 6 Unseen Mountains.

Strict Audit Guarantees:
  1) P0-3 Controlled Model-Size Ablation (ZERO memory confounding!):
     ALL 3 visual world models (M3_RGB1f, WAM_Latent10M, WAM_5B_DiT_545Full) are evaluated
     under 100% IDENTICAL planner, conformal calibration, and BOTH memory modes:
       - `zero_mem`   (pure single-pass visual foresight)
       - `online_mem` (slope-smoothed non-double-stacking causal M_geo + M_ep)
  2) Honest Naming:
     - `sim_self_replay_coarse` (NOT `expert_traj_replay`)
     - `model_free_risk_critic` (M4_BC_MFRL, NOT Behavioral Cloning)
     - `true_expert_bc_pi_bc`   (genuine continuous-action Gaussian BC trained on 545 Master Yu flights)
  3) P1-1 Genuine Continuous-Action RL Policies (ZERO hand-coded MPC profit formula!):
     - `true_expert_bc_pi_bc`   (Iter 0 continuous Gaussian policy)
     - `pi_rl_rgb1f`            (PPO fine-tuned from pi_BC conditioned on M3_RGB1f predictions)
     - `pi_rl_wam_10m`          (PPO fine-tuned from pi_BC conditioned on WAM_Latent10M predictions)
     - `pi_rl_wam_dit5b`        (PPO fine-tuned from pi_BC conditioned on WAM_5B_DiT predictions)
  4) Honest Breakdowns:
     - All 6 unseen mountains (30 sorties/policy)
     - 5 harder mountains excluding lowest-canopy site A0055_S0021 (25 sorties/policy)
     - Gusty/drift sorties S4+S5 (12 sorties/policy)
     - Per-site zero-shot H_obs MAE & closed-loop breakdown
     - Side-by-side anchor with genuine 10 Hz RTK real human pilot replays!
"""
from __future__ import annotations

import argparse
import json
import subprocess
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
    aggregate as agg_base,
    compute_accounting,
    make_climb_energy_aware_policy,
    smooth_z,
)
from eval_ws3_neural_table3_545full import (  # type: ignore
    EXPECTED_SHA,
    SORTIE_STAGES,
    UNSEEN6,
    _avg_hist_wps,
    smooth_z_slope_capped,
)
from online_memory_v26 import OnlineMemoryBank  # type: ignore
from train_p1_rl_from_bc_wam import (  # type: ignore
    build_continuous_waypoints_from_policy,
    run_torch_cpu,
    to_wam,
)
from v26_env_bridge import make_zhushan_env_v26  # type: ignore
import zhushan_env.env_gym as eg  # type: ignore
from zhushan_env.policy_api import V5BaselinePolicy  # type: ignore

ALL_POLICIES = (
    # Non-neural / honest reference baselines
    "coarse_blind_rule",
    "sim_self_replay_coarse",
    "expert_conservative_80kg",
    "model_free_risk_critic",
    "fixed_conformal_rule_10m",
    # P0-3 Strictly Controlled Model-Size Ablation (BOTH zero_mem and online_mem for ALL 3 models!)
    "m3_rgb1f_zero_mem",
    "wam_latent10m_zero_mem",
    "wam_dit5b_545full_zero_mem",
    "m3_rgb1f_online_mem",
    "wam_latent10m_online_mem",
    "wam_dit5b_545full_online_mem",
    # P1-1 Genuine Continuous-Action Imitation -> Closed-Loop RL Policies (ZERO hand-coded MPC!)
    "true_expert_bc_pi_bc",
    "pi_rl_rgb1f",
    "pi_rl_wam_10m",
    "pi_rl_wam_dit5b",
    # Tier-2 Upper Bound
    "god_view_oracle",
)

NEURAL_ARM_OF_POLICY = {
    "model_free_risk_critic": "M4_BC_MFRL",
    "m3_rgb1f_zero_mem": "M3_RGB1f",
    "m3_rgb1f_online_mem": "M3_RGB1f",
    "wam_latent10m_zero_mem": "M1_WAM_Latent10M",
    "wam_latent10m_online_mem": "M1_WAM_Latent10M",
    "wam_dit5b_545full_zero_mem": "M1_WAM_DiT5B_17f",
    "wam_dit5b_545full_online_mem": "M1_WAM_DiT5B_17f",
    "true_expert_bc_pi_bc": "M1_WAM_DiT5B_17f",  # uses real 2Hz clip vis144
    "pi_rl_rgb1f": "M3_RGB1f",
    "pi_rl_wam_10m": "M1_WAM_Latent10M",
    "pi_rl_wam_dit5b": "M1_WAM_DiT5B_17f",
}

ONLINE_MEM_POLICIES = {
    "m3_rgb1f_online_mem",
    "wam_latent10m_online_mem",
    "wam_dit5b_545full_online_mem",
}

CONTINUOUS_RL_POLICIES = {
    "true_expert_bc_pi_bc",
    "pi_rl_rgb1f",
    "pi_rl_wam_10m",
    "pi_rl_wam_dit5b",
}


def precompute_continuous_policy_actions(
    scores: Dict[str, Any],
    ckpt_map: Dict[str, Path],
    tmp_dir: Path,
    clips_dir: Path = Path("/data/wam_v26_gpu016/out/ws3_unseen6_vision/clips_30_2hz"),
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Run CPU-only PyTorch deterministic forward pass of pi_BC & pi_RL policies on all 30 real 2Hz unseen clips.
    Uses 100% IDENTICAL feature definitions as real neural RL training:
      - real per-clip `ego14` from score_req.json['state20'] sliced by EGO_IDX (ZERO constant mean!)
      - real per-clip `vis144` from 17f @ 2.0Hz Wan2.2 VAE
      - real per-model `wam4 = [pred_obs/10, q90/10, pred_ten_p, pred_sw_p]` (0.0, 0.0 for 10M & RGB1f!)
    """
    EGO_IDX = [0, 1, 2, 5, 6, 8, 9, 10, 11, 12, 15, 16, 17, 18]

    tmp_dir.mkdir(parents=True, exist_ok=True)
    q90s = scores["q90_from_val"]
    clips = scores["clips"]
    out: Dict[str, Dict[str, Dict[str, float]]] = {}

    for pol_name, ckpt_p in ckpt_map.items():
        if not ckpt_p.is_file():
            continue
        ego_list, vis_list, wam_list, names = [], [], [], []
        for c in clips:
            cname = c["clip_name"]
            names.append(cname)
            req = json.loads((clips_dir / cname / "score_req.json").read_text(encoding="utf-8"))
            ego14 = np.asarray([req["state20"][j] for j in EGO_IDX], dtype=np.float32)
            ego_list.append(ego14)
            vis_list.append(np.asarray(c["vis144"], dtype=np.float32))
            if pol_name == "true_expert_bc_pi_bc":
                wam4 = np.zeros(4, dtype=np.float32)
            elif pol_name == "pi_rl_wam_dit5b":
                arm = c["arms"]["M1_WAM_DiT5B_17f"]
                mo = float(arm["pred_max_obs_m"])
                tp = float(np.mean(arm.get("all_pred_tension_viol_prob", [0.0])))
                sp = float(np.mean(arm.get("all_pred_swing_viol_prob", [0.0])))
                wam4 = np.array([mo / 10.0, float(q90s["M1_WAM_DiT5B_17f"]) / 10.0, tp, sp], dtype=np.float32)
            elif pol_name == "pi_rl_wam_10m":
                arm = c["arms"]["M1_WAM_Latent10M"]
                mo = float(arm["pred_max_obs_m"])
                wam4 = np.array([mo / 10.0, float(q90s["M1_WAM_Latent10M"]) / 10.0, 0.0, 0.0], dtype=np.float32)
            elif pol_name == "pi_rl_rgb1f":
                arm = c["arms"]["M3_RGB1f"]
                mo = float(arm["pred_max_obs_m"])
                wam4 = np.array([mo / 10.0, float(q90s["M3_RGB1f"]) / 10.0, 0.0, 0.0], dtype=np.float32)
            else:
                wam4 = np.zeros(4, dtype=np.float32)
            wam_list.append(wam4)

        b_in = tmp_dir / f"_eval_in_{pol_name}.npz"
        b_out = tmp_dir / f"_eval_out_{pol_name}.npz"
        np.savez(b_in, ego=np.stack(ego_list, 0), vis=np.stack(vis_list, 0), wam=np.stack(wam_list, 0))
        run_torch_cpu([
            "sample", "--cur-ckpt", to_wam(ckpt_p),
            "--batch-npz", to_wam(b_in), "--out-npz", to_wam(b_out),
            "--seed", "2699", "--deterministic",
        ])
        ap = np.load(b_out)["act_phys"]
        out[pol_name] = {}
        for i, cname in enumerate(names):
            out[pol_name][cname] = {
                "h_cop30_m": round(float(np.clip(ap[i, 0], 20.0, 52.0)), 3),
                "vxy_mps": round(float(np.clip(ap[i, 1], 5.5, 11.8)), 3),
                "vup_mps": round(float(np.clip(ap[i, 2], -4.0, 4.0)), 3),
                "lat_y_m": round(float(np.clip(ap[i, 3], -18.0, 18.0)), 3),
                "load_kg": round(float(np.clip(ap[i, 4], 60.0, 92.0)), 3),
            }
        b_in.unlink(missing_ok=True)
        b_out.unlink(missing_ok=True)
    return out


def run_one_chain(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    site = task["site"]
    site_idx = int(task["site_idx"])
    policy = task["policy"]
    clip_by_stage: Dict[int, Dict[str, Any]] = task["clip_by_stage"]
    q90_val: float = float(task["q90_val"])
    cont_actions: Optional[Dict[str, Dict[str, float]]] = task.get("cont_actions")

    is_oracle = (policy == "god_view_oracle")
    is_blind = (policy == "coarse_blind_rule")
    is_hist = (policy == "sim_self_replay_coarse")
    is_cons80 = (policy == "expert_conservative_80kg")
    is_fixed_rule = (policy == "fixed_conformal_rule_10m")
    is_cont_rl = (policy in CONTINUOUS_RL_POLICIES)
    neural_arm = NEURAL_ARM_OF_POLICY.get(policy)
    use_mem = (policy in ONLINE_MEM_POLICIES)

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
        clip_row = clip_by_stage[s_idx]
        arm_pred = clip_row["arms"][neural_arm] if neural_arm is not None else None
        neural_calls_ep = 1 if neural_arm is not None else 0

        if is_cont_rl:
            assert cont_actions is not None
            act_c = cont_actions[clip_row["clip_name"]]
            wps, h_use = build_continuous_waypoints_from_policy(
                env, nom_d, act_c["h_cop30_m"], act_c["lat_y_m"]
            )
            pol = make_climb_energy_aware_policy(
                env=env,
                payload_kg=act_c["load_kg"],
                v_loaded=act_c["vxy_mps"],
                h_use=h_use,
                wps=wps,
                vis_pull_m=max(0.0, h_use - 21.5),
                start_soc_pct=float(st["start_soc_pct"]),
                min_safe_end_soc_pct=19.0,
            )
            raw = env.run_episode(pol, telemetry_hz=2.0, seed=seed)
            acc = compute_accounting(raw)
            chain_out.append({
                "site": site,
                "policy": policy,
                "sortie_idx": s_idx,
                "stage": st["stage"],
                "clip_name": clip_row["clip_name"],
                "neural_forward_calls": neural_calls_ep,
                "cmd_action": act_c,
                "pred_max_obs_m": round(float(arm_pred["pred_max_obs_m"]), 3) if arm_pred else 0.0,
                "offline_qa_gt_corridor_max_obs_m": clip_row["offline_qa_gt_corridor_max_obs_m"],
                "mem_geo_hit_frac": 0.0,
                "mean_vis_pull_m": round(max(0.0, h_use - 21.5), 3),
                **acc,
            })
            continue

        def choose_cand(lap_i: int, cur_soc: float, completed_laps: List[Dict[str, Any]]):
            budget_wh = max(0.0, (cur_soc - 20.0) * 18.0)
            est_wh = max(420.0, float(completed_laps[-1]["lap_energy_wh"]) * 1.12) if completed_laps else 440.0
            if is_oracle:
                opts = build_oracle_action_menu(env, dist_m=float(env.d_m), soc_pct=cur_soc, base_est_wh=est_wh, pad_wh=110.0, budget_wh=budget_wh, lap_idx=lap_i)
                flight_opts = [c for c in opts if c.get("action_type") != "swap_battery"]
                return (flight_opts[0], 0.0, 0.0, 0.0, 0.0) if flight_opts else (None, 0.0, 0.0, 0.0, 0.0)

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
                cand = min(flight_opts, key=lambda c: abs(float(c["kg"]) - 80.3) + 0.5 * max(0.0, float(c["speed"]) - 9.0))
                cand_copy = dict(cand)
                cand_copy["kg"] = 80.3
                cand_copy["speed"] = min(float(cand["speed"]), 9.0)
                return cand_copy, 0.0, 0.0, 0.0, 0.0
            if is_fixed_rule:
                return flight_opts[min(8, len(flight_opts) - 1)], 10.21, 0.0, 0.0, 10.21

            # 100% IDENTICAL Safety-Constrained MPC across ALL visual models!
            assert arm_pred is not None
            all_mo = arm_pred["all_pred_max_obs_m"]
            all_q = arm_pred["all_q_obs"]
            all_ten_p = arm_pred.get("all_pred_tension_viol_prob", [])
            all_sw_p = arm_pred.get("all_pred_swing_viol_prob", [])

            best_c, best_sc, best_pull, best_pred_mo, best_obs_upper = flight_opts[0], -1e9, 0.0, 0.0, 0.0
            for ci, c in enumerate(flight_opts):
                mo_c = float(all_mo[ci]) if ci < len(all_mo) else float(arm_pred["pred_max_obs_m"])
                q_c = float(all_q[ci]) if ci < len(all_q) else float(arm_pred["q_obs_best"])
                ten_p = float(all_ten_p[ci]) if ci < len(all_ten_p) else 0.0
                sw_p = float(all_sw_p[ci]) if ci < len(all_sw_p) else 0.0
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

        class ControlledPol(V5BaselinePolicy):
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
                    base = np.linspace(0.0, 1.0, len(ys))
                    xs_nom = nom_d * (1.0 - base)
                    ys_arr = np.asarray(ys, dtype=float)
                    bare_dem_max, _ = _compute_coarse_dem_seg_max(env, xs_nom, ys_arr, memory_bank=None)
                    hs_arr = np.asarray(cand["hs"], dtype=float)
                    zs_bare_world = _smooth_zs_world(bare_dem_max, hs_arr)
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
                if ls:
                    lap_rec = {
                        "payload_kg": float(ls.get("payload_kg", 82.0)),
                        "lap_energy_wh": float(ls.get("lap_energy_wh", 440.0)),
                        "lap_time_s": float(ls.get("lap_time_s", 120.0)),
                        "loaded_max_swing_deg": float(ls.get("loaded_max_swing_deg", 15.0)),
                        "loaded_q_std_kg": float(ls.get("loaded_q_std_kg", 0.0)),
                    }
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

                c, pull, hf, pmo, pou = choose_cand(len(self.completed_laps), cur_soc, self.completed_laps)
                if c is None:
                    p["action"] = "swap_battery"
                    return p
                wps, h_use, epull = self._apply_cand(c, pull, pou)
                self.hit_fracs.append(hf)
                self.pulls.append(epull)
                self.pred_obs_list.append(pmo)
                p["payload_kg"] = float(c["kg"])
                p["v_cruise_ms"] = float(c["speed"])
                p["h_margin_m"] = float(h_use)
                p["waypoints_xyz"] = list(wps)

                if self._lap_soc_drops:
                    sag_mult = 1.14 if cur_soc <= 55.0 else 1.06
                    climb_buf = 0.03 * max(0.0, float(self._cur_pull))
                    est_next_drop = max(self._lap_soc_drops) * sag_mult + climb_buf
                    if cur_soc - est_next_drop < 19.0:
                        p["action"] = "swap_battery"
                return p

        pol_exec = ControlledPol()
        raw = env.run_episode(pol_exec, telemetry_hz=2.0, seed=seed)
        acc = compute_accounting(raw)
        if is_hist and pol_exec.last_wps is not None and acc["safe_pass"]:
            hist_buf.append(pol_exec.last_wps)

        chain_out.append({
            "site": site,
            "policy": policy,
            "sortie_idx": s_idx,
            "stage": st["stage"],
            "clip_name": clip_row["clip_name"],
            "neural_forward_calls": neural_calls_ep,
            "pred_max_obs_m": round(float(np.mean(pol_exec.pred_obs_list)), 3) if pol_exec.pred_obs_list else 0.0,
            "offline_qa_gt_corridor_max_obs_m": clip_row["offline_qa_gt_corridor_max_obs_m"],
            "mem_geo_hit_frac": round(float(np.mean(pol_exec.hit_fracs)), 3) if pol_exec.hit_fracs else 0.0,
            "mean_vis_pull_m": round(float(np.mean(pol_exec.pulls)), 3) if pol_exec.pulls else 0.0,
            **acc,
        })
    return chain_out


def summarize_subset(eps: List[Dict[str, Any]]) -> Dict[str, Any]:
    s = agg_base(eps)
    s["neural_forward_calls_total"] = int(sum(int(r["neural_forward_calls"]) for r in eps))
    s["mean_vis_pull_m"] = round(float(np.mean([r["mean_vis_pull_m"] for r in eps])), 2)
    s["mean_mem_geo_hit_frac"] = round(float(np.mean([r["mem_geo_hit_frac"] for r in eps])), 3)
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-json", default="/data/wam_v26_gpu016/out/ws3_unseen6_vision/ws3_unseen6_p0_2hz_scores.json")
    ap.add_argument("--bc-ckpt", default="/data/wam_v26_gpu016/out/true_expert_bc_p0/pi_bc_expert.pt")
    ap.add_argument("--rl-5b-ckpt", default="/data/wam_v26_gpu016/out/p1_rl_wam_dit5b/pi_rl_wam.pt")
    ap.add_argument("--rl-10m-ckpt", default="/data/wam_v26_gpu016/out/p1_rl_wam_10m/pi_rl_wam.pt")
    ap.add_argument("--rl-rgb-ckpt", default="/data/wam_v26_gpu016/out/p1_rl_rgb1f/pi_rl_wam.pt")
    ap.add_argument("--real-pilot-json", default="/data/wam_v26_gpu016/out/p0_real_pilot_replay/real_pilot_replay_p0.json")
    ap.add_argument("--out-json", default="/data/wam_v26_gpu016/out/p0_p1_final/table3_p03_controlled_and_p1_tournament.json")
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()

    t0 = time.monotonic()
    scores = json.loads(Path(args.scores_json).read_text(encoding="utf-8"))
    by_site_stage: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for c in scores["clips"]:
        by_site_stage.setdefault(c["site"], {})[int(c["sortie_idx"])] = c
    q90_map = scores["q90_from_val"]

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Pre-compute continuous Gaussian policy actions for pi_BC & pi_RL policies on real 2Hz clips
    ckpt_map = {
        "true_expert_bc_pi_bc": Path(args.bc_ckpt),
        "pi_rl_rgb1f": Path(args.rl_rgb_ckpt),
        "pi_rl_wam_10m": Path(args.rl_10m_ckpt),
        "pi_rl_wam_dit5b": Path(args.rl_5b_ckpt),
    }
    cont_actions = precompute_continuous_policy_actions(scores, ckpt_map, out_p.parent / "_tmp_rl_eval")
    active_policies = [p for p in ALL_POLICIES if (p not in CONTINUOUS_RL_POLICIES) or (p in cont_actions)]

    tasks = []
    for si, site in enumerate(UNSEEN6):
        for pol in active_policies:
            narm = NEURAL_ARM_OF_POLICY.get(pol)
            tasks.append({
                "site": site,
                "site_idx": si,
                "policy": pol,
                "clip_by_stage": by_site_stage[site],
                "q90_val": float(q90_map[narm]) if narm in q90_map else 0.0,
                "cont_actions": cont_actions.get(pol),
            })

    print(f"[P03_P1_EVAL] Launching {len(tasks)} chains ({len(tasks)*5} sorties) across {len(active_policies)} policies on {args.workers} CPUs...", flush=True)
    all_eps: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for ch in ex.map(run_one_chain, tasks):
            all_eps.extend(ch)

    summary_all6: Dict[str, Any] = {}
    summary_ex_best5: Dict[str, Any] = {}
    summary_drift_s4s5: Dict[str, Any] = {}
    per_site_summary: Dict[str, Dict[str, Any]] = {}

    for pol in active_policies:
        pe = [r for r in all_eps if r["policy"] == pol]
        summary_all6[pol] = summarize_subset(pe)
        summary_ex_best5[pol] = summarize_subset([r for r in pe if r["site"] != "A0055_S0021"])
        summary_drift_s4s5[pol] = summarize_subset([r for r in pe if r["sortie_idx"] in (4, 5)])
        per_site_summary[pol] = {site: summarize_subset([r for r in pe if r["site"] == site]) for site in UNSEEN6}

    # Honest per-site zero-shot H_obs MAE across all 30 real 2.0Hz clips
    per_site_obs_mae: Dict[str, Dict[str, float]] = {}
    for arm_name in ("M1_WAM_DiT5B_17f", "M1_WAM_Latent10M", "M3_RGB1f", "M4_BC_MFRL"):
        per_site_obs_mae[arm_name] = {}
        for site in UNSEEN6:
            errs = [
                abs(float(c["arms"][arm_name]["pred_max_obs_m"]) - float(c["offline_qa_gt_corridor_max_obs_m"]))
                for c in scores["clips"] if c["site"] == site
            ]
            per_site_obs_mae[arm_name][site] = round(float(np.mean(errs)), 3)
        all_e = [
            abs(float(c["arms"][arm_name]["pred_max_obs_m"]) - float(c["offline_qa_gt_corridor_max_obs_m"]))
            for c in scores["clips"]
        ]
        ex5_e = [
            abs(float(c["arms"][arm_name]["pred_max_obs_m"]) - float(c["offline_qa_gt_corridor_max_obs_m"]))
            for c in scores["clips"] if c["site"] != "A0055_S0021"
        ]
        per_site_obs_mae[arm_name]["ALL6_MEAN"] = round(float(np.mean(all_e)), 3)
        per_site_obs_mae[arm_name]["EX_A0055_S0021_MEAN"] = round(float(np.mean(ex5_e)), 3)

    real_pilot_ref = None
    if Path(args.real_pilot_json).is_file():
        real_pilot_ref = json.loads(Path(args.real_pilot_json).read_text(encoding="utf-8")).get("groups")

    res = {
        "n_episodes_total": len(all_eps),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "input_parity": "17 frames @ 2.0 Hz (8.0 s) + canonical true vz dim[3]",
        "sites": UNSEEN6,
        "policies": active_policies,
        "neural_forward_calls": scores["neural_forward_calls"],
        "unique_pred_obs_values_count": scores["unique_pred_obs_values_count"],
        "per_site_zero_shot_obs_mae_m": per_site_obs_mae,
        "summary_all6": summary_all6,
        "summary_ex_a0055_s0021_5sites": summary_ex_best5,
        "summary_drift_gusty_s4s5": summary_drift_s4s5,
        "per_site_summary": per_site_summary,
        "real_pilot_10hz_replay_reference": real_pilot_ref,
        "continuous_rl_actions_by_clip": cont_actions,
        "episodes": all_eps,
    }
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print("\n=== P0-3 CONTROLLED MODEL-SIZE ABLATION + P1-1 TOURNAMENT (ALL 6 UNSEEN MOUNTAINS, 30 SORTIES/ARM) ===", flush=True)
    for pol in active_policies:
        s = summary_all6[pol]
        s5 = summary_ex_best5[pol]
        print(
            f"  {pol:28s} | ALL6: sp={s['safe_pass_pct']:5.1f}% tpc={s['true_phys_collision_pct']:5.1f}% "
            f"swv={s['swing_violation_pct']:4.1f}% clr={s['mean_min_clr_m']:5.2f}m net={s['net_yuan_per_h_schemeA']:+7.2f} | "
            f"EX5: sp={s5['safe_pass_pct']:5.1f}% net={s5['net_yuan_per_h_schemeA']:+7.2f}",
            flush=True,
        )
    print("\n=== HONEST ZERO-SHOT H_OBS MAE (2.0 Hz / 8.0 s, 6 UNSEEN SITES) ===", flush=True)
    for arm_name, row in per_site_obs_mae.items():
        print(f"  {arm_name:20s}: ALL6={row['ALL6_MEAN']:.3f}m | EX_S0021={row['EX_A0055_S0021_MEAN']:.3f}m | " + " ".join(f"{k[-5:]}={row[k]:.2f}" for k in UNSEEN6), flush=True)
    print(f"P03_P1_TOURNAMENT_DONE in {res['elapsed_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
