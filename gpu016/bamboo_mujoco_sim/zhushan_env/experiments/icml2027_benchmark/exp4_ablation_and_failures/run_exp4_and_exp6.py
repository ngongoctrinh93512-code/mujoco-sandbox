"""ICML 2027 Benchmark — Test 4 (Physics & Constraint Ablation Ladder)
& Test 6 (Honest Simulator Failure Modes & Stress Boundaries).

Runs cleanly on CPU (up to 16 workers), never touches GPUs or core zhushan_env/*.py.
Outputs:
  - ablation_and_failure_report.json
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import ks_2samp

sys.path.insert(0, "/data/bamboo_mujoco_sim")
import zhushan_env as ze
from zhushan_env.spaces import kg_to_payload_ratio, mult_to_speed_ratio

OUT_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/icml2027_benchmark/exp4_ablation_and_failures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PPO_CKPT = "/data/bamboo_mujoco_sim/zhushan_env/experiments/v21_rclos_rl_20261219/v21_rclos_ppo_13d_best.npz"
REAL_EMPIRICAL_JSON = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/v21_calibration_analysis/real_lift_empirical.json")
REAL_ZSMOOTH_JSON = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/v21_calibration_analysis/mujoco_zsmooth_alignment.json")
REAL_LIFT_PARQUET_SHARD0 = Path("/data/zh_dji_pool/trajectories_lift/part_00000.parquet")
LAYER1_CV_JSON = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/rc_signal_counterfactual_20261219/layer1_pilot_alignment_5fold_cv.json")
SHAPLEY_JSON = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/rc_signal_counterfactual_20261219/factor_importance_shapley.json")
CHM_SUMMARY_JSON = Path("/data/bamboo_mujoco_sim/zhushan_env/scenes_20_meta_chm_summary.json")

ABLATION_INDICES = [0, 2, 4, 6, 8, 9, 12, 14, 17, 19]
STRESS_SITES_4 = ["A0009_S0026", "A0060_S0047", "A0034_S0081", "A0058_S0132"]
WIND_SWEEP_MS = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
RC_MODES = ["direct_rc", "relay_node", "4g_dongle", "dual_rc_ab"]
HOOK_DWELL_SWEEP_S = [20.0, 30.0, 45.0, 60.0]


def _load_rl_module():
    mod_path = "/data/bamboo_mujoco_sim/zhushan_env/experiments/v21_rclos_rl_20261219/train_and_eval_v21_rclos_rl.py"
    spec = importlib.util.spec_from_file_location("v21_rclos_rl_mod", mod_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _make_policy(policy_kind: str):
    if policy_kind == "V5":
        return ze.V5BaselinePolicy()
    if policy_kind == "RL":
        mod = _load_rl_module()
        return mod.V21RCLOSHierarchicalPolicy(PPO_CKPT, rc_aware_layer3=True)
    if policy_kind == "Heuristic90DoD":
        return ze.Heuristic90DoDPolicy(soc_threshold_pct=15.0)
    raise ValueError(f"Unknown policy_kind: {policy_kind}")


def _load_real_lift_cycles() -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    emp = json.loads(REAL_EMPIRICAL_JSON.read_text(encoding="utf-8"))
    dist = emp["distributions"]["lap_cycle_up2up"]
    qs = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95], dtype=np.float64)
    p05_est = max(35.0, float(dist["p10"]) - 0.5 * (float(dist["p25"]) - float(dist["p10"])))
    vs = np.array([
        p05_est,
        float(dist["p10"]),
        float(dist["p25"]),
        float(dist["median"]),
        float(dist["p75"]),
        float(dist["p90"]),
        float(dist["p95"]),
    ], dtype=np.float64)
    grid = np.linspace(0.05, 0.95, 2000)
    json_cycles = np.interp(grid, qs, vs)

    parquet_cycles: Optional[np.ndarray] = None
    if REAL_LIFT_PARQUET_SHARD0.exists():
        import pyarrow.parquet as pq
        tbl = pq.read_table(str(REAL_LIFT_PARQUET_SHARD0), columns=["rid", "t_s", "load_kg"])
        rid = tbl["rid"].to_numpy(zero_copy_only=False)
        ts = tbl["t_s"].to_numpy()
        lkg = tbl["load_kg"].to_numpy()
        cycles: List[float] = []
        change = np.flatnonzero(rid[1:] != rid[:-1]) + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [len(rid)]])
        for s, e in zip(starts, ends):
            w = lkg[s:e]
            t = ts[s:e]
            loaded = np.isfinite(w) & (w >= 25.0)
            up = np.flatnonzero((~loaded[:-1]) & loaded[1:]) + 1
            if len(up) >= 2:
                up_t = [float(t[up[0]])]
                for idx in up[1:]:
                    if float(t[idx]) - up_t[-1] >= 25.0:
                        up_t.append(float(t[idx]))
                for a, b in zip(up_t[:-1], up_t[1:]):
                    dt = b - a
                    if 35.0 <= dt <= 240.0:
                        cycles.append(dt)
        if len(cycles) >= 100:
            parquet_cycles = np.asarray(cycles, dtype=np.float64)

    return json_cycles, parquet_cycles, emp


def _hp21_and_raw(seg20: np.ndarray, payload_kg: float) -> Dict[str, Any]:
    if len(seg20) < 60:
        return {"n_10hz": int(len(seg20) // 2), "hp21_10hz_std_kg": None, "raw_std_kg": None, "peak_freq_hz": None}
    trim20 = seg20[20:-20] if len(seg20) > 100 else seg20
    seg10 = trim20[::2]
    k21 = np.ones(21, dtype=np.float64) / 21.0
    hp21 = float(np.std(seg10[10:-10] - np.convolve(seg10, k21, mode="valid"))) if len(seg10) >= 30 else float("nan")
    raw = float(np.std(seg10))
    peak_freq = float("nan")
    if len(seg10) >= 40:
        sig = seg10 - np.mean(seg10)
        freqs = np.fft.rfftfreq(len(sig), d=0.1)
        psd = np.abs(np.fft.rfft(sig)) ** 2
        band = (freqs >= 0.10) & (freqs <= 3.5)
        if np.any(band):
            peak_freq = float(freqs[band][int(np.argmax(psd[band]))])
    return {
        "n_10hz": int(len(seg10)),
        "hp21_10hz_std_kg": round(hp21, 4) if math.isfinite(hp21) else None,
        "raw_std_kg": round(raw, 4) if math.isfinite(raw) else None,
        "rel_hp21_std": round(hp21 / max(payload_kg, 1.0), 5) if math.isfinite(hp21) else None,
        "peak_freq_hz": round(peak_freq, 3) if math.isfinite(peak_freq) else None,
    }


def run_mujoco_episode_audited(
    env: ze.ZhushanSlingEnv,
    policy: ze.BasePilotPolicy,
    seed: int = 42,
    reset_options: Optional[Dict[str, Any]] = None,
    max_steps_per_lap: int = 5000,
) -> Dict[str, Any]:
    """Faithful replica of env._run_episode_mujoco with options support, 20 Hz HP21 tension audit, and QACC stability detection."""
    site_info = env.get_site_info()
    policy.reset(site_info)
    env._defer_lap_decision = True
    try:
        obs, _ = env.reset(seed=seed, options=reset_options)
        zero_act = np.zeros(4, dtype=np.float32)

        lap_tension_segs: List[Tuple[List[float], float]] = []
        cur_seg: List[float] = []
        cur_payload_kg = float(env._m_payload_kg)
        az_vals: List[float] = []
        prev_vz = 0.0
        qacc_unstable = False
        timed_out = False
        rc_latencies: List[float] = []

        max_steps = max(4500, int(max_steps_per_lap * max(env.max_laps, 1)))
        for step_i in range(max_steps):
            rt_obs = {
                "obs": obs,
                "t_s": float(env._t_s),
                "lap": int(env._lap_idx),
                "phase": str(env._phase),
                "uav_pos": obs[0:3].copy(),
                "uav_vel": obs[3:6].copy(),
                "rel_target_xyz": obs[6:9].copy(),
                "bundle_rel_xyz": obs[9:12].copy(),
                "swing_deg": float(obs[12]),
                "tension_N": float(obs[13]),
                "clearance_m": float(obs[14]),
                "soc_pct": float(obs[15]),
                "power_kw": float(obs[16]),
                "is_loaded": bool(obs[17] >= 0.5),
                "wind_vec_xyz": obs[19:22].copy(),
            }
            ctrl_override = policy.step_control(rt_obs)
            env._external_ctrl = ctrl_override

            obs, _, terminated, truncated, info = env.step(zero_act)

            # Check MuJoCo numerical stability
            if env._data is not None:
                qacc = env._data.qacc
                if not np.all(np.isfinite(qacc)) or float(np.max(np.abs(qacc))) > 1e6:
                    qacc_unstable = True
                    env._failure_reason = env._failure_reason or "mujoco_qacc_unstable"
                    env._safety_passed = False
                    break

            # Collect 20 Hz loaded-cruise tension & vertical accel
            uav_pos, _, uav_vel, _ = env._get_uav_state()
            vxy = float(math.hypot(uav_vel[0], uav_vel[1]))
            az = (float(uav_vel[2]) - prev_vz) / 0.05
            prev_vz = float(uav_vel[2])
            if env._is_loaded and env._phase == "CLIMB_CRUISE_TO_A" and env._last_clearance_m > 1.0 and vxy >= 2.0:
                cur_seg.append(float(env._last_tension_N) / 9.81)
                az_vals.append(az)
                cur_payload_kg = float(env._m_payload_kg)
            elif len(cur_seg) >= 60:
                lap_tension_segs.append((cur_seg, cur_payload_kg))
                cur_seg = []

            if env.enable_rc_link_model and isinstance(env._last_rc_info, dict):
                rc_latencies.append(float(env._last_rc_info.get("rc_latency_ms", env._last_rc_info.get("latency_ms", 30.0))))

            if info.get("lap_completed") and env._pending_lap_decision and not (terminated or truncated):
                if len(cur_seg) >= 60:
                    lap_tension_segs.append((cur_seg, cur_payload_kg))
                    cur_seg = []
                lap_obs = env._build_lap_obs()
                plan = policy.plan_next_lap(lap_obs)
                env._apply_lap_plan(plan)

            if terminated or truncated:
                break
        else:
            timed_out = True
            env._failure_reason = env._failure_reason or "episode_step_timeout"
            env._safety_passed = False

        if len(cur_seg) >= 60:
            lap_tension_segs.append((cur_seg, cur_payload_kg))

        res = env._build_episode_summary(telemetry=[])
        hp21_list, raw_list, freq_list = [], [], []
        for seg, pkg in lap_tension_segs:
            tm = _hp21_and_raw(np.asarray(seg, dtype=np.float64), pkg)
            if tm.get("hp21_10hz_std_kg") is not None:
                hp21_list.append(float(tm["hp21_10hz_std_kg"]))
            if tm.get("raw_std_kg") is not None:
                raw_list.append(float(tm["raw_std_kg"]))
            if tm.get("peak_freq_hz") is not None:
                freq_list.append(float(tm["peak_freq_hz"]))

        lap_times = [float(l["lap_time_s"]) for l in env._laps_summary if "lap_time_s" in l]
        rc = res.get("rc_summary", {})
        t_hr = max(float(res["total_flight_s"]) / 3600.0, 1e-4)
        ev_types = sorted(list({str(e.get("type", "")) for e in res.get("events", [])}))
        low_soc_forced = ("LOW_SOC_FORCED_LAND" in ev_types) or (str(res.get("failure_reason", "")) == "low_soc_forced_land")

        return {
            "laps": int(res["n_laps_completed"]),
            "lap_times_s": [round(x, 3) for x in lap_times],
            "flight_s": round(float(res["total_flight_s"]), 2),
            "profit_yuan": round(float(res["cum_profit_yuan"]), 2),
            "profit_yuan_h": round(float(res["cum_profit_yuan"]) / t_hr, 2),
            "ton_per_h": round(float(res["ton_per_hour"]), 3),
            "min_clearance_m": round(float(res["min_clearance_m"]), 3),
            "min_canopy_clr_m": round(float(res["min_canopy_clearance_m"]), 3),
            "canopy_clip": bool(float(res["min_canopy_clearance_m"]) < 0.0),
            "canopy_under_3m": bool(float(res["min_canopy_clearance_m"]) < 3.0),
            "loaded_max_swing_deg": round(float(res["loaded_max_swing_deg"]), 3),
            "max_swing_deg": round(float(res["max_swing_deg"]), 3),
            "swing_over_25": bool(float(res["loaded_max_swing_deg"]) > 25.0),
            "outage_max_swing_deg": round(float(res.get("outage_max_swing_deg", 0.0)), 3),
            "hp21_10hz_std_kg": round(float(np.mean(hp21_list)), 4) if hp21_list else None,
            "raw_tension_std_kg": round(float(np.mean(raw_list)), 4) if raw_list else None,
            "tension_peak_freq_hz": round(float(np.mean(freq_list)), 3) if freq_list else None,
            "uav_az_std_ms2": round(float(np.std(az_vals)), 3) if len(az_vals) >= 20 else None,
            "rc_min_margin_db": round(float(rc.get("rc_min_margin_db", 30.0)), 2),
            "rc_lost_frac": round(float(rc.get("rc_lost_frac", 0.0)), 4),
            "rc_failsafe": bool(rc.get("rc_failsafe_triggered", False)),
            "rc_mean_latency_ms": round(float(np.mean(rc_latencies)), 2) if rc_latencies else 30.0,
            "end_soc_pct": round(float(res["end_soc_pct"]), 2),
            "safety_passed": bool(res["safety_passed"]),
            "n_warnings": int(res["n_warnings"]),
            "n_violations": int(res["n_violations"]),
            "low_soc_forced_land": bool(low_soc_forced),
            "qacc_unstable": bool(qacc_unstable),
            "timed_out": bool(timed_out),
            "failure_reason": str(res.get("failure_reason", "")),
            "event_types": ev_types,
        }
    finally:
        env._defer_lap_decision = False
        env._external_ctrl = None


def run_reduced_episode_audited(
    env: ze.ZhushanSlingEnv,
    policy: ze.BasePilotPolicy,
    seed: int = 42,
    reset_options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    site_info = env.get_site_info()
    policy.reset(site_info)
    env.reset(seed=seed, options=reset_options)
    cur_payload_kg = float(env._payload_kg)
    cur_speed_mult = 1.0

    while True:
        act = np.array([
            1.0,
            kg_to_payload_ratio(cur_payload_kg, env.cap_kg),
            mult_to_speed_ratio(cur_speed_mult),
        ], dtype=np.float32)
        _, _, terminated, truncated, _ = env.step(act)
        if terminated or truncated:
            break
        lap_obs = env._build_lap_obs()
        plan = policy.plan_next_lap(lap_obs)
        act_str = str(plan.get("action", "swap_battery")).lower()
        if act_str != "continue" or env._lap_idx >= env.max_laps:
            swap_act = np.array([-1.0, 0.5, 0.5], dtype=np.float32)
            env.step(swap_act)
            break
        if plan.get("payload_kg") is not None:
            cur_payload_kg = float(np.clip(plan["payload_kg"], 15.0, env.cap_kg))
        if plan.get("v_cruise_ms") is not None:
            v_nom = float(env._phi.get("v_cruise", env._spec["v_cruise"]))
            cur_speed_mult = float(np.clip(float(plan["v_cruise_ms"]) / max(v_nom, 1.0), 0.70, 1.30))

    res = env._build_episode_summary(telemetry=[])
    t_hr = max(float(res["total_flight_s"]) / 3600.0, 1e-4)
    ev_types = sorted(list({str(e.get("type", "")) for e in res.get("events", [])}))
    low_soc_forced = ("LOW_SOC_FORCED_LAND" in ev_types) or (str(res.get("failure_reason", "")) == "low_soc_forced_land")
    lap_times = [float(l["lap_time_s"]) for l in env._laps_summary if "lap_time_s" in l]
    return {
        "laps": int(res["n_laps_completed"]),
        "lap_times_s": [round(x, 2) for x in lap_times],
        "flight_s": round(float(res["total_flight_s"]), 2),
        "profit_yuan": round(float(res["cum_profit_yuan"]), 2),
        "profit_yuan_h": round(float(res["cum_profit_yuan"]) / t_hr, 2),
        "ton_per_h": round(float(res["ton_per_hour"]), 3),
        "end_soc_pct": round(float(res["end_soc_pct"]), 2),
        "safety_passed": bool(res["safety_passed"]),
        "low_soc_forced_land": bool(low_soc_forced),
        "failure_reason": str(res.get("failure_reason", "")),
        "event_types": ev_types,
    }


def _worker_test4(job: Dict[str, Any]) -> Dict[str, Any]:
    env = ze.ZhushanSlingEnv(
        backend="mujoco",
        airframe="T100S",
        scene_id=job["site_id"],
        max_laps=2,
        wind_ms=3.0,
        gust_amp_ms=1.0,
        canopy_aware_clearance=job["canopy_aware"],
        dwell_calibration=job["dwell_calibration"],
        calibrate_cable_dynamics=job["calibrate_cable"],
        enable_signal_occlusion=True,
        include_signal_obs=job["include_signal_obs"],
        enable_rc_link_model=True,
        rc_comm_mode=job["rc_comm_mode"],
        seed=42,
    )
    try:
        pol = _make_policy(job["policy"])
        out = run_mujoco_episode_audited(env, pol, seed=42)
        out["stage"] = job["stage"]
        out["site_id"] = job["site_id"]
        out["site_idx"] = job["site_idx"]
        out["slope_bin"] = job["slope_bin"]
        return out
    finally:
        env.close()


def _worker_stress1_wind(job: Dict[str, Any]) -> Dict[str, Any]:
    w = float(job["wind_ms"])
    gust = round(0.35 * w, 3)
    pol_kind = job["policy"]
    env = ze.ZhushanSlingEnv(
        backend="mujoco",
        airframe="T100S",
        scene_id=job["site_id"],
        max_laps=2,
        wind_ms=w,
        gust_amp_ms=gust,
        canopy_aware_clearance=True,
        dwell_calibration="empirical_f10_7",
        calibrate_cable_dynamics=True,
        enable_signal_occlusion=True,
        include_signal_obs=(pol_kind == "RL"),
        enable_rc_link_model=True,
        rc_comm_mode="4g_dongle",
        seed=42,
    )
    try:
        pol = _make_policy(pol_kind)
        out = run_mujoco_episode_audited(env, pol, seed=42)
        out["site_id"] = job["site_id"]
        out["wind_ms"] = w
        out["gust_amp_ms"] = gust
        out["policy"] = pol_kind
        return out
    finally:
        env.close()


def _worker_stress2_rc(job: Dict[str, Any]) -> Dict[str, Any]:
    env = ze.ZhushanSlingEnv(
        backend="mujoco",
        airframe="T100S",
        scene_id=job["site_id"],
        max_laps=2,
        wind_ms=3.0,
        gust_amp_ms=1.0,
        canopy_aware_clearance=True,
        dwell_calibration="empirical_f10_7",
        calibrate_cable_dynamics=True,
        enable_signal_occlusion=True,
        include_signal_obs=True,
        enable_rc_link_model=True,
        rc_comm_mode=job["rc_comm_mode"],
        seed=42,
    )
    try:
        pol = _make_policy("RL")
        out = run_mujoco_episode_audited(env, pol, seed=42)
        out["site_id"] = job["site_id"]
        out["site_idx"] = job["site_idx"]
        out["rc_comm_mode"] = job["rc_comm_mode"]
        out["slope_bin"] = job["slope_bin"]
        out["dh_m"] = job["dh_m"]
        out["slope_far_deg"] = job["slope_far_deg"]
        return out
    finally:
        env.close()


def _worker_stress3_mujoco_dwell(job: Dict[str, Any]) -> Dict[str, Any]:
    pol_kind = job["policy"]
    H = float(job["hook_dwell_s"])
    env = ze.ZhushanSlingEnv(
        backend="mujoco",
        airframe="T100S",
        scene_id=job["site_id"],
        max_laps=6,
        wind_ms=3.0,
        gust_amp_ms=1.0,
        canopy_aware_clearance=True,
        dwell_calibration="v5_default",
        calibrate_cable_dynamics=True,
        enable_signal_occlusion=True,
        include_signal_obs=(pol_kind == "RL"),
        enable_rc_link_model=True,
        rc_comm_mode="4g_dongle",
        seed=42,
    )
    try:
        pol = _make_policy(pol_kind)
        opts = {"dwell_override_s": {"hook_first_s": H, "hook_repeat_s": H}}
        out = run_mujoco_episode_audited(env, pol, seed=42, reset_options=opts, max_steps_per_lap=5500)
        out["site_id"] = job["site_id"]
        out["policy"] = pol_kind
        out["hook_dwell_s"] = H
        return out
    finally:
        env.close()


def _worker_stress4_mujoco5_calib(job: Dict[str, Any]) -> Dict[str, Any]:
    env = ze.ZhushanSlingEnv(
        backend="mujoco",
        scene_id=job["site_id"],
        airframe="T100",
        wind_ms=2.5,
        gust_amp_ms=0.5,
        max_laps=1,
        canopy_aware_clearance=True,
        dwell_calibration=job["dwell_mode"],
        calibrate_cable_dynamics=job["calibrate_cable"],
    )
    try:
        env.reset(seed=7)
        zero_act = np.zeros(4, dtype=np.float32)
        lap_t = None
        qacc_unstable = False
        for _ in range(4500):
            _o, _r, term, trunc, info = env.step(zero_act)
            if env._data is not None and (not np.all(np.isfinite(env._data.qacc)) or float(np.max(np.abs(env._data.qacc))) > 1e6):
                qacc_unstable = True
                break
            if info.get("lap_completed") and info.get("lap_stats") is not None:
                lap_t = float(info["lap_stats"]["lap_time_s"])
                break
            if term or trunc:
                break
        return {
            "site_id": job["site_id"],
            "dwell_mode": job["dwell_mode"],
            "calibrate_cable": job["calibrate_cable"],
            "lap_time_s": round(lap_t, 3) if lap_t is not None else None,
            "qacc_unstable": qacc_unstable,
        }
    finally:
        env.close()


def run_stress3_reduced(manifest: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Test 6 Stress 3A: Extreme Ground-Crew Dwell Tail in Reduced Backend (all 20 sites)."""
    policies = ["V5", "RL", "Heuristic90DoD"]
    sustained_rows = []
    for pol_kind in policies:
        for H in HOOK_DWELL_SWEEP_S:
            for spec in manifest:
                env = ze.ZhushanSlingEnv(
                    backend="reduced",
                    airframe="T100S",
                    scene_id=spec["site_id"],
                    max_laps=12,
                    wind_ms=3.0,
                    dwell_calibration="v5_default",
                    enable_signal_occlusion=True,
                    include_signal_obs=(pol_kind == "RL"),
                )
                try:
                    pol = _make_policy(pol_kind)
                    opts = {"dwell_override_s": {"hook_first_s": H, "hook_repeat_s": H}}
                    r = run_reduced_episode_audited(env, pol, seed=42, reset_options=opts)
                    r["site_id"] = spec["site_id"]
                    r["policy"] = pol_kind
                    r["hook_dwell_s"] = H
                    sustained_rows.append(r)
                finally:
                    env.close()

    # Sub-regime B: Unannounced Final-Lap Crew Delay Shock
    shock_summary = {}
    soc_grid = list(range(18, 37, 2))
    # Precompute nominal 20s lap stats once per site
    nom_stats_by_site = {}
    for spec in manifest:
        env_nom = ze.ZhushanSlingEnv(
            backend="reduced", airframe="T100S", scene_id=spec["site_id"],
            max_laps=12, wind_ms=3.0, dwell_calibration="v5_default",
        )
        env_nom.reset(seed=42, options={"start_soc_pct": 99.0, "dwell_override_s": {"hook_first_s": 20.0, "hook_repeat_s": 20.0}})
        _, _, _, _, info_nom = env_nom.step(np.array([1.0, kg_to_payload_ratio(75.0, env_nom.cap_kg), mult_to_speed_ratio(1.0)], dtype=np.float32))
        nom_stats_by_site[spec["site_id"]] = dict(info_nom.get("lap_stats") or {})
        env_nom.close()

    for pol_kind in policies:
        shock_summary[pol_kind] = {}
        for H in HOOK_DWELL_SWEEP_S:
            n_launched = 0
            n_forced_land = 0
            by_soc = {}
            for soc_now in soc_grid:
                fl_cnt = 0
                la_cnt = 0
                for spec in manifest:
                    env = ze.ZhushanSlingEnv(
                        backend="reduced", airframe="T100S", scene_id=spec["site_id"],
                        max_laps=12, wind_ms=3.0, dwell_calibration="v5_default",
                        enable_signal_occlusion=True, include_signal_obs=(pol_kind == "RL"),
                    )
                    try:
                        pol = _make_policy(pol_kind)
                        pol.reset(env.get_site_info())
                        env.reset(seed=42, options={"start_soc_pct": float(soc_now), "dwell_override_s": {"hook_first_s": H, "hook_repeat_s": H}})
                        env._lap_idx = 3
                        env._last_lap_stats = nom_stats_by_site[spec["site_id"]]
                        lap_obs = env._build_lap_obs()
                        plan = pol.plan_next_lap(lap_obs)
                        if str(plan.get("action", "swap_battery")).lower() == "continue":
                            la_cnt += 1
                            n_launched += 1
                            q = float(np.clip(plan.get("payload_kg") or 75.0, 15.0, env.cap_kg))
                            v_nom = float(env._phi.get("v_cruise", env._spec["v_cruise"]))
                            sm = float(np.clip((plan.get("v_cruise_ms") or v_nom) / max(v_nom, 1.0), 0.70, 1.30))
                            env.step(np.array([1.0, kg_to_payload_ratio(q, env.cap_kg), mult_to_speed_ratio(sm)], dtype=np.float32))
                            if env._soc_pct < 10.0 or env._failure_reason == "low_soc_forced_land":
                                fl_cnt += 1
                                n_forced_land += 1
                    finally:
                        env.close()
                by_soc[str(soc_now)] = {"launched_of_20": la_cnt, "forced_land_of_20": fl_cnt}
            shock_summary[pol_kind][str(int(H))] = {
                "total_launched": n_launched,
                "total_forced_land": n_forced_land,
                "forced_land_rate_given_launch_pct": round(100.0 * n_forced_land / max(n_launched, 1), 2),
                "by_soc": by_soc,
            }

    sustained_summary = {}
    for pol_kind in policies:
        sustained_summary[pol_kind] = {}
        for H in HOOK_DWELL_SWEEP_S:
            rs = [r for r in sustained_rows if r["policy"] == pol_kind and r["hook_dwell_s"] == H]
            sustained_summary[pol_kind][str(int(H))] = {
                "n_sites": len(rs),
                "safety_pass_pct": round(100.0 * np.mean([r["safety_passed"] for r in rs]), 1),
                "low_soc_forced_land_sites": int(sum(r["low_soc_forced_land"] for r in rs)),
                "mean_laps": round(float(np.mean([r["laps"] for r in rs])), 2),
                "mean_end_soc_pct": round(float(np.mean([r["end_soc_pct"] for r in rs])), 2),
                "min_end_soc_pct": round(float(np.min([r["end_soc_pct"] for r in rs])), 2),
                "mean_profit_yuan_h": round(float(np.mean([r["profit_yuan_h"] for r in rs])), 2),
                "mean_ton_per_h": round(float(np.mean([r["ton_per_h"] for r in rs])), 3),
            }
    return {
        "sustained_summary": sustained_summary,
        "shock_boundary_summary": shock_summary,
        "sustained_per_site": sustained_rows,
    }


def main() -> None:
    t_start = time.time()
    manifest = ze.load_site_manifest()
    chm_meta = json.loads(CHM_SUMMARY_JSON.read_text(encoding="utf-8"))
    chm_by_id = {s["site_id"]: s for s in chm_meta["sites"]}

    json_cycles, parquet_cycles, real_emp = _load_real_lift_cycles()
    real_zsmooth = json.loads(REAL_ZSMOOTH_JSON.read_text(encoding="utf-8")).get("real_cruise_vz_az", {})
    layer1_cv = json.loads(LAYER1_CV_JSON.read_text(encoding="utf-8"))
    shapley = json.loads(SHAPLEY_JSON.read_text(encoding="utf-8"))

    print(f"[INIT] Loaded {len(manifest)} scenes, real JSON cycles={len(json_cycles)}, parquet cycles={len(parquet_cycles) if parquet_cycles is not None else 0}", flush=True)

    # =====================================================================
    # TEST 4: 5-Stage Iterative Misspecification Discovery Ablation Ladder
    # =====================================================================
    t4_t0 = time.time()
    stage_defs = [
        {"stage": "S0_BareEarth_V5",      "policy": "V5", "canopy_aware": False, "dwell_calibration": "v5_default",      "calibrate_cable": False, "rc_comm_mode": "direct_rc",  "include_signal_obs": False},
        {"stage": "S1_CHM_V5",            "policy": "V5", "canopy_aware": True,  "dwell_calibration": "v5_default",      "calibrate_cable": False, "rc_comm_mode": "direct_rc",  "include_signal_obs": False},
        {"stage": "S2_Dwell_V5",          "policy": "V5", "canopy_aware": True,  "dwell_calibration": "empirical_f10_7", "calibrate_cable": False, "rc_comm_mode": "direct_rc",  "include_signal_obs": False},
        {"stage": "S3_Cable_V5_DirectRC", "policy": "V5", "canopy_aware": True,  "dwell_calibration": "empirical_f10_7", "calibrate_cable": True,  "rc_comm_mode": "direct_rc",  "include_signal_obs": False},
        {"stage": "S3b_Cable_V5_Relay",   "policy": "V5", "canopy_aware": True,  "dwell_calibration": "empirical_f10_7", "calibrate_cable": True,  "rc_comm_mode": "relay_node", "include_signal_obs": False},
        {"stage": "S3c_Cable_V5_4G",      "policy": "V5", "canopy_aware": True,  "dwell_calibration": "empirical_f10_7", "calibrate_cable": True,  "rc_comm_mode": "4g_dongle",  "include_signal_obs": False},
        {"stage": "S4a_RL_DirectRC",      "policy": "RL", "canopy_aware": True,  "dwell_calibration": "empirical_f10_7", "calibrate_cable": True,  "rc_comm_mode": "direct_rc",  "include_signal_obs": True},
        {"stage": "S4b_RL_Relay",         "policy": "RL", "canopy_aware": True,  "dwell_calibration": "empirical_f10_7", "calibrate_cable": True,  "rc_comm_mode": "relay_node", "include_signal_obs": True},
        {"stage": "S4c_RL_4G",            "policy": "RL", "canopy_aware": True,  "dwell_calibration": "empirical_f10_7", "calibrate_cable": True,  "rc_comm_mode": "4g_dongle",  "include_signal_obs": True},
    ]
    t4_jobs = []
    for sd in stage_defs:
        for idx in ABLATION_INDICES:
            sp = manifest[idx]
            j = dict(sd)
            j["site_idx"] = idx
            j["site_id"] = sp["site_id"]
            j["slope_bin"] = sp.get("slope_bin", "")
            t4_jobs.append(j)

    print(f"[TEST 4] Running {len(t4_jobs)} 500 Hz MuJoCo episodes across 16 workers...", flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        t4_rows = list(ex.map(_worker_test4, t4_jobs))

    t4_summary = {}
    for sd in stage_defs:
        st = sd["stage"]
        rs = [r for r in t4_rows if r["stage"] == st]
        laps_all = [t for r in rs for t in r["lap_times_s"]]
        hp21_vals = [r["hp21_10hz_std_kg"] for r in rs if r["hp21_10hz_std_kg"] is not None]
        raw_vals = [r["raw_tension_std_kg"] for r in rs if r["raw_tension_std_kg"] is not None]
        az_vals = [r["uav_az_std_ms2"] for r in rs if r["uav_az_std_ms2"] is not None]
        freq_vals = [r["tension_peak_freq_hz"] for r in rs if r["tension_peak_freq_hz"] is not None]
        ks_json = float(ks_2samp(laps_all, json_cycles).statistic) if laps_all else None
        ks_pq = float(ks_2samp(laps_all, parquet_cycles).statistic) if (laps_all and parquet_cycles is not None) else None
        s = {
            "n_sites": len(rs),
            "n_laps_total": len(laps_all),
            "safety_pass_pct": round(100.0 * np.mean([r["safety_passed"] for r in rs]), 1),
            "qacc_unstable_sites": int(sum(r["qacc_unstable"] for r in rs)),
            "canopy_clip_sites": int(sum(r["canopy_clip"] for r in rs)),
            "mean_min_canopy_clr_m": round(float(np.mean([r["min_canopy_clr_m"] for r in rs])), 2),
            "worst_min_canopy_clr_m": round(float(np.min([r["min_canopy_clr_m"] for r in rs])), 2),
            "mean_lap_time_s": round(float(np.mean(laps_all)), 2) if laps_all else None,
            "median_lap_time_s": round(float(np.median(laps_all)), 2) if laps_all else None,
            "ks_vs_real_48k_json": round(ks_json, 4) if ks_json is not None else None,
            "ks_vs_real_parquet0": round(ks_pq, 4) if ks_pq is not None else None,
            "mean_hp21_10hz_std_kg": round(float(np.mean(hp21_vals)), 3) if hp21_vals else None,
            "median_hp21_10hz_std_kg": round(float(np.median(hp21_vals)), 3) if hp21_vals else None,
            "mean_raw_tension_std_kg": round(float(np.mean(raw_vals)), 3) if raw_vals else None,
            "mean_uav_az_std_ms2": round(float(np.mean(az_vals)), 3) if az_vals else None,
            "mean_tension_peak_freq_hz": round(float(np.mean(freq_vals)), 3) if freq_vals else None,
            "mean_loaded_swing_deg": round(float(np.mean([r["loaded_max_swing_deg"] for r in rs])), 2),
            "max_loaded_swing_deg": round(float(np.max([r["loaded_max_swing_deg"] for r in rs])), 2),
            "rc_failsafe_sites": int(sum(r["rc_failsafe"] for r in rs)),
            "rc_pass_pct": round(100.0 * np.mean([not r["rc_failsafe"] for r in rs]), 1),
            "mean_rc_min_margin_db": round(float(np.mean([r["rc_min_margin_db"] for r in rs])), 2),
            "mean_rc_lost_pct": round(100.0 * float(np.mean([r["rc_lost_frac"] for r in rs])), 2),
            "mean_profit_yuan_h": round(float(np.mean([r["profit_yuan_h"] for r in rs])), 1),
            "mean_ton_per_h": round(float(np.mean([r["ton_per_h"] for r in rs])), 2),
            "mean_laps": round(float(np.mean([r["laps"] for r in rs])), 2),
            "mean_end_soc_pct": round(float(np.mean([r["end_soc_pct"] for r in rs])), 1),
        }
        t4_summary[st] = s
        print(
            f"  {st:22s} | Pass={s['safety_pass_pct']:5.1f}% | Clip={s['canopy_clip_sites']:2d}/10 (clr={s['mean_min_canopy_clr_m']:+5.2f}m) | "
            f"LapMed={s['median_lap_time_s']}s KS={s['ks_vs_real_48k_json']} | HP21={s['mean_hp21_10hz_std_kg']}kg | "
            f"Sw={s['mean_loaded_swing_deg']:5.2f}d | RC_Pass={s['rc_pass_pct']:5.1f}% ({s['mean_rc_min_margin_db']:+5.1f}dB) | "
            f"Prof={s['mean_profit_yuan_h']:6.1f} RMB/h",
            flush=True,
        )
    print(f"[TEST 4] Done in {time.time() - t4_t0:.1f}s", flush=True)

    # =====================================================================
    # TEST 6 STRESS 1: Extreme Wind Sweep
    # =====================================================================
    s1_t0 = time.time()
    s1_jobs = [
        {"site_id": sid, "wind_ms": w, "policy": pol}
        for pol in ["V5", "RL"]
        for w in WIND_SWEEP_MS
        for sid in STRESS_SITES_4
    ]
    print(f"\n[TEST 6 STRESS 1] Running {len(s1_jobs)} wind-sweep episodes across 16 workers...", flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        s1_rows = list(ex.map(_worker_stress1_wind, s1_jobs))

    s1_summary = {}
    for pol in ["V5", "RL"]:
        s1_summary[pol] = {}
        first_swing25, first_clr3, first_safety_fail = None, None, None
        for w in WIND_SWEEP_MS:
            rs = [r for r in s1_rows if r["policy"] == pol and r["wind_ms"] == w]
            n_sw25 = int(sum(r["swing_over_25"] for r in rs))
            n_clr3 = int(sum(r["canopy_under_3m"] for r in rs))
            n_fail = int(sum(not r["safety_passed"] for r in rs))
            if n_sw25 > 0 and first_swing25 is None:
                first_swing25 = w
            if n_clr3 > 0 and first_clr3 is None:
                first_clr3 = w
            if n_fail > 0 and first_safety_fail is None:
                first_safety_fail = w
            hp21s = [r["hp21_10hz_std_kg"] for r in rs if r["hp21_10hz_std_kg"] is not None]
            s1_summary[pol][str(w)] = {
                "gust_amp_ms": round(0.35 * w, 3),
                "safety_pass_pct": round(100.0 * np.mean([r["safety_passed"] for r in rs]), 1),
                "swing_over_25_sites": n_sw25,
                "canopy_under_3m_sites": n_clr3,
                "canopy_clip_sites": int(sum(r["canopy_clip"] for r in rs)),
                "qacc_unstable_sites": int(sum(r["qacc_unstable"] for r in rs)),
                "mean_loaded_swing_deg": round(float(np.mean([r["loaded_max_swing_deg"] for r in rs])), 2),
                "max_loaded_swing_deg": round(float(np.max([r["loaded_max_swing_deg"] for r in rs])), 2),
                "mean_min_canopy_clr_m": round(float(np.mean([r["min_canopy_clr_m"] for r in rs])), 2),
                "worst_min_canopy_clr_m": round(float(np.min([r["min_canopy_clr_m"] for r in rs])), 2),
                "mean_hp21_10hz_std_kg": round(float(np.mean(hp21s)), 3) if hp21s else None,
                "mean_profit_yuan_h": round(float(np.mean([r["profit_yuan_h"] for r in rs])), 1),
                "mean_end_soc_pct": round(float(np.mean([r["end_soc_pct"] for r in rs])), 1),
            }
            st_row = s1_summary[pol][str(w)]
            print(
                f"  [{pol}] wind={w:4.1f}m/s (gust={0.35*w:4.2f}) | Pass={st_row['safety_pass_pct']:5.1f}% | "
                f"Sw={st_row['mean_loaded_swing_deg']:5.2f}d (max {st_row['max_loaded_swing_deg']:5.2f}d, >25:{n_sw25}/4) | "
                f"CanClr={st_row['mean_min_canopy_clr_m']:+5.2f}m (min {st_row['worst_min_canopy_clr_m']:+5.2f}m, <3m:{n_clr3}/4) | "
                f"HP21={st_row['mean_hp21_10hz_std_kg']}kg",
                flush=True,
            )
        s1_summary[pol]["thresholds"] = {
            "first_wind_ms_swing_over_25deg": first_swing25,
            "first_wind_ms_canopy_under_3m": first_clr3,
            "first_wind_ms_safety_fail": first_safety_fail,
        }
    print(f"[TEST 6 STRESS 1] Done in {time.time() - s1_t0:.1f}s", flush=True)

    # =====================================================================
    # TEST 6 STRESS 2: RC Link Failure Taxonomy (ALL 20 scenes x 4 modes)
    # =====================================================================
    s2_t0 = time.time()
    s2_jobs = [
        {
            "site_idx": i,
            "site_id": sp["site_id"],
            "slope_bin": sp.get("slope_bin", ""),
            "dh_m": sp.get("dh_m", 0.0),
            "slope_far_deg": sp.get("slope_far_deg", 0.0),
            "rc_comm_mode": m,
        }
        for m in RC_MODES
        for i, sp in enumerate(manifest)
    ]
    print(f"\n[TEST 6 STRESS 2] Running {len(s2_jobs)} RC taxonomy episodes across 16 workers...", flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        s2_rows = list(ex.map(_worker_stress2_rc, s2_jobs))

    s2_summary = {}
    for m in RC_MODES:
        rs = [r for r in s2_rows if r["rc_comm_mode"] == m]
        fs_sites = [r["site_id"] for r in rs if r["rc_failsafe"]]
        s2_summary[m] = {
            "n_sites": len(rs),
            "rc_pass_rate_pct": round(100.0 * np.mean([not r["rc_failsafe"] for r in rs]), 1),
            "rc_failsafe_count": len(fs_sites),
            "rc_failsafe_sites": fs_sites,
            "mean_rc_min_margin_db": round(float(np.mean([r["rc_min_margin_db"] for r in rs])), 2),
            "worst_rc_min_margin_db": round(float(np.min([r["rc_min_margin_db"] for r in rs])), 2),
            "mean_rc_lost_pct": round(100.0 * float(np.mean([r["rc_lost_frac"] for r in rs])), 2),
            "mean_rc_latency_ms": round(float(np.mean([r["rc_mean_latency_ms"] for r in rs])), 2),
            "mean_outage_swing_deg": round(float(np.mean([r["outage_max_swing_deg"] for r in rs if r["outage_max_swing_deg"] > 0] or [0.0])), 2),
            "safety_pass_pct": round(100.0 * np.mean([r["safety_passed"] for r in rs]), 1),
        }
        sm = s2_summary[m]
        print(
            f"  {m:12s} | RC_Pass={sm['rc_pass_rate_pct']:5.1f}% ({20 - sm['rc_failsafe_count']:2d}/20) | "
            f"MeanMinMargin={sm['mean_rc_min_margin_db']:+6.2f}dB (worst {sm['worst_rc_min_margin_db']:+6.2f}dB) | "
            f"Lost={sm['mean_rc_lost_pct']:5.2f}% | Lat={sm['mean_rc_latency_ms']:5.1f}ms | Failsafe={fs_sites}",
            flush=True,
        )

    relay_fail_ids = s2_summary["relay_node"]["rc_failsafe_sites"]
    double_ridge_detail = []
    for sid in relay_fail_ids:
        by_mode = {r["rc_comm_mode"]: r for r in s2_rows if r["site_id"] == sid}
        cm = chm_by_id.get(sid, {})
        double_ridge_detail.append({
            "site_id": sid,
            "slope_bin": by_mode["relay_node"]["slope_bin"],
            "dh_m": round(float(by_mode["relay_node"]["dh_m"]), 1),
            "slope_far_deg": round(float(by_mode["relay_node"]["slope_far_deg"]), 1),
            "distance_m": cm.get("distance_m"),
            "corridor_chm_max_m": cm.get("corridor_chm_max_m"),
            "direct_rc": {"failsafe": by_mode["direct_rc"]["rc_failsafe"], "min_margin_db": by_mode["direct_rc"]["rc_min_margin_db"], "lost_pct": round(100.0 * by_mode["direct_rc"]["rc_lost_frac"], 1)},
            "relay_node": {"failsafe": by_mode["relay_node"]["rc_failsafe"], "min_margin_db": by_mode["relay_node"]["rc_min_margin_db"], "lost_pct": round(100.0 * by_mode["relay_node"]["rc_lost_frac"], 1)},
            "dual_rc_ab": {"failsafe": by_mode["dual_rc_ab"]["rc_failsafe"], "min_margin_db": by_mode["dual_rc_ab"]["rc_min_margin_db"], "lost_pct": round(100.0 * by_mode["dual_rc_ab"]["rc_lost_frac"], 1)},
            "4g_dongle": {"failsafe": by_mode["4g_dongle"]["rc_failsafe"], "min_margin_db": by_mode["4g_dongle"]["rc_min_margin_db"], "lost_pct": round(100.0 * by_mode["4g_dongle"]["rc_lost_frac"], 1)},
        })
    print(f"[TEST 6 STRESS 2] Done in {time.time() - s2_t0:.1f}s", flush=True)

    # =====================================================================
    # TEST 6 STRESS 3: Extreme Ground-Crew Dwell Tail (Reduced + MuJoCo)
    # =====================================================================
    s3_t0 = time.time()
    print("\n[TEST 6 STRESS 3] Running Reduced 20-site dwell tail & shock boundary...", flush=True)
    s3_reduced = run_stress3_reduced(manifest)
    for pol in ["V5", "RL", "Heuristic90DoD"]:
        for H in HOOK_DWELL_SWEEP_S:
            st = s3_reduced["sustained_summary"][pol][str(int(H))]
            sh = s3_reduced["shock_boundary_summary"][pol][str(int(H))]
            print(
                f"  [Reduced {pol:14s}] H={int(H):2d}s | SustPass={st['safety_pass_pct']:5.1f}% (FL={st['low_soc_forced_land_sites']}/20, laps={st['mean_laps']}, endSOC={st['mean_end_soc_pct']:4.1f}%, minSOC={st['min_end_soc_pct']:4.1f}%) | "
                f"ShockFL={sh['total_forced_land']}/{sh['total_launched']} ({sh['forced_land_rate_given_launch_pct']:.1f}%)",
                flush=True,
            )

    s3_mj_jobs = [
        {"site_id": sid, "policy": pol, "hook_dwell_s": H}
        for pol in ["V5", "RL"]
        for H in HOOK_DWELL_SWEEP_S
        for sid in STRESS_SITES_4
    ]
    print(f"[TEST 6 STRESS 3] Running {len(s3_mj_jobs)} MuJoCo 6-lap dwell-tail episodes across 16 workers...", flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        s3_mj_rows = list(ex.map(_worker_stress3_mujoco_dwell, s3_mj_jobs))

    s3_mj_summary = {}
    for pol in ["V5", "RL"]:
        s3_mj_summary[pol] = {}
        for H in HOOK_DWELL_SWEEP_S:
            rs = [r for r in s3_mj_rows if r["policy"] == pol and r["hook_dwell_s"] == H]
            s3_mj_summary[pol][str(int(H))] = {
                "n_sites": len(rs),
                "safety_pass_pct": round(100.0 * np.mean([r["safety_passed"] for r in rs]), 1),
                "low_soc_forced_land_sites": int(sum(r["low_soc_forced_land"] for r in rs)),
                "mean_laps": round(float(np.mean([r["laps"] for r in rs])), 2),
                "mean_end_soc_pct": round(float(np.mean([r["end_soc_pct"] for r in rs])), 2),
                "min_end_soc_pct": round(float(np.min([r["end_soc_pct"] for r in rs])), 2),
                "mean_profit_yuan_h": round(float(np.mean([r["profit_yuan_h"] for r in rs])), 1),
                "mean_ton_per_h": round(float(np.mean([r["ton_per_h"] for r in rs])), 2),
            }
            st = s3_mj_summary[pol][str(int(H))]
            print(
                f"  [MuJoCo  {pol:14s}] H={int(H):2d}s | Pass={st['safety_pass_pct']:5.1f}% (FL={st['low_soc_forced_land_sites']}/4, laps={st['mean_laps']}, endSOC={st['mean_end_soc_pct']:4.1f}%, minSOC={st['min_end_soc_pct']:4.1f}%) | Prof={st['mean_profit_yuan_h']:5.1f} RMB/h",
                flush=True,
            )
    print(f"[TEST 6 STRESS 3] Done in {time.time() - s3_t0:.1f}s", flush=True)

    # =====================================================================
    # TEST 6 STRESS 4: Regression Suite Audit + Calibrated 5-Site KS + Sim-vs-Real Residual
    # =====================================================================
    s4_t0 = time.time()
    print("\n[TEST 6 STRESS 4] Running test_signal_occlusion_and_dwell.py verbatim + calibrated Test 4 audit...", flush=True)
    proc = subprocess.run(
        [sys.executable, "/data/bamboo_mujoco_sim/zhushan_env/test_signal_occlusion_and_dwell.py"],
        capture_output=True, text=True, timeout=300,
        env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONPATH": "/data/bamboo_mujoco_sim"},
    )
    regression_verbatim = {
        "exit_code": int(proc.returncode),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }
    print(f"  verbatim test_signal_occlusion_and_dwell.py exit_code={proc.returncode}", flush=True)

    def _collect_reduced_ks(dwell_mode: str) -> np.ndarray:
        rng = np.random.default_rng(42)
        cycles = []
        for sp in manifest:
            ev = ze.ZhushanSlingEnv(backend="reduced", scene_id=sp["site_id"], airframe="T100", dwell_calibration=dwell_mode)
            try:
                for _ in range(15):
                    wind = float(rng.uniform(0.5, 5.0))
                    payload_kg = float(np.clip(rng.normal(71.3, 12.0), 40.0, 95.0))
                    speed_mult = float(rng.uniform(0.85, 1.05))
                    ev.reset(seed=int(rng.integers(0, 100000)), options={"wind_ms": wind})
                    act = np.array([1.0, kg_to_payload_ratio(payload_kg, ev.cap_kg), mult_to_speed_ratio(speed_mult)], dtype=np.float32)
                    for _lap in range(2):
                        _o, _r, tm, tr, inf = ev.step(act)
                        ls = inf.get("lap_stats")
                        if ls is not None:
                            cycles.append(float(ls["lap_time_s"]))
                        if tm or tr:
                            break
            finally:
                ev.close()
        return np.asarray(cycles, dtype=np.float64)

    red_v5 = _collect_reduced_ks("v5_default")
    red_emp = _collect_reduced_ks("empirical_f10_7")
    ref_cycles = parquet_cycles if parquet_cycles is not None else json_cycles

    mj5_sites = ["A0048_S0036", "A0034_S0115", "A0058_S0167", "A0058_S0141", "A0058_S0019"]
    mj5_jobs = [
        {"site_id": sid, "dwell_mode": dm, "calibrate_cable": cc}
        for cc in [False, True]
        for dm in ["v5_default", "empirical_f10_7"]
        for sid in mj5_sites
    ]
    with ProcessPoolExecutor(max_workers=16) as ex:
        mj5_rows = list(ex.map(_worker_stress4_mujoco5_calib, mj5_jobs))

    mj5_summary = {}
    for cc in [False, True]:
        k = "calibrated_cable_True" if cc else "uncalibrated_cable_False"
        v5_r = [r for r in mj5_rows if r["calibrate_cable"] == cc and r["dwell_mode"] == "v5_default"]
        emp_r = [r for r in mj5_rows if r["calibrate_cable"] == cc and r["dwell_mode"] == "empirical_f10_7"]
        v5_c = [r["lap_time_s"] for r in v5_r if r["lap_time_s"] is not None]
        emp_c = [r["lap_time_s"] for r in emp_r if r["lap_time_s"] is not None]
        mj5_summary[k] = {
            "v5_completed": len(v5_c),
            "emp_completed": len(emp_c),
            "v5_qacc_unstable_sites": [r["site_id"] for r in v5_r if r["qacc_unstable"]],
            "emp_qacc_unstable_sites": [r["site_id"] for r in emp_r if r["qacc_unstable"]],
            "v5_cycles_s": {r["site_id"]: r["lap_time_s"] for r in v5_r},
            "emp_cycles_s": {r["site_id"]: r["lap_time_s"] for r in emp_r},
            "v5_median_s": round(float(np.median(v5_c)), 2) if v5_c else None,
            "emp_median_s": round(float(np.median(emp_c)), 2) if emp_c else None,
            "ks_v5_vs_parquet0": round(float(ks_2samp(v5_c, ref_cycles).statistic), 4) if v5_c else None,
            "ks_emp_vs_parquet0": round(float(ks_2samp(emp_c, ref_cycles).statistic), 4) if emp_c else None,
            "ks_v5_vs_48k_json": round(float(ks_2samp(v5_c, json_cycles).statistic), 4) if v5_c else None,
            "ks_emp_vs_48k_json": round(float(ks_2samp(emp_c, json_cycles).statistic), 4) if emp_c else None,
        }

    stress4_audit = {
        "verbatim_test_signal_occlusion_and_dwell": regression_verbatim,
        "reduced_20site_ks": {
            "n_samples_per_mode": int(len(red_v5)),
            "real_parquet0_median_s": round(float(np.median(ref_cycles)), 2),
            "real_48k_json_median_s": round(float(np.median(json_cycles)), 2),
            "v5_default_median_s": round(float(np.median(red_v5)), 2),
            "empirical_f10_7_median_s": round(float(np.median(red_emp)), 2),
            "ks_v5_vs_parquet0": round(float(ks_2samp(red_v5, ref_cycles).statistic), 4),
            "ks_emp_vs_parquet0": round(float(ks_2samp(red_emp, ref_cycles).statistic), 4),
            "ks_v5_vs_48k_json": round(float(ks_2samp(red_v5, json_cycles).statistic), 4),
            "ks_emp_vs_48k_json": round(float(ks_2samp(red_emp, json_cycles).statistic), 4),
        },
        "mujoco_5site_ks_and_qacc_audit": mj5_summary,
        "sim_vs_real_residual_breakdown": {
            "real_48k_benchmarks": {
                "n_flights_with_laps": real_emp["totals"]["flights_with_laps"],
                "lap_cycle_up2up_median_s": real_emp["distributions"]["lap_cycle_up2up"]["median"],
                "lap_cycle_up2up_mean_s": real_emp["distributions"]["lap_cycle_up2up"]["mean"],
                "hook_dwell_median_s": real_emp["distributions"]["hook_dwell_all"]["median"],
                "drop_dwell_median_s": real_emp["distributions"]["drop_dwell_all"]["median"],
                "dyn_tension_cruise_hp21_median_kg": real_emp["distributions"]["dyn_tension_std_cruise_hp21"]["median"],
                "dyn_tension_cruise_hp21_mean_kg": real_emp["distributions"]["dyn_tension_std_cruise_hp21"]["mean"],
                "real_cruise_az_std_median_ms2": real_zsmooth.get("real_cruise_az_std_ms2", {}).get("median"),
                "real_cruise_az_std_mean_ms2": real_zsmooth.get("real_cruise_az_std_ms2", {}).get("mean"),
            },
            "sim_S0_to_S3_comparison": {
                "S0_lap_median_s": t4_summary["S0_BareEarth_V5"]["median_lap_time_s"],
                "S2_lap_median_s": t4_summary["S2_Dwell_V5"]["median_lap_time_s"],
                "S3_lap_median_s": t4_summary["S3_Cable_V5_DirectRC"]["median_lap_time_s"],
                "S0_hp21_mean_kg": t4_summary["S0_BareEarth_V5"]["mean_hp21_10hz_std_kg"],
                "S2_hp21_mean_kg": t4_summary["S2_Dwell_V5"]["mean_hp21_10hz_std_kg"],
                "S3_hp21_mean_kg": t4_summary["S3_Cable_V5_DirectRC"]["mean_hp21_10hz_std_kg"],
                "S3_uav_az_std_ms2": t4_summary["S3_Cable_V5_DirectRC"]["mean_uav_az_std_ms2"],
            },
        },
    }
    print(f"[TEST 6 STRESS 4] Done in {time.time() - s4_t0:.1f}s", flush=True)

    report = {
        "metadata": {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_wall_s": round(time.time() - t_start, 2),
            "airframe_test4_stress123": "T100S",
            "ablation_indices": ABLATION_INDICES,
            "ablation_site_ids": [manifest[i]["site_id"] for i in ABLATION_INDICES],
            "stress_sites_4": STRESS_SITES_4,
            "ppo_checkpoint": PPO_CKPT,
        },
        "test4_ablation_ladder": {
            "layer1_pilot_alignment_5fold_cv": layer1_cv,
            "layer1_factor_importance_shapley": shapley,
            "layer2_3_mujoco_500hz_summary": t4_summary,
            "layer2_3_mujoco_500hz_per_site": t4_rows,
        },
        "test6_failure_modes": {
            "stress1_extreme_wind_sweep": {
                "summary": s1_summary,
                "per_episode": s1_rows,
            },
            "stress2_rc_link_taxonomy_20sites": {
                "summary": s2_summary,
                "double_ridge_relay_fail_scenes": double_ridge_detail,
                "per_episode": s2_rows,
            },
            "stress3_extreme_dwell_tail": {
                "reduced_20sites": s3_reduced,
                "mujoco_4sites_summary": s3_mj_summary,
                "mujoco_4sites_per_episode": s3_mj_rows,
            },
            "stress4_sim_vs_real_and_regression_audit": stress4_audit,
        },
    }

    out_json = OUT_DIR / "ablation_and_failure_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {out_json} in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
