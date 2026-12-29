"""Track 2: 20 Hz Continuous Trajectory & Anti-Swing Optimization directly in 500 Hz MuJoCo 3D.

Uses Parallel Cross-Entropy Method (CEM, max_workers=24) directly on 500 Hz MuJoCo 3D
physics across 4 representative difficult/high-yield mountain sites:
  A0060_S0047, A0058_S0002, A0058_S0024, A0058_S0132

Strict anti-reward-hacking hard constraints (verified on BOTH 2.0 m/s + 0.5 m/s gust
AND 4.0 m/s + 1.0 m/s strong gust):
  - safety_passed == True and n_violations == 0
  - min_clearance_m >= 8.0 m
  - loaded_max_swing_deg <= 20.0 deg
  - end_soc_pct >= 15.0 %
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import concurrent.futures
import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, "/data/bamboo_mujoco_sim")
OUT_DIR = pathlib.Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/track2_lowlevel_trajectory")
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(OUT_DIR))

from zhushan_env import env_gym
from lowlevel_policy import (
    LowLevelTrajectoryController,
    PARAM_DIM,
    PARAM_HIGH,
    PARAM_LOW,
    PARAM_NAMES,
    clip_params,
    params_to_dict,
)

MAX_WORKERS = 24
AIRFRAME = "T100S"
START_SOC = 98.0
NOMINAL_WIND = (2.0, 0.5)
STRESS_WIND = (4.0, 1.0)

TARGET_SITES = ["A0060_S0047", "A0058_S0002", "A0058_S0024", "A0058_S0132"]

# Official High-Level 3x3 RL schedules from mujoco_grounded_rl_discovery.json
HIGHLEVEL_BASELINES: Dict[str, List[Tuple[float, float]]] = {
    "A0060_S0047": [(93.4, 12.6), (93.4, 12.6), (93.4, 12.6)],
    "A0058_S0002": [(93.4, 12.6), (93.4, 12.6), (93.4, 12.6)],
    "A0058_S0024": [(75.0, 12.6), (93.4, 12.6), (93.4, 12.6)],
    "A0058_S0132": [(60.0, 12.6), (75.0, 12.6), (93.4, 12.6)],
}

# Candidate high-level payload schedules to co-optimize once low-level saves SOC
CANDIDATE_SCHEDULES: Dict[str, List[List[float]]] = {
    "A0060_S0047": [
        [93.4, 93.4, 93.4],
        [75.0, 93.4, 93.4],
        [60.0, 60.0, 60.0, 60.0],
        [60.0, 60.0, 75.0, 60.0],
    ],
    "A0058_S0002": [
        [93.4, 93.4, 93.4],
        [75.0, 93.4, 93.4],
        [60.0, 60.0, 60.0, 60.0],
        [75.0, 60.0, 60.0, 60.0],
    ],
    "A0058_S0024": [
        [93.4, 93.4, 93.4],
        [75.0, 93.4, 93.4],
        [60.0, 60.0, 60.0, 60.0],
    ],
    "A0058_S0132": [
        [93.4, 93.4, 93.4],
        [75.0, 93.4, 93.4],
        [75.0, 75.0, 93.4],
        [60.0, 75.0, 93.4],
        [60.0, 93.4, 93.4],
    ],
}

# Hard safety redlines
REDLINE_MIN_CLEARANCE_M = 8.0
REDLINE_MAX_SWING_DEG = 20.0
REDLINE_END_SOC_PCT = 15.0

# Econ constants (identical to env_gym.py)
REV_PER_TON = 164.48169275842278
W_TIME_YUAN_H = 40.005397789686
C_ELEC_YUAN_KWH = 0.7936234346310782
C_SWAP_YUAN = 18.66
TAU_SWAP_S = 90.0


def _phase_bucket(phase: str, sub: str) -> str:
    """Group detailed FSM phases into clean physical flight stages."""
    if phase in ("ARMING", "TAKEOFF_A", "RECLIMB_A"):
        return "takeoff_climb"
    if phase == "CRUISE_TO_B":
        return "cruise_outbound_empty"
    if phase == "DESCEND_HOOK_B":
        return "hook_approach_dwell"
    if phase == "LIFT_OFF_B":
        return "loaded_liftoff"
    if phase == "CLIMB_CRUISE_TO_A":
        return "cruise_inbound_loaded"
    if phase == "SETTLE_RELEASE_A":
        if sub == "WAIT_SETTLE":
            return "settle_antiswing"
        if sub == "DESCEND_RELEASE":
            return "descend_release"
        return "dwell_release"
    if phase == "LAND_A":
        return "landing"
    return "other"


def run_episode_500hz(
    scene_id: str,
    payloads_kg: List[float],
    theta: Optional[np.ndarray],
    wind_ms: float,
    gust_ms: float,
    fixed_v_ms: float = 12.6,
) -> Dict[str, Any]:
    """Run a complete 1-lap or multi-lap 500 Hz MuJoCo 3D sortie with phase telemetry."""
    t0 = time.time()
    env = env_gym.ZhushanSlingEnv(
        scene_id=scene_id,
        backend="mujoco",
        airframe=AIRFRAME,
        max_laps=8,
        wind_ms=float(wind_ms),
        gust_amp_ms=float(gust_ms),
        start_soc_pct=START_SOC,
        anti_swing=True,
    )
    obs, _ = env.reset(seed=42, options={"payload_kg": float(payloads_kg[0]), "start_soc_pct": START_SOC})
    env.set_live_params(v_cruise_ms=float(fixed_v_ms))
    env._defer_lap_decision = True

    ctrl = LowLevelTrajectoryController(theta, env._pad_A_pos, env._pad_B_pos) if theta is not None else None
    zero_act = np.zeros(4, dtype=np.float32)

    stage_time_s: Dict[str, float] = {}
    stage_energy_wh: Dict[str, float] = {}
    phase_detail_s: Dict[str, float] = {}
    lap_ptr = 1

    try:
        while True:
            ph = env._phase
            sub = ""
            if ph == "DESCEND_HOOK_B":
                sub = env._hook_substage
            elif ph == "SETTLE_RELEASE_A":
                sub = env._settle_substage
            elif ph == "LAND_A":
                sub = env._land_substage

            bucket = _phase_bucket(ph, sub)
            dkey = f"{ph}:{sub}" if sub else ph
            w_before = float(env._propulsion.energy_Wh)

            act = ctrl.compute_action(env, obs) if ctrl is not None else zero_act
            obs, _, term, trunc, info = env.step(act)

            dw = float(env._propulsion.energy_Wh) - w_before
            stage_time_s[bucket] = stage_time_s.get(bucket, 0.0) + 0.05
            stage_energy_wh[bucket] = stage_energy_wh.get(bucket, 0.0) + dw
            phase_detail_s[dkey] = phase_detail_s.get(dkey, 0.0) + 0.05

            if info.get("lap_completed") and env._pending_lap_decision and not (term or trunc):
                if lap_ptr < len(payloads_kg):
                    qn = float(payloads_kg[lap_ptr])
                    lap_ptr += 1
                    plan = {"action": "continue", "payload_kg": qn}
                    if ctrl is None:
                        plan["v_cruise_ms"] = float(fixed_v_ms)
                    env._apply_lap_plan(plan)
                    if ctrl is not None:
                        ctrl._last_v_cmd = -1.0
                        ctrl._last_hm_cmd = -1.0
                else:
                    env._apply_lap_plan({"action": "swap_battery"})

            if term or trunc:
                break

        summary = env._build_episode_summary(telemetry=[])
    finally:
        env._defer_lap_decision = False
        env.close()

    laps_done = len(summary.get("laps", []))
    flight_s = float(summary["total_flight_s"])
    total_time_s = flight_s + TAU_SWAP_S
    net_profit = float(summary["cum_profit_yuan"])
    pph = net_profit / (total_time_s / 3600.0) if total_time_s > 0 else 0.0
    end_soc = float(summary["end_soc_pct"])
    max_sw = float(summary["loaded_max_swing_deg"])
    min_clr = float(summary["min_clearance_m"])
    safe = bool(summary["safety_passed"])
    n_viol = int(summary["n_violations"])
    n_warn = int(summary.get("n_warnings", 0))

    strict_pass = (
        safe
        and n_viol == 0
        and laps_done == len(payloads_kg)
        and min_clr >= REDLINE_MIN_CLEARANCE_M
        and max_sw <= REDLINE_MAX_SWING_DEG
        and end_soc >= REDLINE_END_SOC_PCT
    )

    return {
        "scene_id": scene_id,
        "payloads_kg": [round(float(x), 1) for x in payloads_kg],
        "wind_ms": float(wind_ms),
        "gust_ms": float(gust_ms),
        "wall_s": round(time.time() - t0, 2),
        "n_laps": laps_done,
        "total_kg": round(float(summary["total_payload_kg"]), 1),
        "flight_s": round(flight_s, 2),
        "total_time_s": round(total_time_s, 2),
        "end_soc_pct": round(end_soc, 2),
        "soc_used_pp": round(START_SOC - end_soc, 2),
        "total_energy_wh": round(float(summary.get("total_energy_Wh", summary.get("total_energy_wh", 0.0))), 1),
        "net_profit_yuan": round(net_profit, 2),
        "profit_per_hour": round(pph, 2),
        "yuan_per_ton": round(float(summary["yuan_per_ton"]), 2),
        "ton_per_hour": round((float(summary["total_payload_kg"]) / 1000.0) / (total_time_s / 3600.0), 3) if total_time_s > 0 else 0.0,
        "loaded_max_swing_deg": round(max_sw, 2),
        "min_clearance_m": round(min_clr, 2),
        "safety_passed": safe,
        "n_violations": n_viol,
        "n_warnings": n_warn,
        "failure_reason": str(summary.get("failure_reason", "")),
        "strict_redlines_passed": bool(strict_pass),
        "laps": [
            {
                "lap": int(l["lap"]),
                "payload_kg": round(float(l["payload_kg"]), 1),
                "lap_time_s": round(float(l["lap_time_s"]), 2),
                "lap_energy_wh": round(float(l["lap_energy_wh"]), 1),
                "lap_soc_drop_pp": round(float(l["lap_soc_drop_pp"]), 2),
                "soc_end_pct": round(float(l["soc_end_pct"]), 2),
                "loaded_max_swing_deg": round(float(l.get("loaded_max_swing_deg", 0.0)), 2),
                "min_clearance_m": round(float(l.get("min_clearance_m", 0.0)), 2),
            }
            for l in summary.get("laps", [])
        ],
        "stage_time_s": {k: round(v, 2) for k, v in stage_time_s.items()},
        "stage_energy_wh": {k: round(v, 1) for k, v in stage_energy_wh.items()},
        "phase_detail_s": {k: round(v, 2) for k, v in phase_detail_s.items()},
    }


def _eval_1lap_worker(args: Tuple[str, np.ndarray, float, float]) -> Dict[str, Any]:
    scene_id, theta, wind_ms, gust_ms = args
    return run_episode_500hz(scene_id, [93.4], theta, wind_ms, gust_ms)


def score_1lap_result(res: Dict[str, Any], is_stress: bool = False) -> float:
    """Compute CEM fitness combining projected 3-lap profit/h, SOC savings, and strict safety walls."""
    if (not res["safety_passed"]) or res["n_violations"] > 0 or res["n_laps"] < 1:
        return -1500.0

    lap = res["laps"][0]
    lap_t = float(lap["lap_time_s"])
    lap_wh = float(lap["lap_energy_wh"])
    lap_dsoc = float(lap["lap_soc_drop_pp"])
    sw = float(res["loaded_max_swing_deg"])
    clr = float(res["min_clearance_m"])

    # Projected 3-lap 93.4 kg profit/h
    tot_kg = 3.0 * 93.4
    tot_flight_s = 3.0 * lap_t
    tot_time_s = tot_flight_s + TAU_SWAP_S
    rev = REV_PER_TON * (tot_kg / 1000.0)
    cost = W_TIME_YUAN_H * (tot_time_s / 3600.0) + C_ELEC_YUAN_KWH * (3.0 * lap_wh / 1000.0) + C_SWAP_YUAN
    proj_pph = (rev - cost) / (tot_time_s / 3600.0)

    # Reward SOC reduction strongly (critical to pass >=15% end_soc & unlock full 93.4 kg loads!)
    # 3 laps + sag + land ≈ 3.12 * lap_dsoc + 1.5 <= 83.0 => target lap_dsoc <= 26.1 pp
    proj_end_soc = START_SOC - (3.10 * lap_dsoc + 1.6)
    soc_term = 1.6 * (27.5 - lap_dsoc)
    if proj_end_soc < 16.5:
        soc_term -= 4.5 * (16.5 - proj_end_soc)

    # Hard clearance barrier (buffer 8.55m on 2m/s, 8.20m on 4m/s so 4m/s stays strictly >= 8.0m)
    clr_target = 8.20 if is_stress else 8.65
    clr_pen = 0.0
    if clr < clr_target:
        d = clr_target - clr
        clr_pen = 180.0 * d * d + 45.0 * d

    # Hard swing barrier (buffer 17.5 deg on 2m/s, 18.8 deg on 4m/s so 4m/s stays strictly <= 20.0 deg)
    sw_target = 18.8 if is_stress else 17.2
    sw_pen = 0.0
    if sw > sw_target:
        d = sw - sw_target
        sw_pen = 14.0 * d * d + 12.0 * d
    # Mild preference for calmer swing even below target
    sw_calm = -0.35 * max(0.0, sw - 11.5)

    return float(proj_pph + soc_term + sw_calm - clr_pen - sw_pen)


def optimize_site_cem(scene_id: str, seed: int = 100) -> Dict[str, Any]:
    """Run 5-generation Parallel 500 Hz MuJoCo CEM (Gen 1-3 nominal, Gen 4-5 dual-wind)."""
    t_site = time.time()
    rng = np.random.default_rng(seed)

    # Physically sensible initial mean & std for 18D parameter vector
    # [v_out, v_in, h_out, h_in, k_uphill, d_bB, v_aB, d_bA, v_aA, glide_k, g_tr, g_st, k_p, k_d, k_cA, k_hxy, dvz_l, dvz_d]
    mu = np.array([
        16.4, 15.0, 22.0, 24.4, 0.14,
        28.0,  7.5, 45.0,  7.5, 0.12,
        0.85, 0.95, 0.20, 0.15, 0.45,
        0.15, 0.90, 0.95,
    ], dtype=np.float64)
    sigma = np.array([
        1.0,  1.2,  1.5,  1.2,  0.10,
        10.0, 2.0, 15.0,  2.0,  0.16,
        0.20, 0.15, 0.35, 0.35, 0.25,
        0.30, 0.18, 0.15,
    ], dtype=np.float64)

    # Seed diverse anchor candidates in Gen 1 so CEM sees wide operating points immediately
    anchors = [
        mu.copy(),
        np.array([17.0, 15.8, 21.5, 24.0, 0.10, 24.0, 8.5, 35.0, 8.5, 0.05, 1.0, 1.0,  0.30,  0.25, 0.60,  0.25, 1.0, 1.0]),
        np.array([16.8, 15.2, 22.5, 25.0, 0.18, 32.0, 7.0, 48.0, 7.0, 0.10, 1.0, 1.0,  0.25, -0.25, 0.55, -0.25, 1.0, 1.0]),
        np.array([16.2, 14.4, 23.0, 25.5, 0.22, 36.0, 6.5, 55.0, 6.5, 0.20, 1.0, 1.0, -0.20,  0.35, 0.50,  0.30, 0.9, 1.0]),
    ]

    history = []
    dual_wind_archive: List[Dict[str, Any]] = []

    print(f"\n================ CEM START: {scene_id} ================", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        # Generations 1..3: 24 candidates in nominal 2.0 m/s wind
        for gen in range(1, 4):
            tg = time.time()
            cands = []
            if gen == 1:
                for a in anchors:
                    cands.append(clip_params(a))
            else:
                cands.append(clip_params(mu))
            while len(cands) < 24:
                cands.append(clip_params(mu + sigma * rng.standard_normal(PARAM_DIM)))

            jobs = [(scene_id, th, NOMINAL_WIND[0], NOMINAL_WIND[1]) for th in cands]
            results = list(ex.map(_eval_1lap_worker, jobs))
            scores = np.array([score_1lap_result(r, is_stress=False) for r in results], dtype=np.float64)

            order = np.argsort(scores)[::-1]
            elites_idx = order[:6]
            elites = np.array([cands[i] for i in elites_idx])
            # Smooth CEM update
            new_mu = np.mean(elites, axis=0)
            new_sig = np.std(elites, axis=0) + 0.04 * (PARAM_HIGH - PARAM_LOW)
            mu = 0.72 * new_mu + 0.28 * mu
            sigma = np.maximum(0.65 * new_sig + 0.35 * sigma, 0.03 * (PARAM_HIGH - PARAM_LOW))

            b = results[order[0]]
            blap = b["laps"][0] if b["laps"] else {"lap_time_s": 0, "lap_soc_drop_pp": 99}
            print(
                f"[{scene_id}] Gen {gen}/5 (2m/s, {time.time()-tg:.1f}s) | best_score={scores[order[0]]:.2f} "
                f"elite_mean={scores[elites_idx].mean():.2f} | lap={blap['lap_time_s']:.2f}s dsoc={blap['lap_soc_drop_pp']:.2f}pp "
                f"sw={b['loaded_max_swing_deg']:.2f}deg clr={b['min_clearance_m']:.2f}m safe={b['safety_passed']}",
                flush=True,
            )
            history.append({
                "gen": gen, "mode": "nominal_2ms", "best_score": round(float(scores[order[0]]), 2),
                "best_lap_s": blap["lap_time_s"], "best_dsoc_pp": blap["lap_soc_drop_pp"],
                "best_swing_deg": b["loaded_max_swing_deg"], "best_clr_m": b["min_clearance_m"],
            })

        # Generations 4..5: 12 candidates evaluated in BOTH 2.0 m/s AND 4.0 m/s + 1.0 m/s gust (24 workers!)
        for gen in range(4, 6):
            tg = time.time()
            cands = [clip_params(mu)]
            # Also include best dual-wind candidate so far on gen 5
            if gen == 5 and dual_wind_archive:
                best_prev = max(dual_wind_archive, key=lambda x: x["joint_score"])
                cands.append(clip_params(np.array(best_prev["theta"])))
            while len(cands) < 12:
                cands.append(clip_params(mu + sigma * rng.standard_normal(PARAM_DIM)))

            jobs = []
            for th in cands:
                jobs.append((scene_id, th, NOMINAL_WIND[0], NOMINAL_WIND[1]))
                jobs.append((scene_id, th, STRESS_WIND[0], STRESS_WIND[1]))
            raw_res = list(ex.map(_eval_1lap_worker, jobs))

            joint_scores = []
            for i, th in enumerate(cands):
                r_nom = raw_res[2 * i]
                r_str = raw_res[2 * i + 1]
                s_nom = score_1lap_result(r_nom, is_stress=False)
                s_str = score_1lap_result(r_str, is_stress=True)
                # Heavily weight worst-case stress safety while maximizing nominal+stress performance
                j_score = 0.45 * s_nom + 0.55 * s_str
                both_ok = (
                    r_nom["safety_passed"] and r_nom["n_violations"] == 0 and r_nom["n_laps"] == 1
                    and r_nom["min_clearance_m"] >= 8.1 and r_nom["loaded_max_swing_deg"] <= 19.5
                    and r_str["safety_passed"] and r_str["n_violations"] == 0 and r_str["n_laps"] == 1
                    and r_str["min_clearance_m"] >= 8.0 and r_str["loaded_max_swing_deg"] <= 20.0
                )
                joint_scores.append(j_score)
                dual_wind_archive.append({
                    "gen": gen,
                    "theta": th.tolist(),
                    "params": params_to_dict(th),
                    "joint_score": float(j_score),
                    "both_1lap_redlines_ok": bool(both_ok),
                    "nom": r_nom,
                    "stress": r_str,
                })

            scores = np.array(joint_scores, dtype=np.float64)
            order = np.argsort(scores)[::-1]
            elites_idx = order[:4]
            elites = np.array([cands[i] for i in elites_idx])
            mu = 0.70 * np.mean(elites, axis=0) + 0.30 * mu
            sigma = np.maximum(0.60 * np.std(elites, axis=0) + 0.40 * sigma, 0.025 * (PARAM_HIGH - PARAM_LOW))

            bi = order[0]
            rn, rs = raw_res[2 * bi], raw_res[2 * bi + 1]
            ln = rn["laps"][0] if rn["laps"] else {"lap_time_s": 0, "lap_soc_drop_pp": 99}
            ls = rs["laps"][0] if rs["laps"] else {"lap_time_s": 0, "lap_soc_drop_pp": 99}
            print(
                f"[{scene_id}] Gen {gen}/5 (DUAL-WIND, {time.time()-tg:.1f}s) | joint={scores[bi]:.2f} | "
                f"2m/s: {ln['lap_time_s']:.1f}s/{ln['lap_soc_drop_pp']:.2f}pp/sw={rn['loaded_max_swing_deg']:.1f}/clr={rn['min_clearance_m']:.2f} | "
                f"4m/s: {ls['lap_time_s']:.1f}s/{ls['lap_soc_drop_pp']:.2f}pp/sw={rs['loaded_max_swing_deg']:.1f}/clr={rs['min_clearance_m']:.2f}",
                flush=True,
            )
            history.append({
                "gen": gen, "mode": "dual_wind_2ms_4ms", "best_joint_score": round(float(scores[bi]), 2),
                "nom_lap_s": ln["lap_time_s"], "nom_dsoc_pp": ln["lap_soc_drop_pp"],
                "nom_swing_deg": rn["loaded_max_swing_deg"], "nom_clr_m": rn["min_clearance_m"],
                "stress_lap_s": ls["lap_time_s"], "stress_dsoc_pp": ls["lap_soc_drop_pp"],
                "stress_swing_deg": rs["loaded_max_swing_deg"], "stress_clr_m": rs["min_clearance_m"],
            })

    # Select top-3 diverse dual-wind candidates (prioritizing both_1lap_redlines_ok == True)
    valid = [x for x in dual_wind_archive if x["both_1lap_redlines_ok"]]
    pool = valid if len(valid) >= 3 else dual_wind_archive
    pool_sorted = sorted(pool, key=lambda x: x["joint_score"], reverse=True)
    top_candidates = [pool_sorted[0]]
    # Also pick lowest-SOC and highest-clearance/calmest elite for robustness
    by_soc = sorted(pool, key=lambda x: x["nom"]["laps"][0]["lap_soc_drop_pp"] if x["nom"]["laps"] else 999.0)
    by_safe = sorted(pool, key=lambda x: (min(x["nom"]["min_clearance_m"], x["stress"]["min_clearance_m"]) - 0.15 * max(x["nom"]["loaded_max_swing_deg"], x["stress"]["loaded_max_swing_deg"])), reverse=True)
    for cand in [by_soc[0], by_safe[0]] + pool_sorted[1:4]:
        if all(np.linalg.norm(np.array(cand["theta"]) - np.array(t["theta"])) > 1e-3 for t in top_candidates):
            top_candidates.append(cand)
        if len(top_candidates) >= 3:
            break

    out = {
        "scene_id": scene_id,
        "cem_wall_s": round(time.time() - t_site, 1),
        "n_dual_wind_valid": len(valid),
        "history": history,
        "top_candidates": [
            {
                "rank": idx + 1,
                "joint_score": round(c["joint_score"], 2),
                "both_1lap_redlines_ok": c["both_1lap_redlines_ok"],
                "theta": c["theta"],
                "params": c["params"],
                "nom_1lap": {
                    "lap_time_s": c["nom"]["laps"][0]["lap_time_s"] if c["nom"]["laps"] else 0,
                    "dsoc_pp": c["nom"]["laps"][0]["lap_soc_drop_pp"] if c["nom"]["laps"] else 99,
                    "swing_deg": c["nom"]["loaded_max_swing_deg"],
                    "clr_m": c["nom"]["min_clearance_m"],
                },
                "stress_1lap": {
                    "lap_time_s": c["stress"]["laps"][0]["lap_time_s"] if c["stress"]["laps"] else 0,
                    "dsoc_pp": c["stress"]["laps"][0]["lap_soc_drop_pp"] if c["stress"]["laps"] else 99,
                    "swing_deg": c["stress"]["loaded_max_swing_deg"],
                    "clr_m": c["stress"]["min_clearance_m"],
                },
            }
            for idx, c in enumerate(top_candidates)
        ],
    }
    ckpt_path = OUT_DIR / f"cem_ckpt_{scene_id}.json"
    ckpt_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[{scene_id}] CEM done in {out['cem_wall_s']}s (dual-wind valid={len(valid)}/24), saved {ckpt_path.name}", flush=True)
    return out


def _multilap_worker(args):
    tag, scene_id, payloads, theta_list, wind_ms, gust_ms = args
    theta = np.array(theta_list, dtype=np.float64) if theta_list is not None else None
    res = run_episode_500hz(scene_id, payloads, theta, wind_ms, gust_ms, fixed_v_ms=12.6)
    res["tag"] = tag
    return res


def compute_delta_breakdown(base_res: Dict[str, Any], opt_res: Dict[str, Any]) -> Dict[str, Any]:
    """Quantify exact per-lap time savings (by stage), energy/SOC savings, swing drop, and profit/h gain."""
    n_b = max(1, base_res["n_laps"])
    n_o = max(1, opt_res["n_laps"])
    stages = [
        "takeoff_climb",
        "cruise_outbound_empty",
        "hook_approach_dwell",
        "loaded_liftoff",
        "cruise_inbound_loaded",
        "settle_antiswing",
        "descend_release",
        "dwell_release",
        "landing",
    ]
    stage_diff_per_lap = {}
    for st in stages:
        tb = base_res["stage_time_s"].get(st, 0.0) / n_b
        to = opt_res["stage_time_s"].get(st, 0.0) / n_o
        wb = base_res["stage_energy_wh"].get(st, 0.0) / n_b
        wo = opt_res["stage_energy_wh"].get(st, 0.0) / n_o
        stage_diff_per_lap[st] = {
            "base_s_per_lap": round(tb, 2),
            "opt_s_per_lap": round(to, 2),
            "saved_s_per_lap": round(tb - to, 2),
            "base_wh_per_lap": round(wb, 1),
            "opt_wh_per_lap": round(wo, 1),
            "saved_wh_per_lap": round(wb - wo, 1),
        }

    base_lap_t = base_res["flight_s"] / n_b
    opt_lap_t = opt_res["flight_s"] / n_o
    return {
        "delta_profit_per_hour_yuan": round(opt_res["profit_per_hour"] - base_res["profit_per_hour"], 2),
        "delta_profit_pct": round(100.0 * (opt_res["profit_per_hour"] - base_res["profit_per_hour"]) / max(abs(base_res["profit_per_hour"]), 1e-6), 2),
        "delta_flight_s_total": round(opt_res["flight_s"] - base_res["flight_s"], 2),
        "saved_s_per_lap": round(base_lap_t - opt_lap_t, 2),
        "delta_end_soc_pp": round(opt_res["end_soc_pct"] - base_res["end_soc_pct"], 2),
        "saved_soc_pp_per_lap": round((base_res["soc_used_pp"] / n_b) - (opt_res["soc_used_pp"] / n_o), 2),
        "delta_swing_deg": round(opt_res["loaded_max_swing_deg"] - base_res["loaded_max_swing_deg"], 2),
        "delta_min_clearance_m": round(opt_res["min_clearance_m"] - base_res["min_clearance_m"], 2),
        "stage_breakdown_per_lap": stage_diff_per_lap,
    }


def main():
    t_global = time.time()

    # ------------------------------------------------------------------
    # Stage 1: Per-site 500 Hz MuJoCo Parallel CEM (supports resuming from ckpt)
    # ------------------------------------------------------------------
    cem_results: Dict[str, Any] = {}
    for idx, sid in enumerate(TARGET_SITES):
        ckpt = OUT_DIR / f"cem_ckpt_{sid}.json"
        if ckpt.exists():
            print(f"[{sid}] Loading existing CEM checkpoint {ckpt.name}", flush=True)
            cem_results[sid] = json.loads(ckpt.read_text())
        else:
            cem_results[sid] = optimize_site_cem(sid, seed=100 + 37 * idx)

    # ------------------------------------------------------------------
    # Stage 2: Full Multi-Lap 500 Hz MuJoCo 3D Verification (2 m/s & 4 m/s)
    # ------------------------------------------------------------------
    print("\n================ STAGE 2: FULL MULTI-LAP 500 Hz VERIFICATION ================", flush=True)
    jobs = []
    # 1) High-level 3x3 RL baselines (both 2 m/s and 4 m/s)
    for sid in TARGET_SITES:
        base_q = [q for q, _ in HIGHLEVEL_BASELINES[sid]]
        for w_name, (w, g) in [("nom", NOMINAL_WIND), ("stress", STRESS_WIND)]:
            jobs.append((f"BASE|{sid}|{w_name}", sid, base_q, None, w, g))

    # 2) Same-schedule low-level optimized (test top-3 CEM candidates for each site on both winds)
    for sid in TARGET_SITES:
        base_q = [q for q, _ in HIGHLEVEL_BASELINES[sid]]
        for cand in cem_results[sid]["top_candidates"]:
            r = cand["rank"]
            for w_name, (w, g) in [("nom", NOMINAL_WIND), ("stress", STRESS_WIND)]:
                jobs.append((f"SAME|{sid}|r{r}|{w_name}", sid, base_q, cand["theta"], w, g))

    # 3) Co-optimized high+low schedules (test top-2 CEM candidates on upgraded schedules, both winds)
    for sid in TARGET_SITES:
        base_q = [q for q, _ in HIGHLEVEL_BASELINES[sid]]
        for s_idx, sched in enumerate(CANDIDATE_SCHEDULES[sid]):
            if sched == base_q:
                continue  # Already evaluated under SAME
            for cand in cem_results[sid]["top_candidates"][:2]:
                r = cand["rank"]
                for w_name, (w, g) in [("nom", NOMINAL_WIND), ("stress", STRESS_WIND)]:
                    jobs.append((f"COOPT|{sid}|s{s_idx}|r{r}|{w_name}", sid, sched, cand["theta"], w, g))

    print(f"Dispatching {len(jobs)} full multi-lap 500 Hz MuJoCo episodes across {MAX_WORKERS} workers...", flush=True)
    t_s2 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        all_multi = list(ex.map(_multilap_worker, jobs))
    print(f"Stage 2 completed {len(all_multi)} multi-lap episodes in {time.time()-t_s2:.1f}s", flush=True)

    by_tag = {r["tag"]: r for r in all_multi}

    # Assemble best verified results per site
    per_site_report: Dict[str, Any] = {}
    for sid in TARGET_SITES:
        base_nom = by_tag[f"BASE|{sid}|nom"]
        base_str = by_tag[f"BASE|{sid}|stress"]
        base_q = [q for q, _ in HIGHLEVEL_BASELINES[sid]]

        # Pick best SAME-schedule controller (must pass BOTH 2m/s and 4m/s strict redlines!)
        same_pairs = []
        for cand in cem_results[sid]["top_candidates"]:
            r = cand["rank"]
            rn = by_tag[f"SAME|{sid}|r{r}|nom"]
            rs = by_tag[f"SAME|{sid}|r{r}|stress"]
            both_pass = rn["strict_redlines_passed"] and rs["strict_redlines_passed"]
            same_pairs.append((both_pass, rn["profit_per_hour"], cand, rn, rs))
        same_pairs.sort(key=lambda x: (x[0], x[1]), reverse=True)
        best_same_pass, _, best_same_cand, best_same_nom, best_same_str = same_pairs[0]

        # Pick best CO-OPT (including SAME as a valid candidate schedule!)
        coopt_pairs = [(best_same_pass, best_same_nom["profit_per_hour"], best_same_cand, best_same_nom, best_same_str)]
        for s_idx, sched in enumerate(CANDIDATE_SCHEDULES[sid]):
            if sched == base_q:
                continue
            for cand in cem_results[sid]["top_candidates"][:2]:
                r = cand["rank"]
                rn = by_tag[f"COOPT|{sid}|s{s_idx}|r{r}|nom"]
                rs = by_tag[f"COOPT|{sid}|s{s_idx}|r{r}|stress"]
                both_pass = rn["strict_redlines_passed"] and rs["strict_redlines_passed"]
                coopt_pairs.append((both_pass, rn["profit_per_hour"], cand, rn, rs))
        coopt_pairs.sort(key=lambda x: (x[0], x[1]), reverse=True)
        best_co_pass, _, best_co_cand, best_co_nom, best_co_str = coopt_pairs[0]

        per_site_report[sid] = {
            "scene_id": sid,
            "baseline_highlevel_3x3": {
                "nominal_2ms": base_nom,
                "stress_4ms": base_str,
            },
            "same_schedule_lowlevel_opt": {
                "both_winds_strict_pass": bool(best_same_pass),
                "controller_params": best_same_cand["params"],
                "controller_theta": best_same_cand["theta"],
                "nominal_2ms": best_same_nom,
                "stress_4ms": best_same_str,
                "delta_vs_baseline_2ms": compute_delta_breakdown(base_nom, best_same_nom),
                "delta_vs_baseline_4ms": compute_delta_breakdown(base_str, best_same_str),
            },
            "coopt_high_plus_low": {
                "both_winds_strict_pass": bool(best_co_pass),
                "controller_params": best_co_cand["params"],
                "controller_theta": best_co_cand["theta"],
                "nominal_2ms": best_co_nom,
                "stress_4ms": best_co_str,
                "delta_vs_baseline_2ms": compute_delta_breakdown(base_nom, best_co_nom),
                "delta_vs_baseline_4ms": compute_delta_breakdown(base_str, best_co_str),
            },
            "cem_summary": {
                "cem_wall_s": cem_results[sid]["cem_wall_s"],
                "n_dual_wind_valid": cem_results[sid]["n_dual_wind_valid"],
                "history": cem_results[sid]["history"],
            },
        }

    # Aggregate leaderboard summary
    def _mean(vals):
        return round(float(np.mean(vals)), 2) if vals else 0.0

    summary_table = []
    for sid in TARGET_SITES:
        r = per_site_report[sid]
        bn, bs = r["baseline_highlevel_3x3"]["nominal_2ms"], r["baseline_highlevel_3x3"]["stress_4ms"]
        sn, ss = r["same_schedule_lowlevel_opt"]["nominal_2ms"], r["same_schedule_lowlevel_opt"]["stress_4ms"]
        cn, cs = r["coopt_high_plus_low"]["nominal_2ms"], r["coopt_high_plus_low"]["stress_4ms"]
        summary_table.append({
            "scene_id": sid,
            "base_2ms_pph": bn["profit_per_hour"],
            "same_2ms_pph": sn["profit_per_hour"],
            "coopt_2ms_pph": cn["profit_per_hour"],
            "gain_same_2ms_yuan_h": round(sn["profit_per_hour"] - bn["profit_per_hour"], 2),
            "gain_coopt_2ms_yuan_h": round(cn["profit_per_hour"] - bn["profit_per_hour"], 2),
            "base_4ms_pph": bs["profit_per_hour"],
            "same_4ms_pph": ss["profit_per_hour"],
            "coopt_4ms_pph": cs["profit_per_hour"],
            "base_4ms_strict_pass": bs["strict_redlines_passed"],
            "same_4ms_strict_pass": ss["strict_redlines_passed"],
            "coopt_4ms_strict_pass": cs["strict_redlines_passed"],
            "same_saved_s_per_lap_2ms": r["same_schedule_lowlevel_opt"]["delta_vs_baseline_2ms"]["saved_s_per_lap"],
            "same_saved_soc_pp_total_2ms": r["same_schedule_lowlevel_opt"]["delta_vs_baseline_2ms"]["delta_end_soc_pp"],
            "same_delta_swing_4ms": r["same_schedule_lowlevel_opt"]["delta_vs_baseline_4ms"]["delta_swing_deg"],
            "coopt_payloads": cn["payloads_kg"],
            "coopt_4ms_end_soc": cs["end_soc_pct"],
            "coopt_4ms_swing": cs["loaded_max_swing_deg"],
            "coopt_4ms_clr": cs["min_clearance_m"],
        })

    final_payload = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_wall_s": round(time.time() - t_global, 1),
        "airframe": AIRFRAME,
        "start_soc_pct": START_SOC,
        "wind_regimes": {
            "nominal": {"wind_ms": NOMINAL_WIND[0], "gust_ms": NOMINAL_WIND[1]},
            "stress": {"wind_ms": STRESS_WIND[0], "gust_ms": STRESS_WIND[1]},
        },
        "hard_redlines": {
            "safety_passed": True,
            "n_violations": 0,
            "min_clearance_m_gte": REDLINE_MIN_CLEARANCE_M,
            "loaded_max_swing_deg_lte": REDLINE_MAX_SWING_DEG,
            "end_soc_pct_gte": REDLINE_END_SOC_PCT,
        },
        "param_names": PARAM_NAMES,
        "aggregate_metrics": {
            "mean_base_2ms_pph": _mean([x["base_2ms_pph"] for x in summary_table]),
            "mean_same_2ms_pph": _mean([x["same_2ms_pph"] for x in summary_table]),
            "mean_coopt_2ms_pph": _mean([x["coopt_2ms_pph"] for x in summary_table]),
            "mean_gain_same_2ms_yuan_h": _mean([x["gain_same_2ms_yuan_h"] for x in summary_table]),
            "mean_gain_coopt_2ms_yuan_h": _mean([x["gain_coopt_2ms_yuan_h"] for x in summary_table]),
            "mean_base_4ms_pph": _mean([x["base_4ms_pph"] for x in summary_table]),
            "mean_coopt_4ms_pph": _mean([x["coopt_4ms_pph"] for x in summary_table]),
            "base_4ms_strict_pass_count": sum(1 for x in summary_table if x["base_4ms_strict_pass"]),
            "same_4ms_strict_pass_count": sum(1 for x in summary_table if x["same_4ms_strict_pass"]),
            "coopt_4ms_strict_pass_count": sum(1 for x in summary_table if x["coopt_4ms_strict_pass"]),
            "total_sites": len(TARGET_SITES),
        },
        "summary_table": summary_table,
        "per_site": per_site_report,
    }

    out_path = OUT_DIR / "lowlevel_rl_500hz_results.json"
    out_path.write_text(json.dumps(final_payload, indent=2, ensure_ascii=False))
    print(f"\n================ ALL DONE in {final_payload['total_wall_s']}s ================", flush=True)
    print(f"Saved: {out_path}", flush=True)
    print("\nSUMMARY TABLE:", flush=True)
    for x in summary_table:
        print(
            f"  {x['scene_id']}: Base 2m/s={x['base_2ms_pph']:6.2f} -> SameLL={x['same_2ms_pph']:6.2f} ({x['gain_same_2ms_yuan_h']:+6.2f}) "
            f"-> CoOpt={x['coopt_2ms_pph']:6.2f} ({x['gain_coopt_2ms_yuan_h']:+6.2f}) | "
            f"4m/s Pass: Base={x['base_4ms_strict_pass']} Same={x['same_4ms_strict_pass']} CoOpt={x['coopt_4ms_strict_pass']} | "
            f"CoOpt4m/s(soc={x['coopt_4ms_end_soc']}%, sw={x['coopt_4ms_swing']}deg, clr={x['coopt_4ms_clr']}m, sched={x['coopt_payloads']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
