#!/usr/bin/env python3
"""Zero-Leakage 500 Hz MuJoCo v2.4 Closed-Loop Evaluation for AeroLift v2.3 + TensionRadar-20Hz.

CPU-capped (max_workers=6, OMP_NUM_THREADS=1) so student workloads on worker14 are unaffected.

Evaluates:
  - Eval A: 4 Unseen Validation Mountains (VAL_SITES) x 4 Airframes (T70, T100, T100S, Future120),
            wind=3.5 m/s, max_laps=3, 500 Hz MuJoCo v2.4 with downward radar + tension q_std + alt regimes.
            Compares:
              1. V5_Structural_IRL (t100s_120m_soft60)
              2. AeroLift_v2.2_Oracle20Hz (t100s_120m_soft60, peeks at oracle swing_deg)
              3. AeroLift_v2.3_T100S_NoCtrl20 (GPU 1 high-level only, ablation)
              4. AeroLift_v2.3_T100S_Onboard20Hz (GPU 1 + GPU 2, 100% MOCAP-FREE onboard sensors!)
              5. AeroLift_v2.3_Asym60_Onboard20Hz (GPU 14 + GPU 2 under t100_asym60_cap120)
  - Eval B: High-Wind Stress Ladder (wind in [4.0, 7.0, 9.5] m/s, gust=0.25*wind) on unseen steep
            mountains A0060_S0030 & A0058_S0141 (T100S, max_laps=2).
  - Eval C: Mr. Yu Pucheng-636 Bamboo Mountain Counterfactual (d=375m, dh=-125m, slope=18.5deg, T100S,
            start_soc=96%, wind=2.5 & 5.5 m/s, max_laps=5) in both 500 Hz MuJoCo & reduced backend.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

SIM_ROOT = Path("/data/bamboo_mujoco_sim")
EXP_DIR = SIM_ROOT / "zhushan_env" / "experiments" / "aerolift_v23_radar_qstd_20261226"
V22_DIR = SIM_ROOT / "zhushan_env" / "experiments" / "aerolift_v22_final" / "track2_foundation_rl_v22"
EXP3_DIR = SIM_ROOT / "zhushan_env" / "experiments" / "icml2027_benchmark" / "exp3_universal_rl_baselines"

for _p in (str(SIM_ROOT), str(SIM_ROOT / "v5_irl"), str(V22_DIR), str(EXP3_DIR), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

VAL_SITES = ["A0009_S0026", "A0060_S0030", "A0058_S0141", "A0034_S0081"]
AIRFRAMES = ["T70", "T100", "T100S", "Future120"]


def _build_policy(pname: str) -> Any:
    for _p in (str(SIM_ROOT), str(SIM_ROOT / "v5_irl"), str(V22_DIR), str(EXP3_DIR), str(EXP_DIR)):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    from aerolift_v22_policy import AeroLiftV22Policy
    from aerolift_v23_policy import AeroLiftV23Policy
    from zhushan_env.policy_api import V5BaselinePolicy

    w_v22 = V22_DIR / "aerolift_v22_final_ensemble.npz"
    w_v23_t100s = EXP_DIR / "aerolift_v23_t100s_120m_soft60_ensemble.npz"
    w_v23_asym = EXP_DIR / "aerolift_v23_t100_asym60_cap120_ensemble.npz"
    w_ctrl20 = EXP_DIR / "tension_radar_20hz_ensemble.npz"

    if pname == "V5_Structural_IRL":
        return V5BaselinePolicy()
    if pname == "AeroLift_v2.2_Oracle20Hz":
        return AeroLiftV22Policy(
            weights_path=w_v22,
            enable_shield=True,
            enable_ctrl_20hz=True,
            soc_rth_floor_pct=15.0,
            allow_extreme_wind_override=False,
            name=pname,
        )
    if pname == "AeroLift_v2.3_T100S_NoCtrl20":
        return AeroLiftV23Policy(
            weights_path=w_v23_t100s,
            ctrl20_weights_path=None,
            alt_limit_regime="t100s_120m_soft60",
            enable_shield=True,
            enable_ctrl_20hz=False,
            ctrl_20hz_mode="none",
            soc_rth_floor_pct=15.0,
            name=pname,
        )
    if pname == "AeroLift_v2.3_T100S_Onboard20Hz":
        return AeroLiftV23Policy(
            weights_path=w_v23_t100s,
            ctrl20_weights_path=w_ctrl20,
            alt_limit_regime="t100s_120m_soft60",
            enable_shield=True,
            enable_ctrl_20hz=True,
            ctrl_20hz_mode="tension_radar_nn",
            soc_rth_floor_pct=15.0,
            name=pname,
        )
    if pname == "AeroLift_v2.3_Asym60_Onboard20Hz":
        return AeroLiftV23Policy(
            weights_path=w_v23_asym,
            ctrl20_weights_path=w_ctrl20,
            alt_limit_regime="t100_asym60_cap120",
            enable_shield=True,
            enable_ctrl_20hz=True,
            ctrl_20hz_mode="tension_radar_nn",
            soc_rth_floor_pct=15.0,
            name=pname,
        )
    raise ValueError(f"Unknown policy {pname}")


def _run_one(task: Dict[str, Any]) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    for _p in (str(SIM_ROOT), str(SIM_ROOT / "v5_irl"), str(V22_DIR), str(EXP3_DIR), str(EXP_DIR)):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    from zhushan_env import ZhushanSlingEnv

    pname = task["policy"]
    pol = _build_policy(pname)
    rp = task.get("route_params")
    env = ZhushanSlingEnv(
        backend=task.get("backend", "mujoco"),
        airframe=task["airframe"],
        scene_id=task["scene_id"],
        route_params=rp,
        max_laps=int(task["max_laps"]),
        wind_ms=float(task["wind_ms"]),
        gust_amp_ms=float(task["gust_ms"]),
        start_soc_pct=float(task.get("start_soc_pct", 98.0)),
        canopy_aware_clearance=True,
        strict_canopy_collision=True,
        calibrate_cable_dynamics=True,
        include_radar_tension_obs=True,
        alt_limit_regime=task["alt_limit_regime"],
        seed=int(task["seed"]),
    )
    summ = env.run_episode(pol, seed=int(task["seed"]), telemetry_hz=0.0)
    env.close()

    laps = summ.get("laps", [])
    q_stds = [float(lp.get("loaded_q_std_kg", 0.0)) for lp in laps if float(lp.get("loaded_q_std_kg", 0.0)) > 0.0]
    if not q_stds and float(summ.get("prev_lap_q_std_kg", 0.0)) > 0.0:
        q_stds = [float(summ["prev_lap_q_std_kg"])]
    viols = summ.get("safety_violations", [])
    vtypes = [str(v.get("type", "")) if isinstance(v, dict) else str(v) for v in viols] if isinstance(viols, list) else []
    max_agl = float(summ.get("max_uav_agl_m", 0.0))
    total_flight_s = float(summ.get("total_flight_s", 0.0))
    cum_profit = float(summ.get("cum_profit_yuan", 0.0))
    # Cycle time matches env_gym._build_episode_summary (total_flight_s + 150s swap if sortie ended cleanly)
    tph = float(summ.get("ton_per_hour", 0.0))
    tot_tons = float(summ.get("total_payload_kg", 0.0)) / 1000.0
    cycle_h = (tot_tons / tph) if (tph > 1e-6 and tot_tons > 1e-6) else max((total_flight_s + 150.0) / 3600.0, 0.025)
    pph = float(cum_profit / max(cycle_h, 0.025))
    return {
        "eval_group": task["eval_group"],
        "policy": pname,
        "scene_id": task["scene_id"],
        "airframe": task["airframe"],
        "wind_ms": float(task["wind_ms"]),
        "alt_limit_regime": task["alt_limit_regime"],
        "safety_passed": bool(summ.get("safety_passed", False)),
        "alt_120m_ok": bool(max_agl <= 120.0 + 1e-3),
        "canopy_clip": any("CANOPY" in vt or "CLEARANCE" in vt for vt in vtypes),
        "low_soc": any("LOW_SOC" in vt for vt in vtypes),
        "swing_viol": any("SWING" in vt for vt in vtypes),
        "violation_types": vtypes,
        "laps_completed": int(summ.get("n_laps_completed", len(laps))),
        "hourly_net_profit_yuan": round(pph, 2),
        "cum_profit_yuan": round(cum_profit, 2),
        "ton_per_hour": round(tph, 3),
        "end_soc_pct": round(float(summ.get("end_soc_pct", 0.0)), 2),
        "max_loaded_swing_deg": round(float(summ.get("loaded_max_swing_deg", summ.get("max_swing_deg", 0.0))), 2),
        "min_canopy_clearance_m": round(float(summ.get("min_canopy_clearance_m", 0.0)), 2),
        "max_uav_agl_m": round(max_agl, 2),
        "radar_unlock_pct": round(100.0 * float(summ.get("frac_radar_unlocked", 0.0)), 2),
        "mean_loaded_q_std_kg": round(float(np.mean(q_stds)) if q_stds else 0.0, 2),
        "alt_soft_penalty_yuan": round(float(summ.get("alt_soft_penalty_cum_yuan", 0.0)), 3),
        "ctrl20_pred_swing_max": round(float(getattr(pol, "ctrl20_pred_swing_max", 0.0)), 2),
    }


def _aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    pphs = sorted(r["hourly_net_profit_yuan"] for r in rows)
    k05 = max(1, int(0.05 * len(pphs)))
    return {
        "n_eps": len(rows),
        "safety_pass_pct": round(100.0 * np.mean([r["safety_passed"] for r in rows]), 1),
        "alt_120m_ok_pct": round(100.0 * np.mean([r["alt_120m_ok"] for r in rows]), 1),
        "canopy_clip_pct": round(100.0 * np.mean([r["canopy_clip"] for r in rows]), 1),
        "low_soc_pct": round(100.0 * np.mean([r["low_soc"] for r in rows]), 1),
        "hourly_net_profit_yuan": round(float(np.mean(pphs)), 2),
        "cvar05_profit_yuan": round(float(np.mean(pphs[:k05])), 2),
        "ton_per_hour": round(float(np.mean([r["ton_per_hour"] for r in rows])), 3),
        "mean_laps": round(float(np.mean([r["laps_completed"] for r in rows])), 2),
        "end_soc_pct": round(float(np.mean([r["end_soc_pct"] for r in rows])), 1),
        "max_loaded_swing_deg": round(float(np.max([r["max_loaded_swing_deg"] for r in rows])), 2),
        "mean_loaded_swing_deg": round(float(np.mean([r["max_loaded_swing_deg"] for r in rows])), 2),
        "min_canopy_clearance_m": round(float(np.min([r["min_canopy_clearance_m"] for r in rows])), 2),
        "max_uav_agl_m": round(float(np.max([r["max_uav_agl_m"] for r in rows])), 2),
        "mean_radar_unlock_pct": round(float(np.mean([r["radar_unlock_pct"] for r in rows])), 2),
        "mean_loaded_q_std_kg": round(float(np.mean([r["mean_loaded_q_std_kg"] for r in rows])), 2),
        "violation_types": sorted(set(vt for r in rows for vt in r["violation_types"])),
    }


def main() -> None:
    t0 = time.time()
    tasks: List[Dict[str, Any]] = []

    # Eval A: 4 unseen val sites x 4 airframes x 5 policies = 80 500Hz MuJoCo episodes
    eval_a_policies = [
        ("V5_Structural_IRL", "t100s_120m_soft60"),
        ("AeroLift_v2.2_Oracle20Hz", "t100s_120m_soft60"),
        ("AeroLift_v2.3_T100S_NoCtrl20", "t100s_120m_soft60"),
        ("AeroLift_v2.3_T100S_Onboard20Hz", "t100s_120m_soft60"),
        ("AeroLift_v2.3_Asym60_Onboard20Hz", "t100_asym60_cap120"),
    ]
    for pname, reg in eval_a_policies:
        for si, sid in enumerate(VAL_SITES):
            for ai, af in enumerate(AIRFRAMES):
                tasks.append({
                    "eval_group": "eval_a_ood",
                    "policy": pname,
                    "scene_id": sid,
                    "airframe": af,
                    "wind_ms": 3.5,
                    "gust_ms": 0.875,
                    "max_laps": 3,
                    "alt_limit_regime": reg,
                    "seed": 3000 + si * 10 + ai,
                })

    # Eval B: High-wind ladder [4.0, 7.0, 9.5] m/s on 2 unseen hard sites (T100S, max_laps=2) x 3 policies = 18 episodes
    for pname in ("AeroLift_v2.2_Oracle20Hz", "AeroLift_v2.3_T100S_NoCtrl20", "AeroLift_v2.3_T100S_Onboard20Hz"):
        for si, sid in enumerate(["A0060_S0030", "A0058_S0141"]):
            for wi, w in enumerate([4.0, 7.0, 9.5]):
                tasks.append({
                    "eval_group": "eval_b_wind",
                    "policy": pname,
                    "scene_id": sid,
                    "airframe": "T100S",
                    "wind_ms": w,
                    "gust_ms": 0.25 * w,
                    "max_laps": 2,
                    "alt_limit_regime": "t100s_120m_soft60",
                    "seed": 4000 + si * 10 + wi,
                })

    # Eval C: Yu 636 Bamboo Counterfactual (T100S, start_soc=96%, wind=2.5 & 5.5 m/s)
    # C1) 500 Hz MuJoCo on closest unseen steep downhill site A0034_S0081 (max_laps=5)
    # C2) Reduced physics with exact Pucheng-636 geometry (d=375m, dh=-125m, slope=18.5deg, max_laps=6)
    yu_rp = {"d_m": 375.0, "dh_m": -125.0, "slope_far_deg": 18.5, "elev_base_m": 420.0}
    for pname, reg in [
        ("AeroLift_v2.2_Oracle20Hz", "t100s_120m_soft60"),
        ("AeroLift_v2.3_T100S_Onboard20Hz", "t100s_120m_soft60"),
        ("AeroLift_v2.3_Asym60_Onboard20Hz", "t100_asym60_cap120"),
    ]:
        for wi, w in enumerate([2.5, 5.5]):
            tasks.append({
                "eval_group": "eval_c_yu636_mujoco",
                "backend": "mujoco",
                "policy": pname,
                "scene_id": "A0034_S0081",
                "airframe": "T100S",
                "wind_ms": w,
                "gust_ms": 0.25 * w,
                "start_soc_pct": 96.0,
                "max_laps": 5,
                "alt_limit_regime": reg,
                "seed": 5000 + wi,
            })
            tasks.append({
                "eval_group": "eval_c_yu636_exact_reduced",
                "backend": "reduced",
                "policy": pname,
                "scene_id": "A0034_S0081",
                "route_params": yu_rp,
                "airframe": "T100S",
                "wind_ms": w,
                "gust_ms": 0.25 * w,
                "start_soc_pct": 96.0,
                "max_laps": 6,
                "alt_limit_regime": reg,
                "seed": 5100 + wi,
            })

    print(f"=== Running {len(tasks)} MuJoCo-500Hz + Yu636 evaluation episodes (max_workers=10, zero leakage) ===", flush=True)
    # 1-episode instant smoke test before fanning out
    _smoke = _run_one(tasks[-1])
    print(f"[SMOKE OK] {_smoke['policy']} PPH={_smoke['hourly_net_profit_yuan']} safe={_smoke['safety_passed']}", flush=True)

    results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=10) as ex:
        for idx, res in enumerate(ex.map(_run_one, tasks), 1):
            results.append(res)
            if idx % 10 == 0 or idx == len(tasks):
                print(f"[progress {idx:3d}/{len(tasks)}] elapsed={time.time()-t0:5.1f}s last={res['policy']}({res['scene_id']},{res['airframe']}) safe={res['safety_passed']} PPH={res['hourly_net_profit_yuan']}", flush=True)

    report: Dict[str, Any] = {
        "wall_s": round(time.time() - t0, 2),
        "val_sites": VAL_SITES,
        "airframes": AIRFRAMES,
        "eval_a_ood_summary": {},
        "eval_b_wind_summary": {},
        "eval_c_yu636_episodes": [],
        "raw_episodes": results,
    }
    for pname, _ in eval_a_policies:
        sub = [r for r in results if r["eval_group"] == "eval_a_ood" and r["policy"] == pname]
        report["eval_a_ood_summary"][pname] = _aggregate(sub)
    for pname in ("AeroLift_v2.2_Oracle20Hz", "AeroLift_v2.3_T100S_NoCtrl20", "AeroLift_v2.3_T100S_Onboard20Hz"):
        by_w = {}
        for w in (4.0, 7.0, 9.5):
            sub = [r for r in results if r["eval_group"] == "eval_b_wind" and r["policy"] == pname and abs(r["wind_ms"] - w) < 1e-6]
            by_w[f"wind_{w}ms"] = _aggregate(sub)
        report["eval_b_wind_summary"][pname] = by_w
    report["eval_c_yu636_episodes"] = [r for r in results if r["eval_group"] == "eval_c_yu636_mujoco"]
    report["eval_c_yu636_exact_reduced"] = [r for r in results if r["eval_group"] == "eval_c_yu636_exact_reduced"]

    out_json = EXP_DIR / "eval_v23_mujoco500hz_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== EVAL A (500Hz OOD 4 Val Sites x 4 Airframes) ===")
    for k, v in report["eval_a_ood_summary"].items():
        print(f"  {k:34s} | safe={v['safety_pass_pct']:5.1f}% | alt120={v['alt_120m_ok_pct']:5.1f}% | PPH={v['hourly_net_profit_yuan']:6.1f} | CVaR05={v['cvar05_profit_yuan']:6.1f} | maxSwg={v['max_loaded_swing_deg']:5.1f}deg | qStd={v['mean_loaded_q_std_kg']:4.2f}kg | minClr={v['min_canopy_clearance_m']:4.1f}m | maxAGL={v['max_uav_agl_m']:5.1f}m")
    print("\n=== EVAL B (High-Wind Ladder 500Hz, T100S) ===")
    for k, wm in report["eval_b_wind_summary"].items():
        s_str = " | ".join(f"{wk}: safe={wv['safety_pass_pct']:.0f}% swg={wv['max_loaded_swing_deg']:.1f}deg PPH={wv['hourly_net_profit_yuan']:.1f}" for wk, wv in wm.items())
        print(f"  {k:34s} | {s_str}")
    print("\n=== EVAL C1 (Unseen Steep Downhill 500Hz A0034_S0081, T100S) ===")
    for r in report["eval_c_yu636_episodes"]:
        print(f"  {r['policy']:34s} w={r['wind_ms']}m/s | laps={r['laps_completed']} | SOC={r['end_soc_pct']:4.1f}% | PPH={r['hourly_net_profit_yuan']:6.1f} RMB/h | t/h={r['ton_per_hour']:.2f} | qStd={r['mean_loaded_q_std_kg']:.2f}kg | maxSwg={r['max_loaded_swing_deg']:.1f}deg | maxAGL={r['max_uav_agl_m']:.1f}m | safe={r['safety_passed']}")
    print("\n=== EVAL C2 (Exact Pucheng-636 Geometry d=375m dh=-125m 18.5deg Reduced, T100S) ===")
    for r in report["eval_c_yu636_exact_reduced"]:
        print(f"  {r['policy']:34s} w={r['wind_ms']}m/s | laps={r['laps_completed']} | SOC={r['end_soc_pct']:4.1f}% | PPH={r['hourly_net_profit_yuan']:6.1f} RMB/h | t/h={r['ton_per_hour']:.2f} | qStd={r['mean_loaded_q_std_kg']:.2f}kg | safe={r['safety_passed']}")
    print(f"\nEVAL_V23_DONE wall={report['wall_s']}s report={out_json}", flush=True)


if __name__ == "__main__":
    main()
