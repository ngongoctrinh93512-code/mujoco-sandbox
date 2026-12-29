"""Eval 2: Real 500 Hz MuJoCo 3D Physics Zero-Shot OOD Matrix.

6 policies x 4 unseen held-out mountains (A0009_S0026, A0060_S0030, A0058_S0141, A0034_S0081)
x 4 built-in 500 Hz MuJoCo airframes (T70, T100, T100S, Future120) = 96 full 500 Hz episodes.
Parallelized across CPU cores on worker14 (OMP_NUM_THREADS=1 per worker, zero GPU usage).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

EXP_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/icml2027_benchmark/exp3_universal_rl_baselines")
sys.path.insert(0, str(EXP_DIR))

POLICY_NAMES = [
    "Heuristic_90DoD",
    "V5_Structural_IRL",
    "BlackBox_BC_NoPhysics",
    "SingleMachine_PPO_T100",
    "Universal_PPO_NoPhysicsScale",
    "Ours_PhysicsConditioned_Universal_RL",
]
MUJOCO_AIRFRAMES = ["T70", "T100", "T100S", "Future120"]
OOD_MUJOCO_AIRFRAMES = ["T70", "T100S", "Future120"]
VAL_SITES = ["A0009_S0026", "A0060_S0030", "A0058_S0141", "A0034_S0081"]


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    if str(EXP_DIR) not in sys.path:
        sys.path.insert(0, str(EXP_DIR))
    if "/data/bamboo_mujoco_sim" not in sys.path:
        sys.path.insert(0, "/data/bamboo_mujoco_sim")


def _build_policy(policy_name: str) -> Any:
    from physics_and_policies import (
        BlackBoxBCPolicy,
        FC200AwareHeuristicPolicy,
        FC200AwareV5Policy,
        OursPhysicsConditionedUniversalRLPolicy,
        RawPPOPolicy,
    )
    if policy_name == "Heuristic_90DoD":
        return FC200AwareHeuristicPolicy(soc_threshold_pct=15.0)
    if policy_name == "V5_Structural_IRL":
        return FC200AwareV5Policy()
    if policy_name == "BlackBox_BC_NoPhysics":
        return BlackBoxBCPolicy(EXP_DIR / "blackbox_bc_nophysics.npz")
    if policy_name == "SingleMachine_PPO_T100":
        return RawPPOPolicy(EXP_DIR / "single_machine_ppo_t100.npz", name="SingleMachine_PPO_T100")
    if policy_name == "Universal_PPO_NoPhysicsScale":
        return RawPPOPolicy(EXP_DIR / "universal_ppo_nophysics.npz", name="Universal_PPO_NoPhysicsScale")
    if policy_name == "Ours_PhysicsConditioned_Universal_RL":
        return OursPhysicsConditionedUniversalRLPolicy(
            EXP_DIR / "ours_physics_conditioned_universal_rl.npz", enable_layer3_residual=True
        )
    raise ValueError(f"Unknown policy: {policy_name}")


def _run_one(task: Tuple[str, str, str, int]) -> Dict[str, Any]:
    policy_name, airframe, site_id, seed = task
    t0 = time.time()
    from physics_and_policies import run_policy_mujoco_unified

    pol = _build_policy(policy_name)
    res = run_policy_mujoco_unified(
        policy=pol,
        airframe=airframe,
        site_id=site_id,
        max_laps=3,
        wind_ms=3.5,
        seed=seed,
    )
    rc = res.get("rc_summary") or {}
    sig = res.get("signal_summary") or {}
    laps = res.get("laps") or []
    return {
        "policy": policy_name,
        "airframe": airframe,
        "is_ood_airframe": airframe != "T100",
        "site_id": site_id,
        "seed": seed,
        "elapsed_s": round(time.time() - t0, 2),
        "safety_passed": bool(res.get("safety_passed", False)),
        "success": bool(res.get("success", False)),
        "canopy_clip": bool(res.get("canopy_clip", False)),
        "min_canopy_clearance_m": float(res.get("min_canopy_clearance_m", 0.0)),
        "min_clearance_m": float(res.get("min_clearance_m", 0.0)),
        "loaded_max_swing_deg": float(res.get("loaded_max_swing_deg", 0.0)),
        "outage_max_swing_deg": float(res.get("outage_max_swing_deg", 0.0)),
        "hourly_net_profit_yuan": float(res.get("hourly_net_profit_yuan", 0.0)),
        "cum_profit_yuan": float(res.get("cum_profit_yuan", 0.0)),
        "ton_per_hour": float(res.get("ton_per_hour", 0.0)),
        "end_soc_pct": float(res.get("end_soc_pct", 0.0)),
        "n_laps_completed": int(res.get("n_laps_completed", 0)),
        "total_flight_s": float(res.get("total_flight_s", 0.0)),
        "total_payload_kg": float(res.get("total_payload_kg", 0.0)),
        "low_soc_forced_land": bool(res.get("low_soc_forced_land", False)),
        "rc_min_margin_db": float(rc.get("rc_min_margin_db", 30.0)),
        "rc_lost_pct": 100.0 * float(rc.get("rc_lost_frac", 0.0)),
        "rc_failsafe": bool(rc.get("rc_failsafe_triggered", False)),
        "rtk_fix_pct": 100.0 * float(sig.get("rtk_fix_frac", 1.0)),
        "n_violations": int(res.get("n_violations", 0)),
        "events": res.get("events", []),
        "lap_payloads_kg": [round(float(lp.get("payload_kg", 0.0)), 2) for lp in laps],
    }


def agg_mujoco(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not recs:
        return {}
    return {
        "n_episodes": len(recs),
        "safety_pass_pct": round(100.0 * float(np.mean([1.0 if r["safety_passed"] else 0.0 for r in recs])), 2),
        "canopy_clip_pct": round(100.0 * float(np.mean([1.0 if r["canopy_clip"] else 0.0 for r in recs])), 2),
        "min_canopy_clearance_m": round(float(np.mean([r["min_canopy_clearance_m"] for r in recs])), 2),
        "worst_canopy_clearance_m": round(float(np.min([r["min_canopy_clearance_m"] for r in recs])), 2),
        "max_loaded_swing_deg": round(float(np.mean([r["loaded_max_swing_deg"] for r in recs])), 2),
        "peak_loaded_swing_deg": round(float(np.max([r["loaded_max_swing_deg"] for r in recs])), 2),
        "hourly_net_profit_yuan": round(float(np.mean([r["hourly_net_profit_yuan"] for r in recs])), 2),
        "ton_per_hour": round(float(np.mean([r["ton_per_hour"] for r in recs])), 3),
        "end_soc_pct": round(float(np.mean([r["end_soc_pct"] for r in recs])), 2),
        "mean_laps": round(float(np.mean([r["n_laps_completed"] for r in recs])), 2),
        "rc_min_margin_db": round(float(np.mean([r["rc_min_margin_db"] for r in recs])), 2),
        "rc_lost_pct": round(float(np.mean([r["rc_lost_pct"] for r in recs])), 2),
        "low_soc_forced_land_pct": round(100.0 * float(np.mean([1.0 if r["low_soc_forced_land"] else 0.0 for r in recs])), 2),
    }


def main() -> None:
    t0 = time.time()
    tasks: List[Tuple[str, str, str, int]] = []
    for pn in POLICY_NAMES:
        for af in MUJOCO_AIRFRAMES:
            for sid in VAL_SITES:
                tasks.append((pn, af, sid, 42))

    n_workers = min(32, len(tasks))
    print(f"Launching {len(tasks)} full 500 Hz MuJoCo episodes across {n_workers} CPU workers...", flush=True)
    episodes: List[Dict[str, Any]] = []
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as ex:
        futs = {ex.submit(_run_one, t): t for t in tasks}
        for fut in as_completed(futs):
            rec = fut.result()
            episodes.append(rec)
            done_cnt += 1
            if done_cnt % 16 == 0 or done_cnt == len(tasks):
                print(
                    f"  [{done_cnt:2d}/{len(tasks)} | {time.time()-t0:5.1f}s] last={rec['policy']} "
                    f"{rec['airframe']} {rec['site_id']} safe={rec['safety_passed']} "
                    f"pph={rec['hourly_net_profit_yuan']:.1f} swing={rec['loaded_max_swing_deg']:.1f} "
                    f"canopy={rec['min_canopy_clearance_m']:.2f}m",
                    flush=True,
                )

    episodes.sort(key=lambda r: (POLICY_NAMES.index(r["policy"]), MUJOCO_AIRFRAMES.index(r["airframe"]), VAL_SITES.index(r["site_id"])))

    by_policy_all = {}
    by_policy_ood = {}
    by_policy_af = {}
    for pn in POLICY_NAMES:
        sub = [e for e in episodes if e["policy"] == pn]
        by_policy_all[pn] = agg_mujoco(sub)
        by_policy_ood[pn] = agg_mujoco([e for e in sub if e["is_ood_airframe"]])
        by_policy_af[pn] = {af: agg_mujoco([e for e in sub if e["airframe"] == af]) for af in MUJOCO_AIRFRAMES}

    report = {
        "eval_name": "Eval2_MuJoCo_500Hz_OOD_Matrix",
        "config": {
            "canopy_aware_clearance": True,
            "dwell_calibration": "empirical_f10_7",
            "calibrate_cable_dynamics": True,
            "enable_signal_occlusion": True,
            "enable_rc_link_model": True,
            "wind_ms": 3.5,
            "max_laps": 3,
            "seed": 42,
        },
        "val_sites": VAL_SITES,
        "airframes": MUJOCO_AIRFRAMES,
        "ood_airframes": OOD_MUJOCO_AIRFRAMES,
        "wall_s": round(time.time() - t0, 2),
        "summary_all_4af": by_policy_all,
        "summary_ood_3af": by_policy_ood,
        "summary_by_airframe": by_policy_af,
        "episodes": episodes,
    }
    out_path = EXP_DIR / "eval2_mujoco_500hz_ood.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    print("\n=== EVAL 2: 500 Hz MUJOCO OOD (ALL 4 AIRFRAMES x 4 UNSEEN MOUNTAINS = 16 COMBOS) ===", flush=True)
    hdr = f"{'Policy':36s} | {'Safe%':6s} | {'Clip%':5s} | {'CanopyM':7s} | {'Swing°':6s} | {'RMB/h':7s} | {'t/h':5s} | {'Laps':4s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for pn, s in by_policy_all.items():
        print(
            f"{pn:36s} | {s['safety_pass_pct']:6.1f} | {s['canopy_clip_pct']:5.1f} | "
            f"{s['min_canopy_clearance_m']:7.2f} | {s['max_loaded_swing_deg']:6.2f} | "
            f"{s['hourly_net_profit_yuan']:7.1f} | {s['ton_per_hour']:5.2f} | {s['mean_laps']:4.2f}",
            flush=True,
        )
    print(f"EVAL2_MUJOCO_DONE wall={report['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
