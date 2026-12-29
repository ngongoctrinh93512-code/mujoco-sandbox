"""Eval 1: Reduced Backend Zero-Shot OOD Generalization Matrix.

6 policies x 4 unseen held-out mountains (VAL_INDICES=[2,7,12,17])
x 5 airframes (T70, T100 [in-dist], T100S, Future120, FC200 [140 kg]) x 3 seeds = 360 episodes.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

EXP_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/icml2027_benchmark/exp3_universal_rl_baselines")
sys.path.insert(0, str(EXP_DIR))

from physics_and_policies import (
    BlackBoxBCPolicy,
    FC200AwareHeuristicPolicy,
    FC200AwareV5Policy,
    OursPhysicsConditionedUniversalRLPolicy,
    RawPPOPolicy,
    load_20sites_split,
    run_policy_reduced_unified,
)

AIRFRAMES = ["T70", "T100", "T100S", "Future120", "FC200"]
OOD_AIRFRAMES = ["T70", "T100S", "Future120", "FC200"]
SEEDS = [101, 202, 303]


def build_all_policies() -> List[Any]:
    return [
        FC200AwareHeuristicPolicy(soc_threshold_pct=15.0),
        FC200AwareV5Policy(),
        BlackBoxBCPolicy(EXP_DIR / "blackbox_bc_nophysics.npz"),
        RawPPOPolicy(EXP_DIR / "single_machine_ppo_t100.npz", name="SingleMachine_PPO_T100"),
        RawPPOPolicy(EXP_DIR / "universal_ppo_nophysics.npz", name="Universal_PPO_NoPhysicsScale"),
        OursPhysicsConditionedUniversalRLPolicy(EXP_DIR / "ours_physics_conditioned_universal_rl.npz", enable_layer3_residual=True),
    ]


def agg_records(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not recs:
        return {}
    return {
        "n_episodes": len(recs),
        "safety_pass_pct": round(100.0 * float(np.mean([1.0 if r["safety_passed"] else 0.0 for r in recs])), 2),
        "low_soc_forced_land_pct": round(100.0 * float(np.mean([1.0 if r["low_soc_forced_land"] else 0.0 for r in recs])), 2),
        "hourly_net_profit_yuan": round(float(np.mean([r["hourly_net_profit_yuan"] for r in recs])), 2),
        "hourly_net_profit_std": round(float(np.std([r["hourly_net_profit_yuan"] for r in recs])), 2),
        "ton_per_hour": round(float(np.mean([r["ton_per_hour"] for r in recs])), 3),
        "end_soc_pct": round(float(np.mean([r["end_soc_pct"] for r in recs])), 2),
        "tail_lap_shed_pct": round(100.0 * float(np.mean([1.0 if r["tail_lap_shed"] else 0.0 for r in recs])), 2),
        "mean_laps": round(float(np.mean([r["n_laps_completed"] for r in recs])), 2),
        "mean_payload_ratio_pct": round(100.0 * float(np.mean([r["mean_payload_ratio"] for r in recs])), 2),
        "mean_speed_mult": round(float(np.mean([r["mean_speed_mult"] for r in recs])), 3),
    }


def main() -> None:
    t0 = time.time()
    _, val_sites = load_20sites_split()
    val_ids = [s["site_id"] for s in val_sites]
    policies = build_all_policies()

    episodes: List[Dict[str, Any]] = []
    for pol in policies:
        pname = pol.name
        for af in AIRFRAMES:
            for sid in val_ids:
                for sd in SEEDS:
                    res = run_policy_reduced_unified(
                        policy=pol,
                        airframe=af,
                        site_id=sid,
                        max_laps=10,
                        wind_ms=3.5,
                        dwell_randomize=True,
                        seed=sd,
                    )
                    episodes.append({
                        "policy": pname,
                        "airframe": af,
                        "is_ood_airframe": af != "T100",
                        "site_id": sid,
                        "seed": sd,
                        "safety_passed": bool(res["safety_passed"]),
                        "low_soc_forced_land": bool(res["low_soc_forced_land"]),
                        "hourly_net_profit_yuan": float(res["hourly_net_profit_yuan"]),
                        "cum_profit_yuan": float(res["cum_profit_yuan"]),
                        "ton_per_hour": float(res["ton_per_hour"]),
                        "end_soc_pct": float(res["end_soc_pct"]),
                        "tail_lap_shed": bool(res["tail_lap_shed"]),
                        "n_laps_completed": int(res["n_laps_completed"]),
                        "mean_payload_ratio": float(res["mean_payload_ratio"]),
                        "early_payload_ratio": float(res["early_payload_ratio"]),
                        "tail_payload_ratio": float(res["tail_payload_ratio"]),
                        "mean_speed_mult": float(res["mean_speed_mult"]),
                    })

    by_policy_all: Dict[str, Any] = {}
    by_policy_ood: Dict[str, Any] = {}
    by_policy_airframe: Dict[str, Dict[str, Any]] = {}
    for pol in policies:
        pn = pol.name
        sub = [e for e in episodes if e["policy"] == pn]
        by_policy_all[pn] = agg_records(sub)
        by_policy_ood[pn] = agg_records([e for e in sub if e["is_ood_airframe"]])
        by_policy_airframe[pn] = {
            af: agg_records([e for e in sub if e["airframe"] == af])
            for af in AIRFRAMES
        }

    ours_pol = policies[-1]
    report = {
        "eval_name": "Eval1_Reduced_OOD_Matrix",
        "val_sites": val_ids,
        "airframes": AIRFRAMES,
        "ood_airframes": OOD_AIRFRAMES,
        "seeds": SEEDS,
        "wind_ms": 3.5,
        "max_laps": 10,
        "dwell_calibration": "empirical_f10_7",
        "dwell_randomize": True,
        "wall_s": round(time.time() - t0, 2),
        "ours_guardrail_stats": {
            "overrides": int(getattr(ours_pol, "_guardrail_overrides", 0)),
            "sheds": int(getattr(ours_pol, "_guardrail_sheds", 0)),
        },
        "summary_all_5af": by_policy_all,
        "summary_ood_4af": by_policy_ood,
        "summary_by_airframe": by_policy_airframe,
        "episodes": episodes,
    }
    out_path = EXP_DIR / "eval1_reduced_ood.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    print("\n=== EVAL 1: REDUCED OOD (ALL 5 AIRFRAMES x 4 UNSEEN MOUNTAINS x 3 SEEDS) ===", flush=True)
    hdr = f"{'Policy':36s} | {'Safe%':6s} | {'LowSOC%':7s} | {'RMB/h':8s} | {'t/h':5s} | {'EndSOC':6s} | {'Shed%':6s} | {'Laps':4s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for pn, s in by_policy_all.items():
        print(
            f"{pn:36s} | {s['safety_pass_pct']:6.1f} | {s['low_soc_forced_land_pct']:7.1f} | "
            f"{s['hourly_net_profit_yuan']:8.1f} | {s['ton_per_hour']:5.2f} | {s['end_soc_pct']:6.1f} | "
            f"{s['tail_lap_shed_pct']:6.1f} | {s['mean_laps']:4.2f}",
            flush=True,
        )

    print("\n=== PER-AIRFRAME BREAKDOWN (Safety% / RMB/h) ===", flush=True)
    for pn in by_policy_airframe:
        cols = [
            f"{af}:{by_policy_airframe[pn][af]['safety_pass_pct']:5.1f}%/{by_policy_airframe[pn][af]['hourly_net_profit_yuan']:6.1f}"
            for af in AIRFRAMES
        ]
        print(f"{pn:36s} | " + " | ".join(cols), flush=True)
    print(f"EVAL1_DONE wall={report['wall_s']}s guardrail={report['ours_guardrail_stats']}", flush=True)


if __name__ == "__main__":
    main()
