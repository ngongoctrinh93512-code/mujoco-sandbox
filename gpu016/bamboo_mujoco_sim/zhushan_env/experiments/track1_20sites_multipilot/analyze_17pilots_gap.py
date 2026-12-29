"""17-Pilot 10 Hz Real Trajectory Efficiency Gap & Risk Analysis (2,344 sorties)."""
from __future__ import annotations

import json
import pathlib
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

PARQUET_PATH = pathlib.Path("/data/zh_dji_121_17pilots/decoded_10hz/zhushan_121_17pilots_index.parquet")
OUT_PATH = pathlib.Path(
    "/data/bamboo_mujoco_sim/zhushan_env/experiments/track1_20sites_multipilot/pilot17_efficiency_gap.json"
)

# Rated sling payload capacities (kg) consistent with V5_AIRFRAMES
CAP_KG_BY_DRONE = {
    "T100S": 93.4,
    "T100": 83.4,
    "T70": 65.0,
    "T70P": 65.0,
}

# Frozen V5.0 structural economics
REV_YUAN_PER_TON = 164.48169275842278
W_TIME_YUAN_H = 40.005397789686
C_ELEC_YUAN_KWH = 0.7936234346310782
C_SWAP_YUAN = 18.66
TAU_SWAP_S = 90.0
NOMINAL_KWH_BY_DRONE = {
    "T100S": 2.1525,
    "T100": 2.1525,
    "T70": 1.5400,
    "T70P": 1.5400,
}


def compute_subset_metrics(sub: pd.DataFrame) -> Dict[str, Any]:
    n = int(len(sub))
    if n == 0:
        return {"n_sorties": 0}
    end_soc = sub["end_soc"].to_numpy(dtype=float)
    start_soc = sub["start_soc"].to_numpy(dtype=float)
    q_lap = sub["payload_per_lap_kg"].to_numpy(dtype=float)
    util = sub["cap_util_ratio"].to_numpy(dtype=float)
    laps = sub["delivery_work_lap"].to_numpy(dtype=float)
    soc_per_lap = sub["soc_per_lap"].to_numpy(dtype=float)
    dur_s = sub["duration_s"].to_numpy(dtype=float)
    total_kg = sub["total_kg"].to_numpy(dtype=float)
    vxy = sub["max_vxy_ms"].to_numpy(dtype=float)
    dist_m = sub["max_horizon_distance_m"].to_numpy(dtype=float)

    excess_soc_above_16_5 = np.maximum(0.0, end_soc - 16.5)
    # Tail-taper lap (~0.75x normal lap SoC) physically fits above 15.0% landing floor
    tail_lap_feasible = (end_soc - 15.0) >= (0.75 * np.maximum(soc_per_lap, 8.0))
    full_lap_feasible = (end_soc - 15.0) >= np.maximum(soc_per_lap, 8.0)

    # Empirical sortie economics (V5 formula)
    dsoc_used = np.maximum(0.0, start_soc - end_soc)
    nom_kwh = sub["nominal_kwh"].to_numpy(dtype=float)
    e_kwh = nom_kwh * (dsoc_used / 100.0) * 0.90
    rev = REV_YUAN_PER_TON * (total_kg / 1000.0)
    t_tot_s = dur_s + TAU_SWAP_S
    cost = W_TIME_YUAN_H * (t_tot_s / 3600.0) + C_ELEC_YUAN_KWH * e_kwh + C_SWAP_YUAN
    net_profit = rev - cost
    pph = net_profit / (t_tot_s / 3600.0)
    kg_per_h = total_kg / (t_tot_s / 3600.0)

    cap_kg = sub["cap_kg"].to_numpy(dtype=float)
    extra_kg_from_soc = np.where(tail_lap_feasible, 0.72 * cap_kg, 0.0)
    extra_kg_from_load = np.maximum(0.0, 0.92 * cap_kg - q_lap) * laps
    soc_recovery_uplift_pct = 100.0 * float(np.sum(extra_kg_from_soc) / max(np.sum(total_kg), 1.0))
    load_fill_gap_pct = 100.0 * float(np.mean(np.maximum(0.0, 0.92 - util) / np.maximum(util, 0.1)))
    est_potential_throughput_gap_pct = round(
        float(soc_recovery_uplift_pct + 0.50 * float(np.sum(extra_kg_from_load) / max(np.sum(total_kg), 1.0)) * 100.0),
        1,
    )

    return {
        "n_sorties": n,
        "end_soc_mean": round(float(np.mean(end_soc)), 2),
        "end_soc_median": round(float(np.median(end_soc)), 2),
        "end_soc_p25": round(float(np.percentile(end_soc, 25)), 2),
        "end_soc_p75": round(float(np.percentile(end_soc, 75)), 2),
        "waste_end_soc_ge25_pct": round(100.0 * float(np.mean(end_soc >= 25.0)), 2),
        "waste_end_soc_ge30_pct": round(100.0 * float(np.mean(end_soc >= 30.0)), 2),
        "sweetspot_15_to_25_pct": round(100.0 * float(np.mean((end_soc >= 15.0) & (end_soc < 25.0))), 2),
        "risk_end_soc_lt15_pct": round(100.0 * float(np.mean(end_soc < 15.0)), 2),
        "severe_risk_lt10_pct": round(100.0 * float(np.mean(end_soc < 10.0)), 2),
        "mean_excess_soc_above_16_5_pp": round(float(np.mean(excess_soc_above_16_5)), 2),
        "tail_lap_feasible_pct": round(100.0 * float(np.mean(tail_lap_feasible)), 2),
        "full_lap_feasible_pct": round(100.0 * float(np.mean(full_lap_feasible)), 2),
        "payload_per_lap_kg_mean": round(float(np.mean(q_lap)), 2),
        "payload_per_lap_kg_std": round(float(np.std(q_lap)), 2),
        "payload_per_lap_kg_p25": round(float(np.percentile(q_lap, 25)), 2),
        "payload_per_lap_kg_median": round(float(np.percentile(q_lap, 50)), 2),
        "payload_per_lap_kg_p75": round(float(np.percentile(q_lap, 75)), 2),
        "payload_per_lap_kg_p90": round(float(np.percentile(q_lap, 90)), 2),
        "cap_util_mean_pct": round(100.0 * float(np.mean(util)), 2),
        "cap_util_median_pct": round(100.0 * float(np.median(util)), 2),
        "laps_mean": round(float(np.mean(laps)), 2),
        "soc_per_lap_mean": round(float(np.mean(soc_per_lap)), 2),
        "duration_s_mean": round(float(np.mean(dur_s)), 1),
        "max_vxy_ms_median": round(float(np.median(vxy)), 2),
        "max_horizon_dist_m_median": round(float(np.median(dist_m)), 1),
        "emp_kg_per_hour_mean": round(float(np.mean(kg_per_h)), 1),
        "emp_est_profit_per_hour_yuan": round(float(np.mean(pph)), 2),
        "emp_est_net_profit_per_bat_yuan": round(float(np.mean(net_profit)), 2),
        "soc_recovery_extra_kg_gap_pct": round(soc_recovery_uplift_pct, 2),
        "load_underfill_vs_92pct_gap_pct": round(load_fill_gap_pct, 2),
        "est_combined_efficiency_gap_pct": est_potential_throughput_gap_pct,
    }


def main():
    df = pd.read_parquet(PARQUET_PATH)
    n_raw = int(len(df))
    n_pilots = int(df["pilot_hash"].nunique())

    # delivery_net_weight_kg is encoded in grams in DJI raw export (median ~69,446 g/lap = 69.45 kg/lap)
    df["total_kg"] = df["delivery_net_weight_kg"] / 1000.0
    df["cap_kg"] = df["drone_type"].map(CAP_KG_BY_DRONE).fillna(93.4)
    df["nominal_kwh"] = df["drone_type"].map(NOMINAL_KWH_BY_DRONE).fillna(2.1525)

    df_soc = df[df["end_soc"].notna() & df["start_soc"].notna()].copy()

    valid = df[
        (df["delivery_work_lap"] >= 1)
        & (df["delivery_net_weight_kg"] > 0)
        & df["end_soc"].notna()
        & df["start_soc"].notna()
        & (df["start_soc"] >= 85.0)
        & (df["start_soc"] > df["end_soc"])
    ].copy()
    valid["payload_per_lap_kg"] = valid["total_kg"] / valid["delivery_work_lap"]
    valid["cap_util_ratio"] = valid["payload_per_lap_kg"] / valid["cap_kg"]
    valid["soc_per_lap"] = (valid["start_soc"] - valid["end_soc"]) / valid["delivery_work_lap"]

    valid_all_start = df[
        (df["delivery_work_lap"] >= 1)
        & (df["delivery_net_weight_kg"] > 0)
        & df["end_soc"].notna()
        & df["start_soc"].notna()
    ].copy()
    valid_all_start["payload_per_lap_kg"] = valid_all_start["total_kg"] / valid_all_start["delivery_work_lap"]
    valid_all_start["cap_util_ratio"] = valid_all_start["payload_per_lap_kg"] / valid_all_start["cap_kg"]
    valid_all_start["soc_per_lap"] = np.maximum(0.0, valid_all_start["start_soc"] - valid_all_start["end_soc"]) / valid_all_start["delivery_work_lap"]

    overall_full_bat = compute_subset_metrics(valid)
    overall_all_delivery = compute_subset_metrics(valid_all_start)

    by_drone = {}
    for dt, grp in valid.groupby("drone_type"):
        by_drone[str(dt)] = compute_subset_metrics(grp)

    pilot_rows: List[Dict[str, Any]] = []
    for ph, grp_raw in df.groupby("pilot_hash"):
        grp_val = valid[valid["pilot_hash"] == ph]
        m = compute_subset_metrics(grp_val)
        drones_counts = {str(k): int(v) for k, v in grp_raw["drone_type"].value_counts().items()}
        dom_drone = str(grp_raw["drone_type"].value_counts().index[0])

        waste_rate = m.get("waste_end_soc_ge25_pct", 0.0)
        risk_rate = m.get("risk_end_soc_lt15_pct", 0.0)
        if risk_rate >= 20.0:
            archetype = "aggressive_low_soc_risk"
            archetype_cn = "激进低电风险型(低电<15%违约率高)"
        elif waste_rate >= 55.0:
            archetype = "conservative_high_waste"
            archetype_cn = "保守高余电浪费型(>=25%占比高)"
        else:
            archetype = "balanced_moderate"
            archetype_cn = "均衡作业型"

        pilot_rows.append({
            "pilot_hash": str(ph),
            "n_raw_sorties": int(len(grp_raw)),
            "n_with_soc": int(grp_raw["end_soc"].notna().sum()),
            "n_valid_full_bat_delivery": int(len(grp_val)),
            "dominant_drone": dom_drone,
            "drone_mix": drones_counts,
            "archetype": archetype,
            "archetype_cn": archetype_cn,
            **m,
        })

    pilot_rows.sort(key=lambda x: -x.get("waste_end_soc_ge25_pct", 0.0))

    cohort_summary = {}
    for arch in ["conservative_high_waste", "balanced_moderate", "aggressive_low_soc_risk"]:
        p_ids = [r["pilot_hash"] for r in pilot_rows if r["archetype"] == arch]
        sub = valid[valid["pilot_hash"].isin(p_ids)]
        cohort_summary[arch] = {
            "n_pilots": len(p_ids),
            "pilot_hashes": p_ids,
            **compute_subset_metrics(sub),
        }

    p_wastes = [r["waste_end_soc_ge25_pct"] for r in pilot_rows]
    p_risks = [r["risk_end_soc_lt15_pct"] for r in pilot_rows]
    p_utils = [r["cap_util_mean_pct"] for r in pilot_rows]
    p_gaps = [r["est_combined_efficiency_gap_pct"] for r in pilot_rows]

    out = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_parquet": str(PARQUET_PATH),
        "unit_note": "delivery_net_weight_kg in raw parquet is stored in grams (verified: positive per-lap range 22,540-117,665 g = 22.5-117.7 kg); divided by 1000.0 for kg.",
        "dataset_coverage": {
            "n_raw_sorties": n_raw,
            "n_pilots": n_pilots,
            "n_with_soc_telemetry": int(len(df_soc)),
            "n_valid_delivery_with_soc": int(len(valid_all_start)),
            "n_valid_full_battery_delivery": int(len(valid)),
            "filter_primary": "delivery_work_lap>=1 & delivery_net_weight_kg>0 & start_soc>=85 & end_soc.notna() & start_soc>end_soc",
        },
        "overall_full_battery_delivery": overall_full_bat,
        "overall_all_delivery_with_soc": overall_all_delivery,
        "by_drone_type": by_drone,
        "cohort_summary": cohort_summary,
        "inter_pilot_spread": {
            "waste_ge25_pct_min_max": [round(min(p_wastes), 2), round(max(p_wastes), 2)],
            "risk_lt15_pct_min_max": [round(min(p_risks), 2), round(max(p_risks), 2)],
            "cap_util_pct_min_max": [round(min(p_utils), 2), round(max(p_utils), 2)],
            "est_efficiency_gap_pct_min_max": [round(min(p_gaps), 2), round(max(p_gaps), 2)],
            "mean_pilot_waste_ge25_pct": round(float(np.mean(p_wastes)), 2),
            "mean_pilot_risk_lt15_pct": round(float(np.mean(p_risks)), 2),
            "mean_pilot_est_gap_pct": round(float(np.mean(p_gaps)), 2),
        },
        "per_pilot": pilot_rows,
    }

    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVED {OUT_PATH}")
    print("\n=== OVERALL 17-PILOT FULL-BATTERY DELIVERY (N={}) ===".format(overall_full_bat["n_sorties"]))
    for k in [
        "end_soc_mean", "end_soc_median", "waste_end_soc_ge25_pct", "waste_end_soc_ge30_pct",
        "sweetspot_15_to_25_pct", "risk_end_soc_lt15_pct", "severe_risk_lt10_pct",
        "tail_lap_feasible_pct", "full_lap_feasible_pct",
        "payload_per_lap_kg_mean", "payload_per_lap_kg_median", "cap_util_mean_pct",
        "soc_recovery_extra_kg_gap_pct", "load_underfill_vs_92pct_gap_pct", "est_combined_efficiency_gap_pct",
    ]:
        print(f"  {k:34s}: {overall_full_bat[k]}")

    print("\n=== COHORT SUMMARY ===")
    for arch, c in cohort_summary.items():
        print(
            f"  {arch:24s} | pilots={c['n_pilots']:2d} | N={c['n_sorties']:4d} | endSoC={c['end_soc_mean']:5.1f}% | "
            f"waste>=25%:{c['waste_end_soc_ge25_pct']:5.1f}% | risk<15%:{c['risk_end_soc_lt15_pct']:5.1f}% | "
            f"q_lap={c['payload_per_lap_kg_mean']:5.1f}kg ({c['cap_util_mean_pct']:4.1f}%) | "
            f"tailLapFeas={c['tail_lap_feasible_pct']:4.1f}% | gap={c['est_combined_efficiency_gap_pct']:4.1f}%"
        )

    print("\n=== PER-PILOT TABLE ===")
    for r in pilot_rows:
        print(
            f"  {r['pilot_hash']} ({r['dominant_drone']:5s}, N={r['n_valid_full_bat_delivery']:3d}) | "
            f"endSoC={r['end_soc_mean']:5.1f}% | waste>=25%:{r['waste_end_soc_ge25_pct']:5.1f}% | "
            f"risk<15%:{r['risk_end_soc_lt15_pct']:5.1f}% | q={r['payload_per_lap_kg_mean']:5.1f}kg({r['cap_util_mean_pct']:4.1f}%) | "
            f"tailFeas={r['tail_lap_feasible_pct']:4.1f}% | gap={r['est_combined_efficiency_gap_pct']:4.1f}% | {r['archetype']}"
        )


if __name__ == "__main__":
    main()
