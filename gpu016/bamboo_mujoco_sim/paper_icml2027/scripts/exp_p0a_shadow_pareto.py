#!/usr/bin/env python3
"""P0-A: Risk-Throughput Pareto Frontier on 2,500 Held-Out Real Multi-Lap Flights.

Compares on the exact same zero-leakage 2,500-flight (9,028-lap) cohort:
  1. Static Raw SOC Threshold (B in [20..65]%)
  2. Ex-Ante Physics + Fixed Margin (M in [10..38]%)
  3. RAPTOR-Adapted Physics + Fixed Margin (M in [10..38]%)
  4. Ours: NeuroBEM Heteroscedastic Conformal Quantile/CVaR + RAPTOR (k_mult sweep + exact FlightAdvisor)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

DEPLOY_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/deploy_real_flight")
OUT_JSON = Path("/data/bamboo_mujoco_sim/paper_icml2027/results/p0a_shadow_pareto.json")
sys.path.insert(0, str(DEPLOY_DIR))

from flight_advisor import (
    FlightAdvisor,
    OnlineCalibrator,
    predict_lap_physics,
    resolve_airframe_spec,
)
from run_shadow_replay import AIRFRAME_ORDER, PARQUET_PATH, select_stratified_flights


def precompute_flight_streams() -> List[Dict[str, Any]]:
    df = pd.read_parquet(PARQUET_PATH)
    sub = select_stratified_flights(df)
    advisor = FlightAdvisor(model_dir=DEPLOY_DIR)
    nb = advisor.conformal.nb_cal
    assert nb is not None, "Expected NeuroBEM conformal params"

    streams: List[Dict[str, Any]] = []
    for af in AIRFRAME_ORDER:
        g_af = sub[sub["drone_type"] == af]
        if len(g_af) == 0:
            continue
        spec = resolve_airframe_spec(af)
        for rid, g_fl in g_af.groupby("rid", sort=False):
            cal = OnlineCalibrator()
            rows = list(g_fl.itertuples(index=False))
            laps_info = []
            for k, r in enumerate(rows):
                d_m = float(r.d_m)
                dh_m = float(r.dh_m)
                slope_deg = min(45.0, math.degrees(math.atan2(abs(dh_m), max(d_m, 1.0))))
                q_kg = float(r.loaded_kg)
                soc0 = float(r.soc_start_lap)
                soc1 = float(r.soc_end_lap)
                actual_dsoc = float(r.soc_drop_pp)
                actual_time_s = float(r.lap_time_s)
                is_int = bool(r.is_interior_lap)

                ex = predict_lap_physics(
                    spec=spec, d_m=d_m, dh_m=dh_m, payload_kg=q_kg,
                    soc_start_pct=soc0, slope_deg=slope_deg,
                    alpha_power=1.0, delta_dwell_s=0.0,
                )
                if cal.is_calibrated:
                    ad = predict_lap_physics(
                        spec=spec, d_m=d_m, dh_m=dh_m, payload_kg=q_kg,
                        soc_start_pct=soc0, slope_deg=slope_deg,
                        alpha_power=getattr(cal, 'alpha_power', 1.0),
                        delta_dwell_s=getattr(cal, 'delta_dwell_s', 0.0),
                    )
                    pred_ad_dsoc = ad["dsoc_pp"] * getattr(cal, 'inv_soh', 1.0)
                    pred_ad_time = ad["lap_time_s"]
                else:
                    pred_ad_dsoc = ex["dsoc_pp"]
                    pred_ad_time = ex["lap_time_s"]

                # Compute heteroscedastic NeuroBEM sigma_eff
                d3d = math.hypot(max(d_m, 1.0), dh_m)
                slope_sin = dh_m / max(d3d, 1.0)
                dh_ratio = min(3.0, abs(dh_m) / max(d_m, 1.0))
                v_ratio = min(2.0, max(0.0, (2.0 * d3d / max(pred_ad_time, 1.0)) / max(spec.v_cruise, 1.0)))
                is_first = 1.0 if k == 0 else 0.0
                z_vec = np.array([math.log(max(pred_ad_dsoc, 1.0)), slope_sin, dh_ratio, v_ratio, is_first], dtype=np.float64)
                z_norm = np.clip((z_vec - nb["z_mu"]) / nb["z_sd"], -6.0, 6.0)
                log_s = float(np.clip(float(np.dot(z_norm, nb["w"])) + nb["b"], nb["log_min"], nb["log_max"]))
                sigma_hat = math.exp(log_s)
                sig_eff = sigma_hat * (0.755 if cal.is_calibrated else 1.0)

                laps_info.append({
                    "k": k,
                    "q_kg": q_kg,
                    "soc0": soc0,
                    "soc1": soc1,
                    "actual_dsoc": actual_dsoc,
                    "pred_ex_dsoc": float(ex["dsoc_pp"]),
                    "pred_ad_dsoc": float(pred_ad_dsoc),
                    "sig_eff": float(sig_eff),
                    "calibrated": bool(cal.is_calibrated),
                })

                # Causal update after observing lap k
                cal.update(
                    spec=spec, d_m=d_m, dh_m=dh_m, payload_kg=q_kg,
                    soc_start_pct=soc0, actual_dsoc_pp=actual_dsoc,
                    actual_time_s=actual_time_s, slope_deg=slope_deg,
                    is_first_lap_staging=(k == 0 and not is_int),
                )

            streams.append({
                "airframe": af,
                "rid": str(rid),
                "laps": laps_info,
                "human_min_soc": min(x["soc1"] for x in laps_info),
                "human_end_soc": laps_info[-1]["soc1"],
                "human_total_kg": sum(x["q_kg"] for x in laps_info),
                "human_laps": len(laps_info),
            })
    return streams, {k: float(nb[k]) for k in ("q90", "q95", "q99", "cvar90", "cvar95", "cvar99") if k in nb}


def eval_rule(streams: List[Dict[str, Any]], rule_fn) -> Dict[str, Any]:
    n = len(streams)
    lt15 = 0
    lt12 = 0
    gt40 = 0
    tot_kg = 0.0
    tot_laps = 0
    per_af: Dict[str, Dict[str, float]] = {}

    for st in streams:
        af = st["airframe"]
        if af not in per_af:
            per_af[af] = {"n": 0, "lt15": 0, "lt12": 0, "gt40": 0, "kg": 0.0, "laps": 0}
        per_af[af]["n"] += 1

        end_soc = st["laps"][0]["soc0"]
        min_soc = 100.0
        laps_done = 0
        kg_done = 0.0
        for lp in st["laps"]:
            # Always allow lap 0 if it is safe? No, evaluate stopping rule at every lap (except enforce lap 0 launch for static/margin rules? Wait: let's match FlightAdvisor where even lap 0 can stop if soc0 too low, OR compare both!)
            if rule_fn(lp):
                laps_done += 1
                kg_done += lp["q_kg"]
                end_soc = lp["soc1"]
                min_soc = min(min_soc, lp["soc1"])
            else:
                break
        if min_soc < 15.0:
            lt15 += 1
            per_af[af]["lt15"] += 1
        if min_soc < 12.0:
            lt12 += 1
            per_af[af]["lt12"] += 1
        if end_soc > 40.0:
            gt40 += 1
            per_af[af]["gt40"] += 1
        tot_kg += kg_done
        tot_laps += laps_done
        per_af[af]["kg"] += kg_done
        per_af[af]["laps"] += laps_done

    return {
        "n_flights": n,
        "lt15_pct": round(100.0 * lt15 / n, 3),
        "lt12_pct": round(100.0 * lt12 / n, 3),
        "gt40_pct": round(100.0 * gt40 / n, 3),
        "mean_kg_per_sortie": round(tot_kg / n, 2),
        "mean_laps_per_sortie": round(tot_laps / n, 3),
        "per_af": {
            af: {
                "n": int(v["n"]),
                "lt15_pct": round(100.0 * v["lt15"] / v["n"], 3),
                "gt40_pct": round(100.0 * v["gt40"] / v["n"], 3),
                "mean_kg": round(v["kg"] / v["n"], 2),
            }
            for af, v in per_af.items()
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    streams, nb_quants = precompute_flight_streams()
    print(f"Precomputed {len(streams)} flights in {time.perf_counter()-t0:.2f}s. Conformal params: {nb_quants}")

    human = {
        "label": "Human Pilots (Actual)",
        "lt15_pct": round(100.0 * sum(1 for s in streams if s["human_min_soc"] < 15.0) / len(streams), 3),
        "lt12_pct": round(100.0 * sum(1 for s in streams if s["human_min_soc"] < 12.0) / len(streams), 3),
        "gt40_pct": round(100.0 * sum(1 for s in streams if s["human_end_soc"] > 40.0) / len(streams), 3),
        "mean_kg_per_sortie": round(sum(s["human_total_kg"] for s in streams) / len(streams), 2),
        "mean_laps_per_sortie": round(sum(s["human_laps"] for s in streams) / len(streams), 3),
    }

    # 1. Static Raw SOC threshold sweep
    static_soc = []
    for B in [25, 30, 35, 38, 40, 42, 45, 48, 50, 55, 60, 65]:
        res = eval_rule(streams, lambda lp, B=B: lp["soc0"] >= B)
        res["param"] = B
        static_soc.append(res)

    # 2. Ex-Ante Physics + Fixed Reserve Margin sweep
    exante_margin = []
    for M in [15, 17, 19, 21, 23, 25, 27, 30, 33, 36, 40]:
        res = eval_rule(streams, lambda lp, M=M: (lp["soc0"] - lp["pred_ex_dsoc"]) >= M)
        res["param"] = M
        exante_margin.append(res)

    # 3. RAPTOR Online-Adapted Physics + Fixed Reserve Margin sweep
    raptor_margin = []
    for M in [15, 17, 19, 21, 23, 25, 27, 30, 33, 36]:
        res = eval_rule(streams, lambda lp, M=M: (lp["soc0"] - lp["pred_ad_dsoc"]) >= M)
        res["param"] = M
        raptor_margin.append(res)

    # 4. Ours: NeuroBEM Heteroscedastic Conformal + RAPTOR (floor 15% + multiplier c * sig_eff)
    # Using exact calibrated T100 conformal multipliers + sweep
    conformal_sweep = []
    for name, mult in [
        ("c=0.50", 0.50),
        ("c=1.00", 1.00),
        ("c=1.50", 1.50),
        ("Q90 (1.84)", nb_quants.get("q90", 1.836)),
        ("Q95 (2.61)", nb_quants.get("q95", 2.605)),
        ("CVaR90 (3.15)", nb_quants.get("cvar90", 3.145)),
        ("CVaR95 (4.13)", nb_quants.get("cvar95", 4.128)),
        ("Q99 (5.00)", nb_quants.get("q99", 4.995)),
        ("CVaR99 (7.06)", nb_quants.get("cvar99", 7.060)),
    ]:
        res = eval_rule(streams, lambda lp, m=mult: (lp["soc0"] - (lp["pred_ad_dsoc"] + m * lp["sig_eff"])) >= 15.0)
        res["label"] = name
        res["mult"] = round(float(mult), 3)
        conformal_sweep.append(res)

    # Also evaluate Q95/Q99/CVaR99 with 10% hard floor (to see full curve)
    conformal_floor10 = []
    for name, mult in [
        ("Q95@10%", nb_quants.get("q95", 2.605)),
        ("CVaR95@10%", nb_quants.get("cvar95", 4.128)),
        ("Q99@10%", nb_quants.get("q99", 4.995)),
        ("CVaR99@10%", nb_quants.get("cvar99", 7.060)),
    ]:
        res = eval_rule(streams, lambda lp, m=mult: (lp["soc0"] - (lp["pred_ad_dsoc"] + m * lp["sig_eff"])) >= 10.0)
        res["label"] = name
        res["mult"] = round(float(mult), 3)
        conformal_floor10.append(res)

    out = {
        "n_flights": len(streams),
        "n_laps": sum(len(s["laps"]) for s in streams),
        "nb_conformal_params": nb_quants,
        "human_actual": human,
        "static_raw_soc": static_soc,
        "exante_physics_margin": exante_margin,
        "raptor_physics_margin": raptor_margin,
        "neurobem_conformal_raptor_floor15": conformal_sweep,
        "neurobem_conformal_raptor_floor10": conformal_floor10,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== PARETO SUMMARY (2,500 Held-Out Real Flights) ===")
    print(f"Human Actual: <15%={human['lt15_pct']}%, <12%={human['lt12_pct']}%, >40%={human['gt40_pct']}%, kg={human['mean_kg_per_sortie']}, laps={human['mean_laps_per_sortie']}")
    print("\n-- Static Raw SOC --")
    for r in static_soc:
        print(f"  B>={r['param']:2d}% | <15%={r['lt15_pct']:5.2f}% | <12%={r['lt12_pct']:5.2f}% | >40%={r['gt40_pct']:5.2f}% | kg={r['mean_kg_per_sortie']:6.1f} | laps={r['mean_laps_per_sortie']:.2f}")
    print("\n-- Ex-Ante Physics + Fixed Margin --")
    for r in exante_margin:
        print(f"  M>={r['param']:2d}% | <15%={r['lt15_pct']:5.2f}% | <12%={r['lt12_pct']:5.2f}% | >40%={r['gt40_pct']:5.2f}% | kg={r['mean_kg_per_sortie']:6.1f} | laps={r['mean_laps_per_sortie']:.2f}")
    print("\n-- RAPTOR Physics + Fixed Margin --")
    for r in raptor_margin:
        print(f"  M>={r['param']:2d}% | <15%={r['lt15_pct']:5.2f}% | <12%={r['lt12_pct']:5.2f}% | >40%={r['gt40_pct']:5.2f}% | kg={r['mean_kg_per_sortie']:6.1f} | laps={r['mean_laps_per_sortie']:.2f}")
    print("\n-- Ours: NeuroBEM Conformal + RAPTOR (floor=15%) --")
    for r in conformal_sweep:
        print(f"  {r['label']:14s} | <15%={r['lt15_pct']:5.2f}% | <12%={r['lt12_pct']:5.2f}% | >40%={r['gt40_pct']:5.2f}% | kg={r['mean_kg_per_sortie']:6.1f} | laps={r['mean_laps_per_sortie']:.2f}")
    print("\n-- Ours: NeuroBEM Conformal + RAPTOR (floor=10%) --")
    for r in conformal_floor10:
        print(f"  {r['label']:14s} | <15%={r['lt15_pct']:5.2f}% | <12%={r['lt12_pct']:5.2f}% | >40%={r['gt40_pct']:5.2f}% | kg={r['mean_kg_per_sortie']:6.1f} | laps={r['mean_laps_per_sortie']:.2f}")


if __name__ == "__main__":
    main()
