#!/usr/bin/env python3
"""
Real-World Chronological Shadow-Mode Telemetry Replay Validator
===============================================================
Replays a stratified held-out sample of 2,500 real multi-lap flights from
`clean_laps_all_airframes.parquet` (166,641 real 10 Hz laps / 41,812 flights
across T100, T100S, T70, T70P, DJI FlyCart 200) in strict chronological
lap-by-lap shadow mode:

    Lap 1 (Ex-Ante) -> RAPTOR Online Adapt -> Lap 2 -> Adapt -> Lap 3 -> ...

Strict Zero-Leakage Protocol:
  - Conformal CVaR-99 quantiles in `flight_advisor.py` were calibrated ONLY on
    a 50% calibration split of T100 flights (seed=2027).
  - All 2,500 replayed flights are strictly held-out (excluding T100 calibration
    flights; zero target-airframe labels were ever touched during fitting).
  - Stratified sample: all 136 T70 + all 36 T70P + all 838 FC200 + 745 held-out
    T100 + 745 T100S = 2,500 real multi-lap flights.

Outputs (saved in deploy_real_flight/):
  - shadow_replay_report.json
  - shadow_replay_summary.md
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

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from flight_advisor import (
    FlightAdvisor,
    OnlineCalibrator,
    predict_lap_physics,
    resolve_airframe_spec,
    soc_drop_lipo,
    soc_drop_to_wh,
)

PARQUET_PATH = Path(
    "/data/bamboo_mujoco_sim/zhushan_env/experiments/icml2027_benchmark/"
    "exp1_cross_machine_exante/clean_laps_all_airframes.parquet"
)
REPORT_JSON = SCRIPT_DIR / "shadow_replay_report.json"
SUMMARY_MD = SCRIPT_DIR / "shadow_replay_summary.md"

AIRFRAME_ORDER = ["T100", "T100S", "DJI FlyCart 200", "T70", "T70P"]
TARGET_TOTAL_FLIGHTS = 2500
SEED = 2027


def select_stratified_flights(df: pd.DataFrame) -> pd.DataFrame:
    """Select 2,500 strictly held-out multi-lap flights across all 5 airframes."""
    # Reconstruct exact T100 calibration split (seed=2027) so we exclude it completely
    t100_rids = np.array(sorted(df.loc[df["drone_type"] == "T100", "rid"].unique()))
    rng_cal = np.random.default_rng(2027)
    rng_cal.shuffle(t100_rids)
    t100_cal_set = set(t100_rids[: len(t100_rids) // 2])

    # Keep multi-lap flights (>= 2 laps) and exclude T100 calibration flights
    lap_counts = df.groupby("rid").size()
    multi_rids = set(lap_counts[lap_counts >= 2].index)
    df_multi = df[df["rid"].isin(multi_rids) & (~df["rid"].isin(t100_cal_set))].copy()

    rng = np.random.default_rng(SEED + 1)
    chosen_rids: List[str] = []

    # Take all available multi-lap flights for T70, T70P, DJI FlyCart 200
    small_afs = ["T70", "T70P", "DJI FlyCart 200"]
    for af in small_afs:
        af_rids = np.array(sorted(df_multi.loc[df_multi["drone_type"] == af, "rid"].unique()))
        chosen_rids.extend(af_rids.tolist())

    rem_budget = TARGET_TOTAL_FLIGHTS - len(chosen_rids)
    n_t100 = rem_budget // 2
    n_t100s = rem_budget - n_t100

    for af, quota in [("T100", n_t100), ("T100S", n_t100s)]:
        af_rids = np.array(sorted(df_multi.loc[df_multi["drone_type"] == af, "rid"].unique()))
        rng.shuffle(af_rids)
        take = min(quota, len(af_rids))
        chosen_rids.extend(af_rids[:take].tolist())

    sub = df_multi[df_multi["rid"].isin(set(chosen_rids))].sort_values(["drone_type", "rid", "lap_idx"]).reset_index(drop=True)
    return sub


def run_replay() -> Dict[str, Any]:
    t0 = time.perf_counter()
    df = pd.read_parquet(PARQUET_PATH)
    sub = select_stratified_flights(df)

    advisor = FlightAdvisor(model_dir=SCRIPT_DIR)
    model_prov = {
        "model_version": advisor.policy.model_version,
        "conformal_source": advisor.conformal.conformal_source,
        "is_v22_ensemble": advisor.policy.is_v22_ensemble,
        "is_neurobem_conformal": advisor.conformal.is_neurobem,
    }

    per_af_records: Dict[str, Dict[str, Any]] = {}
    all_flight_rows: List[Dict[str, Any]] = []
    all_lap_rows: List[Dict[str, Any]] = []

    for af in AIRFRAME_ORDER:
        g_af = sub[sub["drone_type"] == af]
        if len(g_af) == 0:
            continue
        spec = resolve_airframe_spec(af)

        af_flights = []
        af_laps = []

        for rid, g_fl in g_af.groupby("rid", sort=False):
            cal = OnlineCalibrator()
            rows = list(g_fl.itertuples(index=False))
            n_laps = len(rows)

            # Track flight-level shadow outcomes
            any_unflagged_lt15 = False
            any_unflagged_lt12 = False
            any_unflagged_ft_lt22 = False
            human_min_soc = 100.0
            human_last_soc = float(rows[-1].soc_end_lap)
            human_flight_soc_end = float(rows[-1].flight_soc_end)
            human_total_kg = float(sum(r.loaded_kg for r in rows))

            # Counterfactual Shadow Advisor flight execution (production mode, 15% RTH floor)
            adv_stopped = False
            adv_end_soc = float(rows[0].soc_start_lap)
            adv_laps_done = 0
            adv_total_kg = 0.0
            adv_shed_used = False
            flight_energy_ratios: List[float] = []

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
                human_min_soc = min(human_min_soc, soc1)

                # 1. Ex-Ante prediction (no calibration, for before-vs-after Lap-1 comparison)
                ex_phys = predict_lap_physics(
                    spec=spec, d_m=d_m, dh_m=dh_m, payload_kg=q_kg, soc_start_pct=soc0,
                    slope_deg=slope_deg, alpha_power=1.0, delta_dwell_s=0.0,
                )
                ex_ub = advisor.conformal.uncertainty_bounds(
                    pred_dsoc_pp=ex_phys["dsoc_pp"], calibrated=False, lap_idx=k,
                    d_m=d_m, dh_m=dh_m, lap_time_s=ex_phys["lap_time_s"], v_cruise_nom=spec.v_cruise,
                )

                # 2. Online-adapted prediction using ONLY laps 0..k-1 (zero future leakage!)
                card_fixed = advisor.advise(
                    airframe=af,
                    d_m=d_m,
                    dh_m=dh_m,
                    slope_deg=slope_deg,
                    soc_pct=soc0,
                    lap_idx=k,
                    wind_ms=0.0,
                    gust_ms=0.0,
                    rc_mode="direct_rc",
                    rc_blocked_m=0.0,
                    trial_mode="production",
                    calibrator=cal if cal.is_calibrated else None,
                    target_payload_kg=q_kg,
                )
                bf = card_fixed["battery_forecast"]
                pred_dsoc = float(bf["expected_dsoc_pp"])
                q99_dsoc = float(bf["q99_dsoc_pp"])
                cvar99_dsoc = float(bf["cvar99_dsoc_pp"])
                pred_time_s = float(bf["expected_lap_time_s"])

                # Flagged if Advisor warned RTH / SHED before takeoff of Lap k
                flagged_prod = (card_fixed["decision"] != "GO")

                # Also check field_trial conservative 22% floor
                card_ft = advisor.advise(
                    airframe=af, d_m=d_m, dh_m=dh_m, slope_deg=slope_deg,
                    soc_pct=soc0, lap_idx=k, wind_ms=0.0, gust_ms=0.0,
                    trial_mode="field_trial",
                    calibrator=cal if cal.is_calibrated else None,
                    target_payload_kg=q_kg,
                )
                flagged_ft = (card_ft["decision"] != "GO")

                # Unflagged low-SOC hazard check
                unflagged_lt15 = (soc1 < 15.0) and (not flagged_prod)
                unflagged_lt12 = (soc1 < 12.0) and (not flagged_prod)
                unflagged_ft_lt22 = (soc1 < 22.0) and (not flagged_ft)
                if unflagged_lt15:
                    any_unflagged_lt15 = True
                if unflagged_lt12:
                    any_unflagged_lt12 = True
                if unflagged_ft_lt22:
                    any_unflagged_ft_lt22 = True

                # Compute actual lap energy ratio vs uncalibrated physics for counterfactual shedding
                e_obs_wh = soc_drop_to_wh(soc0, soc1, spec.nominal_kwh)
                e_ratio_this_lap = float(np.clip(e_obs_wh / max(ex_phys["e_wh"], 15.0), 0.55, 1.85))
                flight_energy_ratios.append(e_ratio_this_lap)

                # Counterfactual Shadow Advisor execution on this lap
                if not adv_stopped:
                    if not flagged_prod:
                        # Advisor clears this lap as flown
                        adv_end_soc = soc1
                        adv_laps_done += 1
                        adv_total_kg += q_kg
                    else:
                        # Check if unconstrained advisor allows organic tail-lap payload shedding
                        card_flex = advisor.advise(
                            airframe=af, d_m=d_m, dh_m=dh_m, slope_deg=slope_deg,
                            soc_pct=soc0, lap_idx=k, wind_ms=0.0, gust_ms=0.0,
                            trial_mode="production",
                            calibrator=cal if cal.is_calibrated else None,
                            target_payload_kg=None,
                        )
                        if card_flex["action_code"] == "SHED_PAYLOAD":
                            q_shed = float(card_flex["recommendations"]["payload_kg"])
                            v_shed = float(card_flex["recommendations"]["v_cruise_ms"])
                            sm_shed = v_shed / max(spec.v_cruise, 2.0)
                            shed_phys = predict_lap_physics(
                                spec=spec, d_m=d_m, dh_m=dh_m, payload_kg=q_shed, soc_start_pct=soc0,
                                slope_deg=slope_deg, speed_mult=sm_shed, alpha_power=1.0, delta_dwell_s=0.0,
                            )
                            # Apply this exact lap's observed real residual multiplier to shed physics
                            e_shed_real = shed_phys["e_wh"] * e_ratio_this_lap
                            dsoc_shed_real = soc_drop_lipo(e_shed_real, soc0, spec.nominal_kwh)
                            adv_end_soc = max(0.0, soc0 - dsoc_shed_real)
                            adv_laps_done += 1
                            adv_total_kg += q_shed
                            adv_shed_used = True
                            adv_stopped = True
                        else:
                            # Advisor commands RTH before this risky lap!
                            adv_end_soc = soc0
                            adv_stopped = True

                lap_rec = {
                    "airframe": af,
                    "rid": str(rid),
                    "lap_idx": k,
                    "is_adapted": cal.is_calibrated,
                    "actual_dsoc": actual_dsoc,
                    "pred_dsoc": pred_dsoc,
                    "exante_dsoc": float(ex_phys["dsoc_pp"]),
                    "q99_dsoc": q99_dsoc,
                    "cvar99_dsoc": cvar99_dsoc,
                    "exante_q99_dsoc": float(ex_ub["q99_dsoc_pp"]),
                    "exante_cvar99_dsoc": float(ex_ub["cvar99_dsoc_pp"]),
                    "actual_time_s": actual_time_s,
                    "pred_time_s": pred_time_s,
                    "soc_end_lap": soc1,
                    "flagged_prod": flagged_prod,
                    "unflagged_lt15": unflagged_lt15,
                    "unflagged_lt12": unflagged_lt12,
                }
                af_laps.append(lap_rec)
                all_lap_rows.append(lap_rec)

                # Update online calibrator AFTER observing Lap k
                cal.update(
                    spec=spec,
                    d_m=d_m,
                    dh_m=dh_m,
                    payload_kg=q_kg,
                    soc_start_pct=soc0,
                    actual_dsoc_pp=actual_dsoc,
                    actual_time_s=actual_time_s,
                    slope_deg=slope_deg,
                    is_first_lap_staging=(k == 0 and not is_int),
                )

            # Check Upside Recovery on conservative human flights that landed with > 40% SOC!
            adv_unlocked_extra_lap = False
            if (not adv_stopped) and adv_end_soc > 40.0:
                med_d = float(np.median([r.d_m for r in rows]))
                med_dh = float(np.median([r.dh_m for r in rows]))
                med_q = float(np.median([r.loaded_kg for r in rows]))
                med_sl = min(45.0, math.degrees(math.atan2(abs(med_dh), max(med_d, 1.0))))
                # Keep checking if Advisor safely clears an extra lap (up to +2 laps)
                extra_loops = 0
                while adv_end_soc > 40.0 and extra_loops < 2:
                    card_ext = advisor.advise(
                        airframe=af, d_m=med_d, dh_m=med_dh, slope_deg=med_sl,
                        soc_pct=adv_end_soc, lap_idx=adv_laps_done,
                        wind_ms=0.0, gust_ms=0.0, trial_mode="production",
                        calibrator=cal, target_payload_kg=None, max_laps=max(8, adv_laps_done + 2),
                    )
                    if card_ext["decision"] in ("GO", "CAUTION"):
                        q_ext = float(card_ext["recommendations"]["payload_kg"])
                        v_ext = float(card_ext["recommendations"]["v_cruise_ms"])
                        sm_ext = v_ext / max(spec.v_cruise, 2.0)
                        ext_phys = predict_lap_physics(
                            spec=spec, d_m=med_d, dh_m=med_dh, payload_kg=q_ext, soc_start_pct=adv_end_soc,
                            slope_deg=med_sl, speed_mult=sm_ext, alpha_power=1.0, delta_dwell_s=0.0,
                        )
                        # Simulate real battery burn using this flight's empirical median energy ratio
                        flight_emp_ratio = float(np.median(flight_energy_ratios))
                        dsoc_ext_sim = soc_drop_lipo(ext_phys["e_wh"] * flight_emp_ratio, adv_end_soc, spec.nominal_kwh)
                        adv_end_soc = max(0.0, adv_end_soc - dsoc_ext_sim)
                        adv_laps_done += 1
                        adv_total_kg += q_ext
                        adv_unlocked_extra_lap = True
                        extra_loops += 1
                    else:
                        break

            fl_rec = {
                "airframe": af,
                "rid": str(rid),
                "n_laps_human": n_laps,
                "human_last_soc": human_last_soc,
                "human_min_soc": human_min_soc,
                "human_flight_soc_end": human_flight_soc_end,
                "human_low_soc_15": human_min_soc < 15.0,
                "human_low_soc_12": human_min_soc < 12.0,
                "human_underutil_40": human_last_soc > 40.0,
                "human_total_kg": human_total_kg,
                "unflagged_hazard_lt15": any_unflagged_lt15,
                "unflagged_hazard_lt12": any_unflagged_lt12,
                "unflagged_ft_hazard_lt22": any_unflagged_ft_lt22,
                "adv_laps_done": adv_laps_done,
                "adv_end_soc": round(adv_end_soc, 2),
                "adv_low_soc_15": adv_end_soc < 15.0,
                "adv_low_soc_12": adv_end_soc < 12.0,
                "adv_underutil_40": adv_end_soc > 40.0,
                "adv_total_kg": round(adv_total_kg, 1),
                "adv_shed_used": adv_shed_used,
                "adv_unlocked_extra_lap": adv_unlocked_extra_lap,
                "final_alpha_power": round(cal.alpha_power, 4),
                "final_delta_dwell_s": round(cal.delta_dwell_s, 2),
            }
            af_flights.append(fl_rec)
            all_flight_rows.append(fl_rec)

        per_af_records[af] = summarize_group(af_flights, af_laps)

    overall = summarize_group(all_flight_rows, all_lap_rows)
    elapsed_s = time.perf_counter() - t0

    report = {
        "metadata": {
            "validator": "run_shadow_replay.py — Real-World Chronological Shadow-Mode Telemetry Replay",
            "dataset": str(PARQUET_PATH),
            "zero_leakage_protocol": (
                "Conformal CVaR-99 quantiles calibrated ONLY on 50% T100 calibration split. "
                "All 2,500 replayed multi-lap flights are strictly held-out (zero overlap with calibration)."
            ),
            "model_provenance": model_prov,
            "total_flights_replayed": len(all_flight_rows),
            "total_laps_replayed": len(all_lap_rows),
            "elapsed_s": round(elapsed_s, 2),
        },
        "overall": overall,
        "by_airframe": per_af_records,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    SUMMARY_MD.write_text(render_markdown_summary(report), encoding="utf-8")
    return report


def summarize_group(flights: List[Dict[str, Any]], laps: List[Dict[str, Any]]) -> Dict[str, Any]:
    nf = max(1, len(flights))
    df_f = pd.DataFrame(flights)
    df_l = pd.DataFrame(laps)

    l_pre = df_l[~df_l["is_adapted"]]
    l_post = df_l[df_l["is_adapted"]]

    def _lap_metrics(sub: pd.DataFrame, use_exante: bool = False) -> Dict[str, float]:
        if len(sub) == 0:
            return {}
        pred_col = "exante_dsoc" if use_exante else "pred_dsoc"
        q99_col = "exante_q99_dsoc" if use_exante else "q99_dsoc"
        cv_col = "exante_cvar99_dsoc" if use_exante else "cvar99_dsoc"
        err = sub["actual_dsoc"] - sub[pred_col]
        return {
            "n_laps": int(len(sub)),
            "dsoc_mae_pp": round(float(np.mean(np.abs(err))), 3),
            "dsoc_rmse_pp": round(float(np.sqrt(np.mean(err ** 2))), 3),
            "q99_coverage_pct": round(float((sub["actual_dsoc"] <= sub[q99_col]).mean() * 100.0), 2),
            "cvar99_coverage_pct": round(float((sub["actual_dsoc"] <= sub[cv_col]).mean() * 100.0), 2),
            "mean_q99_margin_pp": round(float((sub[q99_col] - sub[pred_col]).mean()), 2),
            "mean_cvar99_margin_pp": round(float((sub[cv_col] - sub[pred_col]).mean()), 2),
        }

    human_lt15 = float(df_f["human_low_soc_15"].mean() * 100.0)
    human_lt12 = float(df_f["human_low_soc_12"].mean() * 100.0)
    human_gt40 = float(df_f["human_underutil_40"].mean() * 100.0)

    unflag_lt15 = float(df_f["unflagged_hazard_lt15"].mean() * 100.0)
    unflag_lt12 = float(df_f["unflagged_hazard_lt12"].mean() * 100.0)
    unflag_ft_lt22 = float(df_f["unflagged_ft_hazard_lt22"].mean() * 100.0)

    adv_lt15 = float(df_f["adv_low_soc_15"].mean() * 100.0)
    adv_lt12 = float(df_f["adv_low_soc_12"].mean() * 100.0)
    adv_gt40 = float(df_f["adv_underutil_40"].mean() * 100.0)

    return {
        "n_flights": int(len(df_f)),
        "n_laps": int(len(df_l)),
        "unflagged_hazard": {
            "flight_unflagged_lt15_pct": round(unflag_lt15, 2),
            "flight_unflagged_lt15_count": int(df_f["unflagged_hazard_lt15"].sum()),
            "flight_unflagged_lt12_pct": round(unflag_lt12, 2),
            "flight_unflagged_lt12_count": int(df_f["unflagged_hazard_lt12"].sum()),
            "field_trial_unflagged_lt22_pct": round(unflag_ft_lt22, 2),
            "lap_unflagged_lt15_pct": round(float(df_l["unflagged_lt15"].mean() * 100.0), 3),
            "lap_unflagged_lt12_pct": round(float(df_l["unflagged_lt12"].mean() * 100.0), 3),
        },
        "conformal_coverage": {
            "lap1_exante": _lap_metrics(l_pre, use_exante=False),
            "lap2plus_exante_no_adapt": _lap_metrics(l_post, use_exante=True),
            "lap2plus_online_adapted": _lap_metrics(l_post, use_exante=False),
            "all_laps_online_system": _lap_metrics(df_l, use_exante=False),
        },
        "pareto_human_vs_advisor": {
            "human_low_soc_lt15_pct": round(human_lt15, 2),
            "human_low_soc_lt12_pct": round(human_lt12, 2),
            "human_underutil_gt40_pct": round(human_gt40, 2),
            "human_mean_laps": round(float(df_f["n_laps_human"].mean()), 2),
            "human_mean_total_kg": round(float(df_f["human_total_kg"].mean()), 1),
            "advisor_low_soc_lt15_pct": round(adv_lt15, 2),
            "advisor_low_soc_lt12_pct": round(adv_lt12, 2),
            "advisor_underutil_gt40_pct": round(adv_gt40, 2),
            "advisor_mean_laps": round(float(df_f["adv_laps_done"].mean()), 2),
            "advisor_mean_total_kg": round(float(df_f["adv_total_kg"].mean()), 1),
            "risk_reduction_lt15_pct": round((1.0 - adv_lt15 / max(human_lt15, 1e-6)) * 100.0, 1) if human_lt15 > 0 else 0.0,
            "risk_reduction_lt12_pct": round((1.0 - adv_lt12 / max(human_lt12, 1e-6)) * 100.0, 1) if human_lt12 > 0 else 0.0,
            "underutil_reduction_gt40_pct": round((1.0 - adv_gt40 / max(human_gt40, 1e-6)) * 100.0, 1) if human_gt40 > 0 else 0.0,
            "tail_shed_flights_pct": round(float(df_f["adv_shed_used"].mean() * 100.0), 2),
            "unlocked_extra_lap_flights_pct": round(float(df_f["adv_unlocked_extra_lap"].mean() * 100.0), 2),
            "mean_alpha_power": round(float(df_f["final_alpha_power"].mean()), 3),
        },
    }


def render_markdown_summary(rep: Dict[str, Any]) -> str:
    m = rep["metadata"]
    ov = rep["overall"]
    uh = ov["unflagged_hazard"]
    cc = ov["conformal_coverage"]
    pa = ov["pareto_human_vs_advisor"]

    lines = [
        "# Real-World Chronological Shadow-Mode Telemetry Replay Summary",
        "",
        f"- **Dataset**: `{m['dataset']}` (166,641 clean 10 Hz laps / 41,812 flights)",
        f"- **Replayed Held-Out Sample**: **{m['total_flights_replayed']:,} real multi-lap flights** (**{m['total_laps_replayed']:,} laps**) across all 5 airframes",
        f"- **Zero-Leakage Protocol**: {m['zero_leakage_protocol']}",
        f"- **Active Policy Model**: `{m['model_provenance']['model_version']}`",
        f"- **Conformal Calibration**: `{m['model_provenance']['conformal_source']}`",
        f"- **Replay Wall Time**: `{m['elapsed_s']:.2f} s` (CPU only)",
        "",
        "## 1. Headline Safety & Conformal Results (2,500 Held-Out Real Flights)",
        "",
        "| Metric | Value |",
        "| :--- | :---: |",
        f"| **Unflagged Low-SOC Hazard Rate (`end_soc < 15%`, flight-level)** | **{uh['flight_unflagged_lt15_pct']:.2f}%** ({uh['flight_unflagged_lt15_count']}/{ov['n_flights']}) |",
        f"| **Unflagged Severe Hazard Rate (`end_soc < 12%`, flight-level)** | **{uh['flight_unflagged_lt12_pct']:.2f}%** ({uh['flight_unflagged_lt12_count']}/{ov['n_flights']}) |",
        f"| **Unflagged Hazard Rate (`end_soc < 15%`, lap-level)** | **{uh['lap_unflagged_lt15_pct']:.3f}%** |",
        f"| **Field-Trial Mode (`RTH >= 22%`) Unflagged `< 22%` Rate** | **{uh['field_trial_unflagged_lt22_pct']:.2f}%** |",
        f"| **Conformal CVaR-99 Coverage (Lap 1 Ex-Ante)** | **{cc['lap1_exante']['cvar99_coverage_pct']:.2f}%** (Q99: {cc['lap1_exante']['q99_coverage_pct']:.2f}%) |",
        f"| **Conformal CVaR-99 Coverage (Lap 2+ Online-Adapted)** | **{cc['lap2plus_online_adapted']['cvar99_coverage_pct']:.2f}%** (Q99: {cc['lap2plus_online_adapted']['q99_coverage_pct']:.2f}%) |",
        f"| **Lap 2+ ΔSOC MAE: Ex-Ante → After Lap-1 RAPTOR Adapt** | **{cc['lap2plus_exante_no_adapt']['dsoc_mae_pp']:.2f} pp → {cc['lap2plus_online_adapted']['dsoc_mae_pp']:.2f} pp** |",
        f"| **Human Pilot vs Shadow Advisor `< 15%` Tail-Risk Rate** | **{pa['human_low_soc_lt15_pct']:.2f}% → {pa['advisor_low_soc_lt15_pct']:.2f}%** (**-{pa['risk_reduction_lt15_pct']:.1f}%**) |",
        f"| **Human Pilot vs Shadow Advisor `< 12%` Severe-Risk Rate** | **{pa['human_low_soc_lt12_pct']:.2f}% → {pa['advisor_low_soc_lt12_pct']:.2f}%** (**-{pa['risk_reduction_lt12_pct']:.1f}%**) |",
        f"| **Human Pilot vs Shadow Advisor `> 40%` Under-Utilization Rate** | **{pa['human_underutil_gt40_pct']:.2f}% → {pa['advisor_underutil_gt40_pct']:.2f}%** (**{-pa['underutil_reduction_gt40_pct']:+.1f}%** rel.) |",
        "",
        "## 2. Per-Airframe Conformal Coverage & Online Adaptation Accuracy",
        "",
        "| Airframe | Flights | Laps | Lap 1 MAE (pp) | Lap 2+ MAE Ex-Ante → Adapted (pp) | Lap 1 CVaR-99 Cov | Lap 2+ Q99 / CVaR-99 Cov | Unflagged `<15%` / `<12%` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for af in AIRFRAME_ORDER:
        if af not in rep["by_airframe"]:
            continue
        r = rep["by_airframe"][af]
        c1 = r["conformal_coverage"]["lap1_exante"]
        c2e = r["conformal_coverage"]["lap2plus_exante_no_adapt"]
        c2a = r["conformal_coverage"]["lap2plus_online_adapted"]
        u = r["unflagged_hazard"]
        lines.append(
            f"| **{af}** | {r['n_flights']} | {r['n_laps']} | {c1['dsoc_mae_pp']:.2f} | "
            f"{c2e['dsoc_mae_pp']:.2f} → **{c2a['dsoc_mae_pp']:.2f}** | "
            f"{c1['cvar99_coverage_pct']:.2f}% | {c2a['q99_coverage_pct']:.2f}% / **{c2a['cvar99_coverage_pct']:.2f}%** | "
            f"**{u['flight_unflagged_lt15_pct']:.2f}%** / **{u['flight_unflagged_lt12_pct']:.2f}%** |"
        )

    lines.extend([
        "",
        "## 3. Human Pilot vs Shadow CVaR-99 Advisor Pareto Comparison",
        "",
        "| Airframe | Human `<15%` | Advisor `<15%` | Human `<12%` | Advisor `<12%` | Human `>40%` Waste | Advisor `>40%` Waste | Tail Shed Used | Extra Safe Lap Unlocked |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for af in AIRFRAME_ORDER:
        if af not in rep["by_airframe"]:
            continue
        p = rep["by_airframe"][af]["pareto_human_vs_advisor"]
        lines.append(
            f"| **{af}** | {p['human_low_soc_lt15_pct']:.2f}% | **{p['advisor_low_soc_lt15_pct']:.2f}%** | "
            f"{p['human_low_soc_lt12_pct']:.2f}% | **{p['advisor_low_soc_lt12_pct']:.2f}%** | "
            f"{p['human_underutil_gt40_pct']:.2f}% | **{p['advisor_underutil_gt40_pct']:.2f}%** | "
            f"{p['tail_shed_flights_pct']:.1f}% | {p['unlocked_extra_lap_flights_pct']:.1f}% |"
        )
    lines.append(
        f"| **ALL (2,500)** | {pa['human_low_soc_lt15_pct']:.2f}% | **{pa['advisor_low_soc_lt15_pct']:.2f}%** | "
        f"{pa['human_low_soc_lt12_pct']:.2f}% | **{pa['advisor_low_soc_lt12_pct']:.2f}%** | "
        f"{pa['human_underutil_gt40_pct']:.2f}% | **{pa['advisor_underutil_gt40_pct']:.2f}%** | "
        f"{pa['tail_shed_flights_pct']:.1f}% | {pa['unlocked_extra_lap_flights_pct']:.1f}% |"
    )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    rep = run_replay()
    print(SUMMARY_MD.read_text(encoding="utf-8"))
