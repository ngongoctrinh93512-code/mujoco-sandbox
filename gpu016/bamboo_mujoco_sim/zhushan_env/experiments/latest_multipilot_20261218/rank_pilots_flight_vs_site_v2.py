"""Decoupled Pilot Evaluation v2: Pure Flight Execution Skill vs Site/Selection Conditions.

Explicitly separates:
  A. Pure Flight Execution Skill (0-100, ZERO site-rent / distance / ground-crew contamination):
     1. Aerodynamic Energy Efficiency (25 pts): Within-drone, within-(dist, dh, payload) OLS residual
        of SoC consumption per lap (who uses LESS battery to haul the SAME weight over the SAME 3D distance!).
     2. Battery Discipline & Safety Redline (25 pts): Sweet-spot landing [15%, 25%), low avoidable
        tail-lap waste, and strict penalty for <15% / <10% dangerous over-discharge.
     3. Cruise Tempo & Path Precision (25 pts): Drone-normalized loaded & empty cruise speed,
        airborne-only hover hesitation (rel_h > 8m & vxy < 1.5 m/s, EXCLUDING ground hooking!),
        and 10Hz horizontal path straightness (2*laps*max_dist / integral(vxy dt)).
     4. 10Hz Control Smoothness & Anti-Swing Feel (15 pts): Low horizontal jerk RMS during loaded
        transit + steady cruise speed CV (decisive, non-oscillatory stick inputs).
     5. Payload Confidence / Rated Fill Discipline (10 pts): Normalized within drone type
        (light weight since bamboo bundle density varies slightly by parcel).

  B. Site Selection & Ground-Ops Conditions (reported independently, NOT mixed into flight score!):
     - Median horizontal distance (m), vertical drop (m), effective slope (deg)
     - Site natural revenue benchmark (expected_pph from terrain + drone)
     - Low-altitude ground turnaround time per lap (rel_h <= 8m & vxy < 1.5 m/s — reflects pad
       layout & ground-crew hooking speed, separated from pilot airborne hovering!)
     - Province / region comparison (Fujian Nanping vs Sichuan Yibin/Leshan vs Jiangxi vs Yunnan)
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import sqlite3
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BASE_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/latest_multipilot_20261218")
VALID_PQ = BASE_DIR / "valid_full_bat_lift_sorties_latest.parquet"
OUT_JSON = BASE_DIR / "pilot_flight_vs_site_v2.json"

V_NOM_BY_DRONE = {
    "T100S": 12.0,
    "T100": 10.5,
    "T70": 10.0,
    "T70P": 10.0,
    "DJI FlyCart 200": 12.0,
}


def compute_pure_flight_10hz(args: Tuple[str, str, float, float, float]) -> Optional[Dict[str, Any]]:
    rid, check_path_str, laps, max_h_dist, cap_kg = args
    cp = Path(check_path_str)
    try:
        chk = json.loads(cp.read_text(encoding="utf-8"))
        csvgz = cp.parent / (chk["sha_playback"] + ".csv.gz")
        if not csvgz.exists():
            return None

        t_s, rel_h, vxy, vup, load = [], [], [], [], []
        with gzip.open(csvgz, "rt", encoding="utf-8") as g:
            rdr = csv.DictReader(g)
            for row in rdr:
                t_s.append(float(row["t_s"]))
                rel_h.append(float(row["relative_height_m"]))
                vxy.append(float(row["vxy_ms"]))
                vup.append(float(row["vup_ms"]))
                lv = row.get("load_proxy_kg", "")
                load.append(float(lv) if lv not in ("", "None", None) else 0.0)

        n = len(t_s)
        if n < 40:
            return None

        t = np.asarray(t_s, dtype=np.float64)
        h = np.asarray(rel_h, dtype=np.float64)
        vx = np.asarray(vxy, dtype=np.float64)
        vz = np.asarray(vup, dtype=np.float64)
        ld = np.nan_to_num(np.asarray(load, dtype=np.float64), nan=0.0)
        is_ld = ld >= 15.0

        dt = np.diff(t)
        dt_clean = np.where((dt > 0.02) & (dt < 1.0), dt, 0.1)
        dur_s = float(np.sum(dt_clean))
        if dur_s < 30.0:
            return None

        # 1. Separate AIRBORNE hover hesitation (h > 8m, vx < 1.5) vs LOW-ALT ground/pad hooking (h <= 8m, vx < 1.5)
        airborne = h[:-1] > 8.0
        low_alt = h[:-1] <= 8.0
        slow = vx[:-1] < 1.5
        airborne_t = float(np.sum(dt_clean[airborne]))
        airborne_hover_t = float(np.sum(dt_clean[airborne & slow]))
        ground_turn_t = float(np.sum(dt_clean[low_alt & slow]))

        airborne_hover_frac = airborne_hover_t / max(airborne_t, 1.0)
        ground_turn_s_per_lap = ground_turn_t / max(laps, 1.0)
        airborne_hover_s_per_lap = airborne_hover_t / max(laps, 1.0)

        # 2. 10Hz Horizontal Path Straightness (2 * laps * max_h_dist / integrated horiz path)
        horiz_path_m = float(np.sum(vx[:-1] * dt_clean))
        theo_path_m = 2.0 * max(laps, 1.0) * max(max_h_dist, 30.0)
        path_eff = float(np.clip(theo_path_m / max(horiz_path_m, 1.0), 0.25, 1.15))

        # 3. Pure Moving Cruise Speeds (loaded vs empty) & Cruise Steadiness (CV)
        ld_transit = is_ld[:-1] & (vx[:-1] >= 2.5) & airborne
        em_transit = (~is_ld[:-1]) & (vx[:-1] >= 2.5) & airborne
        vx_ld_med = float(np.median(vx[:-1][ld_transit])) if ld_transit.sum() >= 15 else float("nan")
        vx_em_med = float(np.median(vx[:-1][em_transit])) if em_transit.sum() >= 15 else float("nan")
        # Cruise steadiness: IQR / median during fast loaded transit (lower = smoother, steadier cruise)
        if ld_transit.sum() >= 25:
            v_sub = vx[:-1][ld_transit]
            cruise_cv = float(np.std(v_sub) / max(np.mean(v_sub), 1.0))
        else:
            cruise_cv = float("nan")

        # 4. 10Hz Loaded Transit Horizontal Jerk RMS (direct proxy for stick roughness / sling swing excitation!)
        acc_x = np.diff(vx) / dt_clean
        dt2 = 0.5 * (dt_clean[:-1] + dt_clean[1:])
        jerk_x = np.diff(acc_x) / np.maximum(dt2, 0.05)
        ld_j_mask = is_ld[1:-1] & (vx[1:-1] >= 2.0) & (h[1:-1] > 8.0) & np.isfinite(jerk_x)
        if ld_j_mask.sum() >= 20:
            jk = np.clip(jerk_x[ld_j_mask], -30.0, 30.0)
            jerk_xy_rms = float(np.sqrt(np.mean(jk ** 2)))
        else:
            jerk_xy_rms = float("nan")

        # 5. Vertical climb/descent decisiveness (p90 |vz| when climbing/descending > 0.8 m/s)
        vz_abs = np.abs(vz)
        vz_active = vz_abs[vz_abs >= 0.8]
        vup_p90 = float(np.percentile(vz_active, 90)) if len(vz_active) >= 15 else float("nan")

        # 6. Pure airborne transit speed (distance / airborne_time)
        airborne_eff_ms = theo_path_m / max(airborne_t, 10.0)

        return {
            "record_id": rid,
            "airborne_hover_frac": round(airborne_hover_frac, 4),
            "airborne_hover_s_per_lap": round(airborne_hover_s_per_lap, 2),
            "ground_turn_s_per_lap": round(ground_turn_s_per_lap, 2),
            "path_eff": round(path_eff, 4),
            "vx_ld_air_med": round(vx_ld_med, 3) if np.isfinite(vx_ld_med) else float("nan"),
            "vx_em_air_med": round(vx_em_med, 3) if np.isfinite(vx_em_med) else float("nan"),
            "cruise_cv": round(cruise_cv, 4) if np.isfinite(cruise_cv) else float("nan"),
            "jerk_xy_rms": round(jerk_xy_rms, 4) if np.isfinite(jerk_xy_rms) else float("nan"),
            "vup_p90": round(vup_p90, 3) if np.isfinite(vup_p90) else float("nan"),
            "airborne_eff_ms": round(airborne_eff_ms, 3),
        }
    except Exception:
        return None


def main():
    t0 = time.time()
    valid = pd.read_parquet(VALID_PQ)
    print(f"Loaded {len(valid)} valid full-battery sorties; extracting pure airborne vs ground 10Hz metrics...", flush=True)

    tasks = [
        (str(r["record_id"]), str(r["check_path"]), float(r["delivery_work_lap"]), float(r["max_horizon_distance_m"]), float(r["cap_kg"]))
        for _, r in valid.iterrows()
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=32) as pool:
        for res in pool.map(compute_pure_flight_10hz, tasks, chunksize=64):
            if res is not None:
                rows.append(res)

    df_k = pd.DataFrame(rows)
    df = valid.merge(df_k, on="record_id", how="inner")
    print(f"Merged pure-flight 10Hz kinematics for {len(df)} sorties in {time.time()-t0:.1f}s", flush=True)

    # Drone-normalized speeds
    df["v_nom"] = df["drone_type"].map(V_NOM_BY_DRONE).fillna(11.0)
    df["vx_ld_norm"] = df["vx_ld_air_med"] / df["v_nom"]
    df["vx_em_norm"] = df["vx_em_air_med"] / df["v_nom"]
    df["slope_eff_deg"] = np.degrees(np.arctan2(np.maximum(df["v_dist"], 1.0), np.maximum(df["max_horizon_distance_m"], 30.0)))

    # Pure Aerodynamic Energy Efficiency OLS:
    # Regress soc_per_lap on (drone_type dummies, max_horizon_distance_m, log_dist, v_dist, payload_per_lap_kg, cap_util)
    # Negative residual = pilot uses LESS battery than expected for the EXACT SAME drone, distance, elevation, and payload!
    e_mask = (
        df["soc_per_lap"].notna()
        & (df["soc_per_lap"] >= 4.0)
        & (df["soc_per_lap"] <= 60.0)
        & df["payload_per_lap_kg"].notna()
    )
    df = df[e_mask].copy()
    d_dum = pd.get_dummies(df["drone_type"], drop_first=False, dtype=float)
    X_e = pd.concat([
        d_dum,
        (df["max_horizon_distance_m"] / 100.0).rename("dist_100m"),
        df["log_dist"],
        (df["v_dist"] / 100.0).rename("vdist_100m"),
        (df["payload_per_lap_kg"] / 100.0).rename("q_100kg"),
        (df["max_horizon_distance_m"] * df["payload_per_lap_kg"] / 10000.0).rename("dist_x_q"),
    ], axis=1).to_numpy(dtype=np.float64)
    y_soc = df["soc_per_lap"].to_numpy(dtype=np.float64)
    beta_soc, *_ = np.linalg.lstsq(X_e, y_soc, rcond=None)
    df["expected_soc_per_lap"] = X_e @ beta_soc
    # Positive = SAVED battery (% SoC saved per lap vs peers on identical mission!)
    df["soc_saved_per_lap_pp"] = df["expected_soc_per_lap"] - df["soc_per_lap"]
    df["soc_saved_pct_rel"] = 100.0 * df["soc_saved_per_lap_pp"] / np.maximum(df["expected_soc_per_lap"], 5.0)
    r2_soc = float(1.0 - np.var(df["soc_saved_per_lap_pp"]) / np.var(y_soc))
    print(f"Energy efficiency OLS R2 = {r2_soc:.4f}", flush=True)

    # Also compute pure Airborne Cycle Speed residual (controlling ONLY for dist, dh, drone — EXCLUDING ground hook time!)
    # Pure airborne_eff_ms = 2*laps*dist / airborne_time
    y_air = df["airborne_eff_ms"].to_numpy(dtype=np.float64)
    beta_air, *_ = np.linalg.lstsq(X_e, y_air, rcond=None)
    df["airborne_eff_resid_ms"] = y_air - (X_e @ beta_air)

    # Load pilot geo metadata
    prev = json.loads((BASE_DIR / "pilot_skill_ranking_latest.json").read_text(encoding="utf-8"))
    prev_map = {p["pilot_hash"]: p for p in prev["pilots"]}

    pilot_rows = []
    for phash, g in df.groupby("pilot_hash"):
        if len(g) < 25:
            continue
        pm = prev_map.get(phash, {})
        prov = pm.get("prov", "未知")
        city = pm.get("city", "未知")
        top_loc = pm.get("top_location", "")
        dom_drone = str(g["drone_type"].value_counts().index[0])

        # --- A. PURE FLIGHT EXECUTION METRICS (zero site/rent/ground-crew bias) ---
        soc_saved_rel = float(g["soc_saved_pct_rel"].mean())           # % battery saved per lap vs identical (drone,dist,dh,load)
        soc_saved_pp = float(g["soc_saved_per_lap_pp"].mean())
        vx_ld_norm = float(g["vx_ld_norm"].median())                   # loaded cruise / drone v_nom
        vx_em_norm = float(g["vx_em_norm"].median())                   # empty cruise / drone v_nom
        vx_ld_ms = float(g["vx_ld_air_med"].median())
        vx_em_ms = float(g["vx_em_air_med"].median())
        air_hover_pct = 100.0 * float(g["airborne_hover_frac"].mean()) # ONLY h>8m hover hesitation!
        air_hover_s_lap = float(g["airborne_hover_s_per_lap"].median())
        path_eff_pct = 100.0 * float(g["path_eff"].median())           # straightness of 10Hz flight path
        air_eff_resid = float(g["airborne_eff_resid_ms"].mean())       # extra m/s of airborne net speed vs identical 3D route
        jerk_rms = float(g["jerk_xy_rms"].median())                    # 10Hz loaded stick jerk (lower = smoother anti-swing)
        cruise_cv = float(g["cruise_cv"].median())                     # cruise steadiness (lower = steadier)

        # Battery management & safety discipline
        end_soc_med = float(g["end_soc"].median())
        end_soc_mean = float(g["end_soc"].mean())
        sweetspot_pct = 100.0 * float(((g["end_soc"] >= 15.0) & (g["end_soc"] < 25.0)).mean())
        waste_ge25_pct = 100.0 * float((g["end_soc"] >= 25.0).mean())
        tail_feas_pct = 100.0 * float(g["tail_lap_feasible"].mean())
        risk_lt15_pct = 100.0 * float((g["end_soc"] < 15.0).mean())
        severe_lt10_pct = 100.0 * float((g["end_soc"] < 10.0).mean())
        cap_util_pct = 100.0 * float(g["cap_util"].mean())

        # --- PURE FLIGHT SKILL SCORE (0 - 100) ---
        # 1. Aerodynamic Energy Mastery (25 pts): soc_saved_rel [-20%, +25%] -> [0, 25]
        s_energy = float(np.clip((soc_saved_rel + 20.0) / 45.0, 0.0, 1.0) * 25.0)
        # 2. Battery Discipline & Safety Redline (25 pts):
        #    Rewards sweetspot landing & low avoidable tail-lap waste; strictly penalizes <15% / <10% risk
        s_bat_util = float(np.clip(1.0 - tail_feas_pct / 45.0, 0.0, 1.0) * 6.0 + np.clip(sweetspot_pct / 60.0, 0.0, 1.0) * 6.0)
        s_bat_safe = float(np.clip(1.0 - (risk_lt15_pct / 40.0) - (severe_lt10_pct / 20.0), 0.0, 1.0) * 13.0)
        s_battery = s_bat_util + s_bat_safe
        # 3. Airborne Tempo & Path Precision (25 pts): NO ground hooking time!
        s_speed = float(np.clip((0.55 * vx_ld_norm + 0.45 * vx_em_norm - 0.45) / 0.60, 0.0, 1.0) * 10.0)
        s_airhov = float(np.clip((36.0 - air_hover_pct) / 28.0, 0.0, 1.0) * 8.0)
        s_path = float(np.clip((path_eff_pct - 55.0) / 38.0, 0.0, 1.0) * 7.0)
        s_tempo = s_speed + s_airhov + s_path
        # 4. 10Hz Control Smoothness / Anti-Swing Feel (15 pts): lower jerk & lower cruise CV
        s_jerk = float(np.clip((6.5 - jerk_rms) / 4.0, 0.0, 1.0) * 9.0) if np.isfinite(jerk_rms) else 4.5
        s_cv = float(np.clip((0.46 - cruise_cv) / 0.24, 0.0, 1.0) * 6.0) if np.isfinite(cruise_cv) else 3.0
        s_smooth = s_jerk + s_cv
        # 5. Rated Payload Confidence (10 pts): cap_util [55%, 92%] -> [0, 10]
        s_load = float(np.clip((cap_util_pct - 55.0) / 37.0, 0.0, 1.0) * 10.0)

        flight_skill_score = round(s_energy + s_battery + s_tempo + s_smooth + s_load, 1)

        # --- B. SITE / SELECTION / GROUND-OPS CONDITIONS (DECOUPLED!) ---
        dist_med = float(g["max_horizon_distance_m"].median())
        vdist_med = float(g["v_dist"].median())
        slope_med = float(g["slope_eff_deg"].median())
        ground_turn_s_lap = float(g["ground_turn_s_per_lap"].median())
        site_expected_pph = float(g["expected_pph_yuan"].mean())
        emp_pph = float(g["pph_yuan"].mean())
        old_resid_pph = float(g["skill_residual_pph_yuan"].mean())

        # Site Friendliness Index (0-100: higher = easier/shorter/flatter/faster ground crew;
        # lower = harder/steeper/longer mountain site, e.g. mature Fujian steep ridges!)
        s_dist_easy = float(np.clip((550.0 - dist_med) / 450.0, 0.0, 1.0) * 40.0)
        s_slope_easy = float(np.clip((35.0 - slope_med) / 28.0, 0.0, 1.0) * 30.0)
        s_gnd_easy = float(np.clip((90.0 - ground_turn_s_lap) / 70.0, 0.0, 1.0) * 30.0)
        site_friendliness_score = round(s_dist_easy + s_slope_easy + s_gnd_easy, 1)
        site_difficulty_score = round(100.0 - site_friendliness_score, 1)

        # Pure-flight diagnosis
        f_issues = []
        if risk_lt15_pct >= 25.0:
            f_issues.append(f"低电高危({risk_lt15_pct:.0f}%<15%)")
        if soc_saved_rel <= -5.0:
            f_issues.append(f"飞行费电(同条件多耗{-soc_saved_rel:.0f}%电)")
        if air_hover_pct >= 22.0:
            f_issues.append(f"空中悬停磨蹭({air_hover_pct:.0f}%)")
        if path_eff_pct < 72.0:
            f_issues.append(f"航迹绕飞冗余(直线度{path_eff_pct:.0f}%)")
        if vx_ld_norm < 0.70:
            f_issues.append(f"重载巡航偏慢({vx_ld_ms:.1f}m/s)")
        if tail_feas_pct >= 20.0 or waste_ge25_pct >= 55.0:
            f_issues.append(f"早降浪费(余电中位{end_soc_med:.0f}%)")
        if cap_util_pct < 72.0:
            f_issues.append(f"装车轻载({cap_util_pct:.0f}%)")
        if not f_issues:
            f_issues.append("纯飞控/气动/电控全面顶尖")

        pilot_rows.append({
            "pilot_hash": phash,
            "prov": prov,
            "city": city,
            "top_location": top_loc,
            "dominant_drone": dom_drone,
            "n_valid": int(len(g)),
            "flight_skill_score": flight_skill_score,
            "flight_breakdown": {
                "energy_25": round(s_energy, 1),
                "battery_25": round(s_battery, 1),
                "tempo_path_25": round(s_tempo, 1),
                "smooth_15": round(s_smooth, 1),
                "load_10": round(s_load, 1),
            },
            "site_difficulty_score": site_difficulty_score,
            "site_friendliness_score": site_friendliness_score,
            "soc_saved_rel_pct": round(soc_saved_rel, 1),
            "soc_saved_pp": round(soc_saved_pp, 2),
            "vx_ld_ms": round(vx_ld_ms, 2),
            "vx_em_ms": round(vx_em_ms, 2),
            "vx_ld_norm_pct": round(100.0 * vx_ld_norm, 1),
            "vx_em_norm_pct": round(100.0 * vx_em_norm, 1),
            "airborne_hover_pct": round(air_hover_pct, 1),
            "airborne_hover_s_lap": round(air_hover_s_lap, 1),
            "ground_turn_s_lap": round(ground_turn_s_lap, 1),
            "path_eff_pct": round(path_eff_pct, 1),
            "jerk_xy_rms": round(jerk_rms, 2) if np.isfinite(jerk_rms) else 0.0,
            "cruise_cv": round(cruise_cv, 3) if np.isfinite(cruise_cv) else 0.0,
            "cap_util_pct": round(cap_util_pct, 1),
            "end_soc_med": round(end_soc_med, 1),
            "sweetspot_pct": round(sweetspot_pct, 1),
            "waste_ge25_pct": round(waste_ge25_pct, 1),
            "tail_feas_pct": round(tail_feas_pct, 1),
            "risk_lt15_pct": round(risk_lt15_pct, 1),
            "severe_lt10_pct": round(severe_lt10_pct, 1),
            "dist_med_m": round(dist_med, 0),
            "vdist_med_m": round(vdist_med, 0),
            "slope_med_deg": round(slope_med, 1),
            "emp_pph_yuan": round(emp_pph, 1),
            "site_expected_pph_yuan": round(site_expected_pph, 1),
            "old_resid_pph_yuan": round(old_resid_pph, 1),
            "old_rank": pm.get("rank", 0),
            "flight_diagnosis": "；".join(f_issues),
        })

    pilot_rows.sort(key=lambda r: -r["flight_skill_score"])
    med_flight = float(np.median([r["flight_skill_score"] for r in pilot_rows]))
    med_diff = float(np.median([r["site_difficulty_score"] for r in pilot_rows]))
    for i, r in enumerate(pilot_rows, 1):
        r["flight_rank"] = i
        r["rank_shift_vs_old"] = (r["old_rank"] - i) if r["old_rank"] else 0
        hi_f = r["flight_skill_score"] >= med_flight
        hi_d = r["site_difficulty_score"] >= med_diff
        if hi_f and hi_d:
            r["quadrant"] = "Q1·硬核山地绝活型(高飞行+高难度点)"
        elif hi_f and not hi_d:
            r["quadrant"] = "Q2·顺风高效标杆型(高飞行+友好点)"
        elif not hi_f and not hi_d:
            r["quadrant"] = "Q3·靠好点吃饭型(低飞行+友好点)"
        else:
            r["quadrant"] = "Q4·双弱/高危待改造型(低飞行+高难度点)"

    # Regional comparison: Fujian vs Sichuan (Pure Flight Skill vs Site Difficulty!)
    reg_stats = {}
    for prov_name in ["福建", "四川", "江西", "云南", "未知"]:
        sub = [r for r in pilot_rows if r["prov"] == prov_name]
        if not sub:
            continue
        reg_stats[prov_name] = {
            "n_pilots": len(sub),
            "mean_flight_skill": round(float(np.mean([r["flight_skill_score"] for r in sub])), 1),
            "mean_site_difficulty": round(float(np.mean([r["site_difficulty_score"] for r in sub])), 1),
            "mean_dist_m": round(float(np.mean([r["dist_med_m"] for r in sub])), 0),
            "mean_slope_deg": round(float(np.mean([r["slope_med_deg"] for r in sub])), 1),
            "mean_ground_turn_s_lap": round(float(np.mean([r["ground_turn_s_lap"] for r in sub])), 1),
            "mean_air_hover_pct": round(float(np.mean([r["airborne_hover_pct"] for r in sub])), 1),
            "mean_soc_saved_rel_pct": round(float(np.mean([r["soc_saved_rel_pct"] for r in sub])), 1),
            "mean_emp_pph": round(float(np.mean([r["emp_pph_yuan"] for r in sub])), 1),
        }

    out = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_sorties_analyzed": int(len(df)),
        "n_pilots_ranked": int(len(pilot_rows)),
        "energy_ols_r2": round(r2_soc, 4),
        "median_flight_skill": round(med_flight, 1),
        "median_site_difficulty": round(med_diff, 1),
        "regional_decoupled_comparison": reg_stats,
        "pilots": pilot_rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== REGIONAL DECOUPLED COMPARISON (PURE FLIGHT vs SITE DIFFICULTY) ===")
    for k, v in reg_stats.items():
        print(f"  {k:4s} (n={v['n_pilots']:2d}) | PureFlight={v['mean_flight_skill']:4.1f} | SiteDiff={v['mean_site_difficulty']:4.1f} | Dist={v['mean_dist_m']:3.0f}m Slope={v['mean_slope_deg']:4.1f}deg GndHook={v['mean_ground_turn_s_lap']:4.1f}s/lap | AirHov={v['mean_air_hover_pct']:4.1f}% E_Save={v['mean_soc_saved_rel_pct']:+5.1f}% | RawPPH={v['mean_emp_pph']:5.1f}")

    print(f"\n=== DECOUPLED PURE FLIGHT SKILL LEADERBOARD (n={len(pilot_rows)}) ===")
    print(f"{'Rk':>2} {'Shf':>4} {'Hash':>16} {'Loc':>10} {'Drn':>5} {'FltSc':>5} {'SitDf':>5} {'ESav%':>6} {'AirHv':>5} {'Path%':>5} {'Vld':>4} {'Vem':>4} {'Jrk':>4} {'R15%':>5} {'GndS':>5} {'Dist':>4} {'Quad'}")
    for r in pilot_rows:
        loc = f"{r['prov']}-{r['city']}"[:10]
        dr = r["dominant_drone"].replace("DJI FlyCart 200", "FC200")
        sh = f"{r['rank_shift_vs_old']:+d}"
        print(f"{r['flight_rank']:2d} {sh:>4} {r['pilot_hash']:>16} {loc:>10} {dr:>5} {r['flight_skill_score']:5.1f} {r['site_difficulty_score']:5.1f} {r['soc_saved_rel_pct']:+6.1f} {r['airborne_hover_pct']:5.1f} {r['path_eff_pct']:5.1f} {r['vx_ld_ms']:4.1f} {r['vx_em_ms']:4.1f} {r['jerk_xy_rms']:4.1f} {r['risk_lt15_pct']:5.1f} {r['ground_turn_s_lap']:5.1f} {r['dist_med_m']:4.0f} {r['quadrant'][:12]}")

if __name__ == "__main__":
    main()
