#!/usr/bin/env python3
"""
Parallel Lane 4 — Objective 2: Altitude-Limit Stratified Hypothesis Testing
Tests H1 (60m radar ranging switch & climb wall), H2 (120m AGL ceiling), H3 (500m rel_h ceiling)
across:
  1. National 79,417 lift sorties (T100S=46,780, T100=32,637) + 10Hz load-state counters
  2. scenes20_10hz_radar_agl.parquet (2,161 sorties, 10.50M frames, bit-identical on gpu016 & worker14)
  3. expert_10hz_radar_agl.parquet (2,747 sorties, 12.60M frames)
  4. pilot_A0068_2026_lift_10hz_native_f12_f14.parquet (658 T100S sorties, 2.43M frames, native DJI f12/f14)
Strictly separates T100S and T100. CPU-only, read-only on DB.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

DB = Path("/data/dji_agras_db_20261219")
OUT = Path("/data/swapwam_v26_national_56645")
OUT.mkdir(parents=True, exist_ok=True)

DATE_ERAS = ["pre_2026_05", "2026_05_to_10", "2026_11_plus"]


def date_to_era_str(d: str) -> str:
    s = str(d or "")[:10]
    if s < "2026-05-01":
        return "pre_2026_05"
    if s < "2026-10-30":
        return "2026_05_to_10"
    return "2026_11_plus"


def wilson_ci(k: int, n: int, z: float = 1.959964) -> Tuple[float, float, float]:
    if n <= 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (round(100.0 * p, 3), round(100.0 * max(0.0, center - half), 3), round(100.0 * min(1.0, center + half), 3))


def two_prop_ztest(k1: int, n1: int, k2: int, n2: int) -> Dict:
    if n1 <= 0 or n2 <= 0:
        return {"p1_pct": None, "p2_pct": None, "diff_pp": None, "z": None, "p_value": None}
    p1 = k1 / n1
    p2 = k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2), 1e-18))
    z = (p1 - p2) / se
    pval = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "k1": int(k1), "n1": int(n1), "p1_pct": round(100.0 * p1, 3),
        "k2": int(k2), "n2": int(n2), "p2_pct": round(100.0 * p2, 3),
        "diff_pp": round(100.0 * (p1 - p2), 3),
        "z": round(float(z), 2),
        "p_value": float(f"{pval:.3e}") if pval > 0 else 0.0,
    }


def summarize_sortie_stratum(df: pd.DataFrame) -> Dict:
    n_all = int(len(df))
    if n_all == 0:
        return {"n_sorties": 0}
    has_dem = df["dem_source"].fillna("").astype(str).str.len().gt(0) & df["true_agl_max_m"].notna()
    d_dem = df[has_dem]
    n_dem = int(len(d_dem))

    # Firmware regimes
    reg_counts = df["radar_regime"].value_counts(dropna=False).to_dict()
    reg_pcts = {str(k): round(100.0 * v / n_all, 2) for k, v in reg_counts.items()}

    # H1: 60m ranging switch & climb above 58m
    k_cl58 = int(df["had_climb_above_58m"].fillna(False).sum())
    # Conditional on reaching true_agl >= 58m (so terrain does not confound!)
    d_ge58 = d_dem[d_dem["true_agl_max_m"] >= 58.0]
    n_ge58 = int(len(d_ge58))
    k_cl58_cond = int(d_ge58["had_climb_above_58m"].fillna(False).sum())

    # H2: 120m AGL exceptions (strictly on DEM-covered sorties!)
    k_agl60 = int((d_dem["true_agl_max_m"] > 60.0).sum())
    k_agl100 = int((d_dem["true_agl_max_m"] > 100.0).sum())
    k_agl120 = int((d_dem["true_agl_max_m"] > 120.0).sum())
    k_agl150 = int((d_dem["true_agl_max_m"] > 150.0).sum())
    k_agl200 = int((d_dem["true_agl_max_m"] > 200.0).sum())

    # Uphill vs Downhill > 120m
    up_valid = d_dem["true_agl_uphill_max_m"].dropna()
    dn_valid = d_dem["true_agl_downhill_max_m"].dropna()
    k_up120 = int((up_valid > 120.0).sum())
    k_dn120 = int((dn_valid > 120.0).sum())

    # Clustering around 120m: [110, 118), [118, 122], (122, 130]
    agl_v = d_dem["true_agl_max_m"].to_numpy()
    c_110_118 = int(np.count_nonzero((agl_v >= 110.0) & (agl_v < 118.0)))
    c_118_122 = int(np.count_nonzero((agl_v >= 118.0) & (agl_v <= 122.0)))
    c_122_130 = int(np.count_nonzero((agl_v > 122.0) & (agl_v <= 130.0)))
    dens_center = c_118_122 / 4.0
    dens_neigh = (c_110_118 + c_122_130) / 16.0
    cluster_120_ratio = round(dens_center / dens_neigh, 3) if dens_neigh > 0 else None

    # H3: 500m rel_h_m
    rh_v = df["rel_h_max_m"].dropna().to_numpy()
    n_rh = int(rh_v.size)
    k_rh400 = int(np.count_nonzero(rh_v > 400.0))
    k_rh450 = int(np.count_nonzero(rh_v > 450.0))
    k_rh480 = int(np.count_nonzero(rh_v > 480.0))
    k_rh495_500 = int(np.count_nonzero((rh_v >= 495.0) & (rh_v <= 500.0)))
    k_rh500 = int(np.count_nonzero(rh_v > 500.0))

    p_cl58 = wilson_ci(k_cl58, n_all)
    p_cl58_cond = wilson_ci(k_cl58_cond, n_ge58)
    p_agl60 = wilson_ci(k_agl60, n_dem)
    p_agl120 = wilson_ci(k_agl120, n_dem)
    p_agl150 = wilson_ci(k_agl150, n_dem)
    p_up120 = wilson_ci(k_up120, int(len(up_valid)))
    p_dn120 = wilson_ci(k_dn120, int(len(dn_valid)))
    p_rh500 = wilson_ci(k_rh500, n_rh)

    return {
        "n_sorties": n_all,
        "n_dem_covered": n_dem,
        "dem_coverage_pct": round(100.0 * n_dem / n_all, 2),
        "radar_regime_pct": reg_pcts,
        "H1_60m_switch": {
            "had_climb_gt58m_cnt": k_cl58,
            "had_climb_gt58m_pct_ci": p_cl58,
            "n_reached_agl_ge58m": n_ge58,
            "cond_climb_gt58m_given_agl_ge58m_cnt": k_cl58_cond,
            "cond_climb_gt58m_given_agl_ge58m_pct_ci": p_cl58_cond,
            "radar_clean_max_p95_m": round(float(df["radar_clean_max_m"].dropna().quantile(0.95)), 2) if df["radar_clean_max_m"].notna().any() else None,
            "radar_clean_max_p99_m": round(float(df["radar_clean_max_m"].dropna().quantile(0.99)), 2) if df["radar_clean_max_m"].notna().any() else None,
            "radar_clean_max_abs_m": round(float(df["radar_clean_max_m"].dropna().max()), 2) if df["radar_clean_max_m"].notna().any() else None,
        },
        "H2_120m_agl": {
            "agl_gt60_pct_ci": p_agl60,
            "agl_gt100_cnt": k_agl100,
            "agl_gt120_cnt": k_agl120,
            "agl_gt120_pct_ci": p_agl120,
            "agl_gt150_cnt": k_agl150,
            "agl_gt150_pct_ci": p_agl150,
            "agl_gt200_cnt": k_agl200,
            "uphill_gt120_cnt": k_up120,
            "uphill_n": int(len(up_valid)),
            "uphill_gt120_pct_ci": p_up120,
            "downhill_gt120_cnt": k_dn120,
            "downhill_n": int(len(dn_valid)),
            "downhill_gt120_pct_ci": p_dn120,
            "true_agl_max_p50_m": round(float(np.quantile(agl_v, 0.50)), 2) if n_dem else None,
            "true_agl_max_p90_m": round(float(np.quantile(agl_v, 0.90)), 2) if n_dem else None,
            "true_agl_max_p95_m": round(float(np.quantile(agl_v, 0.95)), 2) if n_dem else None,
            "true_agl_max_p99_m": round(float(np.quantile(agl_v, 0.99)), 2) if n_dem else None,
            "true_agl_max_abs_m": round(float(np.max(agl_v)), 2) if n_dem else None,
            "clustering_120m": {
                "cnt_110_118": c_110_118,
                "cnt_118_122": c_118_122,
                "cnt_122_130": c_122_130,
                "density_ratio_118_122_vs_neighbors": cluster_120_ratio,
            },
        },
        "H3_500m_relh": {
            "n_valid": n_rh,
            "relh_gt400_cnt": k_rh400,
            "relh_gt450_cnt": k_rh450,
            "relh_gt480_cnt": k_rh480,
            "relh_495_500_cnt": k_rh495_500,
            "relh_gt500_cnt": k_rh500,
            "relh_gt500_pct_ci": p_rh500,
            "relh_max_p50_m": round(float(np.quantile(rh_v, 0.50)), 2) if n_rh else None,
            "relh_max_p95_m": round(float(np.quantile(rh_v, 0.95)), 2) if n_rh else None,
            "relh_max_p99_m": round(float(np.quantile(rh_v, 0.99)), 2) if n_rh else None,
            "relh_max_p999_m": round(float(np.quantile(rh_v, 0.999)), 2) if n_rh else None,
            "relh_max_abs_m": round(float(np.max(rh_v)), 2) if n_rh else None,
        },
    }


def analyze_10hz_radar_parquet(path: Path, name: str, fidx_meta: pd.DataFrame) -> Dict:
    print(f"  Analyzing 10 Hz radar dataset: {name} ({path.name}) ...")
    cols = ["rid", "rel_h_m", "vup", "load_kg", "radar_alt_raw_m", "radar_alt_clean_m", "radar_source_flag", "true_agl_dem_m", "agl_fused_best_m"]
    df = pq.read_table(path, columns=cols).to_pandas()
    df = df.merge(fidx_meta, on="rid", how="left")
    df = df[df["drone_type"].isin(["T100S", "T100"])].copy()

    load_ok = df["load_kg"].notna() & (df["load_kg"] >= -5.0) & (df["load_kg"] <= 200.0)
    air = (df["rel_h_m"] > 2.0) | (df["vup"].abs() > 0.5) | (df["true_agl_dem_m"] > 3.0)
    df = df[load_ok & air].copy()
    df["load_state"] = np.where(df["load_kg"] < 15.0, "empty", "loaded")
    df["era"] = df["work_date"].map(date_to_era_str)

    out = {"dataset": name, "n_airborne_frames": int(len(df)), "n_sorties": int(df["rid"].nunique())}

    def frame_block(sub: pd.DataFrame) -> Dict:
        n = int(len(sub))
        if n == 0:
            return {"n_frames": 0}
        agl = sub["true_agl_dem_m"].to_numpy()
        fused = sub["agl_fused_best_m"].to_numpy()
        rh = sub["rel_h_m"].to_numpy()
        vu = sub["vup"].to_numpy()
        flg = sub["radar_source_flag"].to_numpy()
        rclean = sub["radar_alt_clean_m"].to_numpy()

        valid_agl = np.isfinite(agl)
        agl_v = agl[valid_agl]
        vu_v = vu[valid_agl]
        flg_v = flg[valid_agl]
        n_agl = int(agl_v.size)

        rc0 = rclean[(flg == 0) & np.isfinite(rclean)]
        rc0_stats = {
            "n_locked": int(rc0.size),
            "lock_pct": round(100.0 * rc0.size / n, 2),
            "p95_m": round(float(np.quantile(rc0, 0.95)), 2) if rc0.size else None,
            "p99_m": round(float(np.quantile(rc0, 0.99)), 2) if rc0.size else None,
            "max_m": round(float(np.max(rc0)), 2) if rc0.size else None,
        }

        m_gt60 = agl_v > 60.0
        n_gt60 = int(np.count_nonzero(m_gt60))
        flag_gt60 = {}
        flag_names = {
            0: "valid_mmwave_le59_35",
            1: "frozen_cap_hold",
            2: "wgs84_asl_fallback",
            3: "dem30m_virtual_agl",
            4: "rel_h_fallback",
            5: "sentinel_99_2",
            6: "missing_or_invalid",
        }
        if n_gt60 > 0:
            fl60 = flg_v[m_gt60]
            for code, nm in flag_names.items():
                flag_gt60[nm] = round(100.0 * float(np.count_nonzero(fl60 == code)) / n_gt60, 2)

        bands = [
            ("agl_20_50", 20.0, 50.0),
            ("agl_50_56", 50.0, 56.0),
            ("agl_56_60", 56.0, 60.0),
            ("agl_60_80", 60.0, 80.0),
            ("agl_80_120", 80.0, 120.0),
            ("agl_gt120", 120.0, 1000.0),
        ]
        climb_by_band = {}
        for bname, lo, hi in bands:
            mb = (agl_v >= lo) & (agl_v < hi)
            nb = int(np.count_nonzero(mb))
            if nb > 0:
                vub = vu_v[mb]
                climb_by_band[bname] = {
                    "n_frames": nb,
                    "pct_climb_gt0_5": round(100.0 * float(np.count_nonzero(vub > 0.5)) / nb, 2),
                    "pct_climb_gt1_0": round(100.0 * float(np.count_nonzero(vub > 1.0)) / nb, 2),
                    "vup_p90": round(float(np.quantile(vub, 0.90)), 3),
                    "vup_p95": round(float(np.quantile(vub, 0.95)), 3),
                }
            else:
                climb_by_band[bname] = {"n_frames": 0}

        m_gt120 = agl_v > 120.0
        n_gt120 = int(np.count_nonzero(m_gt120))
        m_fgt120 = np.isfinite(fused) & (fused > 120.0)
        n_fgt120 = int(np.count_nonzero(m_fgt120))

        gt120_active_climb_pct = round(100.0 * float(np.count_nonzero(vu_v[m_gt120] > 0.3)) / n_gt120, 2) if n_gt120 > 0 else None
        gt120_desc_or_level_pct = round(100.0 * float(np.count_nonzero(vu_v[m_gt120] <= 0.3)) / n_gt120, 2) if n_gt120 > 0 else None

        f_110_118 = int(np.count_nonzero((agl_v >= 110.0) & (agl_v < 118.0)))
        f_118_122 = int(np.count_nonzero((agl_v >= 118.0) & (agl_v <= 122.0)))
        f_122_130 = int(np.count_nonzero((agl_v > 122.0) & (agl_v <= 130.0)))
        dens_c = f_118_122 / 4.0
        dens_n = (f_110_118 + f_122_130) / 16.0
        f_cluster_120 = round(dens_c / dens_n, 3) if dens_n > 0 else None

        n_rh500 = int(np.count_nonzero(rh > 500.0))
        n_rh480 = int(np.count_nonzero(rh > 480.0))

        return {
            "n_frames": n,
            "n_sorties": int(sub["rid"].nunique()),
            "mmwave_lock": rc0_stats,
            "n_frames_agl_gt60": n_gt60,
            "pct_frames_agl_gt60": round(100.0 * n_gt60 / n_agl, 3) if n_agl else 0.0,
            "radar_flag_when_agl_gt60_pct": flag_gt60,
            "climb_by_agl_band": climb_by_band,
            "n_frames_true_agl_gt120": n_gt120,
            "pct_frames_true_agl_gt120": round(100.0 * n_gt120 / n_agl, 3) if n_agl else 0.0,
            "n_frames_fused_agl_gt120": n_fgt120,
            "pct_frames_fused_agl_gt120": round(100.0 * n_fgt120 / n, 3),
            "when_agl_gt120_pct_climbing_gt0_3": gt120_active_climb_pct,
            "when_agl_gt120_pct_level_or_desc": gt120_desc_or_level_pct,
            "agl_max_m": round(float(np.max(agl_v)), 2) if n_agl else None,
            "agl_p99_m": round(float(np.quantile(agl_v, 0.99)), 2) if n_agl else None,
            "clustering_120m_density_ratio": f_cluster_120,
            "n_frames_relh_gt480": n_rh480,
            "n_frames_relh_gt500": n_rh500,
            "relh_max_m": round(float(np.nanmax(rh)), 2) if np.any(np.isfinite(rh)) else None,
        }

    for dt in ["T100S", "T100"]:
        s_dt = df[df["drone_type"] == dt]
        if len(s_dt) == 0:
            continue
        dt_block = {
            "overall": frame_block(s_dt),
            "by_load_state": {ls: frame_block(s_dt[s_dt["load_state"] == ls]) for ls in ["empty", "loaded"]},
            "by_era": {er: frame_block(s_dt[s_dt["era"] == er]) for er in DATE_ERAS},
            "by_era_x_load_state": {
                er: {ls: frame_block(s_dt[(s_dt["era"] == er) & (s_dt["load_state"] == ls)]) for ls in ["empty", "loaded"]}
                for er in DATE_ERAS
            },
            "by_radar_regime": {
                reg: frame_block(s_dt[s_dt["radar_regime"] == reg])
                for reg in ["gen1_mmwave_cap60", "gen2_wgs84_asl_fallback", "gen3_dem30m_agl", "within_radar_60m"]
                if (s_dt["radar_regime"] == reg).any()
            },
        }
        out[dt] = dt_block
    return out


def analyze_pilot_a0068_native() -> Dict:
    print("  Analyzing golden native protocol dataset: pilot_A0068_2026_lift_10hz_native_f12_f14.parquet ...")
    p = DB / "downward_radar_agl/pilot_A0068_2026_lift_10hz_native_f12_f14.parquet"
    cols = [
        "rid", "work_date", "rel_h_m", "vup", "load_kg",
        "f11_5_ref_code", "f12_raw_agl_m", "f14_agl_src_ffill",
        "radar_mmwave_clean_m", "dji_dem30m_agl_m", "true_agl_dem_m", "agl_fused_best_m",
    ]
    df = pq.read_table(p, columns=cols).to_pandas()
    load_ok = df["load_kg"].notna() & (df["load_kg"] >= -5.0) & (df["load_kg"] <= 200.0)
    air = (df["rel_h_m"] > 2.0) | (df["vup"].abs() > 0.5) | (df["true_agl_dem_m"] > 3.0)
    df = df[load_ok & air].copy()
    df["load_state"] = np.where(df["load_kg"] < 15.0, "empty", "loaded")
    df["era_group"] = np.where(df["work_date"] < "2026-06-01", "2026_03_to_05_gen1", np.where(df["work_date"] >= "2026-12-01", "2026_12_zhushan_gen3", "2026_06_to_11_mid"))

    out = {"n_airborne_frames": int(len(df)), "n_sorties": int(df["rid"].nunique()), "by_era_x_load_state": {}}

    for eg in ["2026_03_to_05_gen1", "2026_06_to_11_mid", "2026_12_zhushan_gen3"]:
        out["by_era_x_load_state"][eg] = {}
        for ls in ["all", "empty", "loaded"]:
            sub = df[df["era_group"] == eg] if ls == "all" else df[(df["era_group"] == eg) & (df["load_state"] == ls)]
            n = int(len(sub))
            if n == 0:
                continue
            agl = sub["true_agl_dem_m"].to_numpy()
            vu = sub["vup"].to_numpy()
            f14 = sub["f14_agl_src_ffill"].to_numpy()
            mmw = sub["radar_mmwave_clean_m"].dropna().to_numpy()
            d30 = sub["dji_dem30m_agl_m"].dropna().to_numpy()
            rh = sub["rel_h_m"].to_numpy()

            m_gt60 = np.isfinite(agl) & (agl > 60.0)
            n_gt60 = int(np.count_nonzero(m_gt60))
            f14_gt60 = {}
            if n_gt60 > 0:
                for code, cname in [(6, "mmwave_f14_6"), (8, "dem30m_f14_8"), (2, "vision_f14_2"), (0, "nolock_f14_0"), (1, "sentinel_99_2_f14_1")]:
                    f14_gt60[cname] = round(100.0 * float(np.count_nonzero(f14[m_gt60] == code)) / n_gt60, 2)

            m_gt120 = np.isfinite(agl) & (agl > 120.0)
            n_gt120 = int(np.count_nonzero(m_gt120))
            m_56_60 = np.isfinite(agl) & (agl >= 56.0) & (agl < 60.0)
            m_60_90 = np.isfinite(agl) & (agl >= 60.0) & (agl < 90.0)

            out["by_era_x_load_state"][eg][ls] = {
                "n_frames": n,
                "n_sorties": int(sub["rid"].nunique()),
                "mmwave_f14_6_max_m": round(float(np.max(mmw)), 2) if mmw.size else None,
                "mmwave_f14_6_p99_m": round(float(np.quantile(mmw, 0.99)), 2) if mmw.size else None,
                "dem30m_f14_8_n_frames": int(d30.size),
                "dem30m_f14_8_p95_m": round(float(np.quantile(d30, 0.95)), 2) if d30.size else None,
                "dem30m_f14_8_p99_m": round(float(np.quantile(d30, 0.99)), 2) if d30.size else None,
                "dem30m_f14_8_max_m": round(float(np.max(d30)), 2) if d30.size else None,
                "n_frames_true_agl_gt60": n_gt60,
                "f14_src_when_true_agl_gt60_pct": f14_gt60,
                "pct_climb_gt0_5_in_56_60m": round(100.0 * float(np.count_nonzero(vu[m_56_60] > 0.5)) / max(int(np.count_nonzero(m_56_60)), 1), 2),
                "pct_climb_gt0_5_in_60_90m": round(100.0 * float(np.count_nonzero(vu[m_60_90] > 0.5)) / max(int(np.count_nonzero(m_60_90)), 1), 2),
                "n_frames_true_agl_gt120": n_gt120,
                "pct_frames_true_agl_gt120": round(100.0 * n_gt120 / n, 3),
                "true_agl_max_m": round(float(np.nanmax(agl)), 2) if np.any(np.isfinite(agl)) else None,
                "relh_max_m": round(float(np.nanmax(rh)), 2) if np.any(np.isfinite(rh)) else None,
                "n_frames_relh_gt500": int(np.count_nonzero(rh > 500.0)),
            }
    return out


def main():
    t0 = time.time()
    print("[1/4] Loading national flights_index & lift_radar_agl_index ...")
    fidx = pq.read_table(
        DB / "tables/flights_index.parquet",
        columns=["rid", "drone_type", "op_bucket", "work_date", "gps_cross_qc_pass", "in_v2_lift_base", "loaded_kg_median", "enu_max_h_m", "f10_max_h_m", "owner_hash"],
    ).to_pandas()
    ridx = pq.read_table(DB / "downward_radar_agl/lift_radar_agl_index.parquet").to_pandas()

    all_t100_check = {}
    for dt in ["T100S", "T100"]:
        sub_all = fidx[fidx["drone_type"] == dt]
        all_t100_check[dt] = {
            "total_all_ops": int(len(sub_all)),
            "enu_max_h_gt500_cnt": int((sub_all["enu_max_h_m"] > 500.0).sum()),
            "f10_max_h_gt500_cnt": int((sub_all["f10_max_h_m"] > 500.0).sum()),
            "enu_max_h_abs_m": round(float(sub_all["enu_max_h_m"].max()), 2),
            "f10_max_h_abs_m": round(float(sub_all["f10_max_h_m"].max()), 2),
        }

    lift = fidx[(fidx["op_bucket"] == "lift") & (fidx["drone_type"].isin(["T100S", "T100"]))].merge(
        ridx, on="rid", how="inner", suffixes=("", "_r")
    )
    lift["era"] = lift["work_date"].map(date_to_era_str)
    lift["is_dec2026"] = lift["work_date"].astype(str).str.startswith("2026-12")
    lift["is_v2_ref"] = lift["in_v2_lift_base"] & lift["loaded_kg_median"].notna()

    print(f"  Merged national lift table: {len(lift)} sorties (T100S={(lift.drone_type=='T100S').sum()}, T100={(lift.drone_type=='T100').sum()})")

    print("[2/4] Computing national stratified hypothesis tests ...")
    national = {}
    for dt in ["T100S", "T100"]:
        s = lift[lift["drone_type"] == dt]
        s_v2 = s[s["is_v2_ref"]]
        national[dt] = {
            "overall_all_lift": summarize_sortie_stratum(s),
            "overall_v2_ref_56k": summarize_sortie_stratum(s_v2),
            "by_date_era": {er: summarize_sortie_stratum(s[s["era"] == er]) for er in DATE_ERAS},
            "dec2026_highlight": summarize_sortie_stratum(s[s["is_dec2026"]]),
            "by_radar_regime": {
                reg: summarize_sortie_stratum(s[s["radar_regime"] == reg])
                for reg in ["within_radar_60m", "gen1_mmwave_cap60", "gen2_wgs84_asl_fallback", "gen3_dem30m_agl"]
                if (s["radar_regime"] == reg).any()
            },
        }

    t100s_all = lift[lift["drone_type"] == "T100S"]
    t100_all = lift[lift["drone_type"] == "T100"]

    def dem_sub(d):
        return d[d["dem_source"].fillna("").astype(str).str.len().gt(0) & d["true_agl_max_m"].notna()]

    s_dem = dem_sub(t100s_all)
    t_dem = dem_sub(t100_all)
    s_ge58 = s_dem[s_dem["true_agl_max_m"] >= 58.0]
    t_ge58 = t_dem[t_dem["true_agl_max_m"] >= 58.0]
    s_pre = dem_sub(t100s_all[t100s_all["era"] == "pre_2026_05"])
    s_post = dem_sub(t100s_all[t100s_all["era"] != "pre_2026_05"])
    s_gen1_ge58 = s_ge58[s_ge58["radar_regime"] == "gen1_mmwave_cap60"]
    s_gen2_ge58 = s_ge58[s_ge58["radar_regime"] == "gen2_wgs84_asl_fallback"]
    s_gen3_ge58 = s_ge58[s_ge58["radar_regime"] == "gen3_dem30m_agl"]

    sig_tests = {
        "H1_climb58_given_agl_ge58_T100S_vs_T100": two_prop_ztest(
            int(s_ge58["had_climb_above_58m"].sum()), len(s_ge58),
            int(t_ge58["had_climb_above_58m"].sum()), len(t_ge58),
        ),
        "H1_climb58_given_agl_ge58_T100S_gen2_vs_gen1": two_prop_ztest(
            int(s_gen2_ge58["had_climb_above_58m"].sum()), len(s_gen2_ge58),
            int(s_gen1_ge58["had_climb_above_58m"].sum()), len(s_gen1_ge58),
        ),
        "H1_climb58_given_agl_ge58_T100S_gen3_vs_gen1": two_prop_ztest(
            int(s_gen3_ge58["had_climb_above_58m"].sum()), len(s_gen3_ge58),
            int(s_gen1_ge58["had_climb_above_58m"].sum()), len(s_gen1_ge58),
        ),
        "H1_T100S_gen2_rollout_post2026_05_vs_pre": two_prop_ztest(
            int((t100s_all[t100s_all["era"] != "pre_2026_05"]["radar_regime"] == "gen2_wgs84_asl_fallback").sum()),
            int((t100s_all["era"] != "pre_2026_05").sum()),
            int((t100s_all[t100s_all["era"] == "pre_2026_05"]["radar_regime"] == "gen2_wgs84_asl_fallback").sum()),
            int((t100s_all["era"] == "pre_2026_05").sum()),
        ),
        "H2_agl_gt120_T100S_vs_T100": two_prop_ztest(
            int((s_dem["true_agl_max_m"] > 120.0).sum()), len(s_dem),
            int((t_dem["true_agl_max_m"] > 120.0).sum()), len(t_dem),
        ),
        "H2_agl_gt120_T100S_post2026_05_vs_pre": two_prop_ztest(
            int((s_post["true_agl_max_m"] > 120.0).sum()), len(s_post),
            int((s_pre["true_agl_max_m"] > 120.0).sum()), len(s_pre),
        ),
        "H2_T100S_downhill_vs_uphill_gt120": two_prop_ztest(
            int((s_dem["true_agl_downhill_max_m"].dropna() > 120.0).sum()), int(s_dem["true_agl_downhill_max_m"].notna().sum()),
            int((s_dem["true_agl_uphill_max_m"].dropna() > 120.0).sum()), int(s_dem["true_agl_uphill_max_m"].notna().sum()),
        ),
        "H2_T100_downhill_vs_uphill_gt120": two_prop_ztest(
            int((t_dem["true_agl_downhill_max_m"].dropna() > 120.0).sum()), int(t_dem["true_agl_downhill_max_m"].notna().sum()),
            int((t_dem["true_agl_uphill_max_m"].dropna() > 120.0).sum()), int(t_dem["true_agl_uphill_max_m"].notna().sum()),
        ),
    }

    print("[3/4] Parsing national 10 Hz load-state altitude counters ...")
    alt_npz_path = OUT / "national_frame_alt_counters.npz"
    nat_10hz_loadstate = {}
    if alt_npz_path.exists():
        alt = np.load(alt_npz_path)
        for mi, mname in [(0, "T100S"), (1, "T100")]:
            nat_10hz_loadstate[mname] = {"by_era_x_load_state": {}, "overall_by_load_state": {}}
            for lsi, lsname in [(0, "empty"), (1, "loaded")]:
                fa = int(alt["frames_air"][mi, :, lsi].sum())
                r20 = int(alt["frames_radar_20_55"][mi, :, lsi].sum())
                r20c = int(alt["frames_radar_20_55_climb"][mi, :, lsi].sum())
                r55 = int(alt["frames_radar_55_60"][mi, :, lsi].sum())
                r55c = int(alt["frames_radar_55_60_climb"][mi, :, lsi].sum())
                r60 = int(alt["frames_radar_gt60"][mi, :, lsi].sum())
                r58c = int(alt["frames_radar_gt58_climb"][mi, :, lsi].sum())
                rh450 = int(alt["frames_relh_gt450"][mi, :, lsi].sum())
                rh480 = int(alt["frames_relh_gt480"][mi, :, lsi].sum())
                rh495 = int(alt["frames_relh_495_500"][mi, :, lsi].sum())
                rh500 = int(alt["frames_relh_gt500"][mi, :, lsi].sum())
                s_any = int(alt["sorties_any"][mi, :, lsi].sum())
                s_cl58 = int(alt["sorties_radar_gt58_climb"][mi, :, lsi].sum())
                s_rh480 = int(alt["sorties_relh_gt480"][mi, :, lsi].sum())
                s_rh500 = int(alt["sorties_relh_gt500"][mi, :, lsi].sum())
                nat_10hz_loadstate[mname]["overall_by_load_state"][lsname] = {
                    "n_air_frames": fa,
                    "n_sorties_with_state": s_any,
                    "pct_climb_when_radar_20_55m": round(100.0 * r20c / max(r20, 1), 2),
                    "pct_climb_when_radar_55_60m": round(100.0 * r55c / max(r55, 1), 2),
                    "frames_radar_gt58_climb": r58c,
                    "frames_radar_60_140m": r60,
                    "sorties_radar_gt58_climb_pct": round(100.0 * s_cl58 / max(s_any, 1), 2),
                    "frames_relh_gt450": rh450,
                    "frames_relh_gt480": rh480,
                    "frames_relh_495_500": rh495,
                    "frames_relh_gt500": rh500,
                    "sorties_relh_gt480": s_rh480,
                    "sorties_relh_gt500": s_rh500,
                }
            for ei, ename in enumerate(DATE_ERAS):
                nat_10hz_loadstate[mname]["by_era_x_load_state"][ename] = {}
                for lsi, lsname in [(0, "empty"), (1, "loaded")]:
                    fa = int(alt["frames_air"][mi, ei, lsi])
                    r20 = int(alt["frames_radar_20_55"][mi, ei, lsi])
                    r20c = int(alt["frames_radar_20_55_climb"][mi, ei, lsi])
                    r55 = int(alt["frames_radar_55_60"][mi, ei, lsi])
                    r55c = int(alt["frames_radar_55_60_climb"][mi, ei, lsi])
                    s_any = int(alt["sorties_any"][mi, ei, lsi])
                    s_cl58 = int(alt["sorties_radar_gt58_climb"][mi, ei, lsi])
                    nat_10hz_loadstate[mname]["by_era_x_load_state"][ename][lsname] = {
                        "n_air_frames": fa,
                        "n_sorties_with_state": s_any,
                        "pct_climb_when_radar_20_55m": round(100.0 * r20c / max(r20, 1), 2),
                        "pct_climb_when_radar_55_60m": round(100.0 * r55c / max(r55, 1), 2),
                        "sorties_radar_gt58_climb_pct": round(100.0 * s_cl58 / max(s_any, 1), 2),
                        "frames_relh_gt480": int(alt["frames_relh_gt480"][mi, ei, lsi]),
                        "frames_relh_gt500": int(alt["frames_relh_gt500"][mi, ei, lsi]),
                    }

    print("[4/4] Analyzing 10 Hz radar-AGL datasets ...")
    fidx_meta = lift[["rid", "drone_type", "work_date", "radar_regime"]].drop_duplicates("rid")
    scenes20_res = analyze_10hz_radar_parquet(DB / "downward_radar_agl/scenes20_10hz_radar_agl.parquet", "scenes20_10hz_radar_agl", fidx_meta)
    expert_res = analyze_10hz_radar_parquet(DB / "downward_radar_agl/expert_10hz_radar_agl.parquet", "expert_10hz_radar_agl", fidx_meta)
    a0068_res = analyze_pilot_a0068_native()

    recommended_regimes = {
        "unconstrained_test": {
            "alias_v24": "none",
            "alt_hard_cap_m": None,
            "rel_h_hard_cap_m": None,
            "radar_soft_start_m": None,
            "radar_soft_penalty_yuan_per_m_s": 0.0,
            "asymmetric_climb_cap_m": None,
            "radar_handoff_mode": "ideal_dem",
            "rationale": "Physics ablation / unconstrained diagnostic mode only; never use for production policy claims.",
        },
        "legacy_t100_asym60": {
            "alias_v24": "t100_asym60_cap120",
            "alt_hard_cap_m": None,
            "alt_soft_warn_m": 120.0,
            "rel_h_hard_cap_m": 500.0,
            "radar_soft_start_m": 58.8,
            "radar_soft_penalty_yuan_per_m_s": 0.004,
            "asymmetric_climb_cap_m": 58.8,
            "radar_handoff_mode": "gen1_frozen_cap",
            "rationale": "Calibrated to T100 (0% Gen-2 across all eras) and pre-2026-05 T100S Gen-1 firmware: mmWave freezes at ~58.8-59.3m, asymmetric climb restriction near 58.8m while passive valley-crossing AGL > 120m occurs in mountain terrain; 500m rel_h is strict hard cap.",
        },
        "empirical_t100s_2026_gen3": {
            "alias_v24": "t100s_120m_soft60",
            "alt_hard_cap_m": 120.0,
            "alt_hard_cap_applies_to": "active_climb_or_regulatory",
            "allow_passive_valley_crossing_agl": True,
            "passive_valley_agl_cap_m": 220.0,
            "rel_h_hard_cap_m": 500.0,
            "radar_soft_start_m": 58.8,
            "radar_soft_penalty_yuan_per_m_s": 0.004,
            "asymmetric_climb_cap_m": None,
            "radar_handoff_mode": "gen3_dem30m_virtual_agl",
            "rationale": "Recommended default for T100S 2026+ deployment: mmWave lock <=58.8m transitions smoothly to onboard 30m DEM virtual AGL (f14=8, observed up to ~118.3m); no 60m climb wall; regulatory 120m AGL ceiling enforced on active climb while distinguishing passive ridge-to-valley AGL excursions; 500m rel_h strict firmware hard cap (0/79,417 exceedances, max 499.9m).",
        },
        "regulatory_caac_120m_strict": {
            "alt_hard_cap_m": 120.0,
            "allow_passive_valley_crossing_agl": False,
            "rel_h_hard_cap_m": 500.0,
            "radar_soft_start_m": 58.8,
            "radar_soft_penalty_yuan_per_m_s": 0.006,
            "asymmetric_climb_cap_m": None,
            "radar_handoff_mode": "gen3_dem30m_virtual_agl",
            "rationale": "Strict CAAC Class-G 120m true-AGL compliance mode (hard shield even during valley crossings) for conservative safety-certified RL evaluation.",
        },
        "caac_agri_30m": {
            "alias_v24": "caac_agri_30m",
            "alt_hard_cap_m": 30.0,
            "rel_h_hard_cap_m": 500.0,
            "radar_soft_start_m": None,
            "radar_soft_penalty_yuan_per_m_s": 0.0,
            "asymmetric_climb_cap_m": None,
            "radar_handoff_mode": "mmwave_only",
            "rationale": "Strict agricultural low-altitude regulatory sensitivity regime (30m AGL cap).",
        },
    }

    output = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "strict_model_separation": True,
            "elapsed_s": round(time.time() - t0, 2),
        },
        "all_ops_226k_relh500_check": all_t100_check,
        "national_lift_79417_sortie_level": national,
        "national_10hz_load_state_counters": nat_10hz_loadstate,
        "significance_tests": sig_tests,
        "scenes20_10hz_radar_agl": scenes20_res,
        "expert_10hz_radar_agl": expert_res,
        "pilot_a0068_native_f12_f14": a0068_res,
        "recommended_v26_alt_limit_regimes": recommended_regimes,
    }

    out_path = OUT / "alt_limit_hypotheses.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB) in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
