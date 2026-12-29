#!/usr/bin/env python3
"""
Parallel Lane 4 — Objective 1 (National Empirical Propulsion & Kinematic Envelope)
+ Frame-Level Load-State Altitude Counters for Objective 2.

Strictly separates T100S and T100. Read-only on /data/dji_agras_db_20261219/.
CPU-only (no GPU touch). Uses 36 worker processes across 153 lift shards (~398.7M frames).
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

DB = Path("/data/dji_agras_db_20261219")
OUT = Path("/data/swapwam_v26_national_56645")
OUT.mkdir(parents=True, exist_ok=True)

NOMINAL_WH = 2152.5  # 1x DB2160 (2.1525 kWh) for both T100S and T100
WH_PER_PP = NOMINAL_WH / 100.0  # 21.525 Wh per 1% SOC

PAYLOAD_BINS = [
    ("empty_0_15", 0.0, 15.0),
    ("light_15_40", 15.0, 40.0),
    ("med_40_65", 40.0, 65.0),
    ("std_65_80", 65.0, 80.0),
    ("heavy_80_95", 80.0, 95.0),
    ("extreme_95p", 95.0, 200.01),
]
N_PB = len(PAYLOAD_BINS)

SOC_BINS = [
    ("soc_lt30", 0.0, 30.0),
    ("soc_30_50", 30.0, 50.0),
    ("soc_50_75", 50.0, 75.0),
    ("soc_ge75", 75.0, 101.0),
]
N_SB = len(SOC_BINS)

# Fine histogram specifications: (name, low, high, n_bins)
HIST_SPECS = {
    "v_xy_air": (0.0, 22.0, 440),       # 0.05 m/s
    "v_xy_active": (0.0, 22.0, 440),    # 0.05 m/s (vxy > 1.0)
    "v_up": (0.0, 12.0, 240),           # 0.05 m/s (vup > 0.2)
    "v_down": (0.0, 12.0, 240),         # 0.05 m/s (-vup > 0.2)
    "a_tan_abs": (0.0, 12.0, 240),      # 0.05 m/s^2
    "a_tan_pos": (0.0, 12.0, 240),      # 0.05 m/s^2 (a_tan > 0.1)
    "a_tan_neg": (0.0, 12.0, 240),      # 0.05 m/s^2 (-a_tan > 0.1)
    "a_z_abs": (0.0, 10.0, 200),        # 0.05 m/s^2
    "a_z_up": (0.0, 10.0, 200),         # 0.05 m/s^2 (a_z > 0.1)
    "load_kg": (0.0, 160.0, 320),       # 0.5 kg
    "dsoc_per_min": (0.0, 25.0, 250),   # 0.1 pp/min (sortie-cell level)
}
METRIC_NAMES = list(HIST_SPECS.keys())

DATE_ERAS = ["pre_2026_05", "2026_05_to_10", "2026_11_plus"]


def date_to_era(work_date: str) -> int:
    s = str(work_date or "")[:10]
    if s < "2026-05-01":
        return 0
    if s < "2026-10-30":
        return 1
    return 2


def add_weighted_hist(hist: np.ndarray, vals: np.ndarray, low: float, high: float, n_bins: int, weight_total: float = 1.0) -> None:
    n = vals.size
    if n == 0:
        return
    scale = n_bins / (high - low)
    idx = np.floor((vals - low) * scale).astype(np.int64)
    np.clip(idx, 0, n_bins - 1, out=idx)
    counts = np.bincount(idx, minlength=n_bins)
    hist += counts * (weight_total / n)


def hist_quantiles(hist: np.ndarray, low: float, high: float, qs=(0.50, 0.90, 0.95, 0.99)) -> Dict[str, float]:
    total = float(hist.sum())
    if total <= 0:
        return {"n_eff": 0.0, "mean": None, "p50": None, "p90": None, "p95": None, "p99": None}
    n_bins = hist.size
    step = (high - low) / n_bins
    centers = low + (np.arange(n_bins) + 0.5) * step
    mean_v = float(np.dot(hist, centers) / total)
    cdf = np.cumsum(hist) / total
    out = {"n_eff": round(total, 1), "mean": round(mean_v, 4)}
    edges = np.linspace(low, high, n_bins + 1)
    for q in qs:
        k = int(np.searchsorted(cdf, q))
        if k >= n_bins:
            val = high
        else:
            c_prev = 0.0 if k == 0 else float(cdf[k - 1])
            c_curr = float(cdf[k])
            frac = (q - c_prev) / max(c_curr - c_prev, 1e-12)
            val = float(edges[k] + np.clip(frac, 0.0, 1.0) * step)
        label = f"p{int(round(q * 100))}"
        out[label] = round(val, 4)
    return out


def init_hist_dict() -> Dict[str, np.ndarray]:
    # Shape: (2 models, 2 cohorts [0=full_qc, 1=v2_base_qc], N_PB, N_SB, n_bins)
    return {
        m: np.zeros((2, 2, N_PB, N_SB, HIST_SPECS[m][2]), dtype=np.float64)
        for m in METRIC_NAMES
    }


def init_alt_arrays() -> Dict[str, np.ndarray]:
    # Shape: (2 models, 3 eras, 2 load_states [0=empty, 1=loaded])
    return {
        "frames_total": np.zeros((2, 3, 2), dtype=np.int64),
        "frames_air": np.zeros((2, 3, 2), dtype=np.int64),
        "frames_relh_gt450": np.zeros((2, 3, 2), dtype=np.int64),
        "frames_relh_gt480": np.zeros((2, 3, 2), dtype=np.int64),
        "frames_relh_495_500": np.zeros((2, 3, 2), dtype=np.int64),
        "frames_relh_gt500": np.zeros((2, 3, 2), dtype=np.int64),
        "frames_radar_55_60": np.zeros((2, 3, 2), dtype=np.int64),
        "frames_radar_gt60": np.zeros((2, 3, 2), dtype=np.int64),
        "frames_radar_55_60_climb": np.zeros((2, 3, 2), dtype=np.int64),
        "frames_radar_gt58_climb": np.zeros((2, 3, 2), dtype=np.int64),
        "frames_radar_20_55": np.zeros((2, 3, 2), dtype=np.int64),
        "frames_radar_20_55_climb": np.zeros((2, 3, 2), dtype=np.int64),
        "relh_tail_hist": np.zeros((2, 3, 2, 120), dtype=np.int64),  # [400, 520) 1m bins
        "radar_mid_hist": np.zeros((2, 3, 2, 100), dtype=np.int64),  # [40, 140) 1m bins
        "sorties_relh_gt480": np.zeros((2, 3, 2), dtype=np.int64),
        "sorties_relh_gt500": np.zeros((2, 3, 2), dtype=np.int64),
        "sorties_radar_gt58_climb": np.zeros((2, 3, 2), dtype=np.int64),
        "sorties_any": np.zeros((2, 3, 2), dtype=np.int64),
    }


def process_shard_batch(args: Tuple[List[str], Dict[str, Tuple[int, int, int, str]]]):
    shard_paths, rid_meta = args
    hists = init_hist_dict()
    cell_sorties = np.zeros((2, 2, N_PB, N_SB), dtype=np.int64)
    cell_frames = np.zeros((2, 2, N_PB, N_SB), dtype=np.int64)
    # Also store collapsed load_state (0=empty, 1=loaded) x soc_bin histograms for equal-sortie-weighting at empty/loaded level!
    ls_hists = {
        m: np.zeros((2, 2, 2, N_SB, HIST_SPECS[m][2]), dtype=np.float64)
        for m in METRIC_NAMES
    }
    ls_sorties = np.zeros((2, 2, 2, N_SB), dtype=np.int64)
    # Collapsed payload_bin x all_soc (equal-sortie-weighted across all SOC!)
    pb_hists = {
        m: np.zeros((2, 2, N_PB, HIST_SPECS[m][2]), dtype=np.float64)
        for m in METRIC_NAMES
    }
    pb_sorties = np.zeros((2, 2, N_PB), dtype=np.int64)

    alt = init_alt_arrays()
    sortie_rows = []
    # For account-level CV: store per-(owner_hash, model, payload_bin, soc_bin) sortie-level summaries?
    # Better: accumulate compact per-(owner_hash, model, load_state, soc_bin) & per-(owner_hash, model, payload_bin) histograms?
    # No, even cleaner: collect a compact list of (rid, model, owner_hash, pb, sb, vxy_p50, vxy_p90, vxy_p95, vup_p90, vup_p95, vdn_p90, vdn_p95, atan_p90, atan_p95, az_p90, az_p95, q_p50, q_p95, q_max, dsoc_pm, n_fr)
    # Wait: 78,900 sorties x ~6 active (pb, sb) cells = ~470k tiny tuples -> super fast and gives exact sortie-level AND account-level CV across ALL strata!
    cell_records = []

    cols = ["rid", "t_s", "rel_h_m", "radar_alt_m", "vxy", "vup", "soc_pct", "load_kg", "mode"]
    sentinel_load_frames = 0
    total_target_frames = 0

    for sp in shard_paths:
        tbl = pq.read_table(sp, columns=cols)
        rid_arr = tbl["rid"].to_numpy(zero_copy_only=False)
        if len(rid_arr) == 0:
            continue

        # Find contiguous rid blocks
        change = np.empty(len(rid_arr), dtype=bool)
        change[0] = True
        change[1:] = rid_arr[1:] != rid_arr[:-1]
        starts = np.flatnonzero(change)
        ends = np.append(starts[1:], len(rid_arr))

        t_all = tbl["t_s"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        relh_all = tbl["rel_h_m"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        rad_all = tbl["radar_alt_m"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        vxy_all = tbl["vxy"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        vup_all = tbl["vup"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        soc_all = tbl["soc_pct"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        load_all = tbl["load_kg"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)

        for s_idx, e_idx in zip(starts, ends):
            rid = str(rid_arr[s_idx])
            meta = rid_meta.get(rid)
            if meta is None:
                continue
            model_i, is_v2_ref, era_i, owner_hash = meta

            t = t_all[s_idx:e_idx]
            n_fr = t.size
            if n_fr < 20:
                continue
            total_target_frames += n_fr

            relh = relh_all[s_idx:e_idx]
            rad = rad_all[s_idx:e_idx]
            vxy = vxy_all[s_idx:e_idx]
            vup = vup_all[s_idx:e_idx]
            soc = soc_all[s_idx:e_idx]
            load_raw = load_all[s_idx:e_idx]

            # Valid load mask (filter out +-327.66 int16 sentinel)
            load_valid = np.isfinite(load_raw) & (load_raw >= -5.0) & (load_raw <= 200.0)
            sentinel_load_frames += int(n_fr - np.count_nonzero(load_valid))
            load_clean = np.where(load_valid, np.maximum(load_raw, 0.0), np.nan)

            # Airborne mask
            air = (relh > 2.0) | (vxy > 0.8) | (np.abs(vup) > 0.5)
            n_air = int(np.count_nonzero(air))
            if n_air < 10:
                continue

            # Smoothed 0.4s central-difference accelerations
            a_tan = np.full(n_fr, np.nan, dtype=np.float64)
            a_z = np.full(n_fr, np.nan, dtype=np.float64)
            if n_fr >= 5:
                dt4 = t[4:] - t[:-4]
                ok4 = (dt4 >= 0.35) & (dt4 <= 0.45)
                if np.any(ok4):
                    at = np.where(ok4, (vxy[4:] - vxy[:-4]) / np.where(ok4, dt4, 1.0), np.nan)
                    az = np.where(ok4, (vup[4:] - vup[:-4]) / np.where(ok4, dt4, 1.0), np.nan)
                    at = np.where(np.abs(at) <= 15.0, at, np.nan)
                    az = np.where(np.abs(az) <= 12.0, az, np.nan)
                    a_tan[2:-2] = at
                    a_z[2:-2] = az

            # Step dt and monotonic SOC drop per step (eliminates T100 +-1% CAN-bus boundary flicker)
            dt1 = np.zeros(n_fr, dtype=np.float64)
            dsoc1 = np.zeros(n_fr, dtype=np.float64)
            valid_soc_pts = np.isfinite(soc) & (soc > 0.0) & (soc <= 100.0)
            has_valid_soc_sortie = False
            if np.count_nonzero(valid_soc_pts) >= 20:
                s_valid = soc[valid_soc_pts]
                if (float(s_valid[0]) - float(s_valid[-1])) >= 2.0:
                    has_valid_soc_sortie = True
            if n_fr >= 2:
                d_t = t[1:] - t[:-1]
                valid_dt = (d_t >= 0.05) & (d_t <= 0.25)
                dt1[1:] = np.where(valid_dt, d_t, 0.0)
                if has_valid_soc_sortie:
                    # Monotonic running minimum on valid positive SOC samples (exact net drop without +-1% flicker)
                    soc_pos = np.where(valid_soc_pts, soc, np.inf)
                    soc_mono = np.minimum.accumulate(soc_pos)
                    d_s = soc_mono[:-1] - soc_mono[1:]
                    valid_ds = valid_dt & np.isfinite(soc_mono[:-1]) & np.isfinite(soc_mono[1:]) & (d_s > 0.0) & (d_s <= 5.0)
                    dsoc1[1:] = np.where(valid_ds, d_s, 0.0)

            # Frame-level bins
            # payload_bin: 0..5, -1 if invalid
            pb_arr = np.full(n_fr, -1, dtype=np.int8)
            valid_air_load = air & load_valid
            if np.any(valid_air_load):
                lc = load_clean[valid_air_load]
                pb_v = np.zeros(lc.size, dtype=np.int8)
                pb_v[lc >= 15.0] = 1
                pb_v[lc >= 40.0] = 2
                pb_v[lc >= 65.0] = 3
                pb_v[lc >= 80.0] = 4
                pb_v[lc >= 95.0] = 5
                pb_arr[valid_air_load] = pb_v

            # soc_bin: 0..3, -1 if invalid
            sb_arr = np.full(n_fr, -1, dtype=np.int8)
            valid_soc = np.isfinite(soc) & (soc > 0.0) & (soc <= 100.0)
            if np.any(valid_soc):
                sv = soc[valid_soc]
                sb_v = np.zeros(sv.size, dtype=np.int8)
                sb_v[sv >= 30.0] = 1
                sb_v[sv >= 50.0] = 2
                sb_v[sv >= 75.0] = 3
                sb_arr[valid_soc] = sb_v

            # Load state for ALL valid-load frames (empty=0, loaded=1)
            ls_arr = np.where(pb_arr == 0, 0, np.where(pb_arr >= 1, 1, -1))

            # --- Objective 2 frame-level altitude counters by (model, era, load_state) ---
            for ls_i in (0, 1):
                m_ls = (ls_arr == ls_i)
                cnt_ls = int(np.count_nonzero(m_ls))
                if cnt_ls == 0:
                    continue
                alt["frames_total"][model_i, era_i, ls_i] += cnt_ls
                alt["frames_air"][model_i, era_i, ls_i] += cnt_ls
                alt["sorties_any"][model_i, era_i, ls_i] += 1

                rh_ls = relh[m_ls]
                rd_ls = rad[m_ls]
                vu_ls = vup[m_ls]

                c450 = int(np.count_nonzero(rh_ls > 450.0))
                c480 = int(np.count_nonzero(rh_ls > 480.0))
                c495 = int(np.count_nonzero((rh_ls >= 495.0) & (rh_ls <= 500.0)))
                c500 = int(np.count_nonzero(rh_ls > 500.0))
                alt["frames_relh_gt450"][model_i, era_i, ls_i] += c450
                alt["frames_relh_gt480"][model_i, era_i, ls_i] += c480
                alt["frames_relh_495_500"][model_i, era_i, ls_i] += c495
                alt["frames_relh_gt500"][model_i, era_i, ls_i] += c500
                if c480 > 0:
                    alt["sorties_relh_gt480"][model_i, era_i, ls_i] += 1
                if c500 > 0:
                    alt["sorties_relh_gt500"][model_i, era_i, ls_i] += 1

                tail_rh = rh_ls[(rh_ls >= 400.0) & (rh_ls < 520.0)]
                if tail_rh.size > 0:
                    b_rh = np.floor(tail_rh - 400.0).astype(np.int64)
                    np.clip(b_rh, 0, 119, out=b_rh)
                    alt["relh_tail_hist"][model_i, era_i, ls_i] += np.bincount(b_rh, minlength=120)

                m_r20_55 = (rd_ls >= 20.0) & (rd_ls < 55.0)
                m_r55_60 = (rd_ls >= 55.0) & (rd_ls <= 60.0)
                m_rgt60 = (rd_ls > 60.0) & (rd_ls < 140.0)  # filter out ASL jumps >= 140m here
                m_rgt58_climb = (rd_ls >= 58.0) & (rd_ls < 140.0) & (vu_ls > 0.3)
                c_r20_55 = int(np.count_nonzero(m_r20_55))
                c_r20_55_cl = int(np.count_nonzero(m_r20_55 & (vu_ls > 0.3)))
                c_r55_60 = int(np.count_nonzero(m_r55_60))
                c_r55_60_cl = int(np.count_nonzero(m_r55_60 & (vu_ls > 0.3)))
                c_rgt60 = int(np.count_nonzero(m_rgt60))
                c_rgt58_cl = int(np.count_nonzero(m_rgt58_climb))

                alt["frames_radar_20_55"][model_i, era_i, ls_i] += c_r20_55
                alt["frames_radar_20_55_climb"][model_i, era_i, ls_i] += c_r20_55_cl
                alt["frames_radar_55_60"][model_i, era_i, ls_i] += c_r55_60
                alt["frames_radar_55_60_climb"][model_i, era_i, ls_i] += c_r55_60_cl
                alt["frames_radar_gt60"][model_i, era_i, ls_i] += c_rgt60
                alt["frames_radar_gt58_climb"][model_i, era_i, ls_i] += c_rgt58_cl
                if c_rgt58_cl >= 5:
                    alt["sorties_radar_gt58_climb"][model_i, era_i, ls_i] += 1

                mid_rd = rd_ls[(rd_ls >= 40.0) & (rd_ls < 140.0)]
                if mid_rd.size > 0:
                    b_rd = np.floor(mid_rd - 40.0).astype(np.int64)
                    np.clip(b_rd, 0, 99, out=b_rd)
                    alt["radar_mid_hist"][model_i, era_i, ls_i] += np.bincount(b_rd, minlength=100)

            # --- Objective 1: Helper to populate histograms for a mask ---
            cohorts_to_fill = (0, 1) if is_v2_ref else (0,)

            def fill_hist_bundle(target_hists, idx_tuple, mask):
                vx_m = vxy[mask]
                vu_m = vup[mask]
                at_m = a_tan[mask]
                az_m = a_z[mask]
                ld_m = load_clean[mask]

                add_weighted_hist(target_hists["v_xy_air"][idx_tuple], vx_m, *HIST_SPECS["v_xy_air"])
                vx_act = vx_m[vx_m > 1.0]
                if vx_act.size >= 5:
                    add_weighted_hist(target_hists["v_xy_active"][idx_tuple], vx_act, *HIST_SPECS["v_xy_active"])
                vu_pos = vu_m[vu_m > 0.2]
                if vu_pos.size >= 5:
                    add_weighted_hist(target_hists["v_up"][idx_tuple], vu_pos, *HIST_SPECS["v_up"])
                vu_neg = -vu_m[vu_m < -0.2]
                if vu_neg.size >= 5:
                    add_weighted_hist(target_hists["v_down"][idx_tuple], vu_neg, *HIST_SPECS["v_down"])

                at_ok = at_m[np.isfinite(at_m)]
                if at_ok.size >= 5:
                    add_weighted_hist(target_hists["a_tan_abs"][idx_tuple], np.abs(at_ok), *HIST_SPECS["a_tan_abs"])
                    at_p = at_ok[at_ok > 0.1]
                    if at_p.size >= 5:
                        add_weighted_hist(target_hists["a_tan_pos"][idx_tuple], at_p, *HIST_SPECS["a_tan_pos"])
                    at_n = -at_ok[at_ok < -0.1]
                    if at_n.size >= 5:
                        add_weighted_hist(target_hists["a_tan_neg"][idx_tuple], at_n, *HIST_SPECS["a_tan_neg"])

                az_ok = az_m[np.isfinite(az_m)]
                if az_ok.size >= 5:
                    add_weighted_hist(target_hists["a_z_abs"][idx_tuple], np.abs(az_ok), *HIST_SPECS["a_z_abs"])
                    az_p = az_ok[az_ok > 0.1]
                    if az_p.size >= 5:
                        add_weighted_hist(target_hists["a_z_up"][idx_tuple], az_p, *HIST_SPECS["a_z_up"])

                add_weighted_hist(target_hists["load_kg"][idx_tuple], ld_m, *HIST_SPECS["load_kg"])

                # Exact monotonic-step SOC burn rate (pp/min) for SOC-valid sorties with >= 20s valid dt
                if has_valid_soc_sortie:
                    dur_s = float(dt1[mask].sum())
                    if dur_s >= 20.0:
                        ds_sum = float(dsoc1[mask].sum())
                        rate_pm = ds_sum / (dur_s / 60.0)
                        if 0.0 <= rate_pm <= 25.0:
                            add_weighted_hist(
                                target_hists["dsoc_per_min"][idx_tuple],
                                np.array([rate_pm], dtype=np.float64),
                                *HIST_SPECS["dsoc_per_min"],
                            )

            # 1a. Full (payload_bin x soc_bin) grid
            for pb_i in range(N_PB):
                m_pb = (pb_arr == pb_i)
                cnt_pb = int(np.count_nonzero(m_pb))
                if cnt_pb < 10:
                    continue
                for coh in cohorts_to_fill:
                    pb_sorties[model_i, coh, pb_i] += 1
                    fill_hist_bundle(pb_hists, (model_i, coh, pb_i), m_pb)

                for sb_i in range(N_SB):
                    m_cell = m_pb & (sb_arr == sb_i)
                    cnt_cell = int(np.count_nonzero(m_cell))
                    if cnt_cell < 10:
                        continue
                    for coh in cohorts_to_fill:
                        cell_sorties[model_i, coh, pb_i, sb_i] += 1
                        cell_frames[model_i, coh, pb_i, sb_i] += cnt_cell
                        fill_hist_bundle(hists, (model_i, coh, pb_i, sb_i), m_cell)

                    # Record sortie-cell summary for held-out account CV (only if >= 20 frames = 2s)
                    if cnt_cell >= 20:
                        vx_c = vxy[m_cell]
                        vx_act_c = vx_c[vx_c > 1.0]
                        vu_c = vup[m_cell]
                        vu_p = vu_c[vu_c > 0.2]
                        vu_n = -vu_c[vu_c < -0.2]
                        at_c = a_tan[m_cell]
                        at_c = np.abs(at_c[np.isfinite(at_c)])
                        az_c = a_z[m_cell]
                        az_c = np.abs(az_c[np.isfinite(az_c)])
                        ld_c = load_clean[m_cell]
                        dur_c = float(dt1[m_cell].sum())
                        dsoc_pm = float(dsoc1[m_cell].sum()) / (dur_c / 60.0) if (has_valid_soc_sortie and dur_c >= 20.0) else np.nan
                        if np.isfinite(dsoc_pm) and dsoc_pm > 25.0:
                            dsoc_pm = np.nan

                        vx_q = np.quantile(vx_act_c, [0.5, 0.9, 0.95]) if vx_act_c.size >= 10 else [np.nan, np.nan, np.nan]
                        vu_q = np.quantile(vu_p, [0.5, 0.9, 0.95]) if vu_p.size >= 10 else [np.nan, np.nan, np.nan]
                        vd_q = np.quantile(vu_n, [0.5, 0.9, 0.95]) if vu_n.size >= 10 else [np.nan, np.nan, np.nan]
                        at_q = np.quantile(at_c, [0.5, 0.9, 0.95]) if at_c.size >= 10 else [np.nan, np.nan, np.nan]
                        az_q = np.quantile(az_c, [0.5, 0.9, 0.95]) if az_c.size >= 10 else [np.nan, np.nan, np.nan]
                        ld_q = np.quantile(ld_c, [0.5, 0.95])
                        cell_records.append((
                            model_i, is_v2_ref, owner_hash, pb_i, sb_i, cnt_cell,
                            float(vx_q[0]), float(vx_q[1]), float(vx_q[2]),
                            float(vu_q[0]), float(vu_q[1]), float(vu_q[2]),
                            float(vd_q[0]), float(vd_q[1]), float(vd_q[2]),
                            float(at_q[1]), float(at_q[2]),
                            float(az_q[1]), float(az_q[2]),
                            float(ld_q[0]), float(ld_q[1]), float(np.max(ld_c)),
                            float(dsoc_pm),
                        ))

            # 1b. Collapsed (load_state x soc_bin) grid
            for ls_i in (0, 1):
                m_ls = (ls_arr == ls_i)
                if np.count_nonzero(m_ls) < 10:
                    continue
                for sb_i in range(N_SB):
                    m_lss = m_ls & (sb_arr == sb_i)
                    if np.count_nonzero(m_lss) < 10:
                        continue
                    for coh in cohorts_to_fill:
                        ls_sorties[model_i, coh, ls_i, sb_i] += 1
                        fill_hist_bundle(ls_hists, (model_i, coh, ls_i, sb_i), m_lss)

            # --- Per-sortie summary row ---
            m_emp = (ls_arr == 0)
            m_lod = (ls_arr == 1)
            ld_air = load_clean[valid_air_load]
            q_max = float(np.max(ld_air)) if ld_air.size > 0 else np.nan
            q_p95 = float(np.quantile(ld_air, 0.95)) if ld_air.size > 0 else np.nan
            q_med_lod = float(np.median(load_clean[m_lod])) if np.any(m_lod) else np.nan
            q_gt95 = int(np.count_nonzero(ld_air >= 95.0)) if ld_air.size > 0 else 0
            q_gt100 = int(np.count_nonzero(ld_air >= 100.0)) if ld_air.size > 0 else 0
            q_gt110 = int(np.count_nonzero(ld_air >= 110.0)) if ld_air.size > 0 else 0
            q_gt120 = int(np.count_nonzero(ld_air >= 120.0)) if ld_air.size > 0 else 0

            def quick_stats(msk):
                if np.count_nonzero(msk) < 10:
                    return (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
                vx_s = vxy[msk]
                vx_a = vx_s[vx_s > 1.0]
                vu_s = vup[msk]
                vp = vu_s[vu_s > 0.2]
                vn = -vu_s[vu_s < -0.2]
                at_s = np.abs(a_tan[msk])
                at_s = at_s[np.isfinite(at_s)]
                az_s = np.abs(a_z[msk])
                az_s = az_s[np.isfinite(az_s)]
                dur_m = float(dt1[msk].sum())
                ds_m = float(dsoc1[msk].sum()) / (dur_m / 60.0) if (has_valid_soc_sortie and dur_m >= 20.0) else np.nan
                if np.isfinite(ds_m) and ds_m > 25.0:
                    ds_m = np.nan
                return (
                    float(np.quantile(vx_a, 0.5)) if vx_a.size >= 5 else np.nan,
                    float(np.quantile(vx_a, 0.95)) if vx_a.size >= 5 else np.nan,
                    float(np.quantile(vp, 0.95)) if vp.size >= 5 else np.nan,
                    float(np.quantile(vn, 0.95)) if vn.size >= 5 else np.nan,
                    float(np.quantile(at_s, 0.95)) if at_s.size >= 5 else np.nan,
                    float(np.quantile(az_s, 0.95)) if az_s.size >= 5 else np.nan,
                    float(dur_m),
                    float(ds_m),
                )

            emp_st = quick_stats(m_emp)
            lod_st = quick_stats(m_lod)
            relh_max_e = float(np.max(relh[m_emp])) if np.any(m_emp) else np.nan
            relh_max_l = float(np.max(relh[m_lod])) if np.any(m_lod) else np.nan

            sortie_rows.append((
                rid, model_i, is_v2_ref, era_i, owner_hash, n_fr, n_air,
                float(dt1[air].sum()), float(dsoc1[air].sum()),
                q_med_lod, q_p95, q_max, q_gt95, q_gt100, q_gt110, q_gt120,
                *emp_st, *lod_st, relh_max_e, relh_max_l,
            ))

    return (
        hists, cell_sorties, cell_frames,
        ls_hists, ls_sorties,
        pb_hists, pb_sorties,
        alt, sortie_rows, cell_records,
        sentinel_load_frames, total_target_frames,
    )


def run_yu_a0068_comparison() -> Tuple[pd.DataFrame, Dict]:
    """Compute identical metrics on pilot_A0068 (Yu / Zhushan 658 T100S sorties) for direct comparison."""
    p_path = DB / "downward_radar_agl/pilot_A0068_2026_lift_10hz_native_f12_f14.parquet"
    cols = ["rid", "work_date", "t_s", "rel_h_m", "radar_alt_m", "vxy", "vup", "soc_pct", "load_kg"]
    tbl = pq.read_table(p_path, columns=cols)
    rid_arr = tbl["rid"].to_numpy(zero_copy_only=False)
    wd_arr = tbl["work_date"].to_numpy(zero_copy_only=False)
    t_all = tbl["t_s"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    relh_all = tbl["rel_h_m"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    vxy_all = tbl["vxy"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    vup_all = tbl["vup"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    soc_all = tbl["soc_pct"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    load_all = tbl["load_kg"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)

    change = np.empty(len(rid_arr), dtype=bool)
    change[0] = True
    change[1:] = rid_arr[1:] != rid_arr[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], len(rid_arr))

    # Equal-sortie-weighted histograms for A0068 all (index 0) and Dec 2026 Zhushan (index 1)
    yu_hists = {m: np.zeros((2, N_PB, N_SB, HIST_SPECS[m][2]), dtype=np.float64) for m in METRIC_NAMES}
    yu_pb_hists = {m: np.zeros((2, N_PB, HIST_SPECS[m][2]), dtype=np.float64) for m in METRIC_NAMES}
    yu_pb_sorties = np.zeros((2, N_PB), dtype=np.int64)
    yu_cell_records = []

    for s_idx, e_idx in zip(starts, ends):
        wd = str(wd_arr[s_idx])
        is_dec = 1 if wd >= "2026-12-01" else 0
        t = t_all[s_idx:e_idx]
        n_fr = t.size
        if n_fr < 20:
            continue
        relh = relh_all[s_idx:e_idx]
        vxy = vxy_all[s_idx:e_idx]
        vup = vup_all[s_idx:e_idx]
        soc = soc_all[s_idx:e_idx]
        load_raw = load_all[s_idx:e_idx]

        load_valid = np.isfinite(load_raw) & (load_raw >= -5.0) & (load_raw <= 200.0)
        load_clean = np.where(load_valid, np.maximum(load_raw, 0.0), np.nan)
        air = (relh > 2.0) | (vxy > 0.8) | (np.abs(vup) > 0.5)
        if np.count_nonzero(air) < 10:
            continue

        a_tan = np.full(n_fr, np.nan)
        a_z = np.full(n_fr, np.nan)
        if n_fr >= 5:
            dt4 = t[4:] - t[:-4]
            ok4 = (dt4 >= 0.35) & (dt4 <= 0.45)
            if np.any(ok4):
                at = np.where(ok4, (vxy[4:] - vxy[:-4]) / np.where(ok4, dt4, 1.0), np.nan)
                az = np.where(ok4, (vup[4:] - vup[:-4]) / np.where(ok4, dt4, 1.0), np.nan)
                a_tan[2:-2] = np.where(np.abs(at) <= 15.0, at, np.nan)
                a_z[2:-2] = np.where(np.abs(az) <= 12.0, az, np.nan)

        dt1 = np.zeros(n_fr)
        dsoc1 = np.zeros(n_fr)
        d_t = t[1:] - t[:-1]
        vdt = (d_t >= 0.05) & (d_t <= 0.25)
        dt1[1:] = np.where(vdt, d_t, 0.0)
        vs_ok = np.isfinite(soc) & (soc > 0) & (soc <= 100)
        soc_mono = np.minimum.accumulate(np.where(vs_ok, soc, np.inf))
        d_s = soc_mono[:-1] - soc_mono[1:]
        vds = vdt & np.isfinite(soc_mono[:-1]) & np.isfinite(soc_mono[1:]) & (d_s > 0) & (d_s <= 5.0)
        dsoc1[1:] = np.where(vds, d_s, 0.0)

        pb_arr = np.full(n_fr, -1, dtype=np.int8)
        val = air & load_valid
        if np.any(val):
            lc = load_clean[val]
            pv = np.zeros(lc.size, dtype=np.int8)
            pv[lc >= 15.0] = 1
            pv[lc >= 40.0] = 2
            pv[lc >= 65.0] = 3
            pv[lc >= 80.0] = 4
            pv[lc >= 95.0] = 5
            pb_arr[val] = pv

        sb_arr = np.full(n_fr, -1, dtype=np.int8)
        vs = np.isfinite(soc) & (soc > 0) & (soc <= 100)
        if np.any(vs):
            sv = soc[vs]
            sbv = np.zeros(sv.size, dtype=np.int8)
            sbv[sv >= 30.0] = 1
            sbv[sv >= 50.0] = 2
            sbv[sv >= 75.0] = 3
            sb_arr[vs] = sbv

        subs = (0, 1) if is_dec else (0,)
        for pb_i in range(N_PB):
            m_pb = (pb_arr == pb_i)
            if np.count_nonzero(m_pb) < 10:
                continue
            for si in subs:
                yu_pb_sorties[si, pb_i] += 1
                vx_m = vxy[m_pb]
                vu_m = vup[m_pb]
                at_m = a_tan[m_pb]
                az_m = a_z[m_pb]
                ld_m = load_clean[m_pb]
                add_weighted_hist(yu_pb_hists["v_xy_air"][si, pb_i], vx_m, *HIST_SPECS["v_xy_air"])
                if np.count_nonzero(vx_m > 1.0) >= 5:
                    add_weighted_hist(yu_pb_hists["v_xy_active"][si, pb_i], vx_m[vx_m > 1.0], *HIST_SPECS["v_xy_active"])
                if np.count_nonzero(vu_m > 0.2) >= 5:
                    add_weighted_hist(yu_pb_hists["v_up"][si, pb_i], vu_m[vu_m > 0.2], *HIST_SPECS["v_up"])
                if np.count_nonzero(vu_m < -0.2) >= 5:
                    add_weighted_hist(yu_pb_hists["v_down"][si, pb_i], -vu_m[vu_m < -0.2], *HIST_SPECS["v_down"])
                at_ok = at_m[np.isfinite(at_m)]
                if at_ok.size >= 5:
                    add_weighted_hist(yu_pb_hists["a_tan_abs"][si, pb_i], np.abs(at_ok), *HIST_SPECS["a_tan_abs"])
                az_ok = az_m[np.isfinite(az_m)]
                if az_ok.size >= 5:
                    add_weighted_hist(yu_pb_hists["a_z_abs"][si, pb_i], np.abs(az_ok), *HIST_SPECS["a_z_abs"])
                add_weighted_hist(yu_pb_hists["load_kg"][si, pb_i], ld_m, *HIST_SPECS["load_kg"])
                dur_s = float(dt1[m_pb].sum())
                if dur_s >= 20.0:
                    rpm = float(dsoc1[m_pb].sum()) / (dur_s / 60.0)
                    if 0 <= rpm <= 25:
                        add_weighted_hist(yu_pb_hists["dsoc_per_min"][si, pb_i], np.array([rpm]), *HIST_SPECS["dsoc_per_min"])

            for sb_i in range(N_SB):
                m_c = m_pb & (sb_arr == sb_i)
                cnt = int(np.count_nonzero(m_c))
                if cnt < 20:
                    continue
                vx_c = vxy[m_c]
                vx_a = vx_c[vx_c > 1.0]
                vu_c = vup[m_c]
                vp = vu_c[vu_c > 0.2]
                vn = -vu_c[vu_c < -0.2]
                at_c = np.abs(a_tan[m_c])
                at_c = at_c[np.isfinite(at_c)]
                az_c = np.abs(a_z[m_c])
                az_c = az_c[np.isfinite(az_c)]
                ld_c = load_clean[m_c]
                dur_c = float(dt1[m_c].sum())
                dpm = float(dsoc1[m_c].sum()) / (dur_c / 60.0) if dur_c >= 20.0 else np.nan
                if np.isfinite(dpm) and dpm > 25.0:
                    dpm = np.nan
                vx_q = np.quantile(vx_a, [0.5, 0.9, 0.95]) if vx_a.size >= 10 else [np.nan, np.nan, np.nan]
                vu_q = np.quantile(vp, [0.5, 0.9, 0.95]) if vp.size >= 10 else [np.nan, np.nan, np.nan]
                vd_q = np.quantile(vn, [0.5, 0.9, 0.95]) if vn.size >= 10 else [np.nan, np.nan, np.nan]
                at_q = np.quantile(at_c, [0.5, 0.9, 0.95]) if at_c.size >= 10 else [np.nan, np.nan, np.nan]
                az_q = np.quantile(az_c, [0.5, 0.9, 0.95]) if az_c.size >= 10 else [np.nan, np.nan, np.nan]
                ld_q = np.quantile(ld_c, [0.5, 0.95])
                yu_cell_records.append((
                    is_dec, pb_i, sb_i, cnt,
                    float(vx_q[0]), float(vx_q[1]), float(vx_q[2]),
                    float(vu_q[0]), float(vu_q[1]), float(vu_q[2]),
                    float(vd_q[0]), float(vd_q[1]), float(vd_q[2]),
                    float(at_q[1]), float(at_q[2]),
                    float(az_q[1]), float(az_q[2]),
                    float(ld_q[0]), float(ld_q[1]), float(np.max(ld_c)),
                    float(dpm),
                ))

    yu_cols = [
        "is_dec", "pb", "sb", "n_fr",
        "vxy_p50", "vxy_p90", "vxy_p95",
        "vup_p50", "vup_p90", "vup_p95",
        "vdn_p50", "vdn_p90", "vdn_p95",
        "atan_p90", "atan_p95", "az_p90", "az_p95",
        "q_p50", "q_p95", "q_max", "dsoc_pm",
    ]
    yu_df = pd.DataFrame(yu_cell_records, columns=yu_cols)
    yu_summary = {}
    for si, label in [(0, "A0068_full_2026"), (1, "A0068_dec2026_zhushan")]:
        yu_summary[label] = {}
        for pb_i, (pb_name, _, _) in enumerate(PAYLOAD_BINS):
            yu_summary[label][pb_name] = {
                "n_sorties": int(yu_pb_sorties[si, pb_i]),
                **{
                    m: hist_quantiles(yu_pb_hists[m][si, pb_i], *HIST_SPECS[m][:2])
                    for m in ["v_xy_air", "v_xy_active", "v_up", "v_down", "a_tan_abs", "a_z_abs", "load_kg", "dsoc_per_min"]
                },
            }
    return yu_df, yu_summary


def heldout_account_cv(cell_df: pd.DataFrame, yu_df: pd.DataFrame, pooled_owners: set) -> Dict:
    """
    Group 5-Fold CV by owner_hash (strictly separating T100S and T100).
    Excludes single-bucket anonymous pools (s41/115_legacy) from per-account CV folds
    so every held-out fold is composed of genuine individual accounts, AND reports
    national-envelope vs Yu(A0068)-envelope out-of-account prediction error on T100S!
    """
    metrics = [
        ("vxy_p50", "v_xy P50 (m/s)"),
        ("vxy_p90", "v_xy P90 (m/s)"),
        ("vxy_p95", "v_xy P95 (m/s)"),
        ("vup_p90", "v_up P90 (m/s)"),
        ("vup_p95", "v_up P95 (m/s)"),
        ("vdn_p90", "v_down P90 (m/s)"),
        ("vdn_p95", "v_down P95 (m/s)"),
        ("atan_p95", "|a_tan| P95 (m/s^2)"),
        ("az_p95", "|a_z| P95 (m/s^2)"),
        ("q_p95", "q_load P95 (kg)"),
        ("dsoc_pm", "dSOC/min (pp/min)"),
    ]
    out = {}

    # Build Yu(A0068) stratum lookup (for T100S comparison)
    yu_all_lut = {}
    for (pb, sb), g in yu_df.groupby(["pb", "sb"]):
        if len(g) >= 5:
            yu_all_lut[(int(pb), int(sb))] = {col: float(g[col].median()) for col, _ in metrics if g[col].notna().sum() >= 3}

    yu_dec_lut = {}
    for (pb, sb), g in yu_df[yu_df.is_dec == 1].groupby(["pb", "sb"]):
        if len(g) >= 5:
            yu_dec_lut[(int(pb), int(sb))] = {col: float(g[col].median()) for col, _ in metrics if g[col].notna().sum() >= 3}

    for model_i, model_name in [(0, "T100S"), (1, "T100")]:
        sub = cell_df[(cell_df.model == model_i) & (~cell_df.owner_hash.isin(pooled_owners))].copy()
        acct_counts = sub.groupby("owner_hash").size().sort_values(ascending=False)
        # Keep accounts with >= 50 sortie-cell observations for reliable ground truth
        valid_accts = acct_counts[acct_counts >= 50].index.tolist()
        sub = sub[sub.owner_hash.isin(valid_accts)]

        # Deterministic stratified-by-size 5-fold assignment (snake order across 5 folds)
        folds = {}
        for idx, acct in enumerate(valid_accts):
            folds[acct] = idx % 5
        sub["fold"] = sub["owner_hash"].map(folds)

        # Ground truth per (account, pb, sb): equal-sortie median across sorties in that account-cell (min 5 sorties)
        acct_gt = []
        for (acct, fold, pb, sb), g in sub.groupby(["owner_hash", "fold", "pb", "sb"]):
            if len(g) < 5:
                continue
            row = {"owner_hash": acct, "fold": int(fold), "pb": int(pb), "sb": int(sb), "n_sorties": int(len(g))}
            for col, _ in metrics:
                vals = g[col].dropna()
                row[col] = float(vals.median()) if len(vals) >= 5 else np.nan
            acct_gt.append(row)
        gt_df = pd.DataFrame(acct_gt)

        # Predict each held-out fold using the other 4 folds (equal-sortie median per (pb, sb))
        # Also evaluate predicting held-out accounts using a single-account median baseline
        # AND (for T100S) using Yu(A0068) full & Dec-2026 envelopes!
        fold_preds = {}
        for f in range(5):
            tr = sub[sub.fold != f]
            lut = {}
            for (pb, sb), g in tr.groupby(["pb", "sb"]):
                if len(g) >= 10:
                    lut[(int(pb), int(sb))] = {col: float(g[col].median()) for col, _ in metrics if g[col].notna().sum() >= 10}
            fold_preds[f] = lut

        # Single-account baseline (for every donor account with >= 200 cells, how well does 1 account predict all others?)
        donor_accts = acct_counts[acct_counts >= 300].index.tolist()[:15]
        donor_luts = {}
        for da in donor_accts:
            dg = sub[sub.owner_hash == da]
            lut = {}
            for (pb, sb), g in dg.groupby(["pb", "sb"]):
                if len(g) >= 5:
                    lut[(int(pb), int(sb))] = {col: float(g[col].median()) for col, _ in metrics if g[col].notna().sum() >= 3}
            donor_luts[da] = lut

        res_metrics = {}
        for col, label in metrics:
            # Equal-account-cell MAE & rel_err for National 5-Fold CV
            nat_errs = []
            nat_rel = []
            nat_bias = []
            yu_errs = []
            yu_rel = []
            yu_bias = []
            yu_dec_errs = []
            single_acct_maes = []

            for _, r in gt_df.iterrows():
                y = r[col]
                if not np.isfinite(y):
                    continue
                key = (int(r["pb"]), int(r["sb"]))
                p_nat = fold_preds[int(r["fold"])].get(key, {}).get(col, np.nan)
                if np.isfinite(p_nat):
                    nat_errs.append(abs(p_nat - y))
                    nat_bias.append(p_nat - y)
                    if abs(y) > 0.2:
                        nat_rel.append(abs(p_nat - y) / abs(y))
                if model_name == "T100S":
                    p_yu = yu_all_lut.get(key, {}).get(col, np.nan)
                    if np.isfinite(p_yu):
                        yu_errs.append(abs(p_yu - y))
                        yu_bias.append(p_yu - y)
                        if abs(y) > 0.2:
                            yu_rel.append(abs(p_yu - y) / abs(y))
                    p_yud = yu_dec_lut.get(key, {}).get(col, np.nan)
                    if np.isfinite(p_yud):
                        yu_dec_errs.append(abs(p_yud - y))

            # Single-account donor median MAE across donors
            for da, lut in donor_luts.items():
                errs_d = []
                for _, r in gt_df[gt_df.owner_hash != da].iterrows():
                    y = r[col]
                    if not np.isfinite(y):
                        continue
                    p = lut.get((int(r["pb"]), int(r["sb"])), {}).get(col, np.nan)
                    if np.isfinite(p):
                        errs_d.append(abs(p - y))
                if len(errs_d) >= 20:
                    single_acct_maes.append(float(np.mean(errs_d)))

            entry = {
                "label": label,
                "n_eval_account_cells": len(nat_errs),
                "national_cv_mae": round(float(np.mean(nat_errs)), 4) if nat_errs else None,
                "national_cv_p90_abs_err": round(float(np.quantile(nat_errs, 0.90)), 4) if nat_errs else None,
                "national_cv_mape_pct": round(100.0 * float(np.mean(nat_rel)), 2) if nat_rel else None,
                "national_cv_bias": round(float(np.mean(nat_bias)), 4) if nat_bias else None,
                "single_account_median_mae": round(float(np.median(single_acct_maes)), 4) if single_acct_maes else None,
                "single_account_p90_mae": round(float(np.quantile(single_acct_maes, 0.90)), 4) if single_acct_maes else None,
            }
            if model_name == "T100S":
                entry["yu_a0068_full_mae"] = round(float(np.mean(yu_errs)), 4) if yu_errs else None
                entry["yu_a0068_full_mape_pct"] = round(100.0 * float(np.mean(yu_rel)), 2) if yu_rel else None
                entry["yu_a0068_full_bias"] = round(float(np.mean(yu_bias)), 4) if yu_bias else None
                entry["yu_a0068_full_n_cells"] = len(yu_errs)
                entry["yu_a0068_dec2026_mae"] = round(float(np.mean(yu_dec_errs)), 4) if yu_dec_errs else None
                entry["yu_a0068_dec2026_n_cells"] = len(yu_dec_errs)
                if entry["national_cv_mae"] and entry["yu_a0068_full_mae"]:
                    entry["national_vs_yu_mae_reduction_pct"] = round(
                        100.0 * (1.0 - entry["national_cv_mae"] / entry["yu_a0068_full_mae"]), 1
                    )
            res_metrics[col] = entry

        out[model_name] = {
            "n_individual_accounts_cv": len(valid_accts),
            "n_sortie_cell_obs_cv": int(len(sub)),
            "n_gt_account_cells": int(len(gt_df)),
            "excluded_pooled_sources": ["s41", "115_legacy"],
            "metrics": res_metrics,
        }
    return out


def main():
    t0 = time.time()
    print("[1/5] Loading flights_index.parquet ...")
    fidx = pq.read_table(
        DB / "tables/flights_index.parquet",
        columns=[
            "rid", "owner", "owner_hash", "source", "drone_type", "op_bucket",
            "duration_s", "n_frames", "gps_cross_qc_pass", "in_v2_lift_base",
            "soc_start", "soc_end", "n_load_laps", "loaded_kg_median", "loaded_kg_max",
            "dynamic_tension_std_kg", "hook_dwell_median_s", "drop_dwell_median_s",
            "work_date", "prov", "parquet_shard",
        ],
    ).to_pandas()

    lift_all = fidx[(fidx.op_bucket == "lift") & (fidx.drone_type.isin(["T100S", "T100"]))].copy()
    lift_qc = lift_all[lift_all.gps_cross_qc_pass].copy()

    # Identify single-bucket pooled owner_hashes (s41 and 115_legacy)
    pooled_owners = set(lift_all[lift_all.source.isin(["s41", "115_legacy"])].owner_hash.unique())

    # Build rid_meta map: rid -> (model_i, is_v2_ref, era_i, owner_hash)
    rid_meta = {}
    for row in lift_qc[["rid", "drone_type", "in_v2_lift_base", "loaded_kg_median", "work_date", "owner_hash"]].itertuples(index=False):
        model_i = 0 if row.drone_type == "T100S" else 1
        is_v2_ref = 1 if (bool(row.in_v2_lift_base) and pd.notna(row.loaded_kg_median)) else 0
        era_i = date_to_era(row.work_date)
        rid_meta[row.rid] = (model_i, is_v2_ref, era_i, str(row.owner_hash))

    cohort_counts = {}
    for dt in ["T100S", "T100"]:
        s_all = lift_all[lift_all.drone_type == dt]
        s_qc = lift_qc[lift_qc.drone_type == dt]
        s_v2_raw = s_all[s_all.in_v2_lift_base & s_all.loaded_kg_median.notna()]
        s_v2_qc = s_qc[s_qc.in_v2_lift_base & s_qc.loaded_kg_median.notna()]
        cohort_counts[dt] = {
            "raw_lift_total": int(len(s_all)),
            "gps_qc_pass_total": int(len(s_qc)),
            "v2_base_loaded_raw": int(len(s_v2_raw)),
            "v2_base_loaded_qc_pass": int(len(s_v2_qc)),
            "unique_accounts_total": int(s_qc.owner_hash.nunique()),
            "unique_individual_accounts": int(s_qc[~s_qc.owner_hash.isin(pooled_owners)].owner_hash.nunique()),
            "date_min": str(s_qc.work_date.min()),
            "date_max": str(s_qc.work_date.max()),
            "total_frames_qc": int(s_qc.n_frames.sum()),
            "total_hours_qc": round(float(s_qc.duration_s.sum() / 3600.0), 2),
        }
    print("Cohort counts:", json.dumps(cohort_counts, indent=2))

    # [2/5] Parallel 153-shard scan
    shards = sorted((DB / "tables/trajectories_lift").glob("part_*.parquet"))
    n_workers = 36
    batches = [shards[i::n_workers] for i in range(n_workers)]
    batches = [[str(p) for p in b] for b in batches if b]
    print(f"[2/5] Scanning {len(shards)} shards across {len(batches)} CPU workers ...")

    agg_hists = init_hist_dict()
    agg_cell_sorties = np.zeros((2, 2, N_PB, N_SB), dtype=np.int64)
    agg_cell_frames = np.zeros((2, 2, N_PB, N_SB), dtype=np.int64)
    agg_ls_hists = {m: np.zeros((2, 2, 2, N_SB, HIST_SPECS[m][2]), dtype=np.float64) for m in METRIC_NAMES}
    agg_ls_sorties = np.zeros((2, 2, 2, N_SB), dtype=np.int64)
    agg_pb_hists = {m: np.zeros((2, 2, N_PB, HIST_SPECS[m][2]), dtype=np.float64) for m in METRIC_NAMES}
    agg_pb_sorties = np.zeros((2, 2, N_PB), dtype=np.int64)
    agg_alt = init_alt_arrays()
    all_sortie_rows = []
    all_cell_records = []
    tot_sentinel = 0
    tot_frames = 0

    with ProcessPoolExecutor(max_workers=len(batches)) as ex:
        futs = [ex.submit(process_shard_batch, (b, rid_meta)) for b in batches]
        done = 0
        for fut in as_completed(futs):
            (
                h, cs, cf, lh, ls, ph, ps, alt_b, srows, crecs, sent, tf
            ) = fut.result()
            for m in METRIC_NAMES:
                agg_hists[m] += h[m]
                agg_ls_hists[m] += lh[m]
                agg_pb_hists[m] += ph[m]
            agg_cell_sorties += cs
            agg_cell_frames += cf
            agg_ls_sorties += ls
            agg_pb_sorties += ps
            for k in agg_alt:
                agg_alt[k] += alt_b[k]
            all_sortie_rows.extend(srows)
            all_cell_records.extend(crecs)
            tot_sentinel += sent
            tot_frames += tf
            done += 1
            if done % 9 == 0 or done == len(batches):
                print(f"  completed {done}/{len(batches)} worker batches ({time.time()-t0:.1f}s)")

    print(f"Scan finished in {time.time()-t0:.1f}s: {len(all_sortie_rows)} sorties, {tot_frames:,} frames, {tot_sentinel:,} load-sentinel frames filtered.")

    # [3/5] Save compact sortie-level table & frame-level alt counters for Objective 2
    sortie_cols = [
        "rid", "model", "is_v2_ref", "era", "owner_hash", "n_frames", "n_air_frames",
        "air_dt_s", "air_dsoc_pp",
        "q_med_loaded", "q_p95", "q_max", "q_gt95_cnt", "q_gt100_cnt", "q_gt110_cnt", "q_gt120_cnt",
        "emp_vxy_p50", "emp_vxy_p95", "emp_vup_p95", "emp_vdn_p95", "emp_atan_p95", "emp_az_p95", "emp_dur_s", "emp_dsoc_pm",
        "lod_vxy_p50", "lod_vxy_p95", "lod_vup_p95", "lod_vdn_p95", "lod_atan_p95", "lod_az_p95", "lod_dur_s", "lod_dsoc_pm",
        "relh_max_empty", "relh_max_loaded",
    ]
    sdf = pd.DataFrame(all_sortie_rows, columns=sortie_cols)
    sdf = sdf.merge(
        lift_qc[["rid", "duration_s", "soc_start", "soc_end", "n_load_laps", "loaded_kg_median", "loaded_kg_max", "dynamic_tension_std_kg", "hook_dwell_median_s", "drop_dwell_median_s", "source", "work_date", "prov"]],
        on="rid", how="left"
    )
    sdf["dsoc_sortie_total"] = sdf["soc_start"] - sdf["soc_end"]
    sdf["dsoc_sortie_valid"] = (sdf["soc_start"] > 0) & (sdf["soc_end"] > 0) & (sdf["dsoc_sortie_total"] > 0) & (sdf["dsoc_sortie_total"] <= 100) & (sdf["duration_s"] >= 30)
    sdf["dsoc_sortie_per_min"] = np.where(sdf["dsoc_sortie_valid"], sdf["dsoc_sortie_total"] / (sdf["duration_s"] / 60.0), np.nan)
    sdf["wh_sortie_total"] = np.where(sdf["dsoc_sortie_valid"], sdf["dsoc_sortie_total"] * WH_PER_PP, np.nan)
    sdf["wh_sortie_per_min"] = np.where(sdf["dsoc_sortie_valid"], sdf["dsoc_sortie_per_min"] * WH_PER_PP, np.nan)
    sdf.to_parquet(OUT / "sortie_kinematics_56645.parquet", index=False)

    # Save alt arrays for Objective 2 script
    np.savez_compressed(OUT / "national_frame_alt_counters.npz", **agg_alt)

    # [4/5] Run Yu/A0068 comparison + Held-Out Account 5-Fold CV
    print("[4/5] Running Yu/A0068 comparison & Held-Out Account Group 5-Fold CV ...")
    yu_df, yu_summary = run_yu_a0068_comparison()

    cell_cols = [
        "model", "is_v2_ref", "owner_hash", "pb", "sb", "n_fr",
        "vxy_p50", "vxy_p90", "vxy_p95",
        "vup_p50", "vup_p90", "vup_p95",
        "vdn_p50", "vdn_p90", "vdn_p95",
        "atan_p90", "atan_p95", "az_p90", "az_p95",
        "q_p50", "q_p95", "q_max", "dsoc_pm",
    ]
    cell_df = pd.DataFrame(all_cell_records, columns=cell_cols)
    cv_results = heldout_account_cv(cell_df, yu_df, pooled_owners)

    # [5/5] Assemble compact envelope_56645.json
    print("[5/5] Assembling envelope_56645.json ...")

    def build_model_bundle(model_i: int, cohort_i: int) -> Dict:
        m_name = "T100S" if model_i == 0 else "T100"
        s_sub = sdf[(sdf.model == model_i) & ((sdf.is_v2_ref == 1) if cohort_i == 1 else True)]

        # Sortie-level summary (equal weight per sortie)
        def s_q(series: pd.Series):
            v = series.dropna()
            if len(v) == 0:
                return {"n": 0, "p50": None, "p90": None, "p95": None, "p99": None, "mean": None}
            qs = np.quantile(v, [0.50, 0.90, 0.95, 0.99])
            return {
                "n": int(len(v)),
                "mean": round(float(v.mean()), 4),
                "p50": round(float(qs[0]), 4),
                "p90": round(float(qs[1]), 4),
                "p95": round(float(qs[2]), 4),
                "p99": round(float(qs[3]), 4),
            }

        # Overload event rates (sortie-level)
        n_s = int(len(s_sub))
        overload = {
            "n_sorties": n_s,
            "pct_sorties_q_ge_95kg": round(100.0 * float((s_sub.q_gt95_cnt > 0).mean()), 3) if n_s else 0.0,
            "pct_sorties_q_ge_100kg": round(100.0 * float((s_sub.q_gt100_cnt > 0).mean()), 3) if n_s else 0.0,
            "pct_sorties_q_ge_110kg": round(100.0 * float((s_sub.q_gt110_cnt > 0).mean()), 3) if n_s else 0.0,
            "pct_sorties_q_ge_120kg": round(100.0 * float((s_sub.q_gt120_cnt > 0).mean()), 3) if n_s else 0.0,
            "pct_sorties_sustained_1s_q_ge_100kg": round(100.0 * float((s_sub.q_gt100_cnt >= 10).mean()), 3) if n_s else 0.0,
            "pct_sorties_sustained_1s_q_ge_110kg": round(100.0 * float((s_sub.q_gt110_cnt >= 10).mean()), 3) if n_s else 0.0,
            "pct_sorties_sustained_1s_q_ge_120kg": round(100.0 * float((s_sub.q_gt120_cnt >= 10).mean()), 3) if n_s else 0.0,
        }

        sortie_level = {
            "n_sorties": n_s,
            "duration_s": s_q(s_sub["duration_s"]),
            "n_load_laps": s_q(s_sub["n_load_laps"]),
            "q_med_loaded_kg": s_q(s_sub["q_med_loaded"]),
            "q_p95_kg": s_q(s_sub["q_p95"]),
            "q_max_kg": s_q(s_sub["q_max"]),
            "dynamic_tension_std_kg": s_q(s_sub["dynamic_tension_std_kg"]),
            "dsoc_sortie_total_pp": s_q(s_sub.loc[s_sub.dsoc_sortie_valid, "dsoc_sortie_total"]),
            "dsoc_sortie_per_min_pp": s_q(s_sub["dsoc_sortie_per_min"]),
            "wh_sortie_total": s_q(s_sub["wh_sortie_total"]),
            "wh_sortie_per_min": s_q(s_sub["wh_sortie_per_min"]),
            "empty_sortie_p95_vxy": s_q(s_sub["emp_vxy_p95"]),
            "empty_sortie_p95_vup": s_q(s_sub["emp_vup_p95"]),
            "empty_sortie_p95_vdown": s_q(s_sub["emp_vdn_p95"]),
            "empty_sortie_p95_atan": s_q(s_sub["emp_atan_p95"]),
            "empty_sortie_p95_az": s_q(s_sub["emp_az_p95"]),
            "empty_dsoc_per_min_pp": s_q(s_sub["emp_dsoc_pm"]),
            "loaded_sortie_p95_vxy": s_q(s_sub["lod_vxy_p95"]),
            "loaded_sortie_p95_vup": s_q(s_sub["lod_vup_p95"]),
            "loaded_sortie_p95_vdown": s_q(s_sub["lod_vdn_p95"]),
            "loaded_sortie_p95_atan": s_q(s_sub["lod_atan_p95"]),
            "loaded_sortie_p95_az": s_q(s_sub["lod_az_p95"]),
            "loaded_dsoc_per_min_pp": s_q(s_sub["lod_dsoc_pm"]),
            "overload_events": overload,
        }

        # Equal-sortie-weighted 10 Hz quantiles by payload_bin (all SOC)
        by_payload = {}
        for pb_i, (pb_name, _, _) in enumerate(PAYLOAD_BINS):
            d = {"n_sorties": int(agg_pb_sorties[model_i, cohort_i, pb_i])}
            for m in METRIC_NAMES:
                d[m] = hist_quantiles(agg_pb_hists[m][model_i, cohort_i, pb_i], *HIST_SPECS[m][:2])
            if d["dsoc_per_min"]["p50"] is not None:
                d["wh_per_min"] = {
                    k: (round(v * WH_PER_PP, 2) if isinstance(v, (int, float)) else v)
                    for k, v in d["dsoc_per_min"].items() if k != "n_eff"
                }
            by_payload[pb_name] = d

        # Equal-sortie-weighted 10 Hz quantiles by load_state (empty/loaded) x soc_bin
        by_load_state_soc = {}
        for ls_i, ls_name in [(0, "empty"), (1, "loaded")]:
            by_load_state_soc[ls_name] = {}
            for sb_i, (sb_name, _, _) in enumerate(SOC_BINS):
                d = {"n_sorties": int(agg_ls_sorties[model_i, cohort_i, ls_i, sb_i])}
                for m in METRIC_NAMES:
                    d[m] = hist_quantiles(agg_ls_hists[m][model_i, cohort_i, ls_i, sb_i], *HIST_SPECS[m][:2])
                if d["dsoc_per_min"]["p50"] is not None:
                    d["wh_per_min"] = {
                        k: (round(v * WH_PER_PP, 2) if isinstance(v, (int, float)) else v)
                        for k, v in d["dsoc_per_min"].items() if k != "n_eff"
                    }
                by_load_state_soc[ls_name][sb_name] = d

        # Full 2D grid: payload_bin x soc_bin (equal-sortie-weighted 10 Hz)
        by_payload_x_soc = {}
        for pb_i, (pb_name, _, _) in enumerate(PAYLOAD_BINS):
            by_payload_x_soc[pb_name] = {}
            for sb_i, (sb_name, _, _) in enumerate(SOC_BINS):
                d = {
                    "n_sorties": int(agg_cell_sorties[model_i, cohort_i, pb_i, sb_i]),
                    "n_frames": int(agg_cell_frames[model_i, cohort_i, pb_i, sb_i]),
                }
                for m in ["v_xy_air", "v_xy_active", "v_up", "v_down", "a_tan_abs", "a_tan_pos", "a_tan_neg", "a_z_abs", "a_z_up", "load_kg", "dsoc_per_min"]:
                    d[m] = hist_quantiles(agg_hists[m][model_i, cohort_i, pb_i, sb_i], *HIST_SPECS[m][:2])
                if d["dsoc_per_min"]["p50"] is not None:
                    d["wh_per_min"] = {
                        k: (round(v * WH_PER_PP, 2) if isinstance(v, (int, float)) else v)
                        for k, v in d["dsoc_per_min"].items() if k != "n_eff"
                    }
                by_payload_x_soc[pb_name][sb_name] = d

        return {
            "aircraft_model": m_name,
            "sortie_level": sortie_level,
            "by_payload_bin_equal_sortie": by_payload,
            "by_load_state_x_soc_equal_sortie": by_load_state_soc,
            "by_payload_x_soc_equal_sortie": by_payload_x_soc,
        }

    result = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "db_source": str(DB),
            "strict_model_separation": True,
            "weighting_method": "equal_sortie_weight_1.0_per_cell",
            "accel_smoothing": "0.4s central difference (t[i+2]-t[i-2]), guard 0.35<=dt<=0.45s",
            "load_sentinel_filter": "[-5, 200] kg (removed int16 +-327.66 sentinels)",
            "sentinel_load_frames_filtered": int(tot_sentinel),
            "total_10hz_frames_scanned": int(tot_frames),
            "nominal_battery_wh": NOMINAL_WH,
            "wh_per_soc_pp": WH_PER_PP,
            "cohort_counts": cohort_counts,
            "elapsed_s": round(time.time() - t0, 2),
        },
        "primary_full_qc_78900": {
            "T100S": build_model_bundle(0, 0),
            "T100": build_model_bundle(1, 0),
        },
        "v2_base_56402_reference": {
            "T100S": build_model_bundle(0, 1),
            "T100": build_model_bundle(1, 1),
        },
        "yu_a0068_comparison": yu_summary,
        "heldout_account_5fold_cv": cv_results,
    }

    out_json = OUT / "envelope_56645.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Saved {out_json} ({out_json.stat().st_size / 1024:.1f} KB) in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
