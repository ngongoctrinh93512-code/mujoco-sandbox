#!/usr/bin/env python3
"""Build clean single-airframe T100S multi-pilot cohort with strict chronological Split-A/B
and exact 10 Hz route geometry (signed dh_m, horizontal distance d_m) + kinematics.
"""
from __future__ import annotations

import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, "/data/bamboo_mujoco_sim")
from v5_irl import physics_layer as pl

DB_TABLES = Path("/data/dji_agras_db_20261219/tables")
OUT_DIR = Path("/data/pilot_inversion_v26_gpu016/out")


def _segment_loaded_hysteresis(load_kg: np.ndarray, on_kg: float = 20.0, off_kg: float = 10.0, min_n: int = 20) -> np.ndarray:
    n = len(load_kg)
    loaded = np.zeros(n, dtype=bool)
    state = False
    pending = 0
    for i in range(n):
        w = load_kg[i]
        if not state:
            if w > on_kg:
                pending += 1
                if pending >= min_n:
                    state = True
                    pending = 0
            else:
                pending = 0
        else:
            if w < off_kg:
                pending += 1
                if pending >= min_n:
                    state = False
                    pending = 0
            else:
                pending = 0
        loaded[i] = state
    return loaded


def _find_intervals(mask: np.ndarray, min_len: int = 30) -> List[Tuple[int, int]]:
    # Vectorized run-length finding
    if mask.size == 0:
        return []
    padded = np.empty(mask.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = mask.astype(np.int8)
    padded[-1] = 0
    diff = np.diff(padded)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s + 1) >= min_len]


def _process_shard(args: Tuple[str, List[str]]) -> List[Dict]:
    shard_rel, rid_list = args
    shard_path = DB_TABLES / shard_rel
    if not shard_path.exists() or not rid_list:
        return []
    rid_set = set(rid_list)
    cols = ["rid", "t_s", "local_x_m", "local_y_m", "rel_h_m", "radar_alt_m", "vxy", "vz", "vup", "load_kg", "soc_pct"]
    tbl = pq.read_table(shard_path, columns=cols, filters=[("rid", "in", rid_list)])
    df = tbl.to_pandas()
    if df.empty:
        return []

    rows = []
    for rid, g in df.groupby("rid", sort=False):
        if rid not in rid_set or len(g) < 300:
            continue
        g = g.sort_values("t_s")
        t = g["t_s"].to_numpy(dtype=np.float64)
        x = g["local_x_m"].to_numpy(dtype=np.float64)
        y = g["local_y_m"].to_numpy(dtype=np.float64)
        h = g["rel_h_m"].to_numpy(dtype=np.float64)
        rad = g["radar_alt_m"].to_numpy(dtype=np.float64)
        vxy = g["vxy"].to_numpy(dtype=np.float64)
        vup = g["vup"].to_numpy(dtype=np.float64)
        load = np.nan_to_num(g["load_kg"].to_numpy(dtype=np.float64), nan=0.0)
        load = np.maximum(0.0, load)
        soc = g["soc_pct"].to_numpy(dtype=np.float64)

        is_loaded = _segment_loaded_hysteresis(load, on_kg=20.0, off_kg=10.0, min_n=20)
        intervals = _find_intervals(is_loaded, min_len=40)
        if len(intervals) < 1:
            continue

        d_laps, dh_laps, startup_6_12, lap_q50, lap_qmax = [], [], [], [], []
        hook_dwells, drop_dwells = [], []
        loaded_dur_list, empty_dur_list = [], []
        for idx_i, (s, e) in enumerate(intervals):
            # Take endpoints of loaded leg (median over 1.5s window to cancel GPS jitter)
            s_hi = min(e, s + 15)
            e_lo = max(s, e - 15)
            xs, ys, hs = np.nanmedian(x[s:s_hi + 1]), np.nanmedian(y[s:s_hi + 1]), np.nanmedian(h[s:s_hi + 1])
            xe, ye, he = np.nanmedian(x[e_lo:e + 1]), np.nanmedian(y[e_lo:e + 1]), np.nanmedian(h[e_lo:e + 1])
            d_i = math.hypot(xe - xs, ye - ys)
            if 15.0 <= d_i <= 1800.0:
                d_laps.append(d_i)
                dh_laps.append(he - hs)  # + means hauling UPHILL
            loaded_dur_list.append(float(t[e] - t[s]))
            # 6-12s after lift-off transition
            i6 = min(len(t) - 1, s + 60)
            i12 = min(len(t) - 1, s + 120)
            if i12 > i6 + 5 and i12 <= e:
                startup_6_12.append(float(np.nanmean(vxy[i6:i12])))
            lw = load[s:e + 1]
            if len(lw) >= 20:
                lap_q50.append(float(np.nanmedian(lw)))
                lap_qmax.append(float(np.nanmax(lw)))
            # Hook dwell before s (low speed within 45s prior)
            w0 = max(0, s - 450)
            hv = vxy[w0:s]
            if len(hv) > 10:
                hook_dwells.append(float(np.sum(hv <= 1.0)) * 0.1)
            # Drop dwell around e (0..+35s after unload)
            w1 = min(len(t), e + 350)
            dv = vxy[max(s, e - 50):w1]
            if len(dv) > 10:
                drop_dwells.append(float(np.sum(dv <= 1.0)) * 0.1)
            if idx_i > 0:
                prev_e = intervals[idx_i - 1][1]
                empty_dur_list.append(float(t[s] - t[prev_e]))

        if not d_laps:
            continue

        # Moving masks
        lm = is_loaded & (vxy >= 1.5)
        em = (~is_loaded) & (vxy >= 1.5)
        # Exclude takeoff/landing 5s
        edge_ok = (np.arange(len(t)) >= 50) & (np.arange(len(t)) <= len(t) - 50)
        lm &= edge_ok
        em &= edge_ok

        # Dynamic tension residual (high-pass via 3.0s moving average subtraction) on loaded cruise
        cru_m = is_loaded & (vxy >= 2.5)
        dyn_t_std = np.nan
        if np.sum(cru_m) >= 50:
            lw_c = load[cru_m]
            if len(lw_c) >= 31:
                k = np.ones(31, dtype=np.float64) / 31.0
                ma = np.convolve(np.pad(lw_c, 15, mode="edge"), k, mode="valid")
                dyn_t_std = float(np.nanstd(lw_c - ma))

        # Radar jumps > 3m step and vertical velocity stability near jumps
        rad_valid = np.isfinite(rad) & (rad > 0.5) & (rad < 65.0)
        dr = np.abs(np.diff(np.where(rad_valid, rad, np.nan)))
        jump_idx = np.where((dr > 3.0) & np.isfinite(dr))[0]
        jump_cnt = int(len(jump_idx))
        radar_jump_vz_std = np.nan
        if jump_cnt >= 1:
            vs = []
            for ji in jump_idx[:50]:
                a0, a1 = max(0, ji - 10), min(len(vup), ji + 11)
                vs.append(vup[a0:a1])
            radar_jump_vz_std = float(np.nanstd(np.concatenate(vs)))

        # Cruise vertical speed stability (fallback smoothness metric)
        vup_cru_std = float(np.nanstd(vup[cru_m])) if np.sum(cru_m) >= 30 else np.nan
        vxy_acc_std = float(np.nanstd(np.diff(vxy[cru_m]) * 10.0)) if np.sum(cru_m) >= 30 else np.nan

        soc_valid = soc[np.isfinite(soc) & (soc > 0.0) & (soc <= 100.0)]
        soc_min = float(np.min(soc_valid)) if len(soc_valid) else np.nan
        d_m = float(np.median(d_laps))
        dh_m = float(np.median(dh_laps))
        slope_deg = float(math.degrees(math.atan2(abs(dh_m), max(d_m, 1.0))))
        # Total flight active time and valid load laps
        rows.append({
            "rid": str(rid),
            "d_m": round(d_m, 2),
            "dh_m": round(dh_m, 2),
            "d3d_m": round(math.hypot(d_m, dh_m), 2),
            "slope_est_deg": round(slope_deg, 2),
            "n_laps_calc": int(len(intervals)),
            "loaded_kg_p50_calc": round(float(np.median(lap_q50)), 2) if lap_q50 else np.nan,
            "loaded_kg_max_calc": round(float(np.max(lap_qmax)), 2) if lap_qmax else np.nan,
            "loaded_vxy_med": round(float(np.nanmedian(vxy[lm])), 3) if np.sum(lm) >= 20 else np.nan,
            "loaded_vxy_p90": round(float(np.nanpercentile(vxy[lm], 90)), 3) if np.sum(lm) >= 20 else np.nan,
            "empty_vxy_med": round(float(np.nanmedian(vxy[em])), 3) if np.sum(em) >= 20 else np.nan,
            "empty_vxy_p90": round(float(np.nanpercentile(vxy[em], 90)), 3) if np.sum(em) >= 20 else np.nan,
            "loaded_vup_p90": round(float(np.nanpercentile(np.abs(vup[lm]), 90)), 3) if np.sum(lm) >= 20 else np.nan,
            "empty_vdn_p90": round(float(np.nanpercentile(np.maximum(-vup[em], 0.0), 90)), 3) if np.sum(em) >= 20 else np.nan,
            "startup_6_12s_vxy": round(float(np.median(startup_6_12)), 3) if startup_6_12 else np.nan,
            "hook_dwell_s_calc": round(float(np.median(hook_dwells)), 2) if hook_dwells else np.nan,
            "drop_dwell_s_calc": round(float(np.median(drop_dwells)), 2) if drop_dwells else np.nan,
            "loaded_dur_med_s": round(float(np.median(loaded_dur_list)), 2) if loaded_dur_list else np.nan,
            "empty_dur_med_s": round(float(np.median(empty_dur_list)), 2) if empty_dur_list else np.nan,
            "dyn_t_std_calc": round(dyn_t_std, 4) if np.isfinite(dyn_t_std) else np.nan,
            "vxy_acc_std_calc": round(vxy_acc_std, 4) if np.isfinite(vxy_acc_std) else np.nan,
            "vup_cru_std_calc": round(vup_cru_std, 4) if np.isfinite(vup_cru_std) else np.nan,
            "radar_jump_cnt_calc": jump_cnt,
            "radar_jump_vz_std": round(radar_jump_vz_std, 4) if np.isfinite(radar_jump_vz_std) else np.nan,
            "soc_min_calc": round(soc_min, 2) if np.isfinite(soc_min) else np.nan,
            "total_payload_kg_calc": round(float(np.sum(lap_q50)), 2) if lap_q50 else 0.0,
            "n_frames_calc": int(len(t)),
            "in_flight_active_s": round(float(t[-1] - t[0]), 2),
        })
    return rows


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fi = pd.read_parquet(DB_TABLES / "flights_index.parquet")
    sub = fi[
        (fi["op_bucket"] == "lift")
        & (fi["drone_type"] == "T100S")
        & (fi["gps_cross_qc_pass"] == True)  # noqa: E712
        & (fi["n_load_laps"] >= 1)
        & (fi["duration_s"].between(90.0, 1200.0))
        & (fi["loaded_kg_median"].between(20.0, 125.0))
        & ((fi["soc_start"] - fi["soc_end"]) >= 8.0)
        & (~fi["owner_hash"].isin(["details", "83dd99f865d5eae2"]))
    ].copy()
    sub = sub.drop_duplicates("rid", keep="first").reset_index(drop=True)

    grp = sub.groupby("owner_hash").agg(n=("rid", "count"), days=("work_date", "nunique")).reset_index()
    qual = grp[(grp["n"] >= 50) & (grp["days"] >= 4)].sort_values("n", ascending=False)
    qual_set = set(qual["owner_hash"])
    assert "863ac5f1301d61e1" in qual_set, "Benchmark pilot Yu (863ac5f1301d61e1) missing!"
    sub = sub[sub["owner_hash"].isin(qual_set)].copy()

    # Chronological 50/50 split by work_date per pilot (ZERO date or rid overlap)
    split_map = {}
    for p, gp in sub.groupby("owner_hash"):
        dates = sorted(gp["work_date"].astype(str).unique())
        cut = max(1, len(dates) // 2)
        a_dates = set(dates[:cut])
        for rid, wd in zip(gp["rid"], gp["work_date"].astype(str)):
            split_map[rid] = "A" if wd in a_dates else "B"
    sub["split"] = sub["rid"].map(split_map)

    # Verify zero overlap
    a_rids = set(sub.loc[sub["split"] == "A", "rid"])
    b_rids = set(sub.loc[sub["split"] == "B", "rid"])
    assert len(a_rids & b_rids) == 0, "Split-A and Split-B rid overlap!"
    for p, gp in sub.groupby("owner_hash"):
        da = set(gp.loc[gp["split"] == "A", "work_date"].astype(str))
        db = set(gp.loc[gp["split"] == "B", "work_date"].astype(str))
        assert len(da & db) == 0, f"Date overlap for pilot {p}"

    print(f"Cohort pre-scan: {len(qual)} pilots, {len(sub)} flights (A={len(a_rids)}, B={len(b_rids)})", flush=True)

    # Parallel 10 Hz shard scan
    shard_groups = sub.groupby("parquet_shard")["rid"].apply(list).to_dict()
    tasks = list(shard_groups.items())
    print(f"Scanning {len(tasks)} trajectories_lift shards with 24 workers...", flush=True)

    results = []
    done = 0
    with ProcessPoolExecutor(max_workers=24) as ex:
        futs = [ex.submit(_process_shard, t) for t in tasks]
        for f in as_completed(futs):
            res = f.result()
            results.extend(res)
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"  shards done: {done}/{len(tasks)} (rows={len(results)}, elapsed={time.time()-t0:.1f}s)", flush=True)

    kin = pd.DataFrame(results)
    merged = sub.merge(kin, on="rid", how="inner")
    # Clean physical energy & route validity
    merged["e_wh_obs"] = pl.soc_drop_to_wh(
        merged["soc_start"].to_numpy(dtype=np.float64),
        merged["soc_end"].to_numpy(dtype=np.float64),
        nominal_kwh=2.1525,
    )
    merged["low_soc_viol"] = (merged["soc_end"] < 12.0).astype(np.int8)
    merged["overload_110_viol"] = (merged["loaded_kg_max_calc"] > 110.0).astype(np.int8)
    merged["total_kg_est"] = merged["n_laps_calc"] * merged["loaded_kg_p50_calc"]
    merged["raw_kg_per_h"] = merged["total_kg_est"] / np.maximum(merged["duration_s"] / 3600.0, 1e-3)
    merged["net_yuan_sortie"] = (
        164.48169 * (merged["total_kg_est"] / 1000.0)
        - 0.79362 * (merged["e_wh_obs"] / 1000.0)
        - 18.66
    )
    merged["raw_yuan_per_h"] = merged["net_yuan_sortie"] / np.maximum((merged["duration_s"] + 90.0) / 3600.0, 1e-3)

    # Re-filter pilots that retain >= 40 valid flights and >= 10 in each split
    pstats = merged.groupby("owner_hash").agg(
        prov=("prov", "first"),
        city=("city", "first"),
        n_total=("rid", "count"),
        n_A=("split", lambda s: int((s == "A").sum())),
        n_B=("split", lambda s: int((s == "B").sum())),
        days_A=("work_date", lambda s: int(s[merged.loc[s.index, "split"] == "A"].nunique())),
        days_B=("work_date", lambda s: int(s[merged.loc[s.index, "split"] == "B"].nunique())),
        d_m_med=("d_m", "median"),
        dh_m_med=("dh_m", "median"),
        loaded_kg_med=("loaded_kg_p50_calc", "median"),
        n_laps_med=("n_laps_calc", "median"),
        hook_dwell_med=("hook_dwell_s_calc", "median"),
        drop_dwell_med=("drop_dwell_s_calc", "median"),
        loaded_vxy_med=("loaded_vxy_med", "median"),
        empty_vxy_med=("empty_vxy_med", "median"),
        soc_end_med=("soc_end", "median"),
        low_soc_rate=("low_soc_viol", "mean"),
        overload_rate=("overload_110_viol", "mean"),
        raw_yuan_h_med=("raw_yuan_per_h", "median"),
    ).reset_index()
    keep_pilots = set(pstats[(pstats["n_A"] >= 10) & (pstats["n_B"] >= 10) & (pstats["n_total"] >= 45)]["owner_hash"])
    assert "863ac5f1301d61e1" in keep_pilots, "Yu dropped after shard scan!"
    merged = merged[merged["owner_hash"].isin(keep_pilots)].reset_index(drop=True)
    pstats = pstats[pstats["owner_hash"].isin(keep_pilots)].sort_values("n_total", ascending=False).reset_index(drop=True)

    out_pq = OUT_DIR / "t100s_pilot_cohort.parquet"
    out_csv = OUT_DIR / "pilot_split_summary.csv"
    merged.to_parquet(out_pq, index=False)
    pstats.to_csv(out_csv, index=False)
    print(f"DONE in {time.time()-t0:.1f}s: {len(pstats)} pilots, {len(merged)} flights "
          f"(A={(merged.split=='A').sum()}, B={(merged.split=='B').sum()}) -> {out_pq}", flush=True)
    print(pstats.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
