#!/usr/bin/env python3
"""Parallel per-lap real dataset extractor across all 5 DJI airframes from 10Hz Parquet."""
from __future__ import annotations

import glob
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

PARQUET_DIR = Path("/data/zh_dji_pool/parquet_10hz")
OUT_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/icml2027_benchmark/exp1_cross_machine_exante")

# Global worker metadata map (initialized per worker via fork or arg)
_META_MAP: Dict[str, Tuple[str, str, int, float, float, float]] = {}


def _measure_hover_dwell(t_s: np.ndarray, vxy: np.ndarray, anchor: int, v_thresh: float = 1.5, max_half_s: float = 60.0) -> float:
    n = len(t_s)
    if n == 0 or anchor < 0 or anchor >= n:
        return float("nan")
    t0 = float(t_s[anchor])
    # Search within +-15s for the lowest-speed point near anchor if anchor is slightly moving
    lo_s = np.searchsorted(t_s, t0 - 10.0)
    hi_s = np.searchsorted(t_s, t0 + 10.0)
    if hi_s > lo_s:
        seg_v = vxy[lo_s:hi_s]
        if np.any(seg_v < v_thresh):
            best = lo_s + int(np.argmin(seg_v))
            anchor = best
            t0 = float(t_s[anchor])
    if vxy[anchor] >= v_thresh:
        return 0.0
    # Expand left and right allowing tiny <=0.5s glitches
    l = anchor
    while l > 0 and (t0 - t_s[l - 1]) <= max_half_s:
        if vxy[l - 1] < v_thresh:
            l -= 1
        elif l >= 5 and np.any(vxy[max(0, l - 5):l - 1] < v_thresh):
            l -= 1
        else:
            break
    r = anchor
    while r + 1 < n and (t_s[r + 1] - t0) <= max_half_s:
        if vxy[r + 1] < v_thresh:
            r += 1
        elif r + 5 < n and np.any(vxy[r + 2:min(n, r + 6)] < v_thresh):
            r += 1
        else:
            break
    return float(t_s[r] - t_s[l])


def _interp_1d(t: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, bool]:
    fin = np.isfinite(y)
    cnt = int(np.sum(fin))
    if cnt < 2:
        return y.copy(), False
    if cnt == len(y):
        return y.astype(np.float64), True
    return np.interp(t, t[fin], y[fin]).astype(np.float64), True


def _cruise_speed(vxy: np.ndarray, i0: int, i1: int) -> float:
    if i1 <= i0 + 5:
        return float("nan")
    seg = vxy[i0:i1]
    seg = seg[np.isfinite(seg)]
    if len(seg) < 5:
        return float("nan")
    fast = seg[seg > 3.0]
    if len(fast) >= 10:
        return float(np.median(fast))
    return float(np.percentile(seg, 85))


def _process_flight(rid: str, grp: pd.DataFrame, meta: Tuple[str, str, int, float, float, float]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    owner, drone_type, start_ts_ms, fl_dur_s, fl_soc0, fl_soc1 = meta
    stats = {"flights": 1, "raw_legs": 0, "shuttle_skipped": 0, "non_rt_skipped": 0, "soc_missing": 0, "valid_laps": 0}

    t = grp["t_s"].to_numpy(dtype=np.float64)
    n = len(t)
    if n < 100:
        return [], stats
    # Ensure sorted
    if not np.all(np.diff(t) >= 0):
        order = np.argsort(t, kind="mergesort")
        grp = grp.iloc[order]
        t = grp["t_s"].to_numpy(dtype=np.float64)

    x_raw = grp["local_x_m"].to_numpy(dtype=np.float64)
    y_raw = grp["local_y_m"].to_numpy(dtype=np.float64)
    h_raw = grp["rel_h_m"].to_numpy(dtype=np.float64)
    vxy = grp["vxy"].to_numpy(dtype=np.float64)
    lk = grp["load_kg"].to_numpy(dtype=np.float64)
    soc_raw = grp["soc_pct"].to_numpy(dtype=np.float64)

    x, ok_x = _interp_1d(t, x_raw)
    y, ok_y = _interp_1d(t, y_raw)
    h, ok_h = _interp_1d(t, h_raw)
    if not (ok_x and ok_y and ok_h):
        return [], stats

    fin_soc = np.isfinite(soc_raw)
    if int(np.sum(fin_soc)) < 2:
        stats["soc_missing"] += 1
        return [], stats
    t_soc_fin = t[fin_soc]
    soc_fin = soc_raw[fin_soc]
    soc_span = float(t_soc_fin[-1] - t_soc_fin[0])
    if soc_span < 25.0:
        stats["soc_missing"] += 1
        return [], stats
    soc = np.interp(t, t_soc_fin, soc_fin)

    # Hysteresis detection of loaded delivery legs with peak-adaptive release threshold
    # Handles both light slings (<8 kg empty) and heavy winches (~10 kg empty on >100 kg loads)
    in_load = False
    above_i = -1
    below_i = -1
    peak_lk = 0.0
    legs: List[Tuple[int, int, float, float, float]] = []  # (up_i, dn_i, d_m, dh_m, loaded_kg)

    for i in range(n):
        v = lk[i]
        if not math.isfinite(v):
            continue
        ti = t[i]
        if not in_load:
            if v > 15.0:
                if above_i < 0:
                    above_i = i
                elif (ti - t[above_i]) >= 2.0:
                    in_load = True
                    up_start = above_i
                    peak_lk = v
                    below_i = -1
            else:
                above_i = -1
        else:
            if v > peak_lk:
                peak_lk = v
            dn_thresh = min(14.0, max(8.0, 0.25 * peak_lk))
            if v < dn_thresh:
                if below_i < 0:
                    below_i = i
                elif (ti - t[below_i]) >= 2.0:
                    in_load = False
                    dn_start = below_i
                    # Evaluate leg quality on ALL finite frames in [up_start, dn_start]
                    seg_lk = lk[up_start:dn_start + 1]
                    seg_lk = seg_lk[np.isfinite(seg_lk)]
                    if len(seg_lk) >= 20:
                        kg_med = float(np.median(seg_lk))
                        frac_loaded = float(np.mean(seg_lk > 15.0))
                        d_m = float(math.hypot(x[dn_start] - x[up_start], y[dn_start] - y[up_start]))
                        dh_m = float(h[dn_start] - h[up_start])
                        dt_l = float(t[dn_start] - t[up_start])
                        if kg_med >= 15.0 and kg_med <= 260.0 and frac_loaded >= 0.65 and d_m >= 35.0 and dt_l >= 8.0:
                            legs.append((up_start, dn_start, d_m, dh_m, kg_med))
                    above_i = -1
            else:
                below_i = -1

    K = len(legs)
    stats["raw_legs"] += K
    if K == 0:
        return [], stats

    # Determine geometry: Geometry A (drop near home) vs Geometry B (pickup near home)
    r_ups = [math.hypot(x[u], y[u]) for u, _, _, _, _ in legs]
    r_dns = [math.hypot(x[d], y[d]) for _, d, _, _, _ in legs]
    geom_A = float(np.median(r_dns)) < float(np.median(r_ups))

    # Airborne window
    air_idx = np.where((h > 3.0) | (vxy > 1.5))[0]
    i_air_start = int(air_idx[0]) if len(air_idx) else 0
    i_air_end = int(air_idx[-1]) if len(air_idx) else (n - 1)

    # Precompute cumulative 2D path length
    dx = np.diff(x)
    dy = np.diff(y)
    cum_path = np.concatenate([[0.0], np.cumsum(np.hypot(dx, dy))])

    rows: List[Dict[str, Any]] = []
    for k, (ui, di, d_m, dh_m, kg_med) in enumerate(legs):
        if geom_A:
            # Drop near base: lap = [empty to pickup -> hook -> loaded to drop]
            if k == 0:
                s_i = i_air_start
                e_i = di
                is_int = False
                e_leg_s, e_leg_e = s_i, ui
            else:
                s_i = legs[k - 1][1]
                e_i = di
                is_int = True
                e_leg_s, e_leg_e = s_i, ui
            # Check shuttle (empty start right next to pickup)
            d_empty = float(math.hypot(x[ui] - x[s_i], y[ui] - y[s_i]))
            d_close = float(math.hypot(x[e_i] - x[s_i], y[e_i] - y[s_i]))
        else:
            # Pickup near base: lap = [loaded to drop -> drop -> empty back to pickup -> hook]
            if k < K - 1:
                s_i = ui
                e_i = legs[k + 1][0]
                is_int = True
                e_leg_s, e_leg_e = di, e_i
            else:
                s_i = ui
                e_i = i_air_end
                is_int = False
                e_leg_s, e_leg_e = di, e_i
            d_empty = float(math.hypot(x[e_i] - x[di], y[e_i] - y[di]))
            d_close = float(math.hypot(x[e_i] - x[s_i], y[e_i] - y[s_i]))

        # Must be a true round-trip (exclude two-way shuttle where empty_d ~ 0, or non-returning)
        if d_empty < 0.5 * d_m:
            stats["shuttle_skipped"] += 1
            continue
        if d_empty > 2.0 * d_m or d_close > max(80.0, 0.45 * d_m):
            stats["non_rt_skipped"] += 1
            continue

        lap_time_s = float(t[e_i] - t[s_i])
        loaded_dt_s = float(t[di] - t[ui])
        empty_dt_s = float(t[e_leg_e] - t[e_leg_s])

        # Verify SOC coverage brackets or is within 15s of lap bounds
        if t[s_i] < t_soc_fin[0] - 15.0 or t[e_i] > t_soc_fin[-1] + 15.0:
            stats["soc_missing"] += 1
            continue
        soc0 = float(soc[s_i])
        soc1 = float(soc[e_i])
        dsoc = soc0 - soc1

        # Strict physical validity filters
        if not (40.0 <= d_m <= 1200.0):
            continue
        if not (25.0 <= lap_time_s <= 360.0):
            continue
        if not (1.0 <= dsoc <= 70.0):
            continue
        if not (10.0 <= soc0 <= 100.0 and soc1 >= 0.0):
            continue

        hook_dw = _measure_hover_dwell(t, vxy, ui)
        drop_dw = _measure_hover_dwell(t, vxy, di)
        v_loaded = _cruise_speed(vxy, ui, di)
        v_empty = _cruise_speed(vxy, e_leg_s, e_leg_e)
        horiz_loaded_path = float(cum_path[di] - cum_path[ui])
        roundtrip_path = float(cum_path[e_i] - cum_path[s_i])
        prod_t_h = (kg_med / 1000.0) * (3600.0 / lap_time_s)

        stats["valid_laps"] += 1
        rows.append({
            "rid": rid,
            "owner": owner,
            "drone_type": drone_type,
            "lap_idx": k,
            "d_m": round(d_m, 2),
            "dh_m": round(dh_m, 2),
            "abs_dh_m": round(abs(dh_m), 2),
            "d3d_m": round(math.hypot(d_m, dh_m), 2),
            "horiz_dist_m": round(horiz_loaded_path, 2),
            "roundtrip_path_m": round(roundtrip_path, 2),
            "d_empty_m": round(d_empty, 2),
            "loaded_kg": round(kg_med, 2),
            "lap_time_s": round(lap_time_s, 2),
            "loaded_dt_s": round(loaded_dt_s, 2),
            "empty_dt_s": round(empty_dt_s, 2),
            "hook_dwell_s": round(hook_dw, 2) if math.isfinite(hook_dw) else np.nan,
            "drop_dwell_s": round(drop_dw, 2) if math.isfinite(drop_dw) else np.nan,
            "soc_start_lap": round(soc0, 3),
            "soc_end_lap": round(soc1, 3),
            "soc_drop_pp": round(dsoc, 3),
            "prod_t_h": round(prod_t_h, 4),
            "vxy_cruise_loaded": round(v_loaded, 2) if math.isfinite(v_loaded) else np.nan,
            "vxy_cruise_empty": round(v_empty, 2) if math.isfinite(v_empty) else np.nan,
            "is_interior_lap": bool(is_int),
            "geom_type": "A_drop_near_base" if geom_A else "B_pickup_near_base",
            "flight_n_laps": K,
            "flight_duration_s": round(fl_dur_s, 2),
            "flight_soc_start": round(fl_soc0, 2) if math.isfinite(fl_soc0) else np.nan,
            "flight_soc_end": round(fl_soc1, 2) if math.isfinite(fl_soc1) else np.nan,
            "start_ts_ms": start_ts_ms,
        })

    return rows, stats


def _process_shard(shard_path: str) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    cols = ["rid", "t_s", "local_x_m", "local_y_m", "rel_h_m", "vxy", "soc_pct", "load_kg"]
    df = pd.read_parquet(shard_path, columns=cols)
    # Keep only QC-pass lift rids in _META_MAP
    rids_in = df["rid"].unique()
    keep_rids = [r for r in rids_in if r in _META_MAP]
    if not keep_rids:
        return [], {"flights": 0, "raw_legs": 0, "shuttle_skipped": 0, "non_rt_skipped": 0, "soc_missing": 0, "valid_laps": 0}
    df = df[df["rid"].isin(keep_rids)]

    out_rows: List[Dict[str, Any]] = []
    tot_stats = {"flights": 0, "raw_legs": 0, "shuttle_skipped": 0, "non_rt_skipped": 0, "soc_missing": 0, "valid_laps": 0}

    for rid, grp in df.groupby("rid", sort=False):
        rows, st = _process_flight(rid, grp, _META_MAP[rid])
        out_rows.extend(rows)
        for k, v in st.items():
            tot_stats[k] += v
    return out_rows, tot_stats


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    idx = pd.read_parquet(PARQUET_DIR / "flights_index.parquet")
    qc = idx[(idx["op_bucket"] == "lift") & (idx["gps_cross_qc_pass"] == True)].copy()
    print(f"Loaded QC-pass lift flights: {len(qc):,}")

    for row in qc[["rid", "owner", "drone_type", "start_ts_ms", "duration_s", "soc_start", "soc_end"]].itertuples(index=False):
        _META_MAP[str(row.rid)] = (
            str(row.owner),
            str(row.drone_type),
            int(row.start_ts_ms),
            float(row.duration_s),
            float(row.soc_start) if pd.notna(row.soc_start) else float("nan"),
            float(row.soc_end) if pd.notna(row.soc_end) else float("nan"),
        )

    shards = sorted(glob.glob(str(PARQUET_DIR / "trajectories_lift" / "part_*.parquet")))
    print(f"Processing {len(shards)} shards with 20 workers...")

    all_rows: List[Dict[str, Any]] = []
    agg_stats = {"flights": 0, "raw_legs": 0, "shuttle_skipped": 0, "non_rt_skipped": 0, "soc_missing": 0, "valid_laps": 0}

    with ProcessPoolExecutor(max_workers=20) as ex:
        futs = {ex.submit(_process_shard, s): s for s in shards}
        done_cnt = 0
        for fut in as_completed(futs):
            rows, st = fut.result()
            all_rows.extend(rows)
            for k, v in st.items():
                agg_stats[k] += v
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(shards):
                print(f"  [{done_cnt:3d}/{len(shards)}] valid_laps={agg_stats['valid_laps']:,}, elapsed={time.time()-t0:.1f}s", flush=True)

    laps_df = pd.DataFrame(all_rows)
    out_pq = OUT_DIR / "clean_laps_all_airframes.parquet"
    laps_df.to_parquet(out_pq, index=False, compression="zstd")
    print(f"Saved {len(laps_df):,} clean laps -> {out_pq} ({out_pq.stat().st_size / 1e6:.2f} MB)")

    summary: Dict[str, Any] = {
        "extraction_elapsed_s": round(time.time() - t0, 2),
        "aggregate_stats": agg_stats,
        "by_airframe": {},
    }
    print("\n=== Clean Per-Lap Summary by Airframe ===")
    for dt, g in laps_df.groupby("drone_type"):
        st = {
            "n_laps": int(len(g)),
            "n_flights": int(g["rid"].nunique()),
            "n_owners": int(g["owner"].nunique()),
            "interior_lap_frac": round(float(g["is_interior_lap"].mean()), 4),
            "geom_A_frac": round(float((g["geom_type"] == "A_drop_near_base").mean()), 4),
            "d_m_med": round(float(g["d_m"].median()), 2),
            "d_m_p10_p90": [round(float(g["d_m"].quantile(0.1)), 1), round(float(g["d_m"].quantile(0.9)), 1)],
            "dh_m_med": round(float(g["dh_m"].median()), 2),
            "abs_dh_m_med": round(float(g["abs_dh_m"].median()), 2),
            "loaded_kg_med": round(float(g["loaded_kg"].median()), 2),
            "loaded_kg_p90": round(float(g["loaded_kg"].quantile(0.9)), 2),
            "lap_time_s_med": round(float(g["lap_time_s"].median()), 2),
            "lap_time_s_mean": round(float(g["lap_time_s"].mean()), 2),
            "hook_dwell_s_med": round(float(g["hook_dwell_s"].median()), 2),
            "drop_dwell_s_med": round(float(g["drop_dwell_s"].median()), 2),
            "soc_drop_pp_med": round(float(g["soc_drop_pp"].median()), 2),
            "soc_drop_pp_mean": round(float(g["soc_drop_pp"].mean()), 2),
            "prod_t_h_med": round(float(g["prod_t_h"].median()), 3),
            "prod_t_h_mean": round(float(g["prod_t_h"].mean()), 3),
            "vxy_loaded_med": round(float(g["vxy_cruise_loaded"].median()), 2),
            "vxy_empty_med": round(float(g["vxy_cruise_empty"].median()), 2),
        }
        summary["by_airframe"][str(dt)] = st
        print(
            f"{dt:16s} | laps={st['n_laps']:7,d} | flt={st['n_flights']:5,d} | own={st['n_owners']:2d} | "
            f"d={st['d_m_med']:5.1f}m | dh={st['dh_m_med']:+6.1f}m | kg={st['loaded_kg_med']:5.1f} | "
            f"tau={st['lap_time_s_med']:5.1f}s | dsoc={st['soc_drop_pp_med']:4.1f}pp | "
            f"prod={st['prod_t_h_med']:4.2f}t/h | vL={st['vxy_loaded_med']:4.1f} vE={st['vxy_empty_med']:4.1f}"
        )

    with open(OUT_DIR / "clean_laps_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
