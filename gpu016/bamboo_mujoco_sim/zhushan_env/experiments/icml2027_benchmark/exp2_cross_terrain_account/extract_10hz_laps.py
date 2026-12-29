from __future__ import annotations

import glob
import json
import math
import os
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/icml2027_benchmark/exp2_cross_terrain_account")
SHARD_DIR = Path("/data/zh_dji_pool/parquet_10hz/trajectories_lift")
INDEX_PATH = Path("/data/zh_dji_pool/parquet_10hz/flights_index.parquet")
DB_PATH = Path("/data/zh_dji_pool/progress_pool.db")


def _measure_hover_dwell(
    t_s: np.ndarray,
    vxy: np.ndarray,
    center_idx: int,
    v_thresh: float = 1.0,
    max_win_s: float = 90.0,
) -> float:
    n = len(t_s)
    if n == 0 or center_idx < 0 or center_idx >= n:
        return float("nan")
    t_c = float(t_s[center_idx])
    best = center_idx
    if not math.isfinite(float(vxy[best])) or float(vxy[best]) > v_thresh:
        lo = max(0, center_idx - 50)
        hi = min(n - 1, center_idx + 50)
        best_dist = 999999
        found = -1
        for k in range(lo, hi + 1):
            v = float(vxy[k])
            if math.isfinite(v) and v <= v_thresh:
                d = abs(k - center_idx)
                if d < best_dist:
                    best_dist = d
                    found = k
        if found < 0:
            return 0.0
        best = found
    l_idx = best
    while l_idx > 0 and (t_c - float(t_s[l_idx - 1])) <= max_win_s:
        v = float(vxy[l_idx - 1])
        if math.isfinite(v) and v <= v_thresh:
            l_idx -= 1
        else:
            break
    r_idx = best
    while r_idx + 1 < n and (float(t_s[r_idx + 1]) - t_c) <= max_win_s:
        v = float(vxy[r_idx + 1])
        if math.isfinite(v) and v <= v_thresh:
            r_idx += 1
        else:
            break
    return float(max(0.0, float(t_s[r_idx]) - float(t_s[l_idx])))


def _win_median(arr: np.ndarray, idx: int, half_w: int = 20) -> float:
    lo = max(0, idx - half_w)
    hi = min(len(arr), idx + half_w + 1)
    seg = arr[lo:hi]
    fin = seg[np.isfinite(seg)]
    if len(fin) == 0:
        return float("nan")
    return float(np.median(fin))


def process_shard(shard_path: str, valid_rids: set) -> List[Dict[str, Any]]:
    cols = ["rid", "t_s", "local_x_m", "local_y_m", "rel_h_m", "vxy", "load_kg", "soc_pct"]
    tbl = pq.read_table(shard_path, columns=cols)
    rid_arr = tbl["rid"].to_numpy(zero_copy_only=False)
    t_arr = tbl["t_s"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    x_arr = tbl["local_x_m"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    y_arr = tbl["local_y_m"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    h_arr = tbl["rel_h_m"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    vxy_arr = tbl["vxy"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    load_arr = tbl["load_kg"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    soc_arr = tbl["soc_pct"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)

    n_rows = len(rid_arr)
    if n_rows == 0:
        return []

    change_idx = np.flatnonzero(rid_arr[1:] != rid_arr[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [n_rows]))

    lap_rows: List[Dict[str, Any]] = []
    for s, e in zip(starts, ends):
        rid = str(rid_arr[s])
        if rid not in valid_rids:
            continue
        n = e - s
        if n < 50:
            continue

        t_s = t_arr[s:e]
        lx = x_arr[s:e]
        ly = y_arr[s:e]
        lh = h_arr[s:e]
        vxy = vxy_arr[s:e]
        load_kg = load_arr[s:e]
        soc = soc_arr[s:e]

        if not np.any(np.isfinite(load_kg)):
            continue
        fin_soc_idx = np.flatnonzero(np.isfinite(soc))
        has_soc = len(fin_soc_idx) >= 2
        if has_soc:
            soc_interp = np.interp(t_s, t_s[fin_soc_idx], soc[fin_soc_idx])
        else:
            soc_interp = np.full(n, np.nan, dtype=np.float64)

        # Hysteresis lap detection (exact match to build_parquet_10hz / analyze_lift_parquet)
        in_load = False
        above_since: Optional[float] = None
        below_since: Optional[float] = None
        up_idxs: List[int] = []
        dn_idxs: List[int] = []
        for i in range(n):
            lk = float(load_kg[i])
            if not math.isfinite(lk):
                continue
            ti = float(t_s[i])
            if not in_load:
                if lk > 20.0:
                    if above_since is None:
                        above_since = ti
                    elif (ti - above_since) >= 2.0:
                        in_load = True
                        up_idxs.append(i)
                        below_since = None
                else:
                    above_since = None
            else:
                if lk < 10.0:
                    if below_since is None:
                        below_since = ti
                    elif (ti - below_since) >= 2.0:
                        in_load = False
                        dn_idxs.append(i)
                        above_since = None
                else:
                    below_since = None

        n_pairs = min(len(up_idxs), len(dn_idxs))
        if n_pairs == 0:
            continue

        # Keep valid ordered pairs (up < dn)
        pairs = []
        for k in range(n_pairs):
            if up_idxs[k] < dn_idxs[k]:
                pairs.append((up_idxs[k], dn_idxs[k]))
        n_laps = len(pairs)
        if n_laps == 0:
            continue

        # Find takeoff index (first moving frame before first hook)
        first_up = pairs[0][0]
        mov = np.flatnonzero((vxy[:first_up] > 1.0) & np.isfinite(vxy[:first_up]))
        takeoff_idx = int(mov[0]) if len(mov) > 0 else 0

        soc_flight_start = float(soc_interp[0]) if has_soc else float("nan")
        soc_flight_end = float(soc_interp[-1]) if has_soc else float("nan")
        flight_dur_s = float(t_s[-1] - t_s[0])

        for k, (uidx, didx) in enumerate(pairs):
            prev_end = takeoff_idx if k == 0 else pairs[k - 1][1]
            tau_s = float(t_s[didx] - t_s[prev_end])
            loaded_leg_s = float(t_s[didx] - t_s[uidx])
            unloaded_leg_s = float(t_s[uidx] - t_s[prev_end])

            soc_before = float(soc_interp[prev_end]) if has_soc else float("nan")
            soc_after = float(soc_interp[didx]) if has_soc else float("nan")
            soc_drop_pp = (soc_before - soc_after) if has_soc else float("nan")

            x_h = _win_median(lx, uidx, 10)
            y_h = _win_median(ly, uidx, 10)
            x_d = _win_median(lx, didx, 10)
            y_d = _win_median(ly, didx, 10)
            d_m = float(math.hypot(x_h - x_d, y_h - y_d))

            h_h = _win_median(lh, uidx, 30)
            h_d = _win_median(lh, didx, 30)
            if math.isfinite(h_h) and math.isfinite(h_d):
                dh_m = float(h_h - h_d)
            else:
                # Fallback to nearest finite h in lap segment
                seg_h = lh[prev_end:didx + 1]
                fin_h = seg_h[np.isfinite(seg_h)]
                dh_m = float(np.max(fin_h) - np.min(fin_h)) if len(fin_h) >= 2 else 0.0

            seg_load = load_kg[uidx:didx + 1]
            pos_load = seg_load[np.isfinite(seg_load) & (seg_load > 10.0) & (seg_load < 250.0)]
            med_load = float(np.median(pos_load)) if len(pos_load) > 0 else float("nan")

            hook_dw = _measure_hover_dwell(t_s, vxy, uidx)
            drop_dw = _measure_hover_dwell(t_s, vxy, didx)

            lap_rows.append({
                "rid": rid,
                "lap_idx": int(k + 1),
                "n_laps": int(n_laps),
                "continue_next": int(1 if k < (n_laps - 1) else 0),
                "tau_s": tau_s,
                "loaded_leg_s": loaded_leg_s,
                "unloaded_leg_s": unloaded_leg_s,
                "d_m": d_m,
                "dh_m": dh_m,
                "load_kg": med_load,
                "hook_dwell_s": hook_dw,
                "drop_dwell_s": drop_dw,
                "soc_before": soc_before,
                "soc_after": soc_after,
                "soc_drop_pp": soc_drop_pp,
                "soc_flight_start": soc_flight_start,
                "soc_flight_end": soc_flight_end,
                "flight_dur_s": flight_dur_s,
            })
    return lap_rows


def main() -> None:
    t0 = time.time()
    df_idx = pd.read_parquet(INDEX_PATH)
    lift = df_idx[(df_idx["op_bucket"] == "lift") & (df_idx["gps_cross_qc_pass"] == True)].copy()
    con = sqlite3.connect(str(DB_PATH))
    pilots = pd.read_sql("SELECT owner, prov, city FROM pilots_pool", con)
    con.close()
    lift = lift.merge(pilots, on="owner", how="left")
    lift["prov"] = lift["prov"].fillna("未标注")
    valid_rids = set(lift["rid"].astype(str))
    print(f"[extract] Clean lift flights in index: {len(valid_rids)}, owners: {len(lift.owner.unique())}")

    shards = sorted(glob.glob(str(SHARD_DIR / "part_*.parquet")))
    print(f"[extract] Scanning {len(shards)} shards with 20 CPU workers...")
    all_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(process_shard, sh, valid_rids) for sh in shards]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            all_rows.extend(res)
            done += 1
            if done % 25 == 0 or done == len(shards):
                print(f"  done {done}/{len(shards)} shards ({len(all_rows)} laps, {time.time()-t0:.1f}s)")

    df_laps = pd.DataFrame(all_rows)
    meta_cols = ["rid", "owner", "source", "prov", "city", "drone_type", "start_ts_ms",
                 "enu_max_r_m", "enu_max_h_m", "soc_start", "soc_end", "duration_s"]
    df_laps = df_laps.merge(lift[meta_cols], on="rid", how="left")
    df_laps["d3d_m"] = np.hypot(df_laps["d_m"], df_laps["dh_m"])
    # Instantaneous lap productivity (ton/h including amortized swap overhead per lap)
    df_laps["prod_t_h_lap"] = (df_laps["load_kg"] / 1000.0) / ((df_laps["tau_s"] + 90.0 / df_laps["n_laps"]) / 3600.0)

    laps_path = OUT_DIR / "lift_laps_10hz.parquet"
    df_laps.to_parquet(laps_path, index=False)

    # Also build flight-level aggregated table
    valid_lap = df_laps[
        df_laps["tau_s"].between(15.0, 600.0) &
        df_laps["d_m"].between(10.0, 2000.0) &
        df_laps["load_kg"].between(15.0, 220.0) &
        df_laps["soc_drop_pp"].between(0.5, 90.0)
    ].copy()
    fl_agg = valid_lap.groupby("rid", as_index=False).agg(
        owner=("owner", "first"),
        source=("source", "first"),
        prov=("prov", "first"),
        drone_type=("drone_type", "first"),
        n_laps=("n_laps", "first"),
        n_valid_laps=("lap_idx", "count"),
        med_d_m=("d_m", "median"),
        med_dh_m=("dh_m", "median"),
        med_load_kg=("load_kg", "median"),
        med_hook_dwell_s=("hook_dwell_s", "median"),
        med_drop_dwell_s=("drop_dwell_s", "median"),
        mean_tau_s=("tau_s", "mean"),
        mean_soc_drop_pp=("soc_drop_pp", "mean"),
        sum_soc_drop_pp=("soc_drop_pp", "sum"),
        soc_start=("soc_flight_start", "first"),
        soc_end=("soc_flight_end", "first"),
        flight_dur_s=("flight_dur_s", "first"),
    )
    fl_agg["total_payload_kg"] = fl_agg["med_load_kg"] * fl_agg["n_laps"]
    fl_agg["prod_t_h"] = (fl_agg["total_payload_kg"] / 1000.0) / ((fl_agg["flight_dur_s"] + 90.0) / 3600.0)
    fl_path = OUT_DIR / "lift_flights_10hz.parquet"
    fl_agg.to_parquet(fl_path, index=False)

    print(f"[extract] Saved {len(df_laps)} total laps ({len(valid_lap)} clean laps) across {len(fl_agg)} clean flights in {time.time()-t0:.1f}s")
    print("[extract] Clean flights by prov:")
    print(fl_agg["prov"].value_counts())
    print("[extract] Clean laps by prov:")
    print(valid_lap["prov"].value_counts())


if __name__ == "__main__":
    main()
