from __future__ import annotations

import glob
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq

OUT_DIR = Path('/data/bamboo_mujoco_sim/zhushan_env/experiments/v21_calibration_analysis')
SHARD_DIR = Path('/data/zh_dji_pool/parquet_10hz/trajectories_lift')


def _measure_hover_dwell(t_s: np.ndarray, vxy: np.ndarray, center_idx: int, v_thresh: float = 1.0, max_win_s: float = 90.0) -> float:
    n = len(t_s)
    if n == 0 or center_idx < 0 or center_idx >= n:
        return float('nan')
    t_c = float(t_s[center_idx])
    best = center_idx
    if not math.isfinite(float(vxy[best])) or float(vxy[best]) > v_thresh:
        lo = max(0, center_idx - 50)
        hi = min(n - 1, center_idx + 50)
        cands = [k for k in range(lo, hi + 1) if math.isfinite(float(vxy[k])) and float(vxy[k]) <= v_thresh]
        if not cands:
            return 0.0
        best = min(cands, key=lambda k: abs(k - center_idx))
    l_idx = best
    while l_idx > 0 and (t_c - float(t_s[l_idx - 1])) <= max_win_s and math.isfinite(float(vxy[l_idx - 1])) and float(vxy[l_idx - 1]) <= v_thresh:
        l_idx -= 1
    r_idx = best
    while r_idx + 1 < n and (float(t_s[r_idx + 1]) - t_c) <= max_win_s and math.isfinite(float(vxy[r_idx + 1])) and float(vxy[r_idx + 1]) <= v_thresh:
        r_idx += 1
    return float(max(0.0, float(t_s[r_idx]) - float(t_s[l_idx])))


def _stats(arr: np.ndarray) -> Optional[Dict[str, float]]:
    if arr is None or len(arr) == 0:
        return None
    a = arr[np.isfinite(arr)]
    if len(a) == 0:
        return None
    q10, q25, q50, q75, q90, q95 = np.quantile(a, [0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    return {
        'n': int(len(a)),
        'mean': round(float(np.mean(a)), 3),
        'std': round(float(np.std(a)), 3),
        'p10': round(float(q10), 3),
        'p25': round(float(q25), 3),
        'median': round(float(q50), 3),
        'p75': round(float(q75), 3),
        'p90': round(float(q90), 3),
        'p95': round(float(q95), 3),
    }


def process_shard(shard_path: str) -> Dict[str, Any]:
    cols = ['rid', 't_s', 'local_x_m', 'local_y_m', 'rel_h_m', 'vxy', 'load_kg', 'f10_event']
    try:
        tbl = pq.read_table(shard_path, columns=cols)
    except Exception as exc:
        return {'error': str(exc), 'shard': shard_path}

    rid_arr = tbl['rid'].to_numpy(zero_copy_only=False)
    t_arr = tbl['t_s'].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    x_arr = tbl['local_x_m'].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    y_arr = tbl['local_y_m'].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    h_arr = tbl['rel_h_m'].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    vxy_arr = tbl['vxy'].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    load_arr = tbl['load_kg'].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    f10_arr = tbl['f10_event'].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)

    n_rows = len(rid_arr)
    if n_rows == 0:
        return {'n_rows': 0, 'n_flights': 0}

    # Find contiguous flight boundaries (shards are written flight-by-flight)
    change_idx = np.flatnonzero(rid_arr[1:] != rid_arr[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [n_rows]))

    out = {
        'n_rows': int(n_rows),
        'n_flights': int(len(starts)),
        'flights_with_laps': 0,
        'flights_with_f10_7': 0,
        'f10_7_matched_up': 0,
        'f10_7_matched_dn': 0,
        'f10_7_total_events': 0,
        'f10_7_val_counts': {},
        'n_load_laps_list': [],
        # Per-event dwells
        'hook_dwell_all': [],
        'hook_dwell_first': [],
        'hook_dwell_repeat': [],
        'hook_dwell_f10_matched': [],
        'hook_dwell_unmatched': [],
        'drop_dwell_all': [],
        'drop_dwell_f10_matched': [],
        'drop_dwell_unmatched': [],
        # Flight-median dwells (matches build_parquet_10hz.py)
        'hook_dwell_flight_med': [],
        'drop_dwell_flight_med': [],
        # Cycle times & geometry
        'lap_cycle_up2up': [],
        'lap_cycle_dn2dn': [],
        'lap_cycle_flight_med': [],
        'loaded_leg_s': [],
        'unloaded_leg_s': [],
        'lap_d_m': [],
        'lap_dh_m': [],
        # Loads & dynamic tension
        'loaded_kg_flight_med': [],
        'loaded_kg_flight_max': [],
        'dyn_tension_std_all_loaded_hp21': [],
        'dyn_tension_std_cruise_hp21': [],
        'dyn_tension_std_cruise_hp11': [],
        'dyn_tension_std_cruise_raw': [],
        'dyn_tension_rel_std_cruise_hp21': [],
        'dyn_tension_rel_std_cruise_raw': [],
        'dyn_tension_peak_freq_hz': [],
        'cruise_vxy_med': [],
        # Binned by load mass
        'dyn_hp21_by_load_bin': {'20_50': [], '50_75': [], '75_plus': []},
    }

    kernel21 = np.ones(21, dtype=np.float64) / 21.0
    kernel11 = np.ones(11, dtype=np.float64) / 11.0

    for s, e in zip(starts, ends):
        t_s = t_arr[s:e]
        vxy = vxy_arr[s:e]
        load_kg = load_arr[s:e]
        f10_7 = f10_arr[s:e]
        lx = x_arr[s:e]
        ly = y_arr[s:e]
        lh = h_arr[s:e]
        n = e - s
        if n < 20 or not np.any(np.isfinite(load_kg)):
            continue

        f10_7_idx = np.flatnonzero(np.isfinite(f10_7))
        f10_7_cnt = int(len(f10_7_idx))
        if f10_7_cnt > 0:
            out['flights_with_f10_7'] += 1
            out['f10_7_total_events'] += f10_7_cnt
            vals, cnts = np.unique(np.round(f10_7[f10_7_idx], 2), return_counts=True)
            for v, c in zip(vals, cnts):
                k = str(float(v))
                out['f10_7_val_counts'][k] = out['f10_7_val_counts'].get(k, 0) + int(c)

        # Hysteresis lap detection (identical to build_parquet_10hz.py)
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

        n_laps = len(up_idxs)
        if n_laps == 0:
            continue
        out['flights_with_laps'] += 1
        out['n_load_laps_list'].append(n_laps)

        f10_7_times = t_s[f10_7_idx] if f10_7_cnt > 0 else np.empty(0, dtype=np.float64)

        f_hooks: List[float] = []
        for lap_k, uidx in enumerate(up_idxs):
            anchor = uidx
            matched = False
            if len(f10_7_times) > 0:
                diffs = np.abs(f10_7_times - t_s[uidx])
                j = int(np.argmin(diffs))
                if diffs[j] <= 15.0:
                    matched = True
                    out['f10_7_matched_up'] += 1
                    anchor = int(f10_7_idx[j])
            dw = _measure_hover_dwell(t_s, vxy, anchor)
            if math.isfinite(dw) and 1.0 <= dw <= 120.0:
                f_hooks.append(dw)
                out['hook_dwell_all'].append(dw)
                if lap_k == 0:
                    out['hook_dwell_first'].append(dw)
                else:
                    out['hook_dwell_repeat'].append(dw)
                if matched:
                    out['hook_dwell_f10_matched'].append(dw)
                else:
                    out['hook_dwell_unmatched'].append(dw)

        f_drops: List[float] = []
        for didx in dn_idxs:
            anchor = didx
            matched = False
            if len(f10_7_times) > 0:
                diffs = np.abs(f10_7_times - t_s[didx])
                j = int(np.argmin(diffs))
                if diffs[j] <= 15.0:
                    matched = True
                    out['f10_7_matched_dn'] += 1
                    anchor = int(f10_7_idx[j])
            dw = _measure_hover_dwell(t_s, vxy, anchor)
            if math.isfinite(dw) and 1.0 <= dw <= 120.0:
                f_drops.append(dw)
                out['drop_dwell_all'].append(dw)
                if matched:
                    out['drop_dwell_f10_matched'].append(dw)
                else:
                    out['drop_dwell_unmatched'].append(dw)

        if f_hooks:
            out['hook_dwell_flight_med'].append(float(np.median(f_hooks)))
        if f_drops:
            out['drop_dwell_flight_med'].append(float(np.median(f_drops)))

        # Cycle times & leg durations
        f_cycles: List[float] = []
        for k in range(len(up_idxs) - 1):
            dt_cyc = float(t_s[up_idxs[k + 1]] - t_s[up_idxs[k]])
            if 20.0 <= dt_cyc <= 600.0:
                out['lap_cycle_up2up'].append(dt_cyc)
                f_cycles.append(dt_cyc)
        for k in range(len(dn_idxs) - 1):
            dt_cyc = float(t_s[dn_idxs[k + 1]] - t_s[dn_idxs[k]])
            if 20.0 <= dt_cyc <= 600.0:
                out['lap_cycle_dn2dn'].append(dt_cyc)
        if f_cycles:
            out['lap_cycle_flight_med'].append(float(np.median(f_cycles)))

        n_pairs = min(len(up_idxs), len(dn_idxs))
        for k in range(n_pairs):
            u, d = up_idxs[k], dn_idxs[k]
            if d > u:
                dt_load = float(t_s[d] - t_s[u])
                if 5.0 <= dt_load <= 400.0:
                    out['loaded_leg_s'].append(dt_load)
                if math.isfinite(lx[u]) and math.isfinite(lx[d]) and math.isfinite(ly[u]) and math.isfinite(ly[d]):
                    dist = math.hypot(lx[d] - lx[u], ly[d] - ly[u])
                    if 10.0 <= dist <= 2000.0:
                        out['lap_d_m'].append(dist)
                if math.isfinite(lh[u]) and math.isfinite(lh[d]):
                    dh = float(lh[d] - lh[u])
                    if -500.0 <= dh <= 500.0:
                        out['lap_dh_m'].append(dh)
            if k + 1 < len(up_idxs) and up_idxs[k + 1] > d:
                dt_un = float(t_s[up_idxs[k + 1]] - t_s[d])
                if 5.0 <= dt_un <= 400.0:
                    out['unloaded_leg_s'].append(dt_un)

        # Loaded tension stats
        loaded_mask = np.isfinite(load_kg) & (load_kg > 20.0)
        if np.sum(loaded_mask) >= 30:
            lvals = load_kg[loaded_mask]
            lmed = float(np.median(lvals))
            out['loaded_kg_flight_med'].append(lmed)
            out['loaded_kg_flight_max'].append(float(np.max(lvals)))
            sm21 = np.convolve(lvals, kernel21, mode='valid')
            hp21_all = float(np.std(lvals[10:-10] - sm21))
            out['dyn_tension_std_all_loaded_hp21'].append(hp21_all)

            # Strict loaded cruise: contiguous segments where load_kg > 20 & vxy >= 2.0
            cruise_mask = loaded_mask & np.isfinite(vxy) & (vxy >= 2.0)
            # Extract contiguous runs >= 40 samples (4s) to avoid splicing discontinuities across laps
            c_int = cruise_mask.astype(np.int8)
            diff_c = np.diff(np.concatenate(([0], c_int, [0])))
            c_starts = np.flatnonzero(diff_c == 1)
            c_ends = np.flatnonzero(diff_c == -1)

            seg_hp21: List[float] = []
            seg_hp11: List[float] = []
            seg_raw: List[float] = []
            seg_rel_hp21: List[float] = []
            seg_rel_raw: List[float] = []
            seg_vxy: List[float] = []
            seg_pfreq: List[float] = []

            for cs, ce in zip(c_starts, c_ends):
                if (ce - cs) < 50:  # >= 5 seconds of continuous loaded cruise
                    continue
                # Trim 1s (10 samples) at segment edges to exclude lift-off / braking transients
                seg = load_kg[cs + 10 : ce - 10]
                if len(seg) < 30:
                    continue
                seg_med = float(np.median(seg))
                if seg_med < 20.0:
                    continue
                s21 = np.convolve(seg, kernel21, mode='valid')
                r21 = seg[10:-10] - s21
                std21 = float(np.std(r21))

                s11 = np.convolve(seg, kernel11, mode='valid')
                r11 = seg[5:-5] - s11
                std11 = float(np.std(r11))

                std_raw = float(np.std(seg))
                seg_hp21.append(std21)
                seg_hp11.append(std11)
                seg_raw.append(std_raw)
                seg_rel_hp21.append(std21 / seg_med)
                seg_rel_raw.append(std_raw / seg_med)
                seg_vxy.append(float(np.median(vxy[cs + 10 : ce - 10])))

                # Dominant frequency in 0.1 - 3.5 Hz (10 Hz sampling -> Nyquist 5 Hz)
                if len(seg) >= 60:
                    dt_seg = np.diff(t_s[cs + 10 : ce - 10])
                    dt_med = float(np.median(dt_seg)) if len(dt_seg) else 0.1
                    if 0.08 <= dt_med <= 0.12:
                        sig = seg - np.mean(seg)
                        freqs = np.fft.rfftfreq(len(sig), d=dt_med)
                        psd = np.abs(np.fft.rfft(sig)) ** 2
                        band = (freqs >= 0.10) & (freqs <= 3.5)
                        if np.any(band):
                            pf = float(freqs[band][int(np.argmax(psd[band]))])
                            seg_pfreq.append(pf)

            if seg_hp21:
                m_hp21 = float(np.median(seg_hp21))
                out['dyn_tension_std_cruise_hp21'].append(m_hp21)
                out['dyn_tension_std_cruise_hp11'].append(float(np.median(seg_hp11)))
                out['dyn_tension_std_cruise_raw'].append(float(np.median(seg_raw)))
                out['dyn_tension_rel_std_cruise_hp21'].append(float(np.median(seg_rel_hp21)))
                out['dyn_tension_rel_std_cruise_raw'].append(float(np.median(seg_rel_raw)))
                out['cruise_vxy_med'].append(float(np.median(seg_vxy)))
                if seg_pfreq:
                    out['dyn_tension_peak_freq_hz'].append(float(np.median(seg_pfreq)))
                if lmed < 50.0:
                    out['dyn_hp21_by_load_bin']['20_50'].append(m_hp21)
                elif lmed < 75.0:
                    out['dyn_hp21_by_load_bin']['50_75'].append(m_hp21)
                else:
                    out['dyn_hp21_by_load_bin']['75_plus'].append(m_hp21)

    return out


def main() -> None:
    t0 = time.time()
    shards = sorted(glob.glob(str(SHARD_DIR / 'part_*.parquet')))
    print(f'[LIFT_PARQUET] scanning {len(shards)} shards with 6 workers...', flush=True)

    agg_lists: Dict[str, List[float]] = {
        k: [] for k in [
            'n_load_laps_list', 'hook_dwell_all', 'hook_dwell_first', 'hook_dwell_repeat',
            'hook_dwell_f10_matched', 'hook_dwell_unmatched',
            'drop_dwell_all', 'drop_dwell_f10_matched', 'drop_dwell_unmatched',
            'hook_dwell_flight_med', 'drop_dwell_flight_med',
            'lap_cycle_up2up', 'lap_cycle_dn2dn', 'lap_cycle_flight_med',
            'loaded_leg_s', 'unloaded_leg_s', 'lap_d_m', 'lap_dh_m',
            'loaded_kg_flight_med', 'loaded_kg_flight_max',
            'dyn_tension_std_all_loaded_hp21', 'dyn_tension_std_cruise_hp21',
            'dyn_tension_std_cruise_hp11', 'dyn_tension_std_cruise_raw',
            'dyn_tension_rel_std_cruise_hp21', 'dyn_tension_rel_std_cruise_raw',
            'dyn_tension_peak_freq_hz', 'cruise_vxy_med',
        ]
    }
    load_bins: Dict[str, List[float]] = {'20_50': [], '50_75': [], '75_plus': []}
    f10_val_counts: Dict[str, int] = {}
    totals = {
        'shards_read': 0,
        'shards_err': 0,
        'n_rows': 0,
        'n_flights': 0,
        'flights_with_laps': 0,
        'flights_with_f10_7': 0,
        'f10_7_matched_up': 0,
        'f10_7_matched_dn': 0,
        'f10_7_total_events': 0,
    }

    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(process_shard, p) for p in shards]
        for fut in as_completed(futs):
            res = fut.result()
            if 'error' in res:
                totals['shards_err'] += 1
                continue
            totals['shards_read'] += 1
            for k in ('n_rows', 'n_flights', 'flights_with_laps', 'flights_with_f10_7',
                      'f10_7_matched_up', 'f10_7_matched_dn', 'f10_7_total_events'):
                totals[k] += int(res.get(k, 0))
            for vk, vc in res.get('f10_7_val_counts', {}).items():
                f10_val_counts[vk] = f10_val_counts.get(vk, 0) + int(vc)
            for k in agg_lists:
                agg_lists[k].extend(res.get(k, []))
            for bk in load_bins:
                load_bins[bk].extend(res.get('dyn_hp21_by_load_bin', {}).get(bk, []))

    summary = {
        'elapsed_s': round(time.time() - t0, 2),
        'totals': totals,
        'f10_7_top_values': dict(sorted(f10_val_counts.items(), key=lambda kv: -kv[1])[:15]),
        'distributions': {k: _stats(np.asarray(v, dtype=np.float64)) for k, v in agg_lists.items()},
        'dyn_hp21_by_load_bin': {k: _stats(np.asarray(v, dtype=np.float64)) for k, v in load_bins.items()},
    }
    out_path = OUT_DIR / 'real_lift_empirical.json'
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[LIFT_PARQUET] DONE in {summary["elapsed_s"]}s -> {out_path}', flush=True)
    print(json.dumps({
        'totals': totals,
        'hook_dwell_flight_med': summary['distributions']['hook_dwell_flight_med'],
        'hook_dwell_first': summary['distributions']['hook_dwell_first'],
        'hook_dwell_repeat': summary['distributions']['hook_dwell_repeat'],
        'drop_dwell_flight_med': summary['distributions']['drop_dwell_flight_med'],
        'lap_cycle_up2up': summary['distributions']['lap_cycle_up2up'],
        'lap_cycle_flight_med': summary['distributions']['lap_cycle_flight_med'],
        'dyn_all_hp21': summary['distributions']['dyn_tension_std_all_loaded_hp21'],
        'dyn_cruise_hp21': summary['distributions']['dyn_tension_std_cruise_hp21'],
        'dyn_cruise_raw': summary['distributions']['dyn_tension_std_cruise_raw'],
        'dyn_peak_freq_hz': summary['distributions']['dyn_tension_peak_freq_hz'],
    }, indent=2), flush=True)


if __name__ == '__main__':
    main()
