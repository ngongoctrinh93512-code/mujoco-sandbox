#!/usr/bin/env python3
"""
Dark-Knowledge Satellite-Trajectory Fusion Probe:
Aligns MILLIONS of real 10 Hz Spreading & Spraying frames pixel-by-pixel to:
  1. Meta 1 m High-Resolution Canopy Height Map (Tolan et al., 2024; quadkeys 132120310 & 132120301)
  2. 0.5 m Jilin-1 z18 Pre-computed Semantic Rasters (all_ridge_new_labels_t050.vrt, all_roads_labels.vrt, all_landcover_labels.vrt)

Directly tests 4 high-taste hypotheses:
  (1) Symmetric 1 m CHM tracking in Spreading & Spraying (within-flight FE, mirroring Bamboo t=+121.4)
  (2) Hurdle-Jumper (Q1 experts) vs Whole-Field Lazy Height-Locker (Q2/Q4) on tree-rimmed paddies
  (3) Pixel-level separation of Physically Forced Obstacle Clearance vs Pure Zero-Tree Moral Hazard
  (4) "Ghost Obstacles" (Dark Knowledge): 10m x 10m spots where Meta 1m CHM == 0 m yet >=5 flights
      repeatedly spike altitude (+2m+) — human 10 Hz trajectories acting as a free invisible-powerline/hazard radar!
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from scipy.ndimage import distance_transform_edt, maximum_filter

DB_DIR = Path('/data/dji_agras_db_20261219/tables')
CHM_DIR = Path('/data/agri_mujoco_sim/inputs/meta_chm_1m')
JL1_VRT_DIR = Path('/data/jl1_nanping_jiangxi_spreading_z18_20261022/vrt')
ECON_DIR = Path('/data/agri_mujoco_sim/outputs/three_task_econ_rl')
OUT_DIR = Path('/data/agri_mujoco_sim/outputs/dark_knowledge_satellite')
OUT_DIR.mkdir(parents=True, exist_ok=True)

MERC_MAX = 20037508.342789244


def latlon_to_merc(lat: np.ndarray, lon: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = lon * MERC_MAX / 180.0
    y = np.log(np.tan((90.0 + np.clip(lat, -85.0, 85.0)) * math.pi / 360.0)) * MERC_MAX / math.pi
    return x, y


def merc_to_latlon(x: float, y: float) -> Tuple[float, float]:
    lon = x * 180.0 / MERC_MAX
    lat = math.degrees(2.0 * math.atan(math.exp(y * math.pi / MERC_MAX)) - math.pi / 2.0)
    return lat, lon


def _worker_process_shard(args: Tuple[str, str, Dict[str, str], Dict[str, str], int]) -> Dict[str, Any]:
    shard_path, task, owner_map, quad_map, stride = args
    chm_files = sorted(CHM_DIR.glob('*.tif'))
    chm_ds_list = []
    for cf_p in chm_files:
        ds = rasterio.open(cf_p)
        chm_ds_list.append((ds, ds.bounds))

    ridge_ds = rasterio.open(JL1_VRT_DIR / 'all_ridge_new_labels_t050.vrt')
    road_ds = rasterio.open(JL1_VRT_DIR / 'all_roads_labels.vrt')

    act_col = 'spread_on' if task == 'spread' else 'spray_on'
    cols = ['rid', 'lat', 'lon', 'radar_alt_m', 'rel_h_m', 'vxy', act_col, 'mode']
    if task == 'spread':
        cols.append('spread_rate')  # f8.3 = disc_rpm
    df = pd.read_parquet(shard_path, columns=cols)

    rids = df['rid'].to_numpy()
    change = np.flatnonzero(rids[1:] != rids[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(df)]])

    lat_a = df['lat'].to_numpy(dtype=np.float64)
    lon_a = df['lon'].to_numpy(dtype=np.float64)
    h_a = df['radar_alt_m'].to_numpy(dtype=np.float64)
    rh_a = df['rel_h_m'].to_numpy(dtype=np.float64)
    v_a = df['vxy'].to_numpy(dtype=np.float64)
    act_a = df[act_col].to_numpy(dtype=np.int32) > 0
    fm_a = df['mode'].to_numpy(dtype=np.int32)
    rpm_a = df['spread_rate'].to_numpy(dtype=np.float64) if task == 'spread' else None

    # Accumulators for frame-level CHM bins & within-flight FE sums
    # Bins by chm_max_15m: [0-1), [1-5), [5-10), [10-15), [15+)
    n_bins = 5
    bin_stats = np.zeros((n_bins, 7), dtype=np.float64)  # count, sum_h, sum_h2, sum_v, sum_rpm, sum_chm0, sum_relh
    bin0_stats = np.zeros((n_bins, 7), dtype=np.float64)

    fe_groups = ['ALL', 'Q1', 'Q2', 'Q3', 'Q4', 'AUTO', 'MANUAL']
    fe_acc = {g: {'n': 0, 'n_flights': 0, 'XtX': np.zeros((2, 2)), 'Xty': np.zeros(2), 'y2': 0.0, 'S_list': []} for g in fe_groups}
    fe_relh_acc = {g: {'n': 0, 'n_flights': 0, 'XtX': np.zeros((2, 2)), 'Xty': np.zeros(2), 'y2': 0.0, 'S_list': []} for g in fe_groups}

    flight_rows: List[Dict[str, Any]] = []
    # Ghost obstacle cell accumulator: (cx10, cy10) -> [count_flights, sum_dh, sum_h, max_chm15, sum_v, rid_sample_list]
    ghost_cells: Dict[Tuple[int, int], List[Any]] = {}

    for s, e in zip(starts, ends):
        rid = str(rids[s])
        # Active points
        la = lat_a[s:e]
        lo = lon_a[s:e]
        h = h_a[s:e]
        rh = rh_a[s:e]
        v = v_a[s:e]
        act = act_a[s:e]
        fm = fm_a[s:e]
        ok = act & np.isfinite(la) & np.isfinite(lo) & np.isfinite(h) & np.isfinite(rh) & (la > 15.0) & (la < 55.0) & (h > 0.2) & (h < 30.0)
        if ok.sum() < 25:
            continue
        idx = np.flatnonzero(ok)[::stride]
        if len(idx) < 12:
            continue
        la_k = la[idx]; lo_k = lo[idx]; h_k = h[idx]; rh_k = rh[idx]; v_k = v[idx]; fm_k = fm[idx]
        rpm_k = rpm_a[s:e][idx] if rpm_a is not None else np.zeros_like(h_k)

        mx, my = latlon_to_merc(la_k, lo_k)
        # Find matching Meta 1m CHM COG
        x0, x1 = float(mx.min()) - 55.0, float(mx.max()) + 55.0
        y0, y1 = float(my.min()) - 55.0, float(my.max()) + 55.0
        if (x1 - x0) > 2500.0 or (y1 - y0) > 2500.0:
            continue  # skip weird GPS jump flights
        matched_ds = None
        for ds, b in chm_ds_list:
            if x0 >= b.left and x1 <= b.right and y0 >= b.bottom and y1 <= b.top:
                matched_ds = ds
                break
        if matched_ds is None:
            continue

        # Windowed read of Meta 1m CHM patch
        try:
            win = from_bounds(x0, y0, x1, y1, matched_ds.transform).round_offsets().round_lengths()
            patch = matched_ds.read(1, window=win).astype(np.float32)
            if patch.size == 0 or patch.shape[0] < 10 or patch.shape[1] < 10:
                continue
            patch = np.where(np.isfinite(patch) & (patch >= 0.0) & (patch < 60.0), patch, 0.0)
            w_tf = matched_ds.window_transform(win)
            px_res = abs(w_tf.a)
        except Exception:
            continue

        # Compute local max CHM (radius 15m) & exact Euclidean distance to tree >= 4m
        rad15 = max(1, int(round(15.0 / max(px_res, 0.5))))
        patch_max15 = maximum_filter(patch, size=2 * rad15 + 1)
        tree_mask = patch >= 4.0
        if tree_mask.any():
            dist_tree_m = distance_transform_edt(~tree_mask) * px_res
        else:
            dist_tree_m = np.full(patch.shape, 999.0, dtype=np.float32)

        # Map each 10Hz frame to patch pixel (row, col)
        cols_p = np.floor((mx - w_tf.c) / w_tf.a).astype(np.int32)
        rows_p = np.floor((my - w_tf.f) / w_tf.e).astype(np.int32)
        in_p = (rows_p >= 0) & (rows_p < patch.shape[0]) & (cols_p >= 0) & (cols_p < patch.shape[1])
        if in_p.sum() < 12:
            continue
        rows_p = rows_p[in_p]; cols_p = cols_p[in_p]
        h_k = h_k[in_p]; rh_k = rh_k[in_p]; v_k = v_k[in_p]; rpm_k = rpm_k[in_p]; fm_k = fm_k[in_p]
        mx = mx[in_p]; my = my[in_p]

        chm0 = patch[rows_p, cols_p].astype(np.float64)
        chm15 = patch_max15[rows_p, cols_p].astype(np.float64)
        dtree = dist_tree_m[rows_p, cols_p].astype(np.float64)

        # Optional 0.5m bund & road exposure from JL1 VRT
        bund_dens_pct = float('nan')
        road_dens_pct = float('nan')
        try:
            rb = ridge_ds.bounds
            if x0 >= rb.left and x1 <= rb.right and y0 >= rb.bottom and y1 <= rb.top:
                w_r = from_bounds(float(mx.min()) - 10.0, float(my.min()) - 10.0, float(mx.max()) + 10.0, float(my.max()) + 10.0, ridge_ds.transform).round_offsets().round_lengths()
                if w_r.width > 4 and w_r.height > 4 and w_r.width < 3000 and w_r.height < 3000:
                    rp = ridge_ds.read(1, window=w_r, out_shape=(min(256, int(w_r.height)), min(256, int(w_r.width))))
                    valid_r = (rp != 255)
                    if valid_r.sum() > 20:
                        bund_dens_pct = float((rp[valid_r] == 1).mean() * 100.0)
                    rdp = road_ds.read(1, window=w_r, out_shape=(min(256, int(w_r.height)), min(256, int(w_r.width))))
                    valid_rd = (rdp != 255)
                    if valid_rd.sum() > 20:
                        road_dens_pct = float((rdp[valid_rd] > 0).mean() * 100.0)
        except Exception:
            pass

        # Frame-level bin accumulation
        edges = [1.0, 5.0, 10.0, 15.0]
        b15 = np.digitize(chm15, edges)
        b0 = np.digitize(chm0, edges)
        for bi in range(n_bins):
            m15 = (b15 == bi)
            if m15.any():
                bin_stats[bi, 0] += m15.sum()
                bin_stats[bi, 1] += h_k[m15].sum()
                bin_stats[bi, 2] += (h_k[m15] ** 2).sum()
                bin_stats[bi, 3] += v_k[m15].sum()
                bin_stats[bi, 4] += rpm_k[m15].sum()
                bin_stats[bi, 5] += chm0[m15].sum()
                bin_stats[bi, 6] += rh_k[m15].sum()
            m0 = (b0 == bi)
            if m0.any():
                bin0_stats[bi, 0] += m0.sum()
                bin0_stats[bi, 1] += h_k[m0].sum()
                bin0_stats[bi, 2] += (h_k[m0] ** 2).sum()
                bin0_stats[bi, 3] += v_k[m0].sum()
                bin0_stats[bi, 4] += rpm_k[m0].sum()
                bin0_stats[bi, 5] += chm0[m0].sum()
                bin0_stats[bi, 6] += rh_k[m0].sum()

        owner = owner_map.get(rid, '')
        quad_full = quad_map.get(owner, '')
        qtag = quad_full[:2] if quad_full.startswith('Q') else ''
        is_auto = int(np.isin(fm_k, [14, 15, 29, 30, 31, 41]).mean() >= 0.5)

        # Within-flight demeaned sufficient stats (BOTH radar_alt_m AND rel_h_m!)
        if np.std(chm15) > 0.2:
            X_dm = np.column_stack([chm0 - chm0.mean(), chm15 - chm15.mean()])
            xtx = X_dm.T @ X_dm
            tags = ['ALL', 'AUTO' if is_auto else 'MANUAL']
            if qtag in fe_acc:
                tags.append(qtag)
            for y_vec, target_acc in [(h_k, fe_acc), (rh_k, fe_relh_acc)]:
                y_dm = y_vec - y_vec.mean()
                xty = X_dm.T @ y_dm
                y2 = float(np.dot(y_dm, y_dm))
                for tg in tags:
                    acc = target_acc[tg]
                    acc['n'] += len(h_k)
                    acc['n_flights'] += 1
                    acc['XtX'] += xtx
                    acc['Xty'] += xty
                    acc['y2'] += y2
                    acc['S_list'].append((xty.astype(np.float32), xtx.astype(np.float32)))

        # Hurdle-jumper metrics within flight (near tree <15m vs far >30m)
        near_m = dtree <= 15.0
        far_m = dtree >= 30.0
        h_near = float(np.median(h_k[near_m])) if near_m.sum() >= 5 else float('nan')
        h_far = float(np.median(h_k[far_m])) if far_m.sum() >= 5 else float('nan')
        h_med = float(np.median(h_k))
        field_max_chm = float(patch.max())
        tree_edge_frac = float((chm15 >= 4.0).mean())

        flight_rows.append({
            'rid': rid, 'owner': owner, 'quad': qtag, 'is_auto': is_auto,
            'lat_med': round(float(np.median(la_k)), 5), 'lon_med': round(float(np.median(lo_k)), 5),
            'n_pts': int(len(h_k)), 'h_med': round(h_med, 3), 'h_p90': round(float(np.percentile(h_k, 90)), 3),
            'h_std': round(float(np.std(h_k)), 3), 'v_med': round(float(np.median(v_k)), 3),
            'rpm_med': round(float(np.median(rpm_k[rpm_k > 50])), 1) if (rpm_k > 50).any() else float('nan'),
            'chm0_mean': round(float(chm0.mean()), 2), 'chm15_mean': round(float(chm15.mean()), 2),
            'chm15_p90': round(float(np.percentile(chm15, 90)), 2),
            'field_max_chm_50m': round(field_max_chm, 2),
            'tree_edge_frac': round(tree_edge_frac, 4),
            'h_near_tree': round(h_near, 3) if np.isfinite(h_near) else float('nan'),
            'h_far_tree': round(h_far, 3) if np.isfinite(h_far) else float('nan'),
            'bund_dens_pct': round(bund_dens_pct, 2) if np.isfinite(bund_dens_pct) else float('nan'),
            'road_dens_pct': round(road_dens_pct, 2) if np.isfinite(road_dens_pct) else float('nan'),
        })

        # Ghost Obstacle detector: 10m x 10m cells where chm15 <= 1.0m yet BOTH radar_alt AND rel_h jump >= +1.5m!
        dh = h_k - h_med
        drh = rh_k - float(np.median(rh_k))
        ghost_m = (chm15 <= 1.0) & (dh >= 1.5) & (drh >= 1.2) & (h_k >= (5.0 if task == 'spread' else 3.5))
        if ghost_m.any():
            cx = np.floor(mx[ghost_m] / 10.0).astype(np.int64)
            cy = np.floor(my[ghost_m] / 10.0).astype(np.int64)
            dh_g = dh[ghost_m]; h_g = h_k[ghost_m]; v_g = v_k[ghost_m]
            # At most 1 vote per flight per 10m cell!
            seen = set()
            for x_i, y_i, dhi, hi, vi in zip(cx, cy, dh_g, h_g, v_g):
                key = (int(x_i), int(y_i))
                if key in seen:
                    continue
                seen.add(key)
                rec = ghost_cells.get(key)
                if rec is None:
                    ghost_cells[key] = [1, float(dhi), float(hi), float(vi), [rid]]
                else:
                    rec[0] += 1
                    rec[1] += float(dhi)
                    rec[2] += float(hi)
                    rec[3] += float(vi)
                    if len(rec[4]) < 8:
                        rec[4].append(rid)

    for ds, _ in chm_ds_list:
        ds.close()
    ridge_ds.close()
    road_ds.close()
    return {
        'bin_stats': bin_stats,
        'bin0_stats': bin0_stats,
        'fe_acc': fe_acc,
        'fe_relh_acc': fe_relh_acc,
        'flight_rows': flight_rows,
        'ghost_cells': ghost_cells,
    }


def finalize_fe(fe_acc: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for g, acc in fe_acc.items():
        if acc['n_flights'] < 20:
            continue
        XtX = acc['XtX'] + np.eye(2) * 1e-8
        beta = np.linalg.solve(XtX, acc['Xty'])
        bread = np.linalg.inv(XtX)
        # Cluster-robust meat: S_i = X_i^T r_i = X_i^T y_i - (X_i^T X_i) beta
        meat = np.zeros((2, 2), dtype=np.float64)
        for xty_i, xtx_i in acc['S_list']:
            si = xty_i.astype(np.float64) - xtx_i.astype(np.float64) @ beta
            meat += np.outer(si, si)
        G = acc['n_flights']
        cov = (G / max(G - 1, 1)) * (bread @ meat @ bread)
        se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
        # Also univariate beta on chm_max_15m alone (most intuitive)
        b15_uni = float(acc['Xty'][1] / max(acc['XtX'][1, 1], 1e-8))
        s15_sq = sum((float(xty_i[1]) - float(xtx_i[1, 1]) * b15_uni) ** 2 for xty_i, xtx_i in acc['S_list'])
        se15_uni = math.sqrt((G / max(G - 1, 1)) * s15_sq) / max(acc['XtX'][1, 1], 1e-8)
        b0_uni = float(acc['Xty'][0] / max(acc['XtX'][0, 0], 1e-8))
        s0_sq = sum((float(xty_i[0]) - float(xtx_i[0, 0]) * b0_uni) ** 2 for xty_i, xtx_i in acc['S_list'])
        se0_uni = math.sqrt((G / max(G - 1, 1)) * s0_sq) / max(acc['XtX'][0, 0], 1e-8)
        out[g] = {
            'n_frames': int(acc['n']),
            'n_flights_with_trees': int(G),
            'uni_beta_chm0m': round(b0_uni, 4), 'uni_t_chm0m': round(b0_uni / max(se0_uni, 1e-9), 2),
            'uni_beta_chm15m': round(b15_uni, 4), 'uni_t_chm15m': round(b15_uni / max(se15_uni, 1e-9), 2),
            'joint_beta_chm0m': round(float(beta[0]), 4), 'joint_t_chm0m': round(float(beta[0] / se[0]), 2),
            'joint_beta_chm15m': round(float(beta[1]), 4), 'joint_t_chm15m': round(float(beta[1] / se[1]), 2),
        }
    return out


def format_bins(arr: np.ndarray, task: str) -> List[Dict[str, Any]]:
    names = ['0-1m (Open/ZeroTree)', '1-5m (Low Shrub/Edge)', '5-10m (Mid Tree)', '10-15m (Tall Tree)', '15m+ (Very Tall Forest)']
    res = []
    for i, nm in enumerate(names):
        cnt = int(arr[i, 0])
        if cnt == 0:
            continue
        hm = arr[i, 1] / cnt
        hsd = math.sqrt(max(arr[i, 2] / cnt - hm * hm, 0.0))
        row = {
            'chm_bin': nm, 'n_frames': cnt,
            'h_radar_mean_m': round(hm, 3), 'h_radar_sd_m': round(hsd, 3),
            'rel_h_mean_m': round(arr[i, 6] / cnt, 3),
            'v_mean_ms': round(arr[i, 3] / cnt, 2),
            'chm0_mean_m': round(arr[i, 5] / cnt, 2),
        }
        if task == 'spread':
            row['rpm_mean'] = round(arr[i, 4] / cnt, 1)
        res.append(row)
    return res


def run_task(task: str, fi: pd.DataFrame) -> Dict[str, Any]:
    t0 = time.time()
    subdir = 'trajectories_spread' if task == 'spread' else 'trajectories_spray'
    shards = [str(p) for p in sorted((DB_DIR / subdir).glob('part_*.parquet'))]
    owner_map = dict(zip(fi['rid'].astype(str), fi['owner_hash'].astype(str)))
    pq_p = pd.read_parquet(ECON_DIR / f'pilots_{task}_skill_effort.parquet')
    quad_map = dict(zip(pq_p['owner_hash'].astype(str), pq_p['quadrant'].astype(str)))

    # Stride=2 => exact 5 Hz across ALL ~82k flights in 132120310 + 132120301!
    tasks_args = [(sp, task, owner_map, quad_map, 2) for sp in shards]

    tot_bin = np.zeros((5, 7), dtype=np.float64)
    tot_bin0 = np.zeros((5, 7), dtype=np.float64)
    fe_groups = ['ALL', 'Q1', 'Q2', 'Q3', 'Q4', 'AUTO', 'MANUAL']
    tot_fe = {g: {'n': 0, 'n_flights': 0, 'XtX': np.zeros((2, 2)), 'Xty': np.zeros(2), 'y2': 0.0, 'S_list': []} for g in fe_groups}
    tot_fe_relh = {g: {'n': 0, 'n_flights': 0, 'XtX': np.zeros((2, 2)), 'Xty': np.zeros(2), 'y2': 0.0, 'S_list': []} for g in fe_groups}
    all_flights: List[Dict[str, Any]] = []
    merged_ghost: Dict[Tuple[int, int], List[Any]] = {}

    with cf.ProcessPoolExecutor(max_workers=20) as ex:
        for res in ex.map(_worker_process_shard, tasks_args):
            tot_bin += res['bin_stats']
            tot_bin0 += res['bin0_stats']
            for g in fe_groups:
                for dst, src in [(tot_fe[g], res['fe_acc'][g]), (tot_fe_relh[g], res['fe_relh_acc'][g])]:
                    dst['n'] += src['n']; dst['n_flights'] += src['n_flights']
                    dst['XtX'] += src['XtX']; dst['Xty'] += src['Xty']; dst['y2'] += src['y2']
                    dst['S_list'].extend(src['S_list'])
            all_flights.extend(res['flight_rows'])
            for k, v in res['ghost_cells'].items():
                cur = merged_ghost.get(k)
                if cur is None:
                    merged_ghost[k] = [v[0], v[1], v[2], v[3], list(v[4])]
                else:
                    cur[0] += v[0]; cur[1] += v[1]; cur[2] += v[2]; cur[3] += v[3]
                    if len(cur[4]) < 12:
                        cur[4].extend(v[4][:12 - len(cur[4])])

    fdf = pd.DataFrame(all_flights)
    fdf.to_parquet(OUT_DIR / f'{task}_chm_aligned_flights.parquet', index=False)

    # Zero-tree vs tree-rimmed moral hazard separation!
    h_cut = 6.0 if task == 'spread' else 3.5
    h_sev = 8.0 if task == 'spread' else 5.0
    fdf['tree_regime'] = pd.cut(
        fdf['field_max_chm_50m'],
        bins=[-1.0, 1.0, 5.0, 10.0, 100.0],
        labels=['ZeroTree_lt1m', 'LowShrub_1_5m', 'MidTree_5_10m', 'TallForest_ge10m']
    )
    by_tree_regime = {}
    for rg, g in fdf.groupby('tree_regime', observed=True):
        by_tree_regime[str(rg)] = {
            'n_flights': int(len(g)),
            'share_of_flights_pct': round(len(g) / max(len(fdf), 1) * 100.0, 1),
            'h_med_m': round(float(g['h_med'].median()), 2),
            'h_mean_m': round(float(g['h_med'].mean()), 2),
            f'h_gt_{h_cut}m_pct': round(float((g['h_med'] > h_cut).mean() * 100.0), 1),
            f'h_gt_{h_sev}m_pct': round(float((g['h_med'] > h_sev).mean() * 100.0), 1),
            'auto_share_pct': round(float(g['is_auto'].mean() * 100.0), 1),
            'bund_dens_med_pct': round(float(g['bund_dens_pct'].median()), 2) if g['bund_dens_pct'].notna().any() else None,
        }

    # Hurdle-Jumper vs Whole-Field Lazy Height-Locker on Tree-Rimmed fields (both near & far exist!)
    tr = fdf.dropna(subset=['h_near_tree', 'h_far_tree']).copy()
    tr['hurdle_jump_m'] = tr['h_near_tree'] - tr['h_far_tree']
    hurdle_by_quad = {}
    for q, g in tr.groupby('quad'):
        if not q:
            continue
        hurdle_by_quad[q] = {
            'n_flights': int(len(g)),
            'h_near_tree_med_m': round(float(g['h_near_tree'].median()), 2),
            'h_far_tree_med_m': round(float(g['h_far_tree'].median()), 2),
            'hurdle_jump_mean_m': round(float(g['hurdle_jump_m'].mean()), 3),
            'hurdle_jump_p75_m': round(float(g['hurdle_jump_m'].quantile(0.75)), 3),
            'lazy_lock_whole_field_pct': round(float((g['h_far_tree'] > h_cut).mean() * 100.0), 1),
        }

    # Top Ghost Obstacle Hotspots (Meta 1m CHM == 0 m yet >=5 flights repeatedly climb!)
    ghost_list = []
    for (cx, cy), v in merged_ghost.items():
        if v[0] >= 5:
            lat, lon = merc_to_latlon((cx + 0.5) * 10.0, (cy + 0.5) * 10.0)
            ghost_list.append({
                'cx10': cx, 'cy10': cy, 'lat': round(lat, 6), 'lon': round(lon, 6),
                'n_flights_climbing': int(v[0]),
                'mean_delta_h_m': round(v[1] / v[0], 2),
                'mean_abs_h_m': round(v[2] / v[0], 2),
                'mean_v_ms': round(v[3] / v[0], 2),
                'sample_rids': v[4][:6],
            })
    ghost_list.sort(key=lambda r: (-r['n_flights_climbing'], -r['mean_delta_h_m']))

    print(f"[{task.upper()}] Done in {time.time()-t0:.1f}s: aligned {len(fdf):,} flights ({int(tot_bin[:,0].sum()):,} 5Hz frames), ghost_cells(>=5)={len(ghost_list):,}", flush=True)
    return {
        'n_flights_aligned': int(len(fdf)),
        'n_5hz_frames_aligned': int(tot_bin[:, 0].sum()),
        'by_chm15m_bins': format_bins(tot_bin, task),
        'by_chm0m_bins': format_bins(tot_bin0, task),
        'within_flight_fe_radar_alt': finalize_fe(tot_fe),
        'within_flight_fe_rel_h': finalize_fe(tot_fe_relh),
        'zero_tree_vs_forest_moral_hazard': by_tree_regime,
        'hurdle_jumper_vs_lazy_locker_by_quad': hurdle_by_quad,
        'ghost_obstacles_chm0_count_ge5': len(ghost_list),
        'ghost_obstacles_chm0_count_ge10': sum(1 for x in ghost_list if x['n_flights_climbing'] >= 10),
        'top_25_ghost_obstacles': ghost_list[:25],
    }


def main() -> None:
    t0 = time.time()
    print('=== Running Dark-Knowledge Satellite-Trajectory Fusion Probe (Meta 1m CHM + 0.5m JL1 VRT) ===', flush=True)
    fi = pd.read_parquet(DB_DIR / 'flights_index.parquet', columns=['rid', 'owner_hash', 'op_bucket', 'drone_type'])
    report = {
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'chm_tiles_used': [p.name for p in sorted(CHM_DIR.glob('*.tif'))],
        'spread': run_task('spread', fi),
        'spray': run_task('spray', fi),
        'elapsed_s': round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / 'dark_knowledge_satellite_report.json'
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"\n=== SAVED DARK-KNOWLEDGE REPORT ({report['elapsed_s']}s): {out_p} ===")


if __name__ == '__main__':
    main()
