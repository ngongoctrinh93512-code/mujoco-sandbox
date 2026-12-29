#!/usr/bin/env python3
"""
Cross-Generation Airframe Obstacle-Avoidance Behavior Benchmark
(G1 Legacy T25/T30/T40 -> G2 Phased-Array T50/T55/T60 -> G3 Safety3.0 T70/T70P/T70S -> G4 LiDAR T100/T100S)

Evaluates EVERY valid Spreading + Spraying 10 Hz flight passing within 35 m of:
  (A) Known Pilot-Annotated Obstacles (96,512 in `all_plot_obstacles.parquet`, predominantly poles/trees/sheds)
  (B) Unannotated Discovered Ghost/Wire Obstacles (1,670 in `discovered_obstacles_ge3_catalog.parquet`, 83% power lines/cables/sheds)

Measures 6 behavioral dimensions per encounter (distance profile 0-35 m + encounter summary):
  1. Avoidance mode: Horizontal Lateral Detour (min_dist_m & core_hole_rate <5m) vs Vertical Climb-Over (delta_h_m & peak_climb_rate_ms)
  2. Approach & braking: Min speed ratio (v_min / v_cruise), hover-stop rate (v < 0.8 m/s within 15 m), dwell seconds within 15 m
  3. Valve shutoff discipline: % of obstacle-avoidance frames where spray/spread is actively cut off vs still dumping mid-hover!
  4. Manual override / automation trust near obstacle (auto_frac near obstacle vs far from obstacle)
  5. Path curvature / heading jerk near obstacle (smooth bypass vs abrupt zig-zag)
  6. Same-Obstacle FE & Same-Pilot FE causal regressions across airframe generations (G1->G2->G3->G4 LiDAR)
  7. Renders a crisp 0.5m Jilin-1 RGB multi-generation head-to-head visual panel on the EXACT SAME obstacles!
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree
from shapely import wkb
from shapely.ops import transform as shp_transform

DB_DIR = Path('/data/dji_agras_db_20261219/tables')
MAC_PLOTS_DIR = Path('/data/agri_mujoco_sim/inputs/mac_plots_20261001')
DK_DIR = Path('/data/agri_mujoco_sim/outputs/dark_knowledge_satellite')
JL1_TILES = Path('/data/jl1_nanping_jiangxi_spreading_z18_20261022/tiles')
OUT_DIR = Path('/data/agri_mujoco_sim/outputs/gen_obstacle_avoidance')
OUT_DIR.mkdir(parents=True, exist_ok=True)

MERC_MAX = 20037508.342789244


def airframe_gen(m: str) -> Tuple[int, str]:
    s = str(m).strip().upper()
    if any(k in s for k in ['T100', '100S', '100P']):
        return 4, 'G4_LiDAR_T100_100S'
    if any(k in s for k in ['T70', '70P', '70S']):
        return 3, 'G3_Safety3_Heavy_T70_70P'
    if any(k in s for k in ['T60', 'T55', 'T25P']):
        return 2, 'G2_Safety3_Mid_T60_T55_T25P'
    if any(k in s for k in ['T50', 'T40', 'T30', 'T25']):
        return 1, 'G1_Early_T30_T25_T50'
    return 0, 'Other'


def latlon_to_merc(lat: np.ndarray, lon: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = lon * MERC_MAX / 180.0
    y = np.log(np.tan((90.0 + np.clip(lat, -85.0, 85.0)) * math.pi / 360.0)) * MERC_MAX / math.pi
    return x, y


def merc_to_latlon(x: float, y: float) -> Tuple[float, float]:
    lon = x * 180.0 / MERC_MAX
    lat = math.degrees(2.0 * math.atan(math.exp(y * math.pi / MERC_MAX)) - math.pi / 2.0)
    return lat, lon


def geom_wgs84_to_merc(g):
    def _proj(lon, lat, z=None):
        x = np.asarray(lon, dtype=np.float64) * MERC_MAX / 180.0
        y = np.log(np.tan((90.0 + np.clip(np.asarray(lat, dtype=np.float64), -85.0, 85.0)) * math.pi / 360.0)) * MERC_MAX / math.pi
        return (x, y) if z is None else (x, y, z)
    return shp_transform(_proj, g)


def fast_fe_ols(df: pd.DataFrame, y_col: str, x_cols: List[str], fe_col: str) -> Dict[str, Any]:
    sub = df[[fe_col, y_col] + x_cols].dropna()
    if len(sub) < 60:
        return {}
    codes, uniques = pd.factorize(sub[fe_col], sort=False)
    G, N = len(uniques), len(sub)
    if G < 5 or N <= G + len(x_cols):
        return {}
    counts = np.bincount(codes).astype(np.float64)
    y = sub[y_col].to_numpy(dtype=np.float64)
    X = sub[x_cols].to_numpy(dtype=np.float64)
    y_dm = y - np.bincount(codes, weights=y, minlength=G)[codes] / counts[codes]
    K = X.shape[1]
    X_dm = np.empty_like(X)
    for j in range(K):
        xj = X[:, j]
        X_dm[:, j] = xj - np.bincount(codes, weights=xj, minlength=G)[codes] / counts[codes]
    XtX = X_dm.T @ X_dm + np.eye(K) * 1e-10
    beta = np.linalg.solve(XtX, X_dm.T @ y_dm)
    resid = y_dm - X_dm @ beta
    S = np.zeros((G, K), dtype=np.float64)
    np.add.at(S, codes, X_dm * resid[:, None])
    bread = np.linalg.inv(XtX)
    dof = (G / max(G - 1, 1)) * ((N - 1) / max(N - G - K, 1))
    cov = dof * (bread @ (S.T @ S) @ bread)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    return {
        'n_obs': int(N), 'n_groups': int(G),
        'coefs': {c: {'beta': round(float(beta[j]), 4), 'se': round(float(se[j]), 4), 't': round(float(beta[j] / se[j]), 2)} for j, c in enumerate(x_cols)},
    }


# Shared global read-only arrays for fork workers
_G_ANN_XY = None
_G_ANN_IDS = None
_G_ANN_TREE = None
_G_UN_XY = None
_G_UN_IDS = None
_G_UN_TREE = None
_G_META = None


def _process_shard(args: Tuple[str, str]) -> Dict[str, Any]:
    shard_path, task = args
    act_col = 'spread_on' if task == 'spread' else 'spray_on'
    cols = ['rid', 't_s', 'lat', 'lon', 'radar_alt_m', 'rel_h_m', 'vx', 'vy', 'vxy', 'vup', 'mode', act_col]
    df = pd.read_parquet(shard_path, columns=cols)

    rids = df['rid'].to_numpy()
    change = np.flatnonzero(rids[1:] != rids[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(df)]])

    t_a = df['t_s'].to_numpy(dtype=np.float64)
    la_a = df['lat'].to_numpy(dtype=np.float64)
    lo_a = df['lon'].to_numpy(dtype=np.float64)
    h_a = df['radar_alt_m'].to_numpy(dtype=np.float64)
    rh_a = df['rel_h_m'].to_numpy(dtype=np.float64)
    vx_a = df['vx'].to_numpy(dtype=np.float64)
    vy_a = df['vy'].to_numpy(dtype=np.float64)
    v_a = df['vxy'].to_numpy(dtype=np.float64)
    vup_a = df['vup'].to_numpy(dtype=np.float64)
    fm_a = df['mode'].to_numpy(dtype=np.int32)
    act_a = df[act_col].to_numpy(dtype=np.int32) > 0

    encounters: List[Dict[str, Any]] = []
    # Distance profile accumulators: key = (obs_source, gen_rank, dist_bin_idx 0..7)
    # dist edges: [0, 4, 8, 12, 16, 20, 25, 35]
    # cols: [n_frames, sum_dh, sum_drh, sum_v_ratio, sum_hover, sum_valve_off, sum_abs_vup, sum_auto, sum_turn_rate]
    prof_acc = np.zeros((2, 4, 7, 9), dtype=np.float64)
    dist_edges = np.array([4.0, 8.0, 12.0, 16.0, 20.0, 25.0, 35.0])

    for s, e in zip(starts, ends):
        if e - s < 60:
            continue
        rid = str(rids[s])
        meta = _G_META.get(rid)
        if meta is None:
            continue
        owner_hash, drone_type, gen_rank = meta
        t = t_a[s:e]
        t0, t1 = t[0], t[-1]
        if t1 - t0 < 30.0:
            continue
        # Exclude takeoff/landing 12s! Keep BOTH active and valve-off frames so we can measure valve shutoff near obstacles!
        ok = (t >= t0 + 12.0) & (t <= t1 - 12.0) & np.isfinite(la_a[s:e]) & np.isfinite(lo_a[s:e]) & np.isfinite(h_a[s:e]) & np.isfinite(rh_a[s:e]) & (la_a[s:e] > 15.0) & (h_a[s:e] > 0.2) & (h_a[s:e] < 35.0)
        if ok.sum() < 30:
            continue
        idx = np.flatnonzero(ok)[::2]  # 5 Hz
        t_k = t[idx]
        la_k = la_a[s:e][idx]; lo_k = lo_a[s:e][idx]
        h_k = h_a[s:e][idx]; rh_k = rh_a[s:e][idx]
        vx_k = vx_a[s:e][idx]; vy_k = vy_a[s:e][idx]
        v_k = v_a[s:e][idx]; vup_k = np.abs(vup_a[s:e][idx])
        fm_k = fm_a[s:e][idx]; act_k = act_a[s:e][idx]
        if act_k.sum() < 15:
            continue

        # Baseline cruise metrics on active frames of this flight
        h_base = float(np.median(h_k[act_k]))
        rh_base = float(np.median(rh_k[act_k]))
        v_base = max(float(np.median(v_k[act_k & (v_k > 1.0)])) if (act_k & (v_k > 1.0)).any() else 4.0, 1.5)
        is_auto_arr = (fm_k == 4).astype(np.float64)
        flight_auto = float(is_auto_arr[act_k].mean())

        # Heading rate (rad/s) for abrupt lateral avoidance turns
        hdg = np.unwrap(np.arctan2(vy_k, vx_k))
        dt = np.diff(t_k, prepend=t_k[0] - 0.2)
        dt = np.where((dt > 0.05) & (dt < 2.0), dt, 0.2)
        turn_rate = np.clip(np.abs(np.diff(hdg, prepend=hdg[0])) / dt, 0.0, 4.0)

        mx, my = latlon_to_merc(la_k, lo_k)
        pts = np.column_stack([mx, my])

        # Query both (0) Annotated obstacles & (1) Unannotated Ghost/Wire obstacles within 35 m!
        for src_i, (tree, o_ids) in enumerate([(_G_ANN_TREE, _G_ANN_IDS), (_G_UN_TREE, _G_UN_IDS)]):
            dists, idxs = tree.query(pts, distance_upper_bound=35.0)
            hit_m = np.isfinite(dists) & (dists < 35.0)
            if not hit_m.any():
                continue

            # Frame-level distance profile accumulation
            h_d = dists[hit_m]
            db = np.digitize(h_d, dist_edges)
            db = np.clip(db, 0, 6)
            dh_h = h_k[hit_m] - h_base
            drh_h = rh_k[hit_m] - rh_base
            vr_h = np.clip(v_k[hit_m] / v_base, 0.0, 2.5)
            hov_h = (v_k[hit_m] < 0.8).astype(np.float64)
            voff_h = (~act_k[hit_m]).astype(np.float64)
            vup_h = vup_k[hit_m]
            au_h = is_auto_arr[hit_m]
            tr_h = turn_rate[hit_m]

            gi = gen_rank - 1
            for b in range(7):
                mb = (db == b)
                if mb.any():
                    prof_acc[src_i, gi, b, 0] += mb.sum()
                    prof_acc[src_i, gi, b, 1] += dh_h[mb].sum()
                    prof_acc[src_i, gi, b, 2] += drh_h[mb].sum()
                    prof_acc[src_i, gi, b, 3] += vr_h[mb].sum()
                    prof_acc[src_i, gi, b, 4] += hov_h[mb].sum()
                    prof_acc[src_i, gi, b, 5] += voff_h[mb].sum()
                    prof_acc[src_i, gi, b, 6] += vup_h[mb].sum()
                    prof_acc[src_i, gi, b, 7] += au_h[mb].sum()
                    prof_acc[src_i, gi, b, 8] += tr_h[mb].sum()

            # Encounter-level summaries per distinct obstacle encountered within 18 m!
            near_m = np.isfinite(dists) & (dists <= 18.0)
            if not near_m.any():
                continue
            near_obs_idxs = np.unique(idxs[near_m])
            for oi in near_obs_idxs[:8]:  # cap 8 per flight to prevent hub explosion
                om = (idxs == oi) & (dists <= 18.0)
                if om.sum() < 2:
                    continue
                d_min = float(dists[om].min())
                dh_max = float(np.max(h_k[om] - h_base))
                drh_max = float(np.max(rh_k[om] - rh_base))
                v_min_rat = float(np.min(v_k[om]) / v_base)
                hover_s = float((v_k[om] < 0.8).sum() * 0.2)
                dwell_18m_s = float(om.sum() * 0.2)
                valve_off_pct = float((~act_k[om]).mean() * 100.0)
                active_hover_dump = int(((v_k[om] < 0.8) & act_k[om]).sum() >= 3)  # >=0.6s hovering with valve OPEN!
                turn_p90 = float(np.percentile(turn_rate[om], 90))
                vup_max = float(np.max(vup_k[om]))
                auto_near = float(is_auto_arr[om].mean())
                # Classify avoidance mode:
                # 1) Vertical Climb-Over: dh_max >= 1.5 and drh_max >= 1.5
                # 2) Horizontal Detour: d_min >= 6.0 (never enters 6m core) and not climbing
                # 3) Hover-Brake Stop: hover_s >= 1.0s
                did_climb = int((dh_max >= 1.5) and (drh_max >= 1.2))
                did_core_avoid = int(d_min >= 6.0)
                did_hover_stop = int(hover_s >= 1.0)
                encounters.append({
                    'rid': rid, 'task': task, 'owner_hash': owner_hash, 'drone_type': drone_type,
                    'gen_rank': gen_rank, 'flight_auto': int(flight_auto >= 0.5),
                    'obs_source': 'annotated' if src_i == 0 else 'unannotated_ghost',
                    'obs_id': str(o_ids[oi]),
                    'd_min_m': round(d_min, 2),
                    'dh_max_m': round(dh_max, 2),
                    'drh_max_m': round(drh_max, 2),
                    'h_base_m': round(h_base, 2),
                    'v_min_ratio': round(min(v_min_rat, 2.0), 3),
                    'hover_s': round(hover_s, 2),
                    'dwell_18m_s': round(dwell_18m_s, 2),
                    'valve_off_pct': round(valve_off_pct, 1),
                    'active_hover_dump': active_hover_dump,
                    'turn_p90_rads': round(turn_p90, 3),
                    'vup_max_ms': round(vup_max, 2),
                    'auto_near': round(auto_near, 3),
                    'manual_override_drop': round(max(0.0, flight_auto - auto_near), 3),
                    'did_climb': did_climb,
                    'did_core_avoid': did_core_avoid,
                    'did_hover_stop': did_hover_stop,
                })

    return {'prof_acc': prof_acc, 'encounters': encounters}


def stitch_jl1_rgb(lat_c: float, lon_c: float, half_m: float = 110.0):
    mx_c, my_c = latlon_to_merc(np.array([lat_c]), np.array([lon_c]))
    mx0, mx1 = float(mx_c[0]) - half_m, float(mx_c[0]) + half_m
    my0, my1 = float(my_c[0]) - half_m, float(my_c[0]) + half_m
    n = 2.0 ** 18
    span = (2.0 * MERC_MAX) / n
    tx0 = int(math.floor((mx0 + MERC_MAX) / span))
    tx1 = int(math.floor((mx1 + MERC_MAX) / span))
    ty0 = int(math.floor((MERC_MAX - my1) / span))
    ty1 = int(math.floor((MERC_MAX - my0) / span))
    nx, ny = tx1 - tx0 + 1, ty1 - ty0 + 1
    canvas = np.zeros((ny * 256, nx * 256, 3), dtype=np.uint8)
    found = 0
    for iy, ty in enumerate(range(ty0, ty1 + 1)):
        for ix, tx in enumerate(range(tx0, tx1 + 1)):
            tp = JL1_TILES / str(tx) / f'{ty}.tile'
            if tp.exists():
                try:
                    im = np.array(Image.open(tp).convert('RGB'))
                    if im.shape[:2] == (256, 256):
                        canvas[iy*256:(iy+1)*256, ix*256:(ix+1)*256] = im
                        found += 1
                except Exception:
                    pass
    left = -MERC_MAX + tx0 * span
    right = -MERC_MAX + (tx1 + 1) * span
    top = MERC_MAX - ty0 * span
    bottom = MERC_MAX - (ty1 + 1) * span
    return canvas, (left, right, bottom, top), found / max(nx * ny, 1)


def main() -> None:
    global _G_ANN_XY, _G_ANN_IDS, _G_ANN_TREE, _G_UN_XY, _G_UN_IDS, _G_UN_TREE, _G_META
    t0 = time.time()
    print('=== Cross-Generation Airframe Obstacle-Avoidance Benchmark (G1 -> G2 -> G3 -> G4 LiDAR) ===', flush=True)

    # 1. Load flight metadata
    fi = pd.read_parquet(DB_DIR / 'flights_index.parquet', columns=['rid', 'owner_hash', 'drone_type', 'op_bucket'])
    fi = fi[fi['op_bucket'].isin(['spread', 'spray'])].copy()
    fi['gen_rank'] = fi['drone_type'].map(lambda d: airframe_gen(d)[0])
    fi = fi[fi['gen_rank'] > 0].copy()
    print('Airframe distribution (spread+spray):', fi['drone_type'].value_counts().to_dict(), flush=True)
    _G_META = {
        str(r.rid): (str(r.owner_hash), str(r.drone_type), int(r.gen_rank))
        for r in fi.itertuples()
    }

    # 2. Load Known Annotated Obstacles (centroids in Mercator)
    odf = pd.read_parquet(MAC_PLOTS_DIR / 'all_plot_obstacles.parquet', columns=['obstacle_source_id', 'geometry'])
    ann_xy, ann_ids = [], []
    for row in odf.itertuples():
        if row.geometry is None:
            continue
        try:
            g = wkb.loads(row.geometry)
            if not g.is_empty:
                c = g.centroid
                if 15.0 < c.y < 55.0 and 70.0 < c.x < 136.0:
                    mx = c.x * MERC_MAX / 180.0
                    my = math.log(math.tan((90.0 + c.y) * math.pi / 360.0)) * MERC_MAX / math.pi
                    ann_xy.append((mx, my))
                    ann_ids.append('A_' + str(row.obstacle_source_id))
        except Exception:
            pass
    _G_ANN_XY = np.array(ann_xy, dtype=np.float64)
    _G_ANN_IDS = np.array(ann_ids)
    _G_ANN_TREE = cKDTree(_G_ANN_XY)

    # 3. Load Unannotated Discovered Ghost/Wire Obstacles (strictly > 25m from annotated!)
    udf = pd.read_parquet(DK_DIR / 'discovered_obstacles_ge3_catalog.parquet')
    udf_un = udf[udf['dist_to_mac_annotated_obs_m'] > 25.0].copy()
    _G_UN_XY = udf_un[['mx', 'my']].to_numpy(dtype=np.float64)
    _G_UN_IDS = np.array(['U_' + str(i) for i in udf_un['obj_id'].to_numpy()])
    _G_UN_TREE = cKDTree(_G_UN_XY)
    print(f'Indexed {len(_G_ANN_XY):,} annotated & {len(_G_UN_XY):,} unannotated obstacles in {time.time()-t0:.1f}s', flush=True)

    # 4. Parallel shard scan
    sp_shards = [(str(p), 'spread') for p in sorted((DB_DIR / 'trajectories_spread').glob('part_*.parquet'))]
    sy_shards = [(str(p), 'spray') for p in sorted((DB_DIR / 'trajectories_spray').glob('part_*.parquet'))]
    tot_prof = np.zeros((2, 4, 7, 9), dtype=np.float64)
    all_enc: List[Dict[str, Any]] = []
    with cf.ProcessPoolExecutor(max_workers=20) as ex:
        for res in ex.map(_process_shard, sp_shards + sy_shards):
            tot_prof += res['prof_acc']
            all_enc.extend(res['encounters'])

    edf = pd.DataFrame(all_enc)
    edf.to_parquet(OUT_DIR / 'gen_obstacle_encounters.parquet', index=False)
    print(f'Extracted {len(edf):,} real obstacle encounters in {time.time()-t0:.1f}s', flush=True)

    gen_names = {1: 'G1_Early_T30_T25_T50', 2: 'G2_Safety3_Mid_T60_T55_T25P', 3: 'G3_Safety3_Heavy_T70_70P', 4: 'G4_LiDAR_T100_100S'}
    bin_labels = ['0-4m', '4-8m', '8-12m', '12-16m', '16-20m', '20-25m', '25-35m']

    def summarize_encounters(sub: pd.DataFrame) -> Dict[str, Any]:
        by_gen = {}
        for g_rank in [1, 2, 3, 4]:
            gg = sub[sub['gen_rank'] == g_rank]
            if len(gg) < 30:
                continue
            by_gen[gen_names[g_rank]] = {
                'n_encounters': int(len(gg)),
                'n_unique_obstacles': int(gg['obs_id'].nunique()),
                'n_unique_pilots': int(gg['owner_hash'].nunique()),
                'h_base_med_m': round(float(gg['h_base_m'].median()), 2),
                'd_min_med_m': round(float(gg['d_min_m'].median()), 2),
                'core_avoid_ge6m_pct': round(float(gg['did_core_avoid'].mean() * 100.0), 1),
                'vertical_climb_rate_pct': round(float(gg['did_climb'].mean() * 100.0), 1),
                'dh_max_mean_m': round(float(gg['dh_max_m'].mean()), 2),
                'dh_max_p75_m': round(float(gg['dh_max_m'].quantile(0.75)), 2),
                'v_min_ratio_med': round(float(gg['v_min_ratio'].median()), 3),
                'hover_stop_ge1s_pct': round(float(gg['did_hover_stop'].mean() * 100.0), 1),
                'dwell_18m_med_s': round(float(gg['dwell_18m_s'].median()), 2),
                'valve_off_near_obs_pct': round(float(gg['valve_off_pct'].mean()), 1),
                'active_hover_dump_pct': round(float(gg['active_hover_dump'].mean() * 100.0), 1),
                'turn_p90_med_rads': round(float(gg['turn_p90_rads'].median()), 3),
                'vup_max_med_ms': round(float(gg['vup_max_ms'].median()), 2),
                'auto_near_pct': round(float(gg['auto_near'].mean() * 100.0), 1),
                'manual_override_drop_pct': round(float(gg['manual_override_drop'].mean() * 100.0), 2),
            }
        # Exact Drone Model Breakdown (T30 vs T50 vs T60 vs T70P vs T100 vs T100S)
        by_model = {}
        for dm, gg in sub.groupby('drone_type'):
            if len(gg) >= 200:
                by_model[str(dm)] = {
                    'n': int(len(gg)),
                    'h_base_med_m': round(float(gg['h_base_m'].median()), 2),
                    'd_min_med_m': round(float(gg['d_min_m'].median()), 2),
                    'climb_pct': round(float(gg['did_climb'].mean() * 100.0), 1),
                    'core_avoid_pct': round(float(gg['did_core_avoid'].mean() * 100.0), 1),
                    'hover_stop_pct': round(float(gg['did_hover_stop'].mean() * 100.0), 1),
                    'valve_off_pct': round(float(gg['valve_off_pct'].mean()), 1),
                    'active_hover_dump_pct': round(float(gg['active_hover_dump'].mean() * 100.0), 1),
                    'turn_p90_med': round(float(gg['turn_p90_rads'].median()), 3),
                    'auto_near_pct': round(float(gg['auto_near'].mean() * 100.0), 1),
                }
        # Causal Same-OBSTACLE FE & Same-PILOT FE (per +1 Generation rank, controlling flight_auto & task!)
        sub_reg = sub.copy()
        sub_reg['is_spread'] = (sub_reg['task'] == 'spread').astype(float)
        sub_reg['did_climb_pct'] = sub_reg['did_climb'] * 100.0
        sub_reg['did_core_pct'] = sub_reg['did_core_avoid'] * 100.0
        sub_reg['did_hover_pct'] = sub_reg['did_hover_stop'] * 100.0
        sub_reg['dump_pct'] = sub_reg['active_hover_dump'] * 100.0
        y_list = ['d_min_m', 'did_core_pct', 'did_climb_pct', 'dh_max_m', 'v_min_ratio', 'did_hover_pct', 'valve_off_pct', 'dump_pct', 'turn_p90_rads', 'vup_max_ms', 'h_base_m', 'auto_near', 'manual_override_drop']
        # Keep only obstacles seen by >= 2 distinct generations for tight Same-Obstacle FE!
        obs_ng = sub_reg.groupby('obs_id')['gen_rank'].nunique()
        multi_gen_obs = set(obs_ng[obs_ng >= 2].index)
        sub_mg = sub_reg[sub_reg['obs_id'].isin(multi_gen_obs)]
        same_obs_fe = {y: fast_fe_ols(sub_mg, y, ['gen_rank', 'flight_auto', 'is_spread'], 'obs_id') for y in y_list}
        same_pilot_fe = {y: fast_fe_ols(sub_reg, y, ['gen_rank', 'flight_auto', 'is_spread'], 'owner_hash') for y in y_list}
        # Pure LiDAR effect: G4 (T100/100S) vs G3 (T70/70P/70S) — same 2025 heavy class, WITH vs WITHOUT 3D LiDAR!
        sub_g34 = sub_reg[sub_reg['gen_rank'].isin([3, 4])].copy()
        sub_g34['is_lidar'] = (sub_g34['gen_rank'] == 4).astype(float)
        obs_g34 = sub_g34.groupby('obs_id')['gen_rank'].nunique()
        sub_g34_mg = sub_g34[sub_g34['obs_id'].isin(set(obs_g34[obs_g34 >= 2].index))]
        lidar_vs_g3_same_obs = {y: fast_fe_ols(sub_g34_mg, y, ['is_lidar', 'flight_auto', 'is_spread'], 'obs_id') for y in y_list}
        lidar_vs_g3_same_pilot = {y: fast_fe_ols(sub_g34, y, ['is_lidar', 'flight_auto', 'is_spread'], 'owner_hash') for y in y_list}
        return {
            'by_generation': by_gen,
            'by_exact_model': by_model,
            'multi_gen_shared_obstacles_count': int(len(multi_gen_obs)),
            'same_obstacle_fe_per_gen': same_obs_fe,
            'same_pilot_fe_per_gen': same_pilot_fe,
            'lidar_g4_vs_g3_same_obs_count': int((obs_g34 >= 2).sum()),
            'lidar_g4_vs_g3_same_obstacle_fe': lidar_vs_g3_same_obs,
            'lidar_g4_vs_g3_same_pilot_fe': lidar_vs_g3_same_pilot,
        }

    # Format distance profiles (0-35m)
    profiles = {}
    for src_i, src_name in [(0, 'annotated_obstacles'), (1, 'unannotated_ghost_wires')]:
        profiles[src_name] = {}
        for gi, g_rank in enumerate([1, 2, 3, 4]):
            rows = []
            for b, bl in enumerate(bin_labels):
                cnt = tot_prof[src_i, gi, b, 0]
                if cnt < 20:
                    continue
                rows.append({
                    'dist_bin': bl, 'n_frames': int(cnt),
                    'dh_mean_m': round(float(tot_prof[src_i, gi, b, 1] / cnt), 3),
                    'drh_mean_m': round(float(tot_prof[src_i, gi, b, 2] / cnt), 3),
                    'v_ratio_mean': round(float(tot_prof[src_i, gi, b, 3] / cnt), 3),
                    'hover_pct': round(float(tot_prof[src_i, gi, b, 4] / cnt * 100.0), 1),
                    'valve_off_pct': round(float(tot_prof[src_i, gi, b, 5] / cnt * 100.0), 1),
                    'abs_vup_mean_ms': round(float(tot_prof[src_i, gi, b, 6] / cnt), 3),
                    'auto_pct': round(float(tot_prof[src_i, gi, b, 7] / cnt * 100.0), 1),
                    'turn_rate_rads': round(float(tot_prof[src_i, gi, b, 8] / cnt), 3),
                })
            profiles[src_name][gen_names[g_rank]] = rows

    # 5. Render Head-to-Head 0.5m Jilin-1 RGB Panel: SAME Obstacle flown by Legacy (G1/G2) vs Modern (G3 T70 / G4 T100 LiDAR)!
    # Find obstacles with BOTH G1/G2 AND G4 (or G3) encounters in JL1 coverage!
    obs_xy_map = {str(oid): (float(xy[0]), float(xy[1])) for oid, xy in zip(_G_ANN_IDS, _G_ANN_XY)}
    for oid, xy in zip(_G_UN_IDS, _G_UN_XY):
        obs_xy_map[str(oid)] = (float(xy[0]), float(xy[1]))

    # Group by obs_id to find best multi-generation showdowns
    g_piv = edf.groupby(['obs_id', 'gen_rank']).size().unstack(fill_value=0)
    # Prefer obstacles that have (G1 or G2) >= 2 AND G4 >= 2 (LiDAR!)
    if 4 in g_piv.columns:
        old_cnt = g_piv.get(1, 0) + g_piv.get(2, 0)
        cand_obs = g_piv[(old_cnt >= 2) & (g_piv[4] >= 2)].copy()
        cand_obs['score'] = old_cnt[cand_obs.index] + cand_obs[4] * 2
        cand_obs = cand_obs.sort_values('score', ascending=False)
    else:
        cand_obs = pd.DataFrame()

    picked_showdowns = []
    # Try to pick 2 Annotated Poles/Trees + 1 Unannotated Ghost/Wire (or vice versa) with rich JL1 coverage!
    un_cands = [o for o in cand_obs.index if str(o).startswith('U_')][:80]
    an_cands = [o for o in cand_obs.index if str(o).startswith('A_')][:120]
    ordered_cands = un_cands[:30] + an_cands[:60] + un_cands[30:] + an_cands[60:]
    n_un_picked, n_an_picked = 0, 0
    for oid in ordered_cands:
        is_un = str(oid).startswith('U_')
        if is_un and n_un_picked >= 2:
            continue
        if (not is_un) and n_an_picked >= 2:
            continue
        xy = obs_xy_map.get(str(oid))
        if xy is None:
            continue
        lat, lon = merc_to_latlon(xy[0], xy[1])
        if any(math.hypot(lat - p['lat'], lon - p['lon']) < 0.002 for p in picked_showdowns):
            continue
        rgb, ext, cov = stitch_jl1_rgb(lat, lon, half_m=100.0)
        if cov < 0.85:
            continue
        sub_o = edf[edf['obs_id'] == str(oid)]
        old_rids = sub_o[sub_o['gen_rank'].isin([1, 2])].sort_values('d_min_m').head(3)['rid'].tolist()
        new_rids = sub_o[sub_o['gen_rank'] == 4].sort_values('d_min_m').head(3)['rid'].tolist()
        old_models = sorted(sub_o[sub_o['gen_rank'].isin([1, 2])]['drone_type'].unique().tolist())
        new_models = sorted(sub_o[sub_o['gen_rank'] == 4]['drone_type'].unique().tolist())
        picked_showdowns.append({
            'obs_id': str(oid), 'obs_type': 'Annotated Pole/Tree' if str(oid).startswith('A_') else 'Unannotated Wire/Ghost',
            'mx': xy[0], 'my': xy[1], 'lat': lat, 'lon': lon,
            'rgb': rgb, 'ext': ext,
            'old_rids': old_rids, 'new_rids': new_rids,
            'old_models': '/'.join(old_models[:2]), 'new_models': '/'.join(new_models[:2]),
        })
        if is_un:
            n_un_picked += 1
        else:
            n_an_picked += 1
        if len(picked_showdowns) >= 3:
            break

    panel_png = OUT_DIR / 'panel_same_obstacle_multigen_comparison_jl1.png'
    if picked_showdowns:
        want_rids = set(r for p in picked_showdowns for r in p['old_rids'] + p['new_rids'])
        tmap = {}
        for subdir, act_col in [('trajectories_spread', 'spread_on'), ('trajectories_spray', 'spray_on')]:
            for sp in sorted((DB_DIR / subdir).glob('part_*.parquet')):
                df = pd.read_parquet(sp, columns=['rid', 'lat', 'lon', 'radar_alt_m', 'vxy', act_col])
                sub = df[df['rid'].astype(str).isin(want_rids)]
                if len(sub):
                    for rid, g in sub.groupby('rid'):
                        mx, my = latlon_to_merc(g['lat'].to_numpy(dtype=np.float64), g['lon'].to_numpy(dtype=np.float64))
                        tmap[str(rid)] = (mx, my, g['radar_alt_m'].to_numpy(dtype=np.float64), g[act_col].to_numpy() > 0)
                if len(tmap) >= len(want_rids):
                    break

        fig, axes = plt.subplots(len(picked_showdowns), 2, figsize=(11.5, 4.8 * len(picked_showdowns)), dpi=160, facecolor='#0f141c')
        if len(picked_showdowns) == 1:
            axes = np.array([axes])
        fig.suptitle('Same-Obstacle Head-to-Head on 0.5m Jilin-1 RGB: Legacy (G1/G2 T30-T60) vs LiDAR Flagship (G4 T100/T100S)',
                     color='#f8fafc', fontsize=12.5, fontweight='bold', y=0.985)
        sc = None
        for ri, item in enumerate(picked_showdowns):
            for ci, (rlist, title_pref) in enumerate([(item['old_rids'], f"Legacy {item['old_models']}"), (item['new_rids'], f"LiDAR {item['new_models']}")]):
                ax = axes[ri, ci]
                left, right, bottom, top = item['ext']
                ax.imshow(item['rgb'], extent=[left, right, bottom, top], origin='upper')
                cx, cy = item['mx'], item['my']
                for rid in rlist:
                    if rid in tmap:
                        tmx, tmy, th, tact = tmap[rid]
                        # Plot active points in plasma, valve-off points in crisp white dots!
                        in_box = (np.abs(tmx - cx) < 105) & (np.abs(tmy - cy) < 105)
                        m_on = in_box & tact
                        m_off = in_box & (~tact)
                        if m_on.any():
                            sc = ax.scatter(tmx[m_on], tmy[m_on], c=th[m_on], cmap='plasma', vmin=2.0, vmax=9.0, s=10, alpha=0.9, linewidths=0)
                        if m_off.any():
                            ax.scatter(tmx[m_off], tmy[m_off], c='#38bdf8', s=14, alpha=0.85, linewidths=1.1, marker='x')
                ax.add_patch(plt.Circle((cx, cy), 6.0, fill=False, edgecolor='#4ade80' if item['obs_id'].startswith('A_') else '#fb7185', linewidth=2.2))
                ax.add_patch(plt.Circle((cx, cy), 18.0, fill=False, edgecolor='#ffffff', linewidth=1.1, linestyle='--', alpha=0.7))
                ax.set_xlim(cx - 95, cx + 95); ax.set_ylim(cy - 95, cy + 95)
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f"{item['obs_type']} | {title_pref}\n(Circle=6m/18m; Color=Active H; Cyan X=Valve OFF)", color='#e2e8f0', fontsize=9.2, pad=5)
        if sc is not None:
            cbar_ax = fig.add_axes([0.92, 0.14, 0.016, 0.72])
            cb = fig.colorbar(sc, cax=cbar_ax)
            cb.set_label('10 Hz Radar Height H (m)', color='#e2e8f0', fontsize=9.5)
            cb.ax.yaxis.set_tick_params(color='#e2e8f0', labelcolor='#e2e8f0')
        fig.subplots_adjust(left=0.03, right=0.90, top=0.92, bottom=0.02, wspace=0.07, hspace=0.18)
        fig.savefig(panel_png, facecolor=fig.get_facecolor())
        plt.close(fig)

    report = {
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_s': round(time.time() - t0, 1),
        'total_encounters': int(len(edf)),
        'all_obstacles': summarize_encounters(edf),
        'annotated_obstacles_poles_trees': summarize_encounters(edf[edf['obs_source'] == 'annotated']),
        'unannotated_ghost_wires': summarize_encounters(edf[edf['obs_source'] == 'unannotated_ghost']),
        'spread_only': summarize_encounters(edf[edf['task'] == 'spread']),
        'spray_only': summarize_encounters(edf[edf['task'] == 'spray']),
        'distance_profiles_0_35m': profiles,
        'n_multigen_showdown_panels': len(picked_showdowns),
        'panel_png': str(panel_png),
    }
    out_j = OUT_DIR / 'gen_obstacle_avoidance_report.json'
    out_j.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n=== SAVED GEN OBSTACLE AVOIDANCE REPORT ({report["elapsed_s"]}s): {out_j} ===', flush=True)


if __name__ == '__main__':
    main()
