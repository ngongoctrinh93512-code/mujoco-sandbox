#!/usr/bin/env python3
"""
Nationwide 10 Hz Farmland Obstacle Discovery & Unannotated Audit against
Mac `统一轨迹面板_20261001/地块与炸机/` (88,364 parcels, 96,603 annotated obstacles)
+ Augmented Union with gpu016's 85,843 newer 2025-2026 DJI parcel GeoJSONs!

Outputs:
  1. Exact count of physical farmland obstacles discovered (10m cells + clustered physical objects)
     across ALL 143,351 Spreading + Spraying 10 Hz flights (excluding takeoff/landing 12s, requiring
     dual-sensor radar+baro climb >= +1.5m AND climb consistency >= 30% of passing flights!).
  2. Exact Annotated vs UNANNOTATED breakdown inside mapped parcels (both <=15m and <=25m buffers,
     split by Zero-Obstacle Parcels vs Partially-Annotated Parcels, Linear vs Point, and Meta 1m CHM
     Tree vs CHM=0m Invisible/Ghost Powerline/Shed/Road!).
  3. Reverse ground-truth validation on known annotated obstacles (climb-over vs lateral-detour hole).
  4. High-res 2x3 0.5m Jilin-1 z18 RGB proof panel drawing:
       - White: official parcel polygon from 统一轨迹面板_20261001
       - Lime Green: official pilot-annotated obstacles
       - Red dashed: UNANNOTATED obstacles discovered by 10 Hz trajectories!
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
import rasterio
from PIL import Image
from rasterio.windows import from_bounds
from shapely import wkb
from shapely.geometry import Point, Polygon, shape
from shapely.ops import transform as shp_transform
from shapely.strtree import STRtree

DB_DIR = Path('/data/dji_agras_db_20261219/tables')
MAC_PLOTS_DIR = Path('/data/agri_mujoco_sim/inputs/mac_plots_20261001')
CHM_DIR = Path('/data/agri_mujoco_sim/inputs/meta_chm_1m')
JL1_TILES = Path('/data/jl1_nanping_jiangxi_spreading_z18_20261022/tiles')
OUT_DIR = Path('/data/agri_mujoco_sim/outputs/dark_knowledge_satellite')
OUT_DIR.mkdir(parents=True, exist_ok=True)

MERC_MAX = 20037508.342789244


def latlon_to_merc_arr(lat: np.ndarray, lon: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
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


def scan_shard_obstacles(args: Tuple[str, str]) -> Dict[str, Any]:
    shard_path, task = args
    act_col = 'spread_on' if task == 'spread' else 'spray_on'
    cols = ['rid', 't_s', 'lat', 'lon', 'radar_alt_m', 'rel_h_m', 'vxy', act_col]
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
    v_a = df['vxy'].to_numpy(dtype=np.float64)
    act_a = df[act_col].to_numpy(dtype=np.int32) > 0

    h_floor = 5.0 if task == 'spread' else 3.5

    # Cell stats: pass_cnt[(cx10, cy10)] = count of distinct flights passing
    pass_cnt: Dict[Tuple[int, int], int] = defaultdict(int)
    # climb_rec[(cx10, cy10)] = [n_climb, n_spread, n_spray, sum_dh, sum_drh, sum_h, sum_v, rids_sample]
    climb_rec: Dict[Tuple[int, int], List[Any]] = {}
    n_flights_valid = 0

    for s, e in zip(starts, ends):
        if e - s < 50:
            continue
        t = t_a[s:e]
        t0, t1 = t[0], t[-1]
        if t1 - t0 < 30.0:
            continue
        la = la_a[s:e]; lo = lo_a[s:e]; h = h_a[s:e]; rh = rh_a[s:e]; v = v_a[s:e]; act = act_a[s:e]
        # Active working frames, strictly excluding takeoff/landing 12s!
        ok = act & (t >= t0 + 12.0) & (t <= t1 - 12.0) & np.isfinite(la) & np.isfinite(lo) & np.isfinite(h) & np.isfinite(rh) & (la > 15.0) & (la < 55.0) & (lo > 70.0) & (lo < 136.0) & (h > 0.2) & (h < 30.0)
        if ok.sum() < 20:
            continue
        n_flights_valid += 1
        # Stride 2 => 5 Hz
        idx = np.flatnonzero(ok)[::2]
        la_k = la[idx]; lo_k = lo[idx]; h_k = h[idx]; rh_k = rh[idx]; v_k = v[idx]
        mx, my = latlon_to_merc_arr(la_k, lo_k)
        cx = np.floor(mx / 10.0).astype(np.int64)
        cy = np.floor(my / 10.0).astype(np.int64)

        # Unique cells passed by this flight
        uniq_cells = set(zip(cx.tolist(), cy.tolist()))
        for k in uniq_cells:
            pass_cnt[k] += 1

        h_med = float(np.median(h_k))
        rh_med = float(np.median(rh_k))
        dh = h_k - h_med
        drh = rh_k - rh_med
        # Dual-sensor physical climb over an obstacle!
        cl = (dh >= 1.5) & (drh >= 1.5) & (h_k >= h_floor)
        if cl.any():
            rid = str(rids[s])
            seen_cl = set()
            for x_i, y_i, dhi, drhi, hi, vi in zip(cx[cl].tolist(), cy[cl].tolist(), dh[cl].tolist(), drh[cl].tolist(), h_k[cl].tolist(), v_k[cl].tolist()):
                key = (x_i, y_i)
                if key in seen_cl:
                    continue
                seen_cl.add(key)
                rec = climb_rec.get(key)
                if rec is None:
                    climb_rec[key] = [1, 1 if task == 'spread' else 0, 1 if task == 'spray' else 0, dhi, drhi, hi, vi, [rid]]
                else:
                    rec[0] += 1
                    if task == 'spread': rec[1] += 1
                    else: rec[2] += 1
                    rec[3] += dhi; rec[4] += drhi; rec[5] += hi; rec[6] += vi
                    if len(rec[7]) < 6:
                        rec[7].append(rid)

    return {'n_flights_valid': n_flights_valid, 'pass_cnt': dict(pass_cnt), 'climb_rec': climb_rec}


def extract_gpu016_extra_obstacles(acct_dir_str: str) -> List[Tuple[float, float]]:
    """Extract centroid (mx, my) of ObstacleZone & MarkZone from newer gpu016 geometry.geojson files."""
    pts: List[Tuple[float, float]] = []
    p = Path(acct_dir_str)
    for gj in p.rglob('geometry.geojson'):
        try:
            d = json.loads(gj.read_text(encoding='utf-8'))
            for ft in d.get('features', []):
                ft_t = (ft.get('properties') or {}).get('funcType', '')
                if ft_t in ('ObstacleZone', 'MarkZone'):
                    geom = ft.get('geometry')
                    if not geom:
                        continue
                    g = shape(geom)
                    if not g.is_empty:
                        c = g.centroid
                        if 15.0 < c.y < 55.0 and 70.0 < c.x < 136.0:
                            mx = c.x * MERC_MAX / 180.0
                            my = math.log(math.tan((90.0 + c.y) * math.pi / 360.0)) * MERC_MAX / math.pi
                            pts.append((mx, my))
        except Exception:
            pass
    return pts


def cluster_cells_to_objects(cells: List[Dict[str, Any]], merge_radius_cells: int = 2) -> List[Dict[str, Any]]:
    """Cluster nearby 10m cells (within merge_radius_cells*10m = 20m) into distinct physical obstacle objects."""
    if not cells:
        return []
    cell_map = {(c['cx10'], c['cy10']): i for i, c in enumerate(cells)}
    parent = list(range(len(cells)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i, c in enumerate(cells):
        cx, cy = c['cx10'], c['cy10']
        for dx in range(-merge_radius_cells, merge_radius_cells + 1):
            for dy in range(-merge_radius_cells, merge_radius_cells + 1):
                if dx == 0 and dy == 0:
                    continue
                j = cell_map.get((cx + dx, cy + dy))
                if j is not None:
                    union(i, j)

    groups = defaultdict(list)
    for i in range(len(cells)):
        groups[find(i)].append(cells[i])

    objects = []
    for oid, members in enumerate(groups.values()):
        xs = np.array([(m['cx10'] + 0.5) * 10.0 for m in members], dtype=np.float64)
        ys = np.array([(m['cy10'] + 0.5) * 10.0 for m in members], dtype=np.float64)
        w = np.array([m['n_climb'] for m in members], dtype=np.float64)
        mx_c = float(np.average(xs, weights=w))
        my_c = float(np.average(ys, weights=w))
        lat_c, lon_c = merc_to_latlon(mx_c, my_c)
        # Span (max pairwise extent)
        if len(xs) >= 2:
            span_m = float(math.hypot(xs.max() - xs.min(), ys.max() - ys.min()) + 10.0)
        else:
            span_m = 10.0
        max_n_climb = max(m['n_climb'] for m in members)
        max_pass = max(m['n_pass'] for m in members)
        mean_dh = float(np.average([m['mean_dh'] for m in members], weights=w))
        mean_h = float(np.average([m['mean_h'] for m in members], weights=w))
        mean_rate = float(np.average([m['climb_rate'] for m in members], weights=w))
        n_sp = sum(m['n_spread'] for m in members)
        n_sy = sum(m['n_spray'] for m in members)
        rids = []
        for m in sorted(members, key=lambda z: -z['n_climb']):
            for r in m['rids']:
                if r not in rids:
                    rids.append(r)
                if len(rids) >= 8:
                    break
            if len(rids) >= 8:
                break
        objects.append({
            'obj_id': oid,
            'n_cells': len(members),
            'span_m': round(span_m, 1),
            'shape_type': 'Linear_Corridor_ge25m' if span_m >= 25.0 else 'Point_Small_lt25m',
            'mx': mx_c, 'my': my_c,
            'lat': round(lat_c, 6), 'lon': round(lon_c, 6),
            'max_flights_climb': int(max_n_climb),
            'max_flights_pass': int(max_pass),
            'climb_consistency_pct': round(mean_rate * 100.0, 1),
            'mean_delta_h_m': round(mean_dh, 2),
            'mean_abs_h_m': round(mean_h, 2),
            'task_mix': 'both' if (n_sp > 0 and n_sy > 0) else ('spread' if n_sp > 0 else 'spray'),
            'rids': rids,
            'cells': [(m['cx10'], m['cy10']) for m in members],
        })
    objects.sort(key=lambda o: (-o['max_flights_climb'], -o['n_cells']))
    return objects


def stitch_jl1_rgb(lat_c: float, lon_c: float, half_m: float = 150.0) -> Tuple[np.ndarray, Tuple[float, float, float, float], float]:
    mx_c, my_c = latlon_to_merc_arr(np.array([lat_c]), np.array([lon_c]))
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
    t0 = time.time()
    print('=== STAGE 1: Scanning ALL 143,351 Spreading + Spraying 10 Hz Flights ===', flush=True)
    sp_shards = [(str(p), 'spread') for p in sorted((DB_DIR / 'trajectories_spread').glob('part_*.parquet'))]
    sy_shards = [(str(p), 'spray') for p in sorted((DB_DIR / 'trajectories_spray').glob('part_*.parquet'))]

    pass_tot: Dict[Tuple[int, int], int] = defaultdict(int)
    climb_tot: Dict[Tuple[int, int], List[Any]] = {}
    n_valid_flights = 0
    with cf.ProcessPoolExecutor(max_workers=20) as ex:
        for res in ex.map(scan_shard_obstacles, sp_shards + sy_shards):
            n_valid_flights += res['n_flights_valid']
            for k, v in res['pass_cnt'].items():
                pass_tot[k] += v
            for k, v in res['climb_rec'].items():
                cur = climb_tot.get(k)
                if cur is None:
                    climb_tot[k] = [v[0], v[1], v[2], v[3], v[4], v[5], v[6], list(v[7])]
                else:
                    for j in range(7):
                        cur[j] += v[j]
                    if len(cur[7]) < 8:
                        cur[7].extend(v[7][:8 - len(cur[7])])

    print(f'Scanned {n_valid_flights:,} valid flights ({len(pass_tot):,} passed 10m cells) in {time.time()-t0:.1f}s', flush=True)

    # Filter candidate obstacle cells at two strict tiers:
    # Tier 1 (Standard): n_climb >= 3 AND climb_rate >= 30%
    # Tier 2 (High-Confidence): n_climb >= 5 AND climb_rate >= 30%
    def build_tier_cells(min_climb: int, min_rate: float = 0.30) -> List[Dict[str, Any]]:
        out = []
        for (cx, cy), v in climb_tot.items():
            nc = v[0]
            if nc < min_climb:
                continue
            np_all = max(pass_tot.get((cx, cy), nc), nc)
            rate = nc / np_all
            if rate < min_rate:
                continue
            out.append({
                'cx10': cx, 'cy10': cy, 'n_climb': nc, 'n_pass': np_all, 'climb_rate': rate,
                'n_spread': v[1], 'n_spray': v[2],
                'mean_dh': v[3] / nc, 'mean_drh': v[4] / nc, 'mean_h': v[5] / nc, 'mean_v': v[6] / nc,
                'rids': v[7],
            })
        return out

    cells_ge3 = build_tier_cells(3, 0.30)
    cells_ge5 = build_tier_cells(5, 0.30)
    objs_ge3 = cluster_cells_to_objects(cells_ge3, merge_radius_cells=2)
    objs_ge5 = cluster_cells_to_objects(cells_ge5, merge_radius_cells=2)
    print(f'Nationwide discovered obstacles: >=3 flights: {len(cells_ge3):,} cells -> {len(objs_ge3):,} objects | >=5 flights: {len(cells_ge5):,} cells -> {len(objs_ge5):,} objects', flush=True)

    # === STAGE 2: Load Mac 统一轨迹面板_20261001 Parcels (88,364) & Annotated Obstacles (96,603) ===
    t1 = time.time()
    print('=== STAGE 2: Loading 88,364 Mac Parcels & 96,603 Annotated Obstacles + STRtree ===', flush=True)
    bdf = pd.read_parquet(MAC_PLOTS_DIR / 'all_plot_boundaries.parquet', columns=['plot_source_id', 'region_source', 'plot_name_raw', 'obstacle_count', 'geometry'])
    odf = pd.read_parquet(MAC_PLOTS_DIR / 'all_plot_obstacles.parquet', columns=['obstacle_source_id', 'plot_source_id', 'region_source', 'obstacle_type_raw', 'geometry'])

    parcel_geoms_m = []
    parcel_meta = []
    for row in bdf.itertuples():
        if row.geometry is None:
            continue
        try:
            g = wkb.loads(row.geometry)
            if g.is_empty:
                continue
            gm = geom_wgs84_to_merc(g)
            parcel_geoms_m.append(gm)
            parcel_meta.append((str(row.plot_source_id), str(row.region_source), str(row.plot_name_raw or ''), int(row.obstacle_count or 0)))
        except Exception:
            pass

    obs_geoms_m = []
    obs_meta = []
    for row in odf.itertuples():
        if row.geometry is None:
            continue
        try:
            g = wkb.loads(row.geometry)
            if g.is_empty:
                continue
            gm = geom_wgs84_to_merc(g)
            obs_geoms_m.append(gm)
            obs_meta.append((str(row.obstacle_source_id), str(row.plot_source_id), str(row.obstacle_type_raw)))
        except Exception:
            pass

    parcel_tree = STRtree(parcel_geoms_m)
    obs_tree = STRtree(obs_geoms_m)
    print(f'Indexed {len(parcel_geoms_m):,} parcels & {len(obs_geoms_m):,} Mac annotated obstacles in {time.time()-t1:.1f}s', flush=True)

    # Also build Benchmark B (Augmented Union with gpu016 newer 2025-2026 DJI geometry.geojson ObstacleZone/MarkZone!)
    t2 = time.time()
    acct_dirs = []
    for root in ['/data/dji_incremental_20261024/outputs', '/data/dji_five_20261121/outputs', '/data/dji_zhang_20261208/outputs']:
        rp = Path(root)
        if rp.exists():
            for d in rp.iterdir():
                if (d / '地块').exists():
                    acct_dirs.append(str(d / '地块'))
    extra_pts = []
    with cf.ProcessPoolExecutor(max_workers=20) as ex:
        for ch in ex.map(extract_gpu016_extra_obstacles, acct_dirs):
            extra_pts.extend(ch)
    extra_geoms = [Point(x, y) for x, y in extra_pts]
    union_obs_geoms = obs_geoms_m + extra_geoms
    union_obs_tree = STRtree(union_obs_geoms)
    print(f'Augmented Union (Benchmark B): +{len(extra_geoms):,} newer gpu016 obstacles -> total {len(union_obs_geoms):,} annotated obstacles ({time.time()-t2:.1f}s)', flush=True)

    # Open Meta 1m CHM COGs to classify Tree vs Ghost (CHM<1m)
    chm_ds_list = [(rasterio.open(p), rasterio.open(p).bounds) for p in sorted(CHM_DIR.glob('*.tif'))]

    def sample_chm15(mx: float, my: float) -> Tuple[bool, float]:
        for ds, b in chm_ds_list:
            if mx - 20 >= b.left and mx + 20 <= b.right and my - 20 >= b.bottom and my + 20 <= b.top:
                try:
                    win = from_bounds(mx - 15.0, my - 15.0, mx + 15.0, my + 15.0, ds.transform).round_offsets().round_lengths()
                    arr = ds.read(1, window=win).astype(np.float32)
                    arr = arr[np.isfinite(arr) & (arr >= 0) & (arr < 60)]
                    return True, float(arr.max()) if arr.size else 0.0
                except Exception:
                    return False, -1.0
        return False, -1.0

    # === STAGE 3: Audit Every Discovered Object Against Mapped Parcels & Annotated Obstacles ===
    def audit_objects(objs: List[Dict[str, Any]]) -> Dict[str, Any]:
        enriched = []
        for o in objs:
            pt = Point(o['mx'], o['my'])
            # Find nearest parcel in Mac 统一轨迹面板_20261001
            p_idx = parcel_tree.nearest(pt)
            p_dist = float(pt.distance(parcel_geoms_m[p_idx]))
            in_parcel = (p_dist == 0.0)
            in_parcel_buf10 = (p_dist <= 10.0)
            pid, reg, pname, p_obscnt = parcel_meta[p_idx]

            # Distance to nearest annotated obstacle (Benchmark A: Mac 统一轨迹面板_20261001)
            o_idx_a = obs_tree.nearest(pt)
            d_obs_a = float(pt.distance(obs_geoms_m[o_idx_a]))
            # Distance to nearest annotated obstacle (Benchmark B: Union with gpu016 newer parcels)
            o_idx_b = union_obs_tree.nearest(pt)
            d_obs_b = float(pt.distance(union_obs_geoms[o_idx_b]))

            in_chm, chm15 = sample_chm15(o['mx'], o['my'])
            if not in_chm:
                chm_cat = 'Outside_CHM_2Tiles'
            elif chm15 < 1.0:
                chm_cat = 'Ghost_CHM_lt1m_Wire_Shed_Road'
            elif chm15 < 4.0:
                chm_cat = 'LowShrub_1_4m'
            else:
                chm_cat = 'Tree_Canopy_ge4m'

            enriched.append({
                **o,
                'nearest_parcel_id': pid, 'nearest_parcel_region': reg,
                'nearest_parcel_name': pname, 'nearest_parcel_obs_cnt': p_obscnt,
                'dist_to_parcel_m': round(p_dist, 1),
                'in_mapped_parcel_strict': in_parcel,
                'in_mapped_parcel_buf10m': in_parcel_buf10,
                'dist_to_mac_annotated_obs_m': round(d_obs_a, 1),
                'dist_to_union_annotated_obs_m': round(d_obs_b, 1),
                'chm15_max_m': round(chm15, 2) if in_chm else None,
                'chm_category': chm_cat,
            })

        def summarize_subset(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
            n = len(sub)
            if n == 0:
                return {'n_objects': 0}
            ann_a15 = sum(1 for x in sub if x['dist_to_mac_annotated_obs_m'] <= 15.0)
            ann_a25 = sum(1 for x in sub if x['dist_to_mac_annotated_obs_m'] <= 25.0)
            ann_b15 = sum(1 for x in sub if x['dist_to_union_annotated_obs_m'] <= 15.0)
            ann_b25 = sum(1 for x in sub if x['dist_to_union_annotated_obs_m'] <= 25.0)
            unann_a15 = [x for x in sub if x['dist_to_mac_annotated_obs_m'] > 15.0]
            unann_a25 = [x for x in sub if x['dist_to_mac_annotated_obs_m'] > 25.0]
            unann_zero_parcel = sum(1 for x in unann_a25 if x['nearest_parcel_obs_cnt'] == 0)
            unann_part_parcel = sum(1 for x in unann_a25 if x['nearest_parcel_obs_cnt'] >= 1)
            chm_in = [x for x in unann_a25 if x['chm15_max_m'] is not None]
            return {
                'n_objects': n,
                'n_cells_10m': int(sum(x['n_cells'] for x in sub)),
                'linear_corridors_ge25m': sum(1 for x in sub if x['shape_type'] == 'Linear_Corridor_ge25m'),
                'point_obstacles_lt25m': sum(1 for x in sub if x['shape_type'] == 'Point_Small_lt25m'),
                'benchmark_A_mac_20261001': {
                    'annotated_le15m': ann_a15, 'unannotated_gt15m': n - ann_a15, 'unannotated_gt15m_pct': round(100.0 * (n - ann_a15) / n, 1),
                    'annotated_le25m': ann_a25, 'unannotated_gt25m': n - ann_a25, 'unannotated_gt25m_pct': round(100.0 * (n - ann_a25) / n, 1),
                    'unannotated_gt25m_in_zero_obs_parcels': unann_zero_parcel,
                    'unannotated_gt25m_in_partially_annotated_parcels': unann_part_parcel,
                },
                'benchmark_B_union_with_gpu016_2025_26': {
                    'annotated_le15m': ann_b15, 'unannotated_gt15m': n - ann_b15, 'unannotated_gt15m_pct': round(100.0 * (n - ann_b15) / n, 1),
                    'annotated_le25m': ann_b25, 'unannotated_gt25m': n - ann_b25, 'unannotated_gt25m_pct': round(100.0 * (n - ann_b25) / n, 1),
                },
                'unannotated_gt25m_chm_breakdown_in_2tiles': {
                    'n_in_chm_zone': len(chm_in),
                    'ghost_chm_lt1m_wire_shed_road': sum(1 for x in chm_in if x['chm_category'] == 'Ghost_CHM_lt1m_Wire_Shed_Road'),
                    'low_shrub_1_4m': sum(1 for x in chm_in if x['chm_category'] == 'LowShrub_1_4m'),
                    'tree_canopy_ge4m': sum(1 for x in chm_in if x['chm_category'] == 'Tree_Canopy_ge4m'),
                },
            }

        strict_in = [x for x in enriched if x['in_mapped_parcel_strict']]
        buf10_in = [x for x in enriched if x['in_mapped_parcel_buf10m']]
        return {
            'all_143k_flights_nationwide': summarize_subset(enriched),
            'strictly_inside_mac_mapped_parcels': summarize_subset(strict_in),
            'inside_or_edge10m_mac_mapped_parcels': summarize_subset(buf10_in),
            'enriched_list': enriched,
        }

    audit_ge3 = audit_objects(objs_ge3)
    audit_ge5 = audit_objects(objs_ge5)

    # === STAGE 4: Reverse Ground-Truth Validation on Known Annotated Obstacles ===
    # Check how many known Mac annotated obstacles overlapped by >=3 passing flights show EITHER
    # vertical climb OR horizontal detour hole (0 passes inside obstacle cell while surrounding ring has >=3 passes)!
    rev_exposed, rev_climb, rev_detour_hole = 0, 0, 0
    for gm in obs_geoms_m:
        c = gm.centroid
        cx = int(math.floor(c.x / 10.0))
        cy = int(math.floor(c.y / 10.0))
        # Check 30m neighborhood (ring) for flights passing nearby
        ring_pass = max((pass_tot.get((cx + dx, cy + dy), 0) for dx in range(-2, 3) for dy in range(-2, 3)), default=0)
        if ring_pass < 3:
            continue
        rev_exposed += 1
        # Did flights climb within 15m of this annotated obstacle?
        has_cl = any(climb_tot.get((cx + dx, cy + dy), [0])[0] >= 2 for dx in range(-1, 2) for dy in range(-1, 2))
        if has_cl:
            rev_climb += 1
        elif pass_tot.get((cx, cy), 0) == 0:
            rev_detour_hole += 1

    reverse_val = {
        'annotated_obstacles_with_ge3_nearby_flights': rev_exposed,
        'detected_via_vertical_climb_over': rev_climb,
        'detected_via_horizontal_detour_hole': rev_detour_hole,
        'total_behavioral_signature_recall_pct': round(100.0 * (rev_climb + rev_detour_hole) / max(rev_exposed, 1), 1),
    }

    # === STAGE 5: Render High-Res 2x3 0.5m Jilin-1 RGB Proof Panel ===
    # Pick 6 showcase UNANNOTATED obstacles strictly inside mapped parcels with 0.5m JL1 RGB coverage:
    # 3 in Partially-Annotated Parcels (where green annotated obstacle AND red unannotated obstacle coexist!)
    # + 3 in Zero-Obstacle Parcels (high-confidence Ghost Powerline / Tree / Shed)!
    cand_in = [x for x in audit_ge3['enriched_list']
               if x['in_mapped_parcel_buf10m'] and x['dist_to_union_annotated_obs_m'] > 25.0 and x['max_flights_climb'] >= 5]
    part_cands = sorted([x for x in cand_in if x['nearest_parcel_obs_cnt'] >= 1], key=lambda z: (-z['max_flights_climb'], -z['n_cells']))
    zero_cands = sorted([x for x in cand_in if x['nearest_parcel_obs_cnt'] == 0], key=lambda z: (-z['max_flights_climb'], -z['n_cells']))

    picked_panels = []
    for pool, need, tag in [(part_cands, 3, 'Partially-Annotated Parcel'), (zero_cands, 3, 'Zero-Obstacle Parcel')]:
        got = 0
        for item in pool:
            if any(math.hypot(item['lat'] - p['lat'], item['lon'] - p['lon']) < 0.0025 for p in picked_panels):
                continue
            rgb, ext, cov = stitch_jl1_rgb(item['lat'], item['lon'], half_m=150.0)
            if cov < 0.85:
                continue
            picked_panels.append({**item, 'panel_tag': tag, 'rgb': rgb, 'ext': ext})
            got += 1
            if got >= need:
                break

    # Load trajectories for picked panels
    want_rids = set(r for p in picked_panels for r in p['rids'][:5])
    traj_map: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for subdir, act_col in [('trajectories_spread', 'spread_on'), ('trajectories_spray', 'spray_on')]:
        for sp in sorted((DB_DIR / subdir).glob('part_*.parquet')):
            df = pd.read_parquet(sp, columns=['rid', 'lat', 'lon', 'radar_alt_m', act_col])
            sub = df[df['rid'].astype(str).isin(want_rids)]
            if len(sub):
                for rid, g in sub.groupby('rid'):
                    m = g[act_col].to_numpy() > 0
                    if m.sum() >= 10:
                        mx, my = latlon_to_merc_arr(g['lat'].to_numpy(dtype=np.float64)[m], g['lon'].to_numpy(dtype=np.float64)[m])
                        traj_map[str(rid)] = (mx, my, g['radar_alt_m'].to_numpy(dtype=np.float64)[m])
            if len(traj_map) >= len(want_rids):
                break

    panel_png = OUT_DIR / 'panel_unannotated_vs_annotated_obstacles_jl1.png'
    if picked_panels:
        nrows = 2 if len(picked_panels) > 3 else 1
        ncols = min(3, len(picked_panels))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 5.6 * nrows), dpi=160, facecolor='#0f141c')
        axes_list = list(np.atleast_1d(axes).flat)
        fig.suptitle('0.5m Jilin-1 RGB + 统一轨迹面板_20261001 Parcels (White) + Pilot-Annotated Obstacles (Green) vs 10 Hz Discovered UNANNOTATED Obstacles (Red)',
                     color='#f8fafc', fontsize=12, fontweight='bold', y=0.98)
        sc = None
        for ax, item in zip(axes_list, picked_panels):
            left, right, bottom, top = item['ext']
            ax.imshow(item['rgb'], extent=[left, right, bottom, top], origin='upper')
            cx, cy = item['mx'], item['my']
            box_pt = Point(cx, cy).buffer(160.0)
            # Draw all official Mac parcels in view (WHITE)
            for idx_p in parcel_tree.query(box_pt):
                pg = parcel_geoms_m[idx_p]
                if pg.geom_type == 'Polygon':
                    xs, ys = pg.exterior.xy
                    ax.plot(xs, ys, color='#ffffff', linewidth=1.3, alpha=0.85)
                elif pg.geom_type == 'MultiPolygon':
                    for subg in pg.geoms:
                        xs, ys = subg.exterior.xy
                        ax.plot(xs, ys, color='#ffffff', linewidth=1.3, alpha=0.85)
            # Draw all official Mac pilot-annotated obstacles in view (BRIGHT LIME GREEN!)
            n_ann_view = 0
            for idx_o in obs_tree.query(box_pt):
                og = obs_geoms_m[idx_o]
                n_ann_view += 1
                if og.geom_type == 'Polygon':
                    xs, ys = og.exterior.xy
                    ax.fill(xs, ys, facecolor='#22c55e', edgecolor='#4ade80', alpha=0.45, linewidth=1.8)
                else:
                    oc = og.centroid
                    ax.scatter([oc.x], [oc.y], s=75, color='#22c55e', edgecolor='#ffffff', linewidth=1.2, zorder=6)
            # Plot 10Hz trajectories colored by height
            for rid in item['rids'][:5]:
                if rid in traj_map:
                    tmx, tmy, th = traj_map[rid]
                    sc = ax.scatter(tmx, tmy, c=th, cmap='plasma', vmin=2.0, vmax=10.0, s=5.5, alpha=0.85, linewidths=0, zorder=4)
            # Circle our UNANNOTATED 10Hz discovered obstacle cells in BRIGHT RED!
            for ccx, ccy in item['cells']:
                rx, ry = (ccx + 0.5) * 10.0, (ccy + 0.5) * 10.0
                ax.add_patch(plt.Rectangle((rx - 5, ry - 5), 10, 10, fill=False, edgecolor='#fb7185', linewidth=1.6, zorder=7))
            ax.add_patch(plt.Circle((cx, cy), max(16.0, item['span_m'] * 0.55), fill=False, edgecolor='#ff2e63', linewidth=2.2, linestyle='--', zorder=8))
            ax.set_xlim(cx - 145, cx + 145)
            ax.set_ylim(cy - 145, cy + 145)
            ax.set_xticks([]); ax.set_yticks([])
            chm_lbl = f"CHM={item['chm15_max_m']:.0f}m" if item['chm15_max_m'] is not None else "CHM=N/A"
            ax.set_title(
                f"{item['panel_tag']} | {item['max_flights_climb']} flights jump +{item['mean_delta_h_m']:.1f}m ({item['climb_consistency_pct']:.0f}%)\n"
                f"Nearest Annotated={item['dist_to_mac_annotated_obs_m']:.0f}m | {chm_lbl} | Span={item['span_m']:.0f}m",
                color='#e2e8f0', fontsize=8.8, pad=5
            )
        for ax in axes_list[len(picked_panels):]:
            ax.axis('off')
        if sc is not None:
            cbar_ax = fig.add_axes([0.93, 0.14, 0.014, 0.72])
            cb = fig.colorbar(sc, cax=cbar_ax)
            cb.set_label('10 Hz Radar Height H (m)', color='#e2e8f0', fontsize=9.5)
            cb.ax.yaxis.set_tick_params(color='#e2e8f0', labelcolor='#e2e8f0')
        fig.subplots_adjust(left=0.02, right=0.91, top=0.90, bottom=0.02, wspace=0.07, hspace=0.16)
        fig.savefig(panel_png, facecolor=fig.get_facecolor())
        plt.close(fig)

    # Save top unannotated catalog Parquet + concise JSON report
    pd.DataFrame([{k: v for k, v in x.items() if k not in ('cells', 'rids')} for x in audit_ge3['enriched_list']]).to_parquet(
        OUT_DIR / 'discovered_obstacles_ge3_catalog.parquet', index=False
    )

    for ds, _ in chm_ds_list:
        ds.close()

    report = {
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_s': round(time.time() - t0, 1),
        'input_summary': {
            'valid_10hz_flights_scanned': n_valid_flights,
            'passed_10m_cells': len(pass_tot),
            'mac_parcels_indexed': len(parcel_geoms_m),
            'mac_annotated_obstacles_indexed': len(obs_geoms_m),
            'gpu016_extra_obstacles_2025_26': len(extra_geoms),
            'union_annotated_obstacles_total': len(union_obs_geoms),
        },
        'tier1_standard_ge3_flights_30pct_consistency': {k: v for k, v in audit_ge3.items() if k != 'enriched_list'},
        'tier2_highconf_ge5_flights_30pct_consistency': {k: v for k, v in audit_ge5.items() if k != 'enriched_list'},
        'reverse_ground_truth_validation': reverse_val,
        'top_15_unannotated_inside_mapped_parcels': [
            {k: v for k, v in x.items() if k not in ('cells',)}
            for x in audit_ge3['enriched_list']
            if x['in_mapped_parcel_buf10m'] and x['dist_to_union_annotated_obs_m'] > 25.0
        ][:15],
        'rendered_panel_png': str(panel_png),
        'n_panels_rendered': len(picked_panels),
    }
    out_json = OUT_DIR / 'unannotated_obstacles_audit_report.json'
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"\n=== SAVED UNANNOTATED OBSTACLE AUDIT ({report['elapsed_s']}s): {out_json} ===")
    print(json.dumps({k: v for k, v in report.items() if k != 'top_15_unannotated_inside_mapped_parcels'}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
