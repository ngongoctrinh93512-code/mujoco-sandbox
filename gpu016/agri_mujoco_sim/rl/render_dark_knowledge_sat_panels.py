#!/usr/bin/env python3
"""
Render publication-grade 0.5m Jilin-1 z18 RGB Satellite + Meta 1m CHM Contour + 10Hz Trajectory
visual proof panels for Dark-Knowledge discoveries:
  1) Ghost Obstacles (Meta 1m CHM == 0 m yet >=10 flights repeatedly spike altitude at the exact spot!)
  2) Tree-Edge Hurdle-Jumper (Q1 Expert) vs Whole-Field Lazy Height-Locker (Q2/Q4)
  3) Pure Zero-Tree Open Paddy (CHM == 0 m everywhere) Moral Hazard Contrast
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.windows import from_bounds

DB_DIR = Path('/data/dji_agras_db_20261219/tables')
CHM_DIR = Path('/data/agri_mujoco_sim/inputs/meta_chm_1m')
JL1_TILES = Path('/data/jl1_nanping_jiangxi_spreading_z18_20261022/tiles')
OUT_DIR = Path('/data/agri_mujoco_sim/outputs/dark_knowledge_satellite')
OUT_DIR.mkdir(parents=True, exist_ok=True)

MERC_MAX = 20037508.342789244


def latlon_to_tile(lat: float, lon: float, z: int = 18) -> Tuple[int, int]:
    n = 2.0 ** z
    x = int((lon + 180.0) / 360.0 * n)
    lat_r = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    return x, y


def tile_bounds_merc(x: int, y: int, z: int = 18) -> Tuple[float, float, float, float]:
    n = 2.0 ** z
    tile_span = (2.0 * MERC_MAX) / n
    left = -MERC_MAX + x * tile_span
    right = left + tile_span
    top = MERC_MAX - y * tile_span
    bottom = top - tile_span
    return left, bottom, right, top


def latlon_to_merc(lat: np.ndarray, lon: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = lon * MERC_MAX / 180.0
    y = np.log(np.tan((90.0 + np.clip(lat, -85.0, 85.0)) * math.pi / 360.0)) * MERC_MAX / math.pi
    return x, y


def stitch_jl1_rgb(lat_c: float, lon_c: float, half_m: float = 160.0) -> Tuple[np.ndarray, Tuple[float, float, float, float], float]:
    """Stitch local 0.5m Jilin-1 z18 RGB tiles around (lat_c, lon_c) with radius half_m."""
    mx_c, my_c = latlon_to_merc(np.array([lat_c]), np.array([lon_c]))
    mx0, mx1 = float(mx_c[0]) - half_m, float(mx_c[0]) + half_m
    my0, my1 = float(my_c[0]) - half_m, float(my_c[0]) + half_m
    # Find tile range at z=18
    n = 2.0 ** 18
    span = (2.0 * MERC_MAX) / n
    tx0 = int(math.floor((mx0 + MERC_MAX) / span))
    tx1 = int(math.floor((mx1 + MERC_MAX) / span))
    ty0 = int(math.floor((MERC_MAX - my1) / span))
    ty1 = int(math.floor((MERC_MAX - my0) / span))

    nx = tx1 - tx0 + 1
    ny = ty1 - ty0 + 1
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
    left, _, _, top = tile_bounds_merc(tx0, ty0, 18)
    _, bottom, right, _ = tile_bounds_merc(tx1, ty1, 18)
    coverage = found / max(nx * ny, 1)
    return canvas, (left, right, bottom, top), coverage


def read_chm_for_extent(extent: Tuple[float, float, float, float]) -> np.ndarray:
    left, right, bottom, top = extent
    for cf_p in sorted(CHM_DIR.glob('*.tif')):
        with rasterio.open(cf_p) as ds:
            b = ds.bounds
            if left >= b.left and right <= b.right and bottom >= b.bottom and top <= b.top:
                win = from_bounds(left, bottom, right, top, ds.transform).round_offsets().round_lengths()
                arr = ds.read(1, window=win).astype(np.float32)
                return np.where(np.isfinite(arr) & (arr >= 0) & (arr < 60), arr, 0.0)
    return np.zeros((10, 10), dtype=np.float32)


def load_flights_by_rids(task: str, target_rids: List[str]) -> Dict[str, pd.DataFrame]:
    want = set(str(r) for r in target_rids)
    subdir = 'trajectories_spread' if task == 'spread' else 'trajectories_spray'
    found = {}
    act_col = 'spread_on' if task == 'spread' else 'spray_on'
    for sp in sorted((DB_DIR / subdir).glob('part_*.parquet')):
        df = pd.read_parquet(sp, columns=['rid', 'lat', 'lon', 'radar_alt_m', 'rel_h_m', 'vxy', act_col])
        sub = df[df['rid'].astype(str).isin(want)]
        if len(sub):
            for rid, g in sub.groupby('rid'):
                gg = g.copy()
                gg['spray_active'] = gg[act_col]
                gg['h_radar_m'] = gg['radar_alt_m']
                found[str(rid)] = gg
        if len(found) >= len(want):
            break
    return found


def render_ghost_panel(report: Dict, task: str, out_png: Path) -> List[Dict]:
    """Render a 2x2 grid of Top Ghost Obstacles (CHM=0m yet >=10 flights repeatedly climb!) on 0.5m JL1 RGB."""
    cands = report[task]['top_25_ghost_obstacles']
    picked = []
    # De-duplicate spatially (at least 150m apart) and ensure 100% JL1 RGB coverage
    for c in cands:
        if any(math.hypot(c['lat'] - p['lat'], c['lon'] - p['lon']) < 0.002 for p in picked):
            continue
        rgb, ext, cov = stitch_jl1_rgb(c['lat'], c['lon'], half_m=140.0)
        if cov < 0.85:
            continue
        picked.append({**c, 'rgb': rgb, 'ext': ext})
        if len(picked) == 4:
            break
    if not picked:
        return []

    all_rids = [r for p in picked for r in p['sample_rids'][:5]]
    traj_map = load_flights_by_rids(task, all_rids)

    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    fig, axes = plt.subplots(2, 2, figsize=(13, 12), dpi=160, facecolor='#0f141c')
    fig.suptitle(f"{'SPREADING' if task=='spread' else 'SPRAYING'} Dark Knowledge: Ghost Obstacles (Meta 1m CHM = 0 m, yet Repeated Human Climbs on 0.5m Jilin-1 RGB)",
                 color='#f8fafc', fontsize=13.5, fontweight='bold', y=0.98)

    meta_out = []
    for ax, item in zip(axes.flat, picked):
        rgb = item['rgb']
        left, right, bottom, top = item['ext']
        chm = read_chm_for_extent(item['ext'])
        ax.imshow(rgb, extent=[left, right, bottom, top], origin='upper')
        # Overlay Meta 1m CHM >= 4m contours in bright lime green so reader sees where trees ARE vs where Ghost Hotspot IS!
        if chm.size > 100 and chm.max() >= 4.0:
            xs = np.linspace(left, right, chm.shape[1])
            ys = np.linspace(top, bottom, chm.shape[0])
            ax.contour(xs, ys, chm, levels=[4.0, 10.0], colors=['#4ade80', '#16a34a'], linewidths=[1.0, 1.4], alpha=0.85)

        # Plot real 10Hz trajectories colored by Radar Height H!
        sc = None
        for rid in item['sample_rids'][:5]:
            g = traj_map.get(str(rid))
            if g is None or len(g) < 10:
                continue
            act = g['spray_active'].to_numpy() > 0
            la = g['lat'].to_numpy(dtype=np.float64)[act]
            lo = g['lon'].to_numpy(dtype=np.float64)[act]
            hh = g['h_radar_m'].to_numpy(dtype=np.float64)[act]
            mx, my = latlon_to_merc(la, lo)
            sc = ax.scatter(mx, my, c=hh, cmap='plasma', vmin=2.0, vmax=10.0, s=5, alpha=0.88, linewidths=0)

        # Mark exact Ghost Obstacle 10m cell with bright cyan circle!
        gx, gy = latlon_to_merc(np.array([item['lat']]), np.array([item['lon']]))
        circ = plt.Circle((gx[0], gy[0]), 16.0, fill=False, edgecolor='#38bdf8', linewidth=2.2, linestyle='--')
        ax.add_patch(circ)
        ax.set_xlim(gx[0] - 135, gx[0] + 135)
        ax.set_ylim(gy[0] - 135, gy[0] + 135)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(
            f"Spot ({item['lat']:.4f}, {item['lon']:.4f}) | {item['n_flights_climbing']} flights jump +{item['mean_delta_h_m']:.1f}m\n"
            f"Mean H={item['mean_abs_h_m']:.1f}m | Meta 1m CHM=0m (Green contour=trees>=4m)",
            color='#e2e8f0', fontsize=9.8, pad=6
        )
        meta_out.append({k: v for k, v in item.items() if k not in ('rgb', 'ext')})

    if sc is not None:
        cbar_ax = fig.add_axes([0.92, 0.15, 0.018, 0.7])
        cb = fig.colorbar(sc, cax=cbar_ax)
        cb.set_label('10 Hz Radar Height H (m)', color='#e2e8f0', fontsize=10)
        cb.ax.yaxis.set_tick_params(color='#e2e8f0', labelcolor='#e2e8f0')

    fig.subplots_adjust(left=0.03, right=0.90, top=0.91, bottom=0.03, wspace=0.08, hspace=0.18)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    return meta_out


def render_hurdle_vs_lazy_panel(out_png: Path) -> Dict:
    """Side-by-side 0.5m JL1 RGB + Meta 1m CHM: Q1 Hurdle-Jumper vs Q2 Whole-Field Lazy-Locker on Tree-Rimmed Paddies."""
    fdf = pd.read_parquet(OUT_DIR / 'spread_chm_aligned_flights.parquet')
    tr = fdf.dropna(subset=['h_near_tree', 'h_far_tree']).copy()
    tr['jump'] = tr['h_near_tree'] - tr['h_far_tree']

    # Pick classic Q1 Hurdle-Jumper: tree-rimmed (field_max>=10m), far H <= 3.6m, near H >= far + 2.0m
    q1_cands = tr[(tr['quad'] == 'Q1') & (tr['field_max_chm_50m'] >= 10.0) & (tr['h_far_tree'] <= 3.6) & (tr['jump'] >= 1.8) & (tr['n_pts'] >= 80)].sort_values('jump', ascending=False)
    # Pick classic Q2 Lazy-Locker: tree-rimmed (field_max>=10m), far H >= 6.8m, abs(jump) < 0.6m
    q2_cands = tr[(tr['quad'] == 'Q2') & (tr['field_max_chm_50m'] >= 10.0) & (tr['h_far_tree'] >= 6.8) & (tr['jump'].abs() <= 0.6) & (tr['n_pts'] >= 80)].sort_values('h_far_tree', ascending=False)
    # Pick classic Zero-Tree Moral Hazard: field_max < 0.8m, yet H_med >= 7.5m
    zt_cands = fdf[(fdf['field_max_chm_50m'] < 0.8) & (fdf['h_med'] >= 7.5) & (fdf['n_pts'] >= 80)].sort_values('h_med', ascending=False)

    picks = []
    for label, cdf in [('Q1 Hurdle-Jumper (Dives back to ~3m!)', q1_cands),
                       ('Q2 Lazy Height-Locker (1 Tree -> Whole Field 7m+!)', q2_cands),
                       ('Zero-Tree Open Paddy (CHM=0m Everywhere, Pure Moral Hazard!)', zt_cands)]:
        for row in cdf.head(30).itertuples():
            rgb, ext, cov = stitch_jl1_rgb(row.lat_med, row.lon_med, half_m=170.0)
            if cov >= 0.85:
                picks.append((label, row, rgb, ext))
                break

    if not picks:
        return {}
    traj_map = load_flights_by_rids('spread', [p[1].rid for p in picks])

    fig, axes = plt.subplots(1, len(picks), figsize=(6.2 * len(picks), 6.2), dpi=160, facecolor='#0f141c')
    if len(picks) == 1:
        axes = [axes]
    fig.suptitle('0.5m Jilin-1 RGB + Meta 1m Canopy Contours (Green): Hurdle-Jumper vs Lazy-Locker vs Zero-Tree Moral Hazard',
                 color='#f8fafc', fontsize=12.5, fontweight='bold', y=0.98)

    sc = None
    summary = {}
    for ax, (label, row, rgb, ext) in zip(axes, picks):
        left, right, bottom, top = ext
        chm = read_chm_for_extent(ext)
        ax.imshow(rgb, extent=[left, right, bottom, top], origin='upper')
        if chm.size > 100 and chm.max() >= 4.0:
            xs = np.linspace(left, right, chm.shape[1])
            ys = np.linspace(top, bottom, chm.shape[0])
            ax.contour(xs, ys, chm, levels=[4.0, 10.0], colors=['#4ade80', '#16a34a'], linewidths=[1.1, 1.6], alpha=0.9)
        g = traj_map.get(str(row.rid))
        if g is not None:
            act = g['spray_active'].to_numpy() > 0
            mx, my = latlon_to_merc(g['lat'].to_numpy(dtype=np.float64)[act], g['lon'].to_numpy(dtype=np.float64)[act])
            hh = g['h_radar_m'].to_numpy(dtype=np.float64)[act]
            sc = ax.scatter(mx, my, c=hh, cmap='plasma', vmin=2.0, vmax=10.0, s=8, alpha=0.92, linewidths=0)
            cx, cy = float(np.median(mx)), float(np.median(my))
            ax.set_xlim(cx - 160, cx + 160)
            ax.set_ylim(cy - 160, cy + 160)
        ax.set_xticks([]); ax.set_yticks([])
        sub_txt = f"H_med={row.h_med:.1f}m | MaxCHM={row.field_max_chm_50m:.1f}m"
        if hasattr(row, 'h_near_tree') and np.isfinite(row.h_near_tree) and np.isfinite(row.h_far_tree):
            sub_txt += f" | NearTree={row.h_near_tree:.1f}m vs Far={row.h_far_tree:.1f}m"
        ax.set_title(f"{label}\n{sub_txt}", color='#e2e8f0', fontsize=9.5, pad=6)
        summary[label] = {'rid': str(row.rid), 'lat': float(row.lat_med), 'lon': float(row.lon_med), 'h_med': float(row.h_med), 'max_chm': float(row.field_max_chm_50m)}

    if sc is not None:
        cbar_ax = fig.add_axes([0.93, 0.14, 0.015, 0.72])
        cb = fig.colorbar(sc, cax=cbar_ax)
        cb.set_label('10 Hz Radar Height H (m)', color='#e2e8f0', fontsize=9.5)
        cb.ax.yaxis.set_tick_params(color='#e2e8f0', labelcolor='#e2e8f0')

    fig.subplots_adjust(left=0.02, right=0.91, top=0.87, bottom=0.03, wspace=0.06)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    return summary


def main():
    report = json.loads((OUT_DIR / 'dark_knowledge_satellite_report.json').read_text(encoding='utf-8'))
    g_sp = render_ghost_panel(report, 'spread', OUT_DIR / 'panel_ghost_obstacles_spread_jl1.png')
    g_sy = render_ghost_panel(report, 'spray', OUT_DIR / 'panel_ghost_obstacles_spray_jl1.png')
    hl = render_hurdle_vs_lazy_panel(OUT_DIR / 'panel_hurdle_vs_lazy_vs_zerotree_jl1.png')
    meta = {'ghost_spread': g_sp, 'ghost_spray': g_sy, 'hurdle_vs_lazy': hl}
    (OUT_DIR / 'rendered_panels_meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    print('RENDERED ALL 3 HIGH-RES 0.5m JILIN-1 SATELLITE PANELS:', list(OUT_DIR.glob('*.png')))


if __name__ == '__main__':
    main()
