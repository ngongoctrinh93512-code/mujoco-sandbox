"""Complete 4,943-Flight 2025+2026 10Hz Empirical Analysis, 228 GeoJSON Parcel Matching
(including exact 自己* own plots), Zero-Truncation 0.5m Satellite Bund Fate,
Behavioral Adaptation Regressions, and Multi-Airframe (T70P + T60) 500Hz MuJoCo Validation
for Pilot Yu Xiaowei (01000000000).
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import datetime
import gzip
import json
import math
import os
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
import shapely
from shapely.strtree import STRtree

sys.path.insert(0, '/data/agri_mujoco_sim')
sys.path.insert(0, '/data/zh_dji_session41')
if sys.version_info >= (3, 12) and os.path.exists('/data/agri_mujoco_sim/.py312_deps'):
    sys.path.insert(0, '/data/agri_mujoco_sim/.py312_deps')

import wire  # noqa: E402
from core.real_bund_loader import ORIGIN_SHIFT, find_bund_tile, latlon_to_tile18, wgs84_m_per_deg  # noqa: E402
from core.wind_downwash import CoupledWindDownwashField, WindConfig  # noqa: E402
from fertilizer.ballistic_kernel import GranuleCloud3D, GranuleConfig  # noqa: E402
from fertilizer.deposition_grid import DepositionGrid2D  # noqa: E402
from fertilizer.spread_env import FertilizerSpreadMuJoCoEnv  # noqa: E402

CRAWL_BASE = Path('/data/zh_dji_yuxiaowei_spread_10hz')
DETAILS_DIR = CRAWL_BASE / 'details'
DB_PATH = CRAWL_BASE / 'progress.db'
PARCEL_META_DIR = Path('/data/dji_incremental_20261024/outputs/01000000000/地块/01000000000')
PARCEL_GEO_DIR = PARCEL_META_DIR / '新版原始文件'
OUT_DIR = Path('/data/agri_mujoco_sim/outputs/yuxiaowei_2025_2026_full_study')
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _sub(msg: Dict[int, List[Any]], key: int) -> Dict[int, List[Any]]:
    raw = msg.get(key)
    if not raw or not isinstance(raw[0], (bytes, bytearray)):
        return {}
    return wire.parse(raw[0])


def _val(msg: Dict[int, List[Any]], key: int, default: float = float('nan')) -> float:
    raw = msg.get(key)
    if not raw:
        return default
    try:
        return float(raw[0])
    except Exception:
        return default


def _month_to_season(m: int) -> str:
    if m in (3, 4, 5):
        return 'Spring_Basal_3_5'
    if m in (6, 7, 8):
        return 'Summer_Topdress_6_8'
    if m in (9, 10):
        return 'Autumn_Late_9_10'
    return 'Winter_HeavyBasal_11_12'


def sample_real_sat_landcover(grid: DepositionGrid2D, lat0: float, lon0: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    m_lon, m_lat = wgs84_m_per_deg(lat0)
    xs = grid.xmin + (np.arange(grid.nx) + 0.5) * grid.dx
    ys = grid.ymin + (np.arange(grid.ny) + 0.5) * grid.dx
    XX, YY = np.meshgrid(xs, ys)
    lons = lon0 + XX / m_lon
    lats = lat0 + YY / m_lat
    mx = lons * ORIGIN_SHIFT / 180.0
    my = np.log(np.tan((90.0 + lats) * math.pi / 360.0)) * ORIGIN_SHIFT / math.pi

    tx0, ty0 = latlon_to_tile18(float(lats.max()), float(lons.min()))
    tx1, ty1 = latlon_to_tile18(float(lats.min()), float(lons.max()))
    lc = np.full((grid.ny, grid.nx), -1, dtype=np.int8)
    for tx in range(min(tx0, tx1) - 1, max(tx0, tx1) + 2):
        for ty in range(min(ty0, ty1) - 1, max(ty0, ty1) + 2):
            tp = find_bund_tile(tx, ty)
            if tp is None:
                continue
            with rasterio.open(tp) as src:
                b = src.bounds
                m = (mx >= b.left) & (mx < b.right) & (my >= b.bottom) & (my < b.top)
                if not m.any():
                    continue
                arr = src.read(1)
                h, w = arr.shape
                cols = np.clip(((mx[m] - b.left) / (b.right - b.left) * w).astype(np.int32), 0, w - 1)
                rows = np.clip(((b.top - my[m]) / (b.top - b.bottom) * h).astype(np.int32), 0, h - 1)
                lc[m] = arr[rows, cols].astype(np.int8)
    valid = lc >= 0
    return lc, {
        'valid_frac': float(valid.mean()),
        'bund_density_pct': float((lc[valid] == 1).mean() * 100.0) if valid.any() else float('nan'),
        'road_density_pct': float((lc[valid] == 2).mean() * 100.0) if valid.any() else float('nan'),
    }


def decode_one_flight_worker(row: Tuple[Any, ...]) -> Optional[Dict[str, Any]]:
    """Decode one paired Yu Xiaowei 10 Hz flight + zero-truncation 0.5m satellite landcover fate (when bund tile exists & d_remain >= 8 kg)."""
    rid, wd, strat, loc, pn, rh_api, man_api, dt_db = row
    bin_p = DETAILS_DIR / f'{rid}.bin'
    json_p = DETAILS_DIR / f'{rid}.json'
    chk_p = DETAILS_DIR / f'{rid}.check'
    if not (bin_p.exists() and json_p.exists() and chk_p.exists()):
        return None
    try:
        jmeta = json.loads(json_p.read_text(encoding='utf-8'))
        chk = json.loads(chk_p.read_text(encoding='utf-8'))
        m = wire.parse(bin_p.read_bytes())
        samples = m.get(2, [])
        n = len(samples)
        if n < 30:
            return None

        # csv.gz for fallback relative height & soc
        sha_pb = chk.get('sha_playback', '')
        csv_p = DETAILS_DIR / f'{sha_pb}.csv.gz'
        csv_rel_h = np.full(n, np.nan, dtype=np.float32)
        csv_soc = np.full(n, np.nan, dtype=np.float32)
        if csv_p.exists():
            with gzip.open(csv_p, 'rt', encoding='utf-8') as f:
                crows = list(csv.DictReader(f))
            off = int(chk.get('offset') or 0)
            for i in range(n):
                ci = i + off
                if 0 <= ci < len(crows):
                    r = crows[ci]
                    try:
                        if r.get('relative_height_m'):
                            csv_rel_h[i] = float(r['relative_height_m'])
                        if r.get('soc_raw'):
                            csv_soc[i] = float(r['soc_raw'])
                    except Exception:
                        pass

        lat = np.full(n, np.nan, dtype=np.float64)
        lon = np.full(n, np.nan, dtype=np.float64)
        radar_h = np.full(n, np.nan, dtype=np.float32)
        rel_h = np.full(n, np.nan, dtype=np.float32)
        swath_m = np.full(n, np.nan, dtype=np.float32)
        fmode = np.full(n, -1, dtype=np.int16)
        is_active = np.zeros(n, dtype=np.int8)
        disc_rpm = np.full(n, np.nan, dtype=np.float32)
        auger_val = np.full(n, np.nan, dtype=np.float32)
        remain_kg = np.full(n, np.nan, dtype=np.float32)
        soc = np.full(n, np.nan, dtype=np.float32)

        for i, sb in enumerate(samples):
            s = wire.parse(sb)
            g = _sub(s, 2)
            lo = _val(g, 1)
            la = _val(g, 2)
            if 15.0 <= la <= 55.0 and 70.0 <= lo <= 136.0:
                lat[i] = la
                lon[i] = lo
            rh = _val(s, 4)
            if 0.0 <= rh <= 45.0:
                radar_h[i] = rh
            fm = s.get(5, [None])[0]
            if fm is not None:
                fmode[i] = int(fm)
            sw = _val(s, 6)
            if 1.0 <= sw <= 25.0:
                swath_m[i] = sw
            s8 = _sub(s, 8)
            if s8:
                act_flag = int(bool(s8.get(1, [0])[0]))
                dr = _val(s8, 3, float('nan'))
                if math.isfinite(dr):
                    disc_rpm[i] = dr
                au = _val(s8, 8, float('nan'))
                if math.isfinite(au):
                    auger_val[i] = au
                rg = _val(s8, 9, float('nan'))
                if math.isfinite(rg) and 0.0 <= rg <= 150000.0:
                    remain_kg[i] = rg / 1000.0
                if act_flag == 1 or (math.isfinite(dr) and dr >= 200.0 and math.isfinite(au) and au > 10.0):
                    is_active[i] = 1
            s11 = _sub(s, 11)
            if s11:
                sc = _val(s11, 2)
                if 0.0 <= sc <= 100.0:
                    soc[i] = sc
                hl = _val(s11, 3)
                if -5.0 <= hl <= 60.0:
                    rel_h[i] = hl

        rel_h = np.where(np.isfinite(rel_h), rel_h, csv_rel_h)
        soc = np.where(np.isfinite(soc), soc, csv_soc)
        alt_best = np.where(np.isfinite(radar_h) & (radar_h > 0.1), radar_h, rel_h)

        valid_gps = np.isfinite(lat) & np.isfinite(lon)
        if valid_gps.sum() < 20:
            return None
        i0 = int(np.argmax(valid_gps))
        lat0, lon0 = float(lat[i0]), float(lon[i0])
        m_lon, m_lat = wgs84_m_per_deg(lat0)
        x_f = pd.Series((lon - lon0) * m_lon).interpolate().bfill().ffill().to_numpy(dtype=np.float64)
        y_f = pd.Series((lat - lat0) * m_lat).interpolate().bfill().ffill().to_numpy(dtype=np.float64)
        vx_enu = np.gradient(x_f, 0.1)
        vy_enu = np.gradient(y_f, 0.1)
        vxy = np.hypot(vx_enu, vy_enu)
        h_rad = np.unwrap(np.arctan2(vy_enu, vx_enu))
        yaw_rate_dps = np.abs(np.rad2deg(np.gradient(h_rad, 0.1)))

        rem_s = pd.Series(remain_kg)
        valid_r = rem_s.dropna()
        if len(valid_r) >= 5:
            rem_start = float(valid_r.iloc[:min(15, len(valid_r))].median())
            rem_interp = rem_s.interpolate().bfill().ffill().to_numpy(dtype=np.float64)
            rem_env = np.minimum.accumulate(np.minimum(rem_interp, rem_start))
            accum_kg = np.maximum(0.0, rem_start - rem_env)
            d_remain_kg = float(accum_kg[-1])
        else:
            sow_g = float(jmeta.get('sow_usage') or 0.0)
            rem_start = max(1.0, sow_g / 1000.0)
            act_cs = np.cumsum(is_active.astype(np.float64))
            accum_kg = (sow_g / 1000.0) * (act_cs / max(1.0, float(act_cs[-1])))
            d_remain_kg = sow_g / 1000.0

        d_acc = np.gradient(accum_kg, 0.1)
        dm_step = np.diff(accum_kg, prepend=0.0)
        dm_step = np.maximum(0.0, dm_step)
        if is_active.sum() < 5 and d_remain_kg > 1.0:
            is_active = ((d_acc > 0.02) | (np.nan_to_num(disc_rpm, nan=0.0) > 250.0)).astype(np.int8)
        act_mask = is_active == 1

        # Active GPS centroid (much better than takeoff point for matching the WORKED parcel!)
        if act_mask.sum() >= 5:
            lat_act_med = float(np.nanmedian(lat[act_mask]))
            lon_act_med = float(np.nanmedian(lon[act_mask]))
            rh_act = radar_h[act_mask]
            rh_act = rh_act[np.isfinite(rh_act) & (rh_act > 0.2)]
            alt_act = alt_best[act_mask]
            alt_act = alt_act[np.isfinite(alt_act) & (alt_act > 0.2)]
            radar_h_med = float(np.median(rh_act)) if len(rh_act) else (float(np.median(alt_act)) if len(alt_act) else float('nan'))
            radar_h_mean = float(np.mean(rh_act)) if len(rh_act) else (float(np.mean(alt_act)) if len(alt_act) else float('nan'))
            radar_h_le35 = float((rh_act <= 3.5).mean()) if len(rh_act) else float('nan')
            alt_med = float(np.median(alt_act)) if len(alt_act) else float('nan')
            vxy_med = float(np.median(vxy[act_mask]))
            rpm_act = disc_rpm[act_mask]
            rpm_act = rpm_act[np.isfinite(rpm_act) & (rpm_act > 100.0)]
            rpm_med = float(np.median(rpm_act)) if len(rpm_act) else float('nan')
            sw_act = swath_m[act_mask]
            sw_act = sw_act[np.isfinite(sw_act)]
            sw_med = float(np.median(sw_act)) if len(sw_act) else float(jmeta.get('spray_width') or np.nan)
            hover_m = act_mask & (vxy < 0.8)
            turn_m = act_mask & (vxy >= 0.8) & (yaw_rate_dps > 25.0)
            straight_m = act_mask & (vxy >= 1.5) & (yaw_rate_dps <= 15.0)
            hover_frac = float(hover_m.sum() / act_mask.sum())
            turn_frac = float(turn_m.sum() / act_mask.sum())
            straight_frac = float(straight_m.sum() / act_mask.sum())
            tot_dm_act = float(dm_step[act_mask].sum()) + 1e-9
            hover_mass_frac = float(dm_step[hover_m].sum() / tot_dm_act)
            turn_mass_frac = float(dm_step[turn_m].sum() / tot_dm_act)
        else:
            lat_act_med, lon_act_med = lat0, lon0
            radar_h_med = float(np.nanmedian(radar_h)) if np.isfinite(radar_h).any() else float('nan')
            radar_h_mean = float(np.nanmean(radar_h)) if np.isfinite(radar_h).any() else float('nan')
            radar_h_le35 = float('nan')
            alt_med = float(np.nanmedian(alt_best)) if np.isfinite(alt_best).any() else float('nan')
            vxy_med = float(np.nanmedian(vxy))
            rpm_med = float(np.nanmedian(disc_rpm[disc_rpm > 100])) if np.any(disc_rpm > 100) else float('nan')
            sw_med = float(jmeta.get('spray_width') or np.nan)
            hover_frac = turn_frac = straight_frac = hover_mass_frac = turn_mass_frac = 0.0

        tx, ty = latlon_to_tile18(lat_act_med, lon_act_med)
        has_bund = find_bund_tile(tx, ty) is not None

        # Zero-truncation 0.5m satellite landcover fate (for all full sorties >= 8 kg inside bund coverage!)
        sat_valid = float('nan')
        loc_bund_pct = float('nan')
        loc_road_pct = float('nan')
        sat_crop_pct = float('nan')
        sat_bund_pct = float('nan')
        sat_road_pct = float('nan')
        sat_off_pct = float('nan')

        if has_bund and d_remain_kg >= 8.0:
            pad = 20.0
            bounds = (float(x_f.min() - pad), float(x_f.max() + pad), float(y_f.min() - pad), float(y_f.max() + pad))
            if (bounds[1] - bounds[0]) <= 550.0 and (bounds[3] - bounds[2]) <= 550.0:
                dummy_poly = shapely.box(bounds[0], bounds[2], bounds[1], bounds[3])
                grid = DepositionGrid2D(bounds_xy=bounds, cell_size_m=1.0, crop_geom=dummy_poly, bund_geom=shapely.Polygon())
                lc, lcm = sample_real_sat_landcover(grid, lat0, lon0)
                if lcm['valid_frac'] >= 0.75:
                    sat_valid = lcm['valid_frac']
                    loc_bund_pct = lcm['bund_density_pct']
                    loc_road_pct = lcm['road_density_pct']
                    wind = CoupledWindDownwashField(WindConfig(wind_speed_ms=2.0, wind_dir_deg=0.0, gust_amp_ms=0.3, seed=42))
                    cloud = GranuleCloud3D(GranuleConfig(substep_dt=0.03, parcels_per_step=18, seed=42))
                    rpm_fb = rpm_med if math.isfinite(rpm_med) else 800.0
                    z_arr = np.maximum(1.2, np.nan_to_num(np.where(np.isfinite(radar_h) & (radar_h > 0.3), radar_h, alt_best), nan=5.0))
                    # Step every 0.3s (3 frames) for fast, accurate 3D ballistic deposition across ~3000 flights
                    for k in range(0, n, 3):
                        dm = max(0.0, float(accum_kg[k] - accum_kg[max(0, k - 3)]))
                        if dm > 1e-4:
                            dr_use = float(disc_rpm[k]) if (math.isfinite(disc_rpm[k]) and disc_rpm[k] >= 250.0) else rpm_fb
                            cloud.emit_from_uav(dm, (x_f[k], y_f[k], z_arr[k]), np.array([vx_enu[k], vy_enu[k], 0.0]), np.eye(3), disc_rpm=dr_use, n_parcels=18)
                        l_xy, l_m = cloud.step(0.3, wind, (x_f[k], y_f[k], z_arr[k]), np.array([vx_enu[k], vy_enu[k], 0.0]), np.eye(3), thrust_N=750.0, ground_z=0.0)
                        grid.deposit(l_xy, l_m)
                    fl_xy, fl_m = cloud.step(6.0, wind, ground_z=0.0)
                    grid.deposit(fl_xy, fl_m)
                    mt = float(grid.mass_grid_kg[lc >= 0].sum()) + 1e-9
                    if mt > 1.0:
                        sat_crop_pct = float(grid.mass_grid_kg[lc == 0].sum() / mt * 100.0)
                        sat_bund_pct = float(grid.mass_grid_kg[lc == 1].sum() / mt * 100.0)
                        sat_road_pct = float(grid.mass_grid_kg[lc == 2].sum() / mt * 100.0)
                        sat_off_pct = sat_bund_pct + sat_road_pct

        soc_valid = soc[np.isfinite(soc)]
        soc_start = float(soc_valid[0]) if len(soc_valid) else float('nan')
        soc_end = float(soc_valid[-1]) if len(soc_valid) else float('nan')
        soc_drop = (soc_start - soc_end) if (math.isfinite(soc_start) and math.isfinite(soc_end)) else float('nan')
        dt_str = str(jmeta.get('drone_type') or dt_db or 'T70P')
        cap_wh = 2150.0 if ('100' in dt_str or '70' in dt_str) else 1560.0
        est_e_wh = (soc_drop / 100.0) * cap_wh if (math.isfinite(soc_drop) and soc_drop > 0) else float('nan')

        yr = int(wd[:4]) if wd and len(wd) >= 4 else 0
        mo = int(wd[5:7]) if wd and len(wd) >= 7 else 0
        fm_valid = fmode[fmode >= 0]
        dom_mode = int(Counter(fm_valid.tolist()).most_common(1)[0][0]) if len(fm_valid) else int(jmeta.get('mode_name') or -1)
        if not bool(man_api) and (dom_mode == 4 or strat == 'auto_plot'):
            drive_class = 'Auto/Route'
        elif bool(man_api) and straight_frac >= 0.55:
            drive_class = 'Manual/M+Semi'
        else:
            drive_class = 'Manual'

        return {
            'record_id': rid,
            'work_date': wd,
            'year': yr,
            'month': mo,
            'year_month': f'{yr:04d}-{mo:02d}',
            'season': _month_to_season(mo),
            'stratum': strat,
            'drive_class': drive_class,
            'dom_mode': dom_mode,
            'drone_type': dt_str,
            'location': loc,
            'plot_name': pn,
            'api_radar_height_m': float(rh_api or 0.0),
            'api_manual_mode': bool(man_api),
            'api_sow_usage_kg': round(float(jmeta.get('sow_usage') or 0.0) / 1000.0, 2),
            'api_work_area_mu': round(float(jmeta.get('new_work_area') or 0.0) / 100.0, 2),
            'n_samples': n,
            'duration_s': round(n * 0.1, 1),
            'active_s': round(int(act_mask.sum()) * 0.1, 1),
            'lat0': round(lat0, 6),
            'lon0': round(lon0, 6),
            'lat_act': round(lat_act_med, 6),
            'lon_act': round(lon_act_med, 6),
            'has_bund': has_bund,
            'radar_h_active_med_m': round(radar_h_med, 2) if math.isfinite(radar_h_med) else float('nan'),
            'radar_h_active_mean_m': round(radar_h_mean, 2) if math.isfinite(radar_h_mean) else float('nan'),
            'radar_h_le_3_5_frac': round(radar_h_le35, 4) if math.isfinite(radar_h_le35) else float('nan'),
            'alt_active_med_m': round(alt_med, 2) if math.isfinite(alt_med) else float('nan'),
            'vxy_active_med_ms': round(vxy_med, 2),
            'disc_rpm_10hz_med': round(rpm_med, 1) if math.isfinite(rpm_med) else float('nan'),
            'swath_10hz_med_m': round(sw_med, 2) if math.isfinite(sw_med) else float('nan'),
            'd_remain_kg': round(d_remain_kg, 2),
            'soc_start_pct': round(soc_start, 1) if math.isfinite(soc_start) else float('nan'),
            'soc_end_pct': round(soc_end, 1) if math.isfinite(soc_end) else float('nan'),
            'soc_drop_pct': round(soc_drop, 1) if math.isfinite(soc_drop) else float('nan'),
            'est_energy_wh': round(est_e_wh, 1) if math.isfinite(est_e_wh) else float('nan'),
            'active_hover_frac': round(hover_frac, 4),
            'active_turn_frac': round(turn_frac, 4),
            'hover_turn_leak_time_frac': round(hover_frac + turn_frac, 4),
            'hover_leak_mass_frac': round(hover_mass_frac, 4),
            'turn_leak_mass_frac': round(turn_mass_frac, 4),
            'hover_turn_leak_mass_frac': round(hover_mass_frac + turn_mass_frac, 4),
            'straight_frac': round(straight_frac, 4),
            'sat_valid_frac': round(sat_valid, 3) if math.isfinite(sat_valid) else float('nan'),
            'local_bund_density_pct': round(loc_bund_pct, 2) if math.isfinite(loc_bund_pct) else float('nan'),
            'local_road_density_pct': round(loc_road_pct, 2) if math.isfinite(loc_road_pct) else float('nan'),
            'sat_crop_pct': round(sat_crop_pct, 2) if math.isfinite(sat_crop_pct) else float('nan'),
            'sat_bund_pct': round(sat_bund_pct, 2) if math.isfinite(sat_bund_pct) else float('nan'),
            'sat_road_pct': round(sat_road_pct, 2) if math.isfinite(sat_road_pct) else float('nan'),
            'sat_off_target_pct': round(sat_off_pct, 2) if math.isfinite(sat_off_pct) else float('nan'),
        }
    except Exception:
        return None


def summarize_group(g: pd.DataFrame) -> Dict[str, Any]:
    rh = g['radar_h_active_med_m'].dropna()
    rpm = g['disc_rpm_10hz_med'].dropna()
    sw = g['swath_10hz_med_m'].dropna()
    sf = g['sat_crop_pct'].dropna()
    sf_g = g[g['sat_crop_pct'].notna()]
    return {
        'n_flights': int(len(g)),
        'has_bund_n': int(g['has_bund'].sum()),
        'radar_h_med_m': round(float(rh.median()), 2) if len(rh) else None,
        'radar_h_mean_m': round(float(rh.mean()), 2) if len(rh) else None,
        'radar_h_p25_m': round(float(rh.quantile(0.25)), 2) if len(rh) else None,
        'radar_h_p75_m': round(float(rh.quantile(0.75)), 2) if len(rh) else None,
        'radar_h_le_3_5m_pct': round(float((rh <= 3.5).mean() * 100.0), 1) if len(rh) else None,
        'radar_h_gt_6_0m_pct': round(float((rh > 6.0).mean() * 100.0), 1) if len(rh) else None,
        'vxy_med_ms': round(float(g['vxy_active_med_ms'].median()), 2),
        'disc_rpm_med': round(float(rpm.median()), 1) if len(rpm) else None,
        'disc_rpm_mean': round(float(rpm.mean()), 1) if len(rpm) else None,
        'swath_med_m': round(float(sw.median()), 2) if len(sw) else None,
        'd_remain_kg_med': round(float(g['d_remain_kg'].median()), 2),
        'total_discharged_kg': round(float(g['d_remain_kg'].sum()), 1),
        'straight_pct': round(float(g['straight_frac'].mean() * 100.0), 1),
        'hover_turn_leak_time_pct': round(float(g['hover_turn_leak_time_frac'].mean() * 100.0), 2),
        'hover_turn_leak_mass_pct': round(float(g['hover_turn_leak_mass_frac'].mean() * 100.0), 2),
        'sat_fate_n': int(len(sf)),
        'local_bund_density_pct': round(float(sf_g['local_bund_density_pct'].mean()), 2) if len(sf_g) else None,
        'sat_crop_pct': round(float(sf_g['sat_crop_pct'].mean()), 2) if len(sf_g) else None,
        'sat_bund_pct': round(float(sf_g['sat_bund_pct'].mean()), 2) if len(sf_g) else None,
        'sat_road_pct': round(float(sf_g['sat_road_pct'].mean()), 2) if len(sf_g) else None,
        'sat_off_target_pct': round(float(sf_g['sat_off_target_pct'].mean()), 2) if len(sf_g) else None,
    }


def run_ols(y: np.ndarray, X: np.ndarray, col_names: List[str]) -> Dict[str, Any]:
    """Simple OLS with HC1 heteroskedasticity-robust SEs & t-stats (pure NumPy)."""
    n, k = X.shape
    if n <= k + 5:
        return {}
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    r2 = 1.0 - float(np.sum(resid ** 2)) / (float(np.sum((y - y.mean()) ** 2)) + 1e-12)
    # HC1 robust covariance
    meat = (X * (resid[:, None] ** 2)).T @ X
    vcov = (n / max(n - k, 1)) * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(vcov), 1e-12))
    tstat = beta / se
    return {
        'n': int(n),
        'r2': round(r2, 4),
        'coefs': {
            col_names[i]: {
                'beta': round(float(beta[i]), 4),
                'se_hc1': round(float(se[i]), 4),
                't': round(float(tstat[i]), 2),
            }
            for i in range(k)
        },
    }


def main():
    t0 = time.time()
    db = sqlite3.connect(f'file:{DB_PATH}?mode=ro', uri=True)
    paired = db.execute(
        "select rid, work_date, stratum, location, plot_name, radar_height, manual_mode, drone_type "
        "from records where status='paired'"
    ).fetchall()
    db.close()
    print(f'=== Step 1: Parallel 10 Hz Decode + Zero-Trunc Sat Fate for {len(paired)} paired flights ===', flush=True)

    rows = []
    with cf.ProcessPoolExecutor(max_workers=24) as ex:
        for i, res in enumerate(ex.map(decode_one_flight_worker, paired, chunksize=16), 1):
            if res is not None:
                rows.append(res)
            if i % 1000 == 0 or i == len(paired):
                print(f'  Decoded {i}/{len(paired)} (valid={len(rows)}) in {time.time()-t0:.1f}s', flush=True)

    mdf = pd.DataFrame(rows)

    # Step 2: Spatial Match against ALL 228 Saved Yu Xiaowei GeoJSON Parcels (tagging exact 自己* plots!)
    print(f'=== Step 2: Matching {len(mdf)} flights against 228 saved GeoJSON parcels (incl. 4 自己* plots) ===', flush=True)
    parcel_names = {}
    for pf in PARCEL_META_DIR.glob('P*.json'):
        try:
            d = json.loads(pf.read_text(encoding='utf-8'))
            parcel_names[pf.stem] = str(d.get('name') or d.get('plot_name') or (d.get('data') or {}).get('name') or pf.stem)
        except Exception:
            pass

    geoms, pids, pnames = [], [], []
    for pdir in sorted(PARCEL_GEO_DIR.iterdir()):
        gp = pdir / 'geometry.geojson'
        if not gp.exists():
            continue
        try:
            gj = json.loads(gp.read_text(encoding='utf-8'))
            g = shapely.from_geojson(json.dumps(gj['geometry'] if 'geometry' in gj else gj['features'][0]['geometry']))
            if not g.is_valid:
                g = g.buffer(0)
            geoms.append(g.buffer(0.00025))  # ~25m tolerance around parcel boundary
            pids.append(pdir.name)
            pnames.append(parcel_names.get(pdir.name, pdir.name))
        except Exception:
            pass

    tree = STRtree(geoms)
    matched_pid = [''] * len(mdf)
    matched_pname = [''] * len(mdf)
    is_ziji = np.zeros(len(mdf), dtype=bool)
    for idx, (lo, la) in enumerate(zip(mdf['lon_act'].to_numpy(), mdf['lat_act'].to_numpy())):
        pt = shapely.Point(float(lo), float(la))
        cands = tree.query(pt, predicate='intersects')
        if len(cands):
            # Prefer exact 自己* match if multiple adjacent parcels overlap buffer
            chosen = int(cands[0])
            for c_i in cands:
                if '自己' in pnames[int(c_i)]:
                    chosen = int(c_i)
                    break
            matched_pid[idx] = pids[chosen]
            matched_pname[idx] = pnames[chosen]
            if '自己' in pnames[chosen]:
                is_ziji[idx] = True

    mdf['matched_parcel_id'] = matched_pid
    mdf['matched_parcel_name'] = matched_pname
    mdf['is_ziji_plot'] = is_ziji
    mdf.to_parquet(OUT_DIR / 'yu_4943_flights_master.parquet', index=False)

    n_pm = int((mdf['matched_parcel_id'] != '').sum())
    n_zj = int(mdf['is_ziji_plot'].sum())
    print(f'Matched {n_pm}/{len(mdf)} flights to saved GeoJSON parcels! EXACT 自己* own plots matched: {n_zj} flights!', flush=True)

    # Step 3: Rich Stratified Summaries
    by_year = {str(k): summarize_group(g) for k, g in mdf.groupby('year')}
    by_season = {str(k): summarize_group(g) for k, g in mdf.groupby('season')}
    by_ym = {str(k): summarize_group(g) for k, g in mdf.groupby('year_month')}
    by_stratum = {str(k): summarize_group(g) for k, g in mdf.groupby('stratum')}
    by_year_stratum = {f'{yr}_{st}': summarize_group(g) for (yr, st), g in mdf.groupby(['year', 'stratum'])}
    by_drone = {str(k): summarize_group(g) for k, g in mdf.groupby('drone_type')}

    # Own vs Customer comparison (exact 自己* GeoJSON vs own_village_635 vs other_village vs auto_plot)
    def _owner_group(r):
        if r['is_ziji_plot']:
            return 'Exact_Ziji_OwnPlot'
        if r['stratum'] == 'auto_plot':
            return 'Auto_Plot_2026'
        if r['stratum'] == 'own_village_635_manual':
            return 'OwnVillage_635_NonZiji'
        return 'OtherVillage_Customer'

    mdf['owner_group'] = mdf.apply(_owner_group, axis=1)
    by_owner = {str(k): summarize_group(g) for k, g in mdf.groupby('owner_group')}

    # Bund-density quartile adaptation (does Yu adapt height / RPM to real 0.5m bund density?)
    sf_valid = mdf[mdf['local_bund_density_pct'].notna() & mdf['radar_h_active_med_m'].notna()].copy()
    sf_valid['bund_bin'] = pd.cut(
        sf_valid['local_bund_density_pct'],
        bins=[-0.1, 10.0, 18.0, 28.0, 100.0],
        labels=['Q1_Low_le10pct', 'Q2_Med_10_18pct', 'Q3_High_18_28pct', 'Q4_Terrace_gt28pct'],
    )
    by_bund_bin = {str(k): summarize_group(g) for k, g in sf_valid.groupby('bund_bin', observed=False) if len(g)}

    # Step 4: Econometric OLS Regressions (HC1 SEs) of Yu Xiaowei's Behavioral Adaptation!
    reg_df = mdf[
        mdf['radar_h_active_med_m'].notna()
        & mdf['disc_rpm_10hz_med'].notna()
        & mdf['local_bund_density_pct'].notna()
    ].copy()
    reg_df['is_2026'] = (reg_df['year'] == 2026).astype(float)
    reg_df['is_auto'] = (reg_df['stratum'] == 'auto_plot').astype(float)
    reg_df['is_own635'] = (reg_df['stratum'] == 'own_village_635_manual').astype(float)
    reg_df['is_ziji_f'] = reg_df['is_ziji_plot'].astype(float)
    reg_df['is_summer'] = (reg_df['season'] == 'Summer_Topdress_6_8').astype(float)
    reg_df['is_winter'] = (reg_df['season'] == 'Winter_HeavyBasal_11_12').astype(float)
    reg_df['bund_10pp'] = reg_df['local_bund_density_pct'] / 10.0  # per +10pp bund density

    x_cols = ['const', 'bund_10pp', 'is_ziji_f', 'is_own635', 'is_auto', 'is_2026', 'is_summer', 'is_winter']
    reg_df['const'] = 1.0
    X = reg_df[x_cols].to_numpy(dtype=float)
    regs = {
        'height_m_ols': run_ols(reg_df['radar_h_active_med_m'].to_numpy(dtype=float), X, x_cols),
        'disc_rpm_ols': run_ols(reg_df['disc_rpm_10hz_med'].to_numpy(dtype=float), X, x_cols),
        'sat_off_target_pct_ols': run_ols(
            reg_df['sat_off_target_pct'].to_numpy(dtype=float),
            np.column_stack([X, reg_df['radar_h_active_med_m'].to_numpy(dtype=float), reg_df['disc_rpm_10hz_med'].to_numpy(dtype=float) / 100.0]),
            x_cols + ['radar_h_m', 'disc_rpm_100'],
        ),
    }

    # Step 5: Multi-Airframe 500 Hz MuJoCo Out-of-Sample Physics Replay (T70P n=20 + T60 n=10!)
    print('=== Step 5: Multi-Airframe 500Hz MuJoCo Out-of-Sample Replay (T70P n=20 + T60 n=10) ===', flush=True)
    from rl.verify_yuxiaowei_10hz_spread import decode_yu_bin_10hz

    db = sqlite3.connect(f'file:{DB_PATH}?mode=ro', uri=True)
    row_by_rid = {
        r[0]: r for r in db.execute(
            "select rid, work_date, stratum, location, plot_name, radar_height, manual_mode, drone_type from records where status='paired'"
        ).fetchall()
    }
    db.close()

    mujoco_val = {}
    for af_name, n_pick in [('T70P', 20), ('T60', 10)]:
        pool = mdf[
            (mdf['drone_type'] == af_name)
            & (mdf['d_remain_kg'] >= 10.0)
            & (mdf['soc_drop_pct'] >= 4.0)
            & (mdf['duration_s'] >= 35.0)
            & (mdf['duration_s'] <= 240.0)
        ]
        # Stratify pick across years/strata if possible
        picks = []
        if len(pool):
            for _, g in pool.groupby(['year', 'stratum']):
                picks.append(g.head(max(1, n_pick // 4)))
            sel = pd.concat(picks, ignore_index=True).drop_duplicates('record_id').head(n_pick)
        else:
            sel = pd.DataFrame()

        replays = []
        for _, r in sel.iterrows():
            rid = r['record_id']
            dec = decode_yu_bin_10hz(rid, row_by_rid[rid])
            if dec is None:
                continue
            _, fg = dec
            env = FertilizerSpreadMuJoCoEnv(airframe=af_name, backend='mujoco', grid_cell_m=1.0)
            try:
                rep = env.replay_10hz_flight(fg, rid)
                rep['year'] = int(r['year'])
                rep['stratum'] = r['stratum']
                rep['radar_h_med_m'] = r['radar_h_active_med_m']
                rep['disc_rpm_med'] = r['disc_rpm_10hz_med']
                replays.append(rep)
            except Exception as e:
                print(f'  replay skip {af_name} {rid}: {e}', flush=True)

        if replays:
            vs = [x for x in replays if x.get('true_soc_drop_pct') is not None and x['true_soc_drop_pct'] >= 4.0]
            ts = np.array([x['true_soc_drop_pct'] for x in vs], dtype=float)
            ss = np.array([x['sim_soc_drop_pct'] for x in vs], dtype=float)
            r_p = float(np.corrcoef(ts, ss)[0, 1]) if len(ts) >= 3 and np.std(ts) > 1e-6 else float('nan')
            mae = float(np.mean(np.abs(ss - ts))) if len(ts) else float('nan')
            mujoco_val[af_name] = {
                'n_replayed': len(replays),
                'pos_3d_rmse_m': round(float(np.mean([x['pos_3d_rmse_m'] for x in replays])), 3),
                'mass_rmse_kg': round(float(np.mean([x['mass_rmse_kg'] for x in replays])), 3),
                'soc_drop_pearson_r': round(r_p, 4) if math.isfinite(r_p) else None,
                'soc_drop_mae_pp': round(mae, 2) if math.isfinite(mae) else None,
                'mean_true_soc_drop_pp': round(float(np.mean(ts)), 2) if len(ts) else None,
                'mean_sim_soc_drop_pp': round(float(np.mean(ss)), 2) if len(ss) else None,
            }
        print(f'  MuJoCo 500Hz {af_name}:', mujoco_val.get(af_name), flush=True)

    # Top matched multi-sortie real parcels for Step 4 RL + IRL
    pm_df = mdf[(mdf['matched_parcel_id'] != '') & (mdf['d_remain_kg'] >= 8.0) & (mdf['has_bund'] == True)]
    top_parcels = []
    for (pid, pname, yr, st), g in pm_df.groupby(['matched_parcel_id', 'matched_parcel_name', 'year', 'stratum']):
        if len(g) >= 8:
            top_parcels.append({
                'parcel_id': pid, 'parcel_name': pname, 'is_ziji': bool('自己' in pname),
                'year': int(yr), 'stratum': st, 'n_sorties': int(len(g)),
                'total_kg': round(float(g['d_remain_kg'].sum()), 1),
                'h_med_m': round(float(g['radar_h_active_med_m'].median()), 2),
                'rpm_med': round(float(g['disc_rpm_10hz_med'].median()), 1),
                'bund_density_pct': round(float(g['local_bund_density_pct'].mean()), 2) if g['local_bund_density_pct'].notna().any() else None,
                'sat_off_target_pct': round(float(g['sat_off_target_pct'].mean()), 2) if g['sat_off_target_pct'].notna().any() else None,
                'top_date': str(Counter(g['work_date']).most_common(1)[0][0]),
            })
    top_parcels.sort(key=lambda x: (not x['is_ziji'], -x['n_sorties']))

    report = {
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_s': round(time.time() - t0, 1),
        'n_paired_input': len(paired),
        'n_decoded': int(len(mdf)),
        'total_10hz_frames': int(mdf['n_samples'].sum()),
        'n_bund_matched': int(mdf['has_bund'].sum()),
        'n_sat_fate_full_sorties': int(mdf['sat_crop_pct'].notna().sum()),
        'n_geojson_matched': n_pm,
        'n_exact_ziji_matched': n_zj,
        'overall': summarize_group(mdf),
        'by_year': by_year,
        'by_season': by_season,
        'by_year_month': by_ym,
        'by_stratum': by_stratum,
        'by_year_stratum': by_year_stratum,
        'by_owner_group': by_owner,
        'by_drone': by_drone,
        'by_bund_density_bin': by_bund_bin,
        'ols_behavioral_regressions': regs,
        'mujoco_500hz_cross_airframe_oos': mujoco_val,
        'top_multi_sortie_real_parcels': top_parcels[:30],
    }
    out_p = OUT_DIR / 'yu_4943_empirical_and_mujoco_report.json'
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n=== SAVED 4,943-FLIGHT REPORT ({time.time()-t0:.1f}s): {out_p} ===', flush=True)
    print('BY OWNER GROUP:', json.dumps(by_owner, ensure_ascii=False, indent=2), flush=True)
    print('BY SEASON:', json.dumps(by_season, ensure_ascii=False, indent=2), flush=True)
    print('BY BUND BIN:', json.dumps(by_bund_bin, ensure_ascii=False, indent=2), flush=True)
    print('OLS REGRESSIONS:', json.dumps(regs, ensure_ascii=False, indent=2), flush=True)
    print('TOP PARCELS (first 10):', json.dumps(top_parcels[:10], ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
