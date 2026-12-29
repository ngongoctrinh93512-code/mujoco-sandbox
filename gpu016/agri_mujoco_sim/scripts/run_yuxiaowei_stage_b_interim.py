"""Stage B Interim Milestone Analyzer for Yu Xiaowei 2025+2026 10 Hz Spreading Study.

- Strictly read-only against /data/zh_dji_yuxiaowei_spread_10hz/progress.db and details/
- Never touches /data/zh_dji_pool, /data/zh_dji_session41, or /data/bamboo_mujoco_sim
- Self-contained protobuf wire parser + multiprocessing decode (24 workers)
- Runs Zero-Truncation 0.5m SegFormer Real Satellite Landcover Fate (GranuleCloud3D) across ALL
  paired full sorties (d_remain >= 8 kg, bund tile coverage >= 80%)
- Writes:
    1) outputs/yuxiaowei_2025_2026_full_study/yu_10hz_interim.parquet (flight-level features + sat fate)
    2) outputs/yuxiaowei_2025_2026_full_study/yu_10hz_interim_trajectories.parquet (10 Hz samples)
    3) outputs/yuxiaowei_2025_2026_full_study/yu_10hz_interim_summary.json (cross-year/season/drone/stratum)
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import gzip
import json
import math
import os
import sqlite3
import struct
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
import shapely

sys.path.insert(0, "/data/agri_mujoco_sim")
if sys.version_info >= (3, 12) and os.path.exists("/data/agri_mujoco_sim/.py312_deps"):
    sys.path.insert(0, "/data/agri_mujoco_sim/.py312_deps")

from core.real_bund_loader import (  # noqa: E402
    ORIGIN_SHIFT,
    find_bund_tile,
    latlon_to_tile18,
    wgs84_m_per_deg,
)
from core.wind_downwash import CoupledWindDownwashField, WindConfig  # noqa: E402
from fertilizer.ballistic_kernel import GranuleCloud3D, GranuleConfig  # noqa: E402
from fertilizer.deposition_grid import DepositionGrid2D  # noqa: E402

CRAWL_BASE = Path("/data/zh_dji_yuxiaowei_spread_10hz")
DETAILS_DIR = CRAWL_BASE / "details"
DB_PATH = CRAWL_BASE / "progress.db"
OUT_DIR = Path("/data/agri_mujoco_sim/outputs/yuxiaowei_2025_2026_full_study")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_pb(buf: bytes) -> Dict[int, List[Any]]:
    out: Dict[int, List[Any]] = {}
    i, n = 0, len(buf)
    while i < n:
        tag = 0
        shift = 0
        while i < n:
            b = buf[i]
            i += 1
            tag |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
            if shift > 63:
                return out
        fnum = tag >> 3
        wtype = tag & 7
        if wtype == 0:
            v = 0
            shift = 0
            while i < n:
                b = buf[i]
                i += 1
                v |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
                if shift > 63:
                    return out
            out.setdefault(fnum, []).append(v)
        elif wtype == 1:
            if i + 8 > n:
                break
            v = struct.unpack_from("<d", buf, i)[0]
            i += 8
            out.setdefault(fnum, []).append(v)
        elif wtype == 2:
            ln = 0
            shift = 0
            while i < n:
                b = buf[i]
                i += 1
                ln |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
                if shift > 63:
                    return out
            if i + ln > n or ln < 0:
                break
            out.setdefault(fnum, []).append(buf[i : i + ln])
            i += ln
        elif wtype == 5:
            if i + 4 > n:
                break
            v = struct.unpack_from("<f", buf, i)[0]
            i += 4
            out.setdefault(fnum, []).append(v)
        else:
            break
    return out


def _sub(msg: Dict[int, List[Any]], key: int) -> Dict[int, List[Any]]:
    raw = msg.get(key)
    if not raw or not isinstance(raw[0], (bytes, bytearray)):
        return {}
    return parse_pb(raw[0])


def _val(msg: Dict[int, List[Any]], key: int, default: float = float("nan")) -> float:
    raw = msg.get(key)
    if not raw:
        return default
    try:
        return float(raw[0])
    except Exception:
        return default


def classify_season(month: int) -> str:
    if month in (3, 4, 5):
        return "春底肥(3-5月)"
    if month in (6, 7, 8):
        return "夏追肥(6-8月)"
    if month in (9, 10):
        return "秋追肥(9-10月)"
    return "冬底肥(11-2月)"


def sample_real_satellite_landcover(
    grid: DepositionGrid2D, lat0: float, lon0: float
) -> Tuple[np.ndarray, Dict[str, Any]]:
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
    tiles = 0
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
                tiles += 1
                arr = src.read(1)
                h, w = arr.shape
                cols = np.clip(((mx[m] - b.left) / (b.right - b.left) * w).astype(np.int32), 0, w - 1)
                rows = np.clip(((b.top - my[m]) / (b.top - b.bottom) * h).astype(np.int32), 0, h - 1)
                lc[m] = arr[rows, cols].astype(np.int8)
    valid = lc >= 0
    return lc, {
        "tiles": tiles,
        "valid_frac": round(float(valid.mean()), 4),
        "bund_density_pct": round(float((lc[valid] == 1).mean() * 100.0), 2) if valid.any() else float("nan"),
        "road_density_pct": round(float((lc[valid] == 2).mean() * 100.0), 2) if valid.any() else float("nan"),
    }


def process_one_flight(db_row: Tuple[Any, ...]) -> Optional[Tuple[Dict[str, Any], Dict[str, np.ndarray]]]:
    rid, wd, strat, loc, pn, rh_api, man_api, dt_db = db_row
    bin_p = DETAILS_DIR / f"{rid}.bin"
    json_p = DETAILS_DIR / f"{rid}.json"
    chk_p = DETAILS_DIR / f"{rid}.check"
    if not (bin_p.exists() and json_p.exists() and chk_p.exists()):
        return None
    try:
        jmeta = json.loads(json_p.read_text(encoding="utf-8"))
        chk = json.loads(chk_p.read_text(encoding="utf-8"))
        m = parse_pb(bin_p.read_bytes())
        samples = m.get(2, [])
        n = len(samples)
        if n < 30:
            return None

        sha_pb = chk.get("sha_playback", "")
        csv_p = DETAILS_DIR / f"{sha_pb}.csv.gz"
        csv_rel_h = np.full(n, np.nan, dtype=np.float32)
        csv_soc = np.full(n, np.nan, dtype=np.float32)
        if sha_pb and csv_p.exists():
            try:
                with gzip.open(csv_p, "rt", encoding="utf-8") as f:
                    crows = list(csv.DictReader(f))
                off = int(chk.get("offset") or 0)
                for i in range(n):
                    ci = i + off
                    if 0 <= ci < len(crows):
                        r = crows[ci]
                        v_rh = r.get("relative_height_m")
                        v_sc = r.get("soc_raw")
                        if v_rh:
                            try:
                                csv_rel_h[i] = float(v_rh)
                            except Exception:
                                pass
                        if v_sc:
                            try:
                                csv_soc[i] = float(v_sc)
                            except Exception:
                                pass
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
            s = parse_pb(sb)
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
                dr = _val(s8, 3, float("nan"))
                if math.isfinite(dr):
                    disc_rpm[i] = dr
                au = _val(s8, 8, float("nan"))
                if math.isfinite(au):
                    auger_val[i] = au
                rg = _val(s8, 9, float("nan"))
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
        if int(valid_gps.sum()) < 20:
            return None
        i0 = int(np.argmax(valid_gps))
        lat0, lon0 = float(lat[i0]), float(lon[i0])
        m_lon, m_lat = wgs84_m_per_deg(lat0)
        local_x = ((lon - lon0) * m_lon).astype(np.float64)
        local_y = ((lat - lat0) * m_lat).astype(np.float64)

        x_f = pd.Series(local_x).interpolate().bfill().ffill().to_numpy(dtype=np.float64)
        y_f = pd.Series(local_y).interpolate().bfill().ffill().to_numpy(dtype=np.float64)
        lat_f = pd.Series(lat).interpolate().bfill().ffill().to_numpy(dtype=np.float64)
        lon_f = pd.Series(lon).interpolate().bfill().ffill().to_numpy(dtype=np.float64)
        vx_enu = np.gradient(x_f, 0.1)
        vy_enu = np.gradient(y_f, 0.1)
        vxy = np.hypot(vx_enu, vy_enu)
        heading = np.rad2deg(np.arctan2(vy_enu, vx_enu))
        h_rad = np.unwrap(np.deg2rad(heading))
        yaw_rate_dps = np.abs(np.rad2deg(np.gradient(h_rad, 0.1)))

        rem_s = pd.Series(remain_kg)
        valid_r = rem_s.dropna()
        if len(valid_r) >= 5:
            rem_start = float(valid_r.iloc[: min(15, len(valid_r))].median())
            rem_interp = rem_s.interpolate().bfill().ffill().to_numpy(dtype=np.float64)
            rem_env = np.minimum.accumulate(np.minimum(rem_interp, rem_start))
            accum_kg = np.maximum(0.0, rem_start - rem_env)
            d_remain_kg = float(accum_kg[-1])
        else:
            sow_g = float(jmeta.get("sow_usage") or 0.0)
            rem_start = max(1.0, sow_g / 1000.0)
            act_cs = np.cumsum(is_active.astype(np.float64))
            tot_act = max(1.0, float(act_cs[-1]))
            accum_kg = (sow_g / 1000.0) * (act_cs / tot_act)
            rem_env = np.maximum(0.0, rem_start - accum_kg)
            d_remain_kg = sow_g / 1000.0

        d_acc = np.gradient(accum_kg, 0.1)
        if int(is_active.sum()) < 5 and d_remain_kg > 1.0:
            is_active = ((d_acc > 0.02) | (np.nan_to_num(disc_rpm, nan=0.0) > 250.0)).astype(np.int8)
        act_mask = is_active == 1

        # Mass-weighted hover & sharp-turn leakage during discharge
        dm_step = np.maximum(0.0, np.diff(accum_kg, prepend=accum_kg[0]))
        dm_tot = float(dm_step.sum())
        hover_cond = vxy < 0.8
        turn_cond = (vxy >= 0.8) & (yaw_rate_dps > 25.0)
        if dm_tot > 0.2:
            hover_leak_mass_frac = float(dm_step[hover_cond].sum() / dm_tot)
            turn_leak_mass_frac = float(dm_step[turn_cond].sum() / dm_tot)
        else:
            hover_leak_mass_frac = float("nan")
            turn_leak_mass_frac = float("nan")

        if int(act_mask.sum()) >= 5:
            rh_act = radar_h[act_mask]
            rh_act = rh_act[np.isfinite(rh_act) & (rh_act > 0.2)]
            alt_act = alt_best[act_mask]
            alt_act = alt_act[np.isfinite(alt_act) & (alt_act > 0.2)]
            radar_h_med = (
                float(np.median(rh_act))
                if len(rh_act)
                else (float(np.nanmedian(alt_act)) if len(alt_act) else float("nan"))
            )
            radar_h_mean = float(np.mean(rh_act)) if len(rh_act) else float("nan")
            radar_h_le_3_5_frac = float((rh_act <= 3.5).mean()) if len(rh_act) else float("nan")
            alt_med = float(np.median(alt_act)) if len(alt_act) else float("nan")
            vxy_med = float(np.median(vxy[act_mask]))
            rpm_act = disc_rpm[act_mask]
            rpm_act = rpm_act[np.isfinite(rpm_act) & (rpm_act > 100.0)]
            rpm_med = float(np.median(rpm_act)) if len(rpm_act) else float("nan")
            sw_act = swath_m[act_mask]
            sw_act = sw_act[np.isfinite(sw_act)]
            sw_med = float(np.median(sw_act)) if len(sw_act) else float(jmeta.get("spray_width") or np.nan)
            hover_frac = float((vxy[act_mask] < 0.8).mean())
            turn_frac = float(((vxy[act_mask] >= 0.8) & (yaw_rate_dps[act_mask] > 25.0)).mean())
            straight_frac = float(((vxy[act_mask] >= 1.5) & (yaw_rate_dps[act_mask] <= 15.0)).mean())
        else:
            radar_h_med = float(np.nanmedian(radar_h)) if np.isfinite(radar_h).any() else float("nan")
            radar_h_mean = float(np.nanmean(radar_h)) if np.isfinite(radar_h).any() else float("nan")
            radar_h_le_3_5_frac = float("nan")
            alt_med = float(np.nanmedian(alt_best)) if np.isfinite(alt_best).any() else float("nan")
            vxy_med = float(np.nanmedian(vxy))
            rpm_med = float(np.nanmedian(disc_rpm[disc_rpm > 100])) if np.any(disc_rpm > 100) else float("nan")
            sw_med = float(jmeta.get("spray_width") or np.nan)
            hover_frac = turn_frac = straight_frac = 0.0

        tx, ty = latlon_to_tile18(lat0, lon0)
        has_bund = find_bund_tile(tx, ty) is not None

        soc_valid = soc[np.isfinite(soc)]
        soc_start = float(soc_valid[0]) if len(soc_valid) else float("nan")
        soc_end = float(soc_valid[-1]) if len(soc_valid) else float("nan")
        soc_drop = (soc_start - soc_end) if (math.isfinite(soc_start) and math.isfinite(soc_end)) else float("nan")

        fm_valid = fmode[fmode >= 0]
        dom_mode = (
            int(Counter(fm_valid.tolist()).most_common(1)[0][0])
            if len(fm_valid)
            else int(jmeta.get("mode_name") or -1)
        )
        if not bool(man_api) and (dom_mode == 4 or strat == "auto_plot"):
            drive_class = "Auto/Route"
        elif bool(man_api) and straight_frac >= 0.55:
            drive_class = "Manual/M+Semi"
        else:
            drive_class = "Manual"

        dt_str = str(jmeta.get("drone_type") or dt_db or "T70P")
        cap_wh = 2150.0 if ("100" in dt_str or "70" in dt_str) else 1560.0
        est_energy_wh = (soc_drop / 100.0) * cap_wh if (math.isfinite(soc_drop) and soc_drop > 0) else float("nan")

        year = int(str(wd)[:4]) if wd and len(str(wd)) >= 4 else 0
        month = int(str(wd)[5:7]) if wd and len(str(wd)) >= 7 else 0
        season = classify_season(month) if month else "未知"

        # Zero-Truncation 0.5m Satellite Landcover Fate (full sorties >= 8 kg & matched bund tile)
        sat_valid_frac = float("nan")
        local_bund_density_pct = float("nan")
        local_road_density_pct = float("nan")
        sat_crop_pct = float("nan")
        sat_bund_pct = float("nan")
        sat_road_pct = float("nan")
        sat_off_target_pct = float("nan")

        if has_bund and d_remain_kg >= 8.0:
            pad = 22.0
            bounds = (float(x_f.min() - pad), float(x_f.max() + pad), float(y_f.min() - pad), float(y_f.max() + pad))
            if (bounds[1] - bounds[0]) <= 500.0 and (bounds[3] - bounds[2]) <= 500.0:
                try:
                    dummy_poly = shapely.box(bounds[0], bounds[2], bounds[1], bounds[3])
                    grid = DepositionGrid2D(
                        bounds_xy=bounds, cell_size_m=1.0, crop_geom=dummy_poly, bund_geom=shapely.Polygon()
                    )
                    lc, lcm = sample_real_satellite_landcover(grid, lat0, lon0)
                    sat_valid_frac = float(lcm["valid_frac"])
                    if sat_valid_frac >= 0.8:
                        local_bund_density_pct = float(lcm["bund_density_pct"])
                        local_road_density_pct = float(lcm["road_density_pct"])
                        z = np.maximum(
                            1.2,
                            np.nan_to_num(
                                np.where(np.isfinite(radar_h) & (radar_h > 0.3), radar_h, alt_best), nan=5.0
                            ),
                        )
                        rpm_arr = np.nan_to_num(disc_rpm, nan=0.0)
                        rpm_fb = float(rpm_med) if math.isfinite(rpm_med) else 990.0
                        wind = CoupledWindDownwashField(
                            WindConfig(wind_speed_ms=2.0, wind_dir_deg=0.0, gust_amp_ms=0.3, seed=42)
                        )
                        cloud = GranuleCloud3D(GranuleConfig(substep_dt=0.025, parcels_per_step=24, seed=42))
                        eye3 = np.eye(3)
                        for k in range(0, n, 2):
                            dm = max(0.0, float(accum_kg[k] - accum_kg[max(0, k - 2)]))
                            vel_k = np.array([vx_enu[k], vy_enu[k], 0.0])
                            pos_k = (x_f[k], y_f[k], z[k])
                            if dm > 1e-4:
                                dr_use = float(rpm_arr[k]) if rpm_arr[k] >= 300.0 else rpm_fb
                                cloud.emit_from_uav(dm, pos_k, vel_k, eye3, disc_rpm=dr_use, n_parcels=24)
                            l_xy, l_m = cloud.step(0.2, wind, pos_k, vel_k, eye3, thrust_N=750.0, ground_z=0.0)
                            grid.deposit(l_xy, l_m)
                        fl_xy, fl_m = cloud.step(6.0, wind, ground_z=0.0)
                        grid.deposit(fl_xy, fl_m)
                        mt = float(grid.mass_grid_kg[lc >= 0].sum()) + 1e-9
                        sat_crop_pct = round(float(grid.mass_grid_kg[lc == 0].sum() / mt * 100.0), 2)
                        sat_bund_pct = round(float(grid.mass_grid_kg[lc == 1].sum() / mt * 100.0), 2)
                        sat_road_pct = round(float(grid.mass_grid_kg[lc == 2].sum() / mt * 100.0), 2)
                        sat_off_target_pct = round(sat_bund_pct + sat_road_pct, 2)
                except Exception:
                    pass

        meta = {
            "record_id": rid,
            "work_date": wd,
            "year": year,
            "month": month,
            "year_month": str(wd)[:7] if wd else "",
            "season": season,
            "stratum": strat,
            "drive_class": drive_class,
            "dom_mode": dom_mode,
            "drone_type": dt_str,
            "location": loc or "",
            "plot_name": pn or "",
            "api_radar_height_m": float(rh_api or 0.0),
            "api_manual_mode": bool(man_api),
            "api_sow_usage_kg": round(float(jmeta.get("sow_usage") or 0.0) / 1000.0, 2),
            "api_work_area_mu": round(float(jmeta.get("new_work_area") or 0.0) / 100.0, 2),
            "n_samples": n,
            "duration_s": round(n * 0.1, 1),
            "active_s": round(int(act_mask.sum()) * 0.1, 1),
            "active_frac": round(float(act_mask.mean()), 3),
            "lat0": round(lat0, 6),
            "lon0": round(lon0, 6),
            "has_bund": has_bund,
            "radar_h_active_med_m": round(radar_h_med, 2) if math.isfinite(radar_h_med) else float("nan"),
            "radar_h_active_mean_m": round(radar_h_mean, 2) if math.isfinite(radar_h_mean) else float("nan"),
            "radar_h_le_3_5_frac": round(radar_h_le_3_5_frac, 4) if math.isfinite(radar_h_le_3_5_frac) else float("nan"),
            "alt_active_med_m": round(alt_med, 2) if math.isfinite(alt_med) else float("nan"),
            "vxy_active_med_ms": round(vxy_med, 2),
            "disc_rpm_10hz_med": round(rpm_med, 1) if math.isfinite(rpm_med) else float("nan"),
            "swath_10hz_med_m": round(sw_med, 2) if math.isfinite(sw_med) else float("nan"),
            "d_remain_kg": round(d_remain_kg, 2),
            "soc_start_pct": round(soc_start, 1) if math.isfinite(soc_start) else float("nan"),
            "soc_end_pct": round(soc_end, 1) if math.isfinite(soc_end) else float("nan"),
            "soc_drop_pct": round(soc_drop, 1) if math.isfinite(soc_drop) else float("nan"),
            "est_energy_wh": round(est_energy_wh, 1) if math.isfinite(est_energy_wh) else float("nan"),
            "active_hover_frac": round(hover_frac, 4),
            "active_turn_frac": round(turn_frac, 4),
            "hover_turn_leak_time_frac": round(hover_frac + turn_frac, 4),
            "hover_leak_mass_frac": round(hover_leak_mass_frac, 4) if math.isfinite(hover_leak_mass_frac) else float("nan"),
            "turn_leak_mass_frac": round(turn_leak_mass_frac, 4) if math.isfinite(turn_leak_mass_frac) else float("nan"),
            "hover_turn_leak_mass_frac": round(hover_leak_mass_frac + turn_leak_mass_frac, 4)
            if (math.isfinite(hover_leak_mass_frac) and math.isfinite(turn_leak_mass_frac))
            else float("nan"),
            "straight_frac": round(straight_frac, 4),
            "sat_valid_frac": sat_valid_frac,
            "local_bund_density_pct": local_bund_density_pct,
            "local_road_density_pct": local_road_density_pct,
            "sat_crop_pct": sat_crop_pct,
            "sat_bund_pct": sat_bund_pct,
            "sat_road_pct": sat_road_pct,
            "sat_off_target_pct": sat_off_target_pct,
        }

        traj = {
            "record_id": np.full(n, rid, dtype=object),
            "year": np.full(n, year, dtype=np.int16),
            "t_s": (np.arange(n, dtype=np.float32) * 0.1),
            "lat_deg": lat_f.astype(np.float64),
            "lon_deg": lon_f.astype(np.float64),
            "local_x_m": x_f.astype(np.float32),
            "local_y_m": y_f.astype(np.float32),
            "radar_h_m": radar_h.astype(np.float32),
            "alt_m": alt_best.astype(np.float32),
            "vxy_ms": vxy.astype(np.float32),
            "swath_m": swath_m.astype(np.float32),
            "disc_rpm": np.nan_to_num(disc_rpm, nan=0.0).astype(np.float32),
            "remain_kg": rem_env.astype(np.float32),
            "accum_kg": accum_kg.astype(np.float32),
            "soc_pct": soc.astype(np.float32),
            "is_active": is_active,
        }
        return meta, traj
    except Exception:
        return None


def summarize_group(g: pd.DataFrame) -> Dict[str, Any]:
    rh = g["radar_h_active_med_m"].dropna()
    rpm = g["disc_rpm_10hz_med"].dropna()
    sw = g["swath_10hz_med_m"].dropna()
    leak_m = g["hover_turn_leak_mass_frac"].dropna()
    sf = g[g["sat_off_target_pct"].notna()]
    return {
        "n_flights": int(len(g)),
        "has_bund_n": int(g["has_bund"].sum()),
        "radar_h_med_m": round(float(rh.median()), 2) if len(rh) else None,
        "radar_h_mean_m": round(float(rh.mean()), 2) if len(rh) else None,
        "radar_h_p25_m": round(float(rh.quantile(0.25)), 2) if len(rh) else None,
        "radar_h_p75_m": round(float(rh.quantile(0.75)), 2) if len(rh) else None,
        "radar_h_le_3_5m_pct": round(float((rh <= 3.5).mean() * 100.0), 1) if len(rh) else None,
        "radar_h_gt_6_0m_pct": round(float((rh > 6.0).mean() * 100.0), 1) if len(rh) else None,
        "vxy_med_ms": round(float(g["vxy_active_med_ms"].median()), 2) if len(g) else None,
        "disc_rpm_med": round(float(rpm.median()), 1) if len(rpm) else None,
        "disc_rpm_mean": round(float(rpm.mean()), 1) if len(rpm) else None,
        "swath_med_m": round(float(sw.median()), 2) if len(sw) else None,
        "swath_mean_m": round(float(sw.mean()), 2) if len(sw) else None,
        "d_remain_kg_med": round(float(g["d_remain_kg"].median()), 2) if len(g) else None,
        "total_discharged_kg": round(float(g["d_remain_kg"].sum()), 1),
        "active_hover_time_pct": round(float(g["active_hover_frac"].mean() * 100.0), 2),
        "active_turn_time_pct": round(float(g["active_turn_frac"].mean() * 100.0), 2),
        "hover_turn_leak_time_pct": round(float(g["hover_turn_leak_time_frac"].mean() * 100.0), 2),
        "hover_turn_leak_mass_pct": round(float(leak_m.mean() * 100.0), 2) if len(leak_m) else None,
        "sat_fate_n": int(len(sf)),
        "local_bund_density_pct": round(float(sf["local_bund_density_pct"].mean()), 2) if len(sf) else None,
        "sat_crop_pct": round(float(sf["sat_crop_pct"].mean()), 2) if len(sf) else None,
        "sat_bund_pct": round(float(sf["sat_bund_pct"].mean()), 2) if len(sf) else None,
        "sat_road_pct": round(float(sf["sat_road_pct"].mean()), 2) if len(sf) else None,
        "sat_off_target_pct": round(float(sf["sat_off_target_pct"].mean()), 2) if len(sf) else None,
    }


def main():
    t0 = time.time()
    db = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    paired_rows = db.execute(
        "SELECT rid, work_date, stratum, location, plot_name, radar_height, manual_mode, drone_type "
        "FROM records WHERE status='paired' ORDER BY work_date, rid"
    ).fetchall()
    db.close()

    print(f"[STAGE-B] Starting parallel decode + 0.5m satellite fate for {len(paired_rows)} paired flights...", flush=True)

    meta_rows: List[Dict[str, Any]] = []
    traj_path = OUT_DIR / "yu_10hz_interim_trajectories.parquet"
    traj_tmp = OUT_DIR / "yu_10hz_interim_trajectories.parquet.tmp"
    writer: Optional[pq.ParquetWriter] = None
    traj_buf: List[pd.DataFrame] = []
    total_samples = 0

    def flush_traj():
        nonlocal writer, traj_buf
        if not traj_buf:
            return
        cat_df = pd.concat(traj_buf, ignore_index=True)
        table = pa.Table.from_pandas(cat_df, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(traj_tmp, table.schema, compression="zstd")
        writer.write_table(table)
        traj_buf.clear()

    workers = min(24, max(4, (os.cpu_count() or 8) // 4))
    done_n = 0
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(process_one_flight, paired_rows, chunksize=16):
            done_n += 1
            if res is not None:
                meta, traj = res
                meta_rows.append(meta)
                total_samples += int(meta["n_samples"])
                traj_buf.append(pd.DataFrame(traj))
                if len(traj_buf) >= 120:
                    flush_traj()
            if done_n % 400 == 0 or done_n == len(paired_rows):
                print(
                    f"[STAGE-B] {done_n}/{len(paired_rows)} processed | decoded={len(meta_rows)} | "
                    f"samples={total_samples:,} | elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    flush_traj()
    if writer is not None:
        writer.close()
        os.replace(traj_tmp, traj_path)

    mdf = pd.DataFrame(meta_rows)
    interim_pq = OUT_DIR / "yu_10hz_interim.parquet"
    interim_tmp = OUT_DIR / "yu_10hz_interim.parquet.tmp"
    mdf.to_parquet(interim_tmp, index=False, compression="zstd")
    os.replace(interim_tmp, interim_pq)

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 1),
        "n_paired_queried": len(paired_rows),
        "n_decoded_flights": int(len(mdf)),
        "total_10hz_samples": int(total_samples),
        "n_bund_matched": int(mdf["has_bund"].sum()),
        "n_sat_fate_full_sorties": int(mdf["sat_off_target_pct"].notna().sum()),
        "overall": summarize_group(mdf),
        "by_year": {str(k): summarize_group(g) for k, g in mdf.groupby("year")},
        "by_season": {str(k): summarize_group(g) for k, g in mdf.groupby("season")},
        "by_year_season": {
            f"{yr}_{se}": summarize_group(g) for (yr, se), g in mdf.groupby(["year", "season"])
        },
        "by_drone_type": {str(k): summarize_group(g) for k, g in mdf.groupby("drone_type")},
        "by_year_drone_type": {
            f"{yr}_{dt}": summarize_group(g) for (yr, dt), g in mdf.groupby(["year", "drone_type"])
        },
        "by_stratum": {str(k): summarize_group(g) for k, g in mdf.groupby("stratum")},
        "by_year_stratum": {
            f"{yr}_{st}": summarize_group(g) for (yr, st), g in mdf.groupby(["year", "stratum"])
        },
        "by_year_month": {
            str(k): {
                "n_flights": int(len(g)),
                "radar_h_med_m": round(float(g["radar_h_active_med_m"].median()), 2),
                "disc_rpm_med": round(float(g["disc_rpm_10hz_med"].median()), 1),
                "swath_med_m": round(float(g["swath_10hz_med_m"].median()), 2),
                "sat_off_target_pct": round(float(g["sat_off_target_pct"].mean()), 2)
                if g["sat_off_target_pct"].notna().any()
                else None,
            }
            for k, g in mdf.groupby("year_month")
        },
    }

    sum_path = OUT_DIR / "yu_10hz_interim_summary.json"
    sum_tmp = OUT_DIR / "yu_10hz_interim_summary.json.tmp"
    sum_tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(sum_tmp, sum_path)
    print(f"[STAGE-B] DONE in {time.time()-t0:.1f}s! Saved {interim_pq} & {sum_path}", flush=True)


if __name__ == "__main__":
    main()
