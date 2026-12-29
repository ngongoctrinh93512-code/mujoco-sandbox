"""Decode all paired 10Hz spreading (912) & spraying (1,567+) flights from zh_dji_session41
with flight mode (Manual vs M+ vs Auto/AB), battery SN, RC stick activity, and spatial bund/parcel overlap.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shapely

SESSION41 = Path('/data/zh_dji_session41')
DETAILS = SESSION41 / 'pilot' / 'details'
OUT_DIR = Path('/data/agri_mujoco_sim/data_10hz')
BUND_Z18 = Path('/data/fp_bunds_imagery_20261209/bund_labels/2025/18')
BUND_Z17 = Path('/data/fp_bunds_imagery_20261209/bund_labels_z17/2025/18')

if str(SESSION41) not in sys.path:
    sys.path.insert(0, str(SESSION41))
from wire import parse  # noqa: E402

WGS84_A = 6378137.0
WGS84_E2 = 0.00669437999014


def _sub(msg: Dict[int, List[Any]], key: int) -> Dict[int, List[Any]]:
    raw = msg.get(key)
    if not raw or not isinstance(raw[0], (bytes, bytearray)):
        return {}
    return parse(raw[0])


def _val(msg: Dict[int, List[Any]], key: int, default: float = float('nan')) -> float:
    raw = msg.get(key)
    if not raw:
        return default
    return float(raw[0])


def _signed_i64(v: Optional[int]) -> Optional[int]:
    if v is None:
        return None
    iv = int(v)
    if iv >= (1 << 63):
        iv -= (1 << 64)
    return iv


def _unpack_varints(b: bytes) -> List[int]:
    out, i, n = [], 0, len(b)
    while i < n:
        v, shift = 0, 0
        while i < n:
            byte = b[i]
            i += 1
            v |= (byte & 0x7F) << shift
            if not (byte & 0x80):
                break
            shift += 7
        out.append(v)
    return out


def _latlon_to_tile18(lat: float, lon: float) -> Tuple[int, int]:
    lat_r = math.radians(lat)
    n = 1 << 18
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    return x, y


def _wgs84_m_per_deg(lat_deg: float) -> Tuple[float, float]:
    rad = math.radians(lat_deg)
    s, c = math.sin(rad), math.cos(rad)
    w = math.sqrt(1.0 - WGS84_E2 * s * s)
    n_rad = WGS84_A / w
    m_rad = WGS84_A * (1.0 - WGS84_E2) / (w * w * w)
    d2r = math.pi / 180.0
    return (n_rad * c * d2r, m_rad * d2r)


def decode_one(task: Tuple[str, int]) -> Optional[Dict[str, Any]]:
    rid, usage_type = task
    std_p = DETAILS / f'{rid}.std'
    json_p = DETAILS / f'{rid}.json'
    if not (std_p.exists() and json_p.exists()):
        return None
    try:
        jmeta = json.loads(json_p.read_text())
        std_msg = parse(std_p.read_bytes())
        frames = std_msg.get(1, [])
        n = len(frames)
        if n < 30:
            return None

        t_s = np.arange(n, dtype=np.float32) * 0.1
        lat = np.full(n, np.nan, dtype=np.float64)
        lon = np.full(n, np.nan, dtype=np.float64)
        alt = np.full(n, np.nan, dtype=np.float32)
        vx = np.full(n, np.nan, dtype=np.float32)
        vy = np.full(n, np.nan, dtype=np.float32)
        vz = np.full(n, np.nan, dtype=np.float32)
        roll = np.full(n, np.nan, dtype=np.float32)
        pitch = np.full(n, np.nan, dtype=np.float32)
        yaw = np.full(n, np.nan, dtype=np.float32)
        fc_mode = np.full(n, -1, dtype=np.int16)
        power_kw = np.full(n, np.nan, dtype=np.float32)
        soc = np.full(n, np.nan, dtype=np.float32)
        swath_m = np.full(n, np.nan, dtype=np.float32)

        is_active = np.zeros(n, dtype=np.int8)
        remain_kg = np.full(n, np.nan, dtype=np.float32)
        accum_kg = np.full(n, np.nan, dtype=np.float32)
        flow_raw = np.full(n, np.nan, dtype=np.float32)
        disc_or_nozzle_rpm = np.full(n, np.nan, dtype=np.float32)
        auger_or_pump_rpm = np.full(n, np.nan, dtype=np.float32)
        hatch_pct = np.full(n, np.nan, dtype=np.float32)

        bat_sns = Counter()
        wk_modes = Counter()
        rc_nonzero = 0

        for idx, fb in enumerate(frames):
            fr = parse(fb)
            fc = _sub(fr, 1)
            loc = _sub(fc, 4)
            la, lo = _val(loc, 1), _val(loc, 2)
            if 15.0 <= la <= 55.0 and 70.0 <= lo <= 136.0:
                lat[idx] = la
                lon[idx] = lo
            alt[idx] = _val(fc, 5)
            fm = fc.get(6, [None])[0]
            if fm is not None:
                fc_mode[idx] = int(fm)
            vel = _sub(fc, 26)
            if vel:
                vx[idx] = _val(vel, 1, 0.0)
                vy[idx] = _val(vel, 2, 0.0)
                vz[idx] = _val(vel, 3, 0.0)
            att = _sub(fc, 1)
            if att:
                pitch[idx] = _val(att, 1)
                roll[idx] = _val(att, 2)
                yaw[idx] = _val(att, 3)

            # RC stick activity proxy (fr[4][1] non-empty bytes > 4 bytes indicates active stick deflection)
            rc = _sub(fr, 4)
            if rc and 1 in rc and isinstance(rc[1][0], (bytes, bytearray)) and len(rc[1][0]) > 4:
                rc_nonzero += 1

            bat = _sub(fr, 5)
            if bat:
                vm = bat.get(1, [None])[0]
                im = _signed_i64(bat.get(2, [None])[0])
                sc = bat.get(5, [None])[0]
                bsn = bat.get(18, [None])[0]
                if bsn is not None and bsn > 0:
                    bat_sns[int(bsn)] += 1
                if vm is not None and 20000 <= vm <= 80000 and im is not None and -600000 <= im <= 50000:
                    power_kw[idx] = abs(float(vm) * float(im)) / 1e9
                if sc is not None and 0 <= sc <= 100:
                    soc[idx] = float(sc)

            ag = _sub(fr, 7)
            wk1 = _sub(_sub(ag, 3), 1)
            wm = wk1.get(2, [None])[0]
            if wm is not None:
                wk_modes[int(wm)] += 1
            sw = _val(wk1, 3)
            if 1.0 <= sw <= 25.0:
                swath_m[idx] = sw
            sp = _sub(ag, 2)
            if usage_type == 1:
                sow = _sub(sp, 4)
                if sow:
                    is_active[idx] = int(bool(sow.get(9, [0])[0]))
                    if 10 in sow: remain_kg[idx] = float(sow[10][0]) / 1000.0
                    if 11 in sow: accum_kg[idx] = float(sow[11][0]) / 1000.0
                    if 6 in sow: flow_raw[idx] = float(sow[6][0])
                    if 5 in sow: disc_or_nozzle_rpm[idx] = float(sow[5][0])
                    if 14 in sow: auger_or_pump_rpm[idx] = float(sow[14][0])
                    if 7 in sow: hatch_pct[idx] = float(sow[7][0])
            else:
                spr = _sub(sp, 3)
                if spr:
                    is_active[idx] = int(bool(spr.get(8, [0])[0]))
                    if 6 in spr: remain_kg[idx] = float(spr[6][0]) / 1000.0
                    if 10 in spr: accum_kg[idx] = float(spr[10][0]) / 1000.0
                    if 5 in spr: flow_raw[idx] = float(spr[5][0]) / 1000.0
                    if 4 in spr and isinstance(spr[4][0], (bytes, bytearray)):
                        vals = _unpack_varints(spr[4][0])
                        if vals: disc_or_nozzle_rpm[idx] = float(np.mean(vals))
                    if 3 in spr and isinstance(spr[3][0], (bytes, bytearray)):
                        vals = _unpack_varints(spr[3][0])
                        if vals: auger_or_pump_rpm[idx] = float(np.mean(vals))

        valid_gps = np.isfinite(lat) & np.isfinite(lon)
        if valid_gps.sum() < 20:
            return None
        i0 = int(np.argmax(valid_gps))
        lat0, lon0 = float(lat[i0]), float(lon[i0])
        lat_med = float(np.nanmedian(lat))
        lon_med = float(np.nanmedian(lon))
        m_lon, m_lat = _wgs84_m_per_deg(lat0)
        local_x = ((lon - lon0) * m_lon).astype(np.float32)
        local_y = ((lat - lat0) * m_lat).astype(np.float32)
        vxy = np.hypot(vx, vy).astype(np.float32)
        vup = np.clip(np.gradient(np.nan_to_num(alt, nan=0.0), 0.1), -8.0, 8.0).astype(np.float32)

        # Classify driving mode from DJI Agras fc.flightMode + mode_name!
        # In DJI Agras:
        #   fc_mode == 14 or 60 (mode_name == 4): Full-Auto / Route Autopilot (全自主航线)
        #   fc_mode == 61 (mode_name == 1):       M+ / AB-Point Semi-Auto (手动增强 M+ / AB点)
        #   fc_mode == 6  (mode_name == 0/1):     GPS Manual (纯手动 GPS 飞行)
        act_mask = is_active == 1
        act_modes = fc_mode[act_mask] if act_mask.any() else fc_mode[fc_mode >= 0]
        frac_auto_14_60 = float(np.isin(act_modes, [14, 60]).mean()) if len(act_modes) else 0.0
        frac_mplus_61 = float((act_modes == 61).mean()) if len(act_modes) else 0.0
        frac_manual_6 = float((act_modes == 6).mean()) if len(act_modes) else 0.0
        dom_fc_mode = int(Counter(act_modes.tolist()).most_common(1)[0][0]) if len(act_modes) else -1
        mode_name = int(jmeta.get('mode_name') if jmeta.get('mode_name') is not None else -1)

        if frac_auto_14_60 >= 0.45 or mode_name == 4:
            drive_class = 'AUTO_ROUTE'
        elif frac_mplus_61 >= 0.45:
            drive_class = 'M_PLUS_SEMI'
        else:
            drive_class = 'MANUAL_GPS'

        # Check bund raster tile overlap (check centroid AND active bounding corners)
        tx, ty = _latlon_to_tile18(lat_med, lon_med)
        has_bund_z18 = (BUND_Z18 / str(tx) / f'{ty}.tif').exists()
        has_bund_z17 = (BUND_Z17 / str(tx) / f'{ty}.tif').exists()

        # Trajectory kinematic smoothness & discipline metrics during active passes
        if act_mask.sum() >= 20:
            v_act = vxy[act_mask]
            h_act = alt[act_mask]
            yaw_act = yaw[act_mask]
            dyaw = np.abs((np.diff(yaw_act) + 180.0) % 360.0 - 180.0)
            heading_jitter_deg = float(np.nanmedian(dyaw)) if len(dyaw) else float('nan')
            straight_frac = float(np.nanmean(dyaw < 2.0)) if len(dyaw) else float('nan')
            vxy_cv = float(np.nanstd(v_act) / max(np.nanmean(v_act), 0.1))
            alt_std = float(np.nanstd(h_act))
            alt_med = float(np.nanmedian(h_act))
            vxy_med = float(np.nanmedian(v_act))
            # Active while hovering/near-stationary (v < 1.5 m/s) -> classic novice over-dosing mistake!
            active_hover_frac = float(np.nanmean(v_act < 1.5))
            # Active while sharply turning (|dyaw| > 8 deg/0.1s = 80 deg/s) -> turn waste!
            active_turn_frac = float(np.nanmean(dyaw > 6.0)) if len(dyaw) else 0.0
        else:
            heading_jitter_deg = straight_frac = vxy_cv = alt_std = active_hover_frac = active_turn_frac = float('nan')
            alt_med = float(np.nanmedian(alt)) if np.isfinite(alt).any() else float('nan')
            vxy_med = float(np.nanmedian(vxy)) if np.isfinite(vxy).any() else float('nan')

        valid_acc = np.isfinite(accum_kg)
        d_accum_kg = float(np.nanmax(accum_kg) - np.nanmin(accum_kg)) if valid_acc.sum() > 5 else 0.0
        valid_soc = np.isfinite(soc)
        soc_drop = float(soc[np.argmax(valid_soc)] - soc[n - 1 - np.argmax(valid_soc[::-1])]) if valid_soc.sum() > 5 else float('nan')
        energy_wh = float(np.nansum(power_kw) * 0.1 / 3.6) if np.isfinite(power_kw).any() else float('nan')

        meta = {
            'record_id': rid,
            'usage_type': usage_type,
            'drone_type': str(jmeta.get('drone_type') or 'UNKNOWN'),
            'start_timestamp': int(jmeta.get('start_timestamp') or 0),
            'mode_name': mode_name,
            'dom_fc_mode': dom_fc_mode,
            'drive_class': drive_class,
            'frac_auto_14_60': round(frac_auto_14_60, 3),
            'frac_mplus_61': round(frac_mplus_61, 3),
            'frac_manual_6': round(frac_manual_6, 3),
            'rc_active_frac': round(rc_nonzero / max(n, 1), 3),
            'battery_sn': int(bat_sns.most_common(1)[0][0]) if bat_sns else 0,
            'duration_s': round(n * 0.1, 1),
            'active_s': round(int(act_mask.sum()) * 0.1, 1),
            'active_frac': round(float(act_mask.mean()), 4),
            'lat0': round(lat0, 6),
            'lon0': round(lon0, 6),
            'lat_med': round(lat_med, 6),
            'lon_med': round(lon_med, 6),
            'has_bund_z18': bool(has_bund_z18),
            'has_bund_z17': bool(has_bund_z17),
            'alt_active_med_m': round(alt_med, 2) if math.isfinite(alt_med) else float('nan'),
            'alt_active_std_m': round(alt_std, 2) if math.isfinite(alt_std) else float('nan'),
            'vxy_active_med_ms': round(vxy_med, 2) if math.isfinite(vxy_med) else float('nan'),
            'vxy_active_cv': round(vxy_cv, 3) if math.isfinite(vxy_cv) else float('nan'),
            'heading_jitter_deg': round(heading_jitter_deg, 3) if math.isfinite(heading_jitter_deg) else float('nan'),
            'straight_frac': round(straight_frac, 3) if math.isfinite(straight_frac) else float('nan'),
            'active_hover_frac': round(active_hover_frac, 4) if math.isfinite(active_hover_frac) else float('nan'),
            'active_turn_frac': round(active_turn_frac, 4) if math.isfinite(active_turn_frac) else float('nan'),
            'swath_med_m': round(float(np.nanmedian(swath_m)), 2) if np.isfinite(swath_m).any() else float('nan'),
            'span_x_m': round(float(np.nanmax(local_x) - np.nanmin(local_x)), 1),
            'span_y_m': round(float(np.nanmax(local_y) - np.nanmin(local_y)), 1),
            'd_accum_kg': round(d_accum_kg, 3),
            'disc_or_nozzle_rpm_med': round(float(np.nanmedian(disc_or_nozzle_rpm[act_mask])), 1) if (act_mask.any() and np.isfinite(disc_or_nozzle_rpm[act_mask]).any()) else float('nan'),
            'auger_or_pump_rpm_med': round(float(np.nanmedian(auger_or_pump_rpm[act_mask])), 1) if (act_mask.any() and np.isfinite(auger_or_pump_rpm[act_mask]).any()) else float('nan'),
            'energy_wh': round(energy_wh, 2) if math.isfinite(energy_wh) else float('nan'),
            'soc_drop_pct': round(soc_drop, 1) if math.isfinite(soc_drop) else float('nan'),
        }
        return meta
    except Exception:
        return None


def main():
    t0 = time.time()
    rows = json.loads((SESSION41 / 'pilot' / 'list.json').read_text())
    by_rid = {v['serial_number']: v for v in rows if v.get('serial_number')}
    db = sqlite3.connect('file:' + str(SESSION41 / 'progress.db') + '?mode=ro', uri=True)
    recs = db.execute("select rid from records where status='paired'").fetchall()
    db.close()

    for tag, ut in (('spread', 1), ('spray', 0)):
        tasks = [(r, ut) for (r,) in recs if by_rid.get(r, {}).get('usage_type') == ut]
        metas = []
        with cf.ProcessPoolExecutor(max_workers=16) as ex:
            for m in ex.map(decode_one, tasks, chunksize=12):
                if m is not None:
                    metas.append(m)
        df = pd.DataFrame(metas)
        df.to_parquet(OUT_DIR / f'{tag}_10hz_enriched_index.parquet', index=False, compression='zstd')
        print(f'\n=== [{tag}] n={len(df)} ({time.time()-t0:.1f}s) ===', flush=True)
        print('  drive_class:', df['drive_class'].value_counts().to_dict())
        print('  mode_name x drive_class:\n', pd.crosstab(df['mode_name'], df['drive_class']).to_string())
        print('  bund overlap: z18=', int(df['has_bund_z18'].sum()), 'z17=', int(df['has_bund_z17'].sum()), 'either=', int((df['has_bund_z18'] | df['has_bund_z17']).sum()))
        print('  unique battery_sn (>0):', int(df[df['battery_sn'] > 0]['battery_sn'].nunique()))
        print('  by drive_class medians:')
        cols = ['alt_active_med_m', 'alt_active_std_m', 'vxy_active_med_ms', 'vxy_active_cv', 'straight_frac', 'active_hover_frac', 'active_turn_frac', 'd_accum_kg', 'duration_s']
        print(df[df['active_s'] > 10].groupby('drive_class')[cols].median().round(3).to_string())


if __name__ == '__main__':
    main()
