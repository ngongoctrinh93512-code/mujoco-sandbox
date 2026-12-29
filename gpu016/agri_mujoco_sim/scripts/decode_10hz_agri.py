"""Decode all verified 10 Hz spreading (usage_type=1) and spraying (usage_type=0) flights
from /data/zh_dji_session41/pilot/details/ (strictly read-only) into compact Parquet + calibration summary.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SESSION41 = Path('/data/zh_dji_session41')
DETAILS = SESSION41 / 'pilot' / 'details'
OUT_DIR = Path('/data/agri_mujoco_sim/data_10hz')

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


def _wgs84_m_per_deg(lat_deg: float) -> Tuple[float, float]:
    rad = math.radians(lat_deg)
    s, c = math.sin(rad), math.cos(rad)
    w = math.sqrt(1.0 - WGS84_E2 * s * s)
    n_rad = WGS84_A / w
    m_rad = WGS84_A * (1.0 - WGS84_E2) / (w * w * w)
    d2r = math.pi / 180.0
    return (n_rad * c * d2r, m_rad * d2r)


def decode_one(task: Tuple[str, int, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    rid, usage_type, list_meta = task
    std_p = DETAILS / f'{rid}.std'
    json_p = DETAILS / f'{rid}.json'
    chk_p = DETAILS / f'{rid}.check'
    if not (std_p.exists() and json_p.exists()):
        return None
    try:
        jmeta = json.loads(json_p.read_text())
        chk = json.loads(chk_p.read_text()) if chk_p.exists() else {}
        std_msg = parse(std_p.read_bytes())
        frames = std_msg.get(1, [])
        n = len(frames)
        if n < 30:
            return None

        t_s = np.arange(n, dtype=np.float32) * 0.1
        lat = np.full(n, np.nan, dtype=np.float64)
        lon = np.full(n, np.nan, dtype=np.float64)
        alt = np.full(n, np.nan, dtype=np.float32)
        takeoff_alt = np.full(n, np.nan, dtype=np.float32)
        vx = np.full(n, np.nan, dtype=np.float32)
        vy = np.full(n, np.nan, dtype=np.float32)
        vz = np.full(n, np.nan, dtype=np.float32)
        roll = np.full(n, np.nan, dtype=np.float32)
        pitch = np.full(n, np.nan, dtype=np.float32)
        yaw = np.full(n, np.nan, dtype=np.float32)
        v_mv = np.full(n, np.nan, dtype=np.float32)
        i_ma = np.full(n, np.nan, dtype=np.float32)
        power_kw = np.full(n, np.nan, dtype=np.float32)
        soc = np.full(n, np.nan, dtype=np.float32)
        bat_temp = np.full(n, np.nan, dtype=np.float32)
        swath_m = np.full(n, np.nan, dtype=np.float32)

        # Actuator / payload fields
        is_active = np.zeros(n, dtype=np.int8)
        remain_kg = np.full(n, np.nan, dtype=np.float32)
        accum_kg = np.full(n, np.nan, dtype=np.float32)
        flow_raw = np.full(n, np.nan, dtype=np.float32)
        disc_or_nozzle_rpm = np.full(n, np.nan, dtype=np.float32)
        auger_or_pump_rpm = np.full(n, np.nan, dtype=np.float32)
        hatch_pct = np.full(n, np.nan, dtype=np.float32)

        for idx, fb in enumerate(frames):
            fr = parse(fb)
            fc = _sub(fr, 1)
            loc = _sub(fc, 4)
            la = _val(loc, 1)
            lo = _val(loc, 2)
            if 15.0 <= la <= 55.0 and 70.0 <= lo <= 136.0:
                lat[idx] = la
                lon[idx] = lo
            alt[idx] = _val(fc, 5)
            takeoff_alt[idx] = _val(fc, 3)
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

            bat = _sub(fr, 5)
            if bat:
                vm = bat.get(1, [None])[0]
                im = _signed_i64(bat.get(2, [None])[0])
                sc = bat.get(5, [None])[0]
                tp = bat.get(3, [None])[0]
                if vm is not None and 20000 <= vm <= 80000:
                    v_mv[idx] = float(vm)
                if im is not None and -600000 <= im <= 50000:
                    i_ma[idx] = float(im)
                if not math.isnan(v_mv[idx]) and not math.isnan(i_ma[idx]):
                    power_kw[idx] = abs(v_mv[idx] * i_ma[idx]) / 1e9
                if sc is not None and 0 <= sc <= 100:
                    soc[idx] = float(sc)
                if tp is not None and -20.0 <= float(tp) <= 95.0:
                    bat_temp[idx] = float(tp)

            ag = _sub(fr, 7)
            wk1 = _sub(_sub(ag, 3), 1)
            sw = _val(wk1, 3)
            if 1.0 <= sw <= 25.0:
                swath_m[idx] = sw
            sp = _sub(ag, 2)
            if usage_type == 1:
                sow = _sub(sp, 4)
                if sow:
                    is_active[idx] = int(bool(sow.get(9, [0])[0]))
                    if 10 in sow:
                        remain_kg[idx] = float(sow[10][0]) / 1000.0
                    if 11 in sow:
                        accum_kg[idx] = float(sow[11][0]) / 1000.0
                    if 6 in sow:
                        flow_raw[idx] = float(sow[6][0])
                    if 5 in sow:
                        disc_or_nozzle_rpm[idx] = float(sow[5][0])
                    if 14 in sow:
                        auger_or_pump_rpm[idx] = float(sow[14][0])
                    if 7 in sow:
                        hatch_pct[idx] = float(sow[7][0])
            else:
                spr = _sub(sp, 3)
                if spr:
                    is_active[idx] = int(bool(spr.get(8, [0])[0]))
                    if 6 in spr:
                        remain_kg[idx] = float(spr[6][0]) / 1000.0
                    if 10 in spr:
                        accum_kg[idx] = float(spr[10][0]) / 1000.0
                    if 5 in spr:
                        # mL/min -> L/min
                        flow_raw[idx] = float(spr[5][0]) / 1000.0
                    if 4 in spr and isinstance(spr[4][0], (bytes, bytearray)):
                        vals = _unpack_varints(spr[4][0])
                        if vals:
                            disc_or_nozzle_rpm[idx] = float(np.mean(vals))
                    if 3 in spr and isinstance(spr[3][0], (bytes, bytearray)):
                        vals = _unpack_varints(spr[3][0])
                        if vals:
                            auger_or_pump_rpm[idx] = float(np.mean(vals))

        valid_gps = np.isfinite(lat) & np.isfinite(lon)
        if valid_gps.sum() < 20:
            return None
        i0 = int(np.argmax(valid_gps))
        lat0, lon0 = float(lat[i0]), float(lon[i0])
        m_lon, m_lat = _wgs84_m_per_deg(lat0)
        local_x = ((lon - lon0) * m_lon).astype(np.float32)
        local_y = ((lat - lat0) * m_lat).astype(np.float32)
        vxy = np.hypot(vx, vy).astype(np.float32)
        # Note DJI velocity convention: vz in std is typically down (+down or +up); check sign against d(alt)/dt
        dalt = np.gradient(np.nan_to_num(alt, nan=0.0), 0.1)
        corr_vz = np.corrcoef(dalt, np.nan_to_num(vz, nan=0.0))[0, 1] if np.std(vz) > 1e-4 else 0.0
        vup = (vz if corr_vz >= 0 else -vz).astype(np.float32)

        # Compute actual discharge rate from accum_kg derivative (smoothed 1s)
        valid_acc = np.isfinite(accum_kg)
        d_accum_kg = float(np.nanmax(accum_kg) - np.nanmin(accum_kg)) if valid_acc.sum() > 5 else 0.0
        valid_rem = np.isfinite(remain_kg)
        rem_start = float(remain_kg[np.argmax(valid_rem)]) if valid_rem.any() else float('nan')
        rem_end = float(remain_kg[n - 1 - np.argmax(valid_rem[::-1])]) if valid_rem.any() else float('nan')
        d_rem_kg = (rem_start - rem_end) if (math.isfinite(rem_start) and math.isfinite(rem_end)) else 0.0

        valid_soc = np.isfinite(soc)
        soc_start = float(soc[np.argmax(valid_soc)]) if valid_soc.any() else float('nan')
        soc_end = float(soc[n - 1 - np.argmax(valid_soc[::-1])]) if valid_soc.any() else float('nan')
        valid_p = np.isfinite(power_kw)
        energy_wh = float(np.nansum(power_kw) * 0.1 / 3.6) if valid_p.any() else float('nan')

        act_mask = is_active == 1
        meta = {
            'record_id': rid,
            'usage_type': usage_type,
            'drone_type': str(jmeta.get('drone_type') or 'UNKNOWN'),
            'start_timestamp': int(jmeta.get('start_timestamp') or 0),
            'duration_s': round(n * 0.1, 1),
            'n_frames': n,
            'active_s': round(int(act_mask.sum()) * 0.1, 1),
            'active_frac': round(float(act_mask.mean()), 4),
            'lat0': round(lat0, 6),
            'lon0': round(lon0, 6),
            'takeoff_alt_m': round(float(np.nanmedian(takeoff_alt)), 2) if np.isfinite(takeoff_alt).any() else float('nan'),
            'alt_active_med_m': round(float(np.nanmedian(alt[act_mask])), 2) if act_mask.any() else round(float(np.nanmedian(alt)), 2),
            'vxy_active_med_ms': round(float(np.nanmedian(vxy[act_mask])), 2) if act_mask.any() else round(float(np.nanmedian(vxy)), 2),
            'vxy_p95_ms': round(float(np.nanpercentile(vxy[np.isfinite(vxy)], 95)), 2) if np.isfinite(vxy).any() else float('nan'),
            'swath_med_m': round(float(np.nanmedian(swath_m)), 2) if np.isfinite(swath_m).any() else float('nan'),
            'span_x_m': round(float(np.nanmax(local_x) - np.nanmin(local_x)), 1),
            'span_y_m': round(float(np.nanmax(local_y) - np.nanmin(local_y)), 1),
            'remain_start_kg': round(rem_start, 3) if math.isfinite(rem_start) else float('nan'),
            'remain_end_kg': round(rem_end, 3) if math.isfinite(rem_end) else float('nan'),
            'd_remain_kg': round(d_rem_kg, 3),
            'd_accum_kg': round(d_accum_kg, 3),
            'disc_or_nozzle_rpm_med': round(float(np.nanmedian(disc_or_nozzle_rpm[act_mask])), 1) if (act_mask.any() and np.isfinite(disc_or_nozzle_rpm[act_mask]).any()) else float('nan'),
            'auger_or_pump_rpm_med': round(float(np.nanmedian(auger_or_pump_rpm[act_mask])), 1) if (act_mask.any() and np.isfinite(auger_or_pump_rpm[act_mask]).any()) else float('nan'),
            'hatch_pct_med': round(float(np.nanmedian(hatch_pct[act_mask])), 1) if (act_mask.any() and np.isfinite(hatch_pct[act_mask]).any()) else float('nan'),
            'flow_raw_med': round(float(np.nanmedian(flow_raw[act_mask])), 2) if (act_mask.any() and np.isfinite(flow_raw[act_mask]).any()) else float('nan'),
            'power_med_kw': round(float(np.nanmedian(power_kw)), 2) if valid_p.any() else float('nan'),
            'energy_wh': round(energy_wh, 2) if math.isfinite(energy_wh) else float('nan'),
            'soc_start_pct': round(soc_start, 1) if math.isfinite(soc_start) else float('nan'),
            'soc_end_pct': round(soc_end, 1) if math.isfinite(soc_end) else float('nan'),
            'soc_drop_pct': round(soc_start - soc_end, 1) if (math.isfinite(soc_start) and math.isfinite(soc_end)) else float('nan'),
            'vz_corr_sign': round(float(corr_vz), 3),
        }

        df = pd.DataFrame({
            'record_id': rid,
            't_s': t_s,
            'lat_deg': lat.astype(np.float64),
            'lon_deg': lon.astype(np.float64),
            'local_x_m': local_x,
            'local_y_m': local_y,
            'alt_m': alt,
            'vx_ms': vx,
            'vy_ms': vy,
            'vup_ms': vup,
            'vxy_ms': vxy,
            'roll_deg': roll,
            'pitch_deg': pitch,
            'yaw_deg': yaw,
            'power_kw': power_kw,
            'soc_pct': soc,
            'is_active': is_active,
            'remain_kg': remain_kg,
            'accum_kg': accum_kg,
            'flow_raw': flow_raw,
            'disc_or_nozzle_rpm': disc_or_nozzle_rpm,
            'auger_or_pump_rpm': auger_or_pump_rpm,
            'hatch_pct': hatch_pct,
            'swath_m': swath_m,
        })
        return {'meta': meta, 'df': df}
    except Exception:
        return None


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = json.loads((SESSION41 / 'pilot' / 'list.json').read_text())
    by_rid = {v['serial_number']: v for v in rows if v.get('serial_number')}
    db = sqlite3.connect('file:' + str(SESSION41 / 'progress.db') + '?mode=ro', uri=True)
    recs = db.execute("select rid from records where status='paired'").fetchall()
    db.close()

    spread_tasks = [(r, 1, by_rid[r]) for (r,) in recs if by_rid.get(r, {}).get('usage_type') == 1]
    spray_tasks = [(r, 0, by_rid[r]) for (r,) in recs if by_rid.get(r, {}).get('usage_type') == 0]
    print(f'Queued: spread={len(spread_tasks)}, spray={len(spray_tasks)}', flush=True)

    for tag, tasks in [('spread', spread_tasks), ('spray', spray_tasks)]:
        metas, dfs = [], []
        with cf.ProcessPoolExecutor(max_workers=16) as ex:
            for res in ex.map(decode_one, tasks, chunksize=8):
                if res is not None:
                    metas.append(res['meta'])
                    dfs.append(res['df'])
        meta_df = pd.DataFrame(metas)
        meta_df.to_parquet(OUT_DIR / f'{tag}_10hz_index.parquet', index=False, compression='zstd')
        full_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
        full_df.to_parquet(OUT_DIR / f'{tag}_10hz_trajectories.parquet', index=False, compression='zstd')
        summary = {
            'tag': tag,
            'n_flights': len(meta_df),
            'n_rows': len(full_df),
            'drone_types': meta_df['drone_type'].value_counts().to_dict() if len(meta_df) else {},
            'n_with_active': int((meta_df['active_s'] > 5.0).sum()) if len(meta_df) else 0,
            'n_with_mass_change': int((meta_df['d_accum_kg'] > 1.0).sum()) if len(meta_df) else 0,
            'n_with_battery': int((meta_df['soc_drop_pct'] > 2.0).sum()) if len(meta_df) else 0,
            'elapsed_s': round(time.time() - t0, 2),
        }
        (OUT_DIR / f'{tag}_10hz_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f'[{tag}] {json.dumps(summary, ensure_ascii=False)}', flush=True)


if __name__ == '__main__':
    main()
