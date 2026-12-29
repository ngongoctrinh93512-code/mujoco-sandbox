"""Deep behavioral + Agri-MuJoCo 500Hz real-bund comparison:
Yu Xiaowei (01000000000) vs Luo Chunmu (01000000001) vs 187/135 Ordinary Pilots.
"""
from __future__ import annotations

import concurrent.futures as cf
import glob
import json
import math
import os
import re
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, '/data/agri_mujoco_sim')
from core.real_bund_loader import find_bund_tile, latlon_to_tile18, wgs84_m_per_deg
from scripts.evaluate_multipilot_skill_gap import (
    _load_pilot_parcel_poly,
    _parse_kml_coords,
    _simulate_kml_flight_on_real_bunds,
)

CST = timezone(timedelta(hours=8))
OUT_JSON = Path('/data/agri_mujoco_sim/outputs/yuxiaowei_luochunmu_deep_analysis.json')


def read_xlsx_rows(path: str) -> List[Dict[str, str]]:
    ns = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    with zipfile.ZipFile(path) as z:
        ss = []
        if 'xl/sharedStrings.xml' in z.namelist():
            root = ET.fromstring(z.read('xl/sharedStrings.xml'))
            for si in root.iter(ns + 'si'):
                ss.append(''.join(t.text or '' for t in si.iter(ns + 't')))
        sheet = [n for n in sorted(z.namelist()) if n.startswith('xl/worksheets/sheet') and n.endswith('.xml')][0]
        root = ET.fromstring(z.read(sheet))
        headers: Dict[str, str] = {}
        rows: List[Dict[str, str]] = []
        for r_idx, row in enumerate(root.iter(ns + 'row')):
            vals: Dict[str, str] = {}
            for c in row.iter(ns + 'c'):
                ref = c.attrib.get('r', '')
                col = ''.join(ch for ch in ref if ch.isalpha())
                t = c.attrib.get('t')
                v = c.find(ns + 'v')
                is_el = c.find(ns + 'is')
                if t == 's' and v is not None:
                    val = ss[int(v.text)]
                elif is_el is not None:
                    val = ''.join(x.text or '' for x in is_el.iter(ns + 't'))
                elif v is not None and v.text is not None:
                    val = v.text
                else:
                    val = ''
                vals[col] = val.strip()
            if r_idx == 0:
                headers = vals
            else:
                rec = {headers.get(k, k): v for k, v in vals.items() if k in headers}
                rows.append(rec)
    return rows


def parse_float(v: Any) -> Optional[float]:
    if v is None or v == '':
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def parse_dur_s(s: str) -> Optional[float]:
    if not s:
        return None
    parts = s.strip().split(':')
    try:
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        return float(s)
    except Exception:
        return None


def parse_start_dt(s: str) -> Optional[datetime]:
    if not s:
        return None
    m = re.match(r'(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})', s.strip())
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S')
    except Exception:
        return None


def norm_task(s: str) -> str:
    if not s:
        return 'other'
    if '播撒' in s or '撒' in s:
        return 'spread'
    if '喷洒' in s or '喷' in s:
        return 'spray'
    if '吊运' in s or '运输' in s or '运' in s:
        return 'lift'
    return 'other'


def summarize_excel_records(rows: List[Dict[str, str]], kml_meta_by_sn: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    by_year = Counter()
    by_task = Counter()
    by_opmode = Counter()
    by_opmode_task = {'spray': Counter(), 'spread': Counter()}
    by_town = Counter()
    by_drone = Counter()
    by_flyer = Counter()
    days_set = set()
    day_drones: Dict[str, set] = defaultdict(set)
    hours = Counter()
    hours_by_task = {'spray': Counter(), 'spread': Counter()}
    year_task: Dict[str, Counter] = defaultdict(Counter)
    year_height: Dict[str, List[float]] = defaultdict(list)

    stats = {
        'spray': defaultdict(list),
        'spread': defaultdict(list),
    }
    dts = []

    for r in rows:
        sn = r.get('飞行记录编号', '')
        dt = parse_start_dt(r.get('飞行时间', ''))
        if dt:
            dts.append(dt)
            yr = str(dt.year)
            by_year[yr] += 1
            day_str = dt.strftime('%Y-%m-%d')
            days_set.add(day_str)
            hours[dt.hour] += 1
        else:
            yr = ''
            day_str = ''

        task = norm_task(r.get('作业方式', ''))
        by_task[task] += 1
        if yr:
            year_task[yr][task] += 1

        loc = r.get('作业地点', '')
        if loc:
            by_town[loc[:16]] += 1

        drone = r.get('机身码') or r.get('植保机') or r.get('植保机名称') or r.get('植保机名') or ''
        if drone:
            by_drone[drone] += 1
            if day_str:
                day_drones[day_str].add(drone)

        flyer = r.get('飞手名称', '')
        if flyer:
            by_flyer[flyer] += 1

        area = parse_float(r.get('作业面积'))
        amt = parse_float(r.get('总量(升/公斤)'))
        dur = parse_dur_s(r.get('飞行时长（分:秒）', ''))
        spd = parse_float(r.get('速度'))
        hgt = parse_float(r.get('高度'))
        sw = parse_float(r.get('行距'))

        km = kml_meta_by_sn.get(sn) if (kml_meta_by_sn and sn) else None
        opmode = ''
        if km:
            opmode = km.get('op_type', '') or ''
            if hgt is None and km.get('height_m') is not None:
                hgt = km['height_m']
            if spd is None and km.get('speed_ms') is not None:
                spd = km['speed_ms']
            if sw is None and km.get('swath_m') is not None:
                sw = km['swath_m']
            if dur is None and km.get('dur_s') is not None:
                dur = km['dur_s']

        if opmode:
            by_opmode[opmode] += 1
            if task in ('spray', 'spread'):
                by_opmode_task[task][opmode] += 1

        if task in ('spray', 'spread'):
            if dt:
                hours_by_task[task][dt.hour] += 1
            if area is not None and area > 0.05:
                stats[task]['area_mu'].append(area)
            if amt is not None and amt > 0.1:
                stats[task]['amt_kg'].append(amt)
            if area is not None and amt is not None and area > 0.2 and amt > 0.5:
                dose = amt / area
                if (task == 'spray' and 0.2 <= dose <= 15.0) or (task == 'spread' and 1.0 <= dose <= 120.0):
                    stats[task]['dose_per_mu'].append(dose)
            if dur is not None and 10 <= dur <= 3600:
                stats[task]['dur_s'].append(dur)
                if area is not None and area > 0.2:
                    eff_mu_hr = area / (dur / 3600.0)
                    if 1.0 <= eff_mu_hr <= 500.0:
                        stats[task]['mu_per_hr'].append(eff_mu_hr)
            if hgt is not None and 0.5 <= hgt <= 30.0:
                stats[task]['height_m'].append(hgt)
                if yr:
                    year_height[f'{yr}_{task}'].append(hgt)
            if spd is not None and 0.5 <= spd <= 18.0:
                stats[task]['speed_ms'].append(spd)
            if sw is not None and 1.5 <= sw <= 15.0:
                stats[task]['swath_m'].append(sw)
            if km and km.get('track_speed_ms') is not None and 0.5 <= km['track_speed_ms'] <= 18.0:
                stats[task]['track_speed_ms'].append(km['track_speed_ms'])

    def arr_stats(vals: List[float]) -> Dict[str, Any]:
        if not vals:
            return {'n': 0}
        a = np.array(vals, dtype=float)
        return {
            'n': int(len(a)),
            'mean': round(float(np.mean(a)), 2),
            'median': round(float(np.median(a)), 2),
            'p25': round(float(np.percentile(a, 25)), 2),
            'p75': round(float(np.percentile(a, 75)), 2),
            'p90': round(float(np.percentile(a, 90)), 2),
        }

    tot_h = max(sum(hours.values()), 1)
    early_morning = sum(hours[h] for h in range(4, 8)) / tot_h
    midday_hot = sum(hours[h] for h in range(11, 15)) / tot_h
    evening = sum(hours[h] for h in range(16, 19)) / tot_h
    night = sum(hours[h] for h in list(range(19, 24)) + list(range(0, 4))) / tot_h

    multi_drone_days = sum(1 for s in day_drones.values() if len(s) >= 2)

    out_tasks = {}
    for tk in ('spray', 'spread'):
        d = {k: arr_stats(v) for k, v in stats[tk].items()}
        h_arr = np.array(stats[tk]['height_m'], dtype=float) if stats[tk]['height_m'] else np.array([])
        if len(h_arr):
            d['height_gt_5m_pct'] = round(float(np.mean(h_arr > 5.0) * 100.0), 1)
            d['height_gt_8m_pct'] = round(float(np.mean(h_arr > 8.0) * 100.0), 1)
            d['height_le_3_5m_pct'] = round(float(np.mean(h_arr <= 3.5) * 100.0), 1)
        th = max(sum(hours_by_task[tk].values()), 1)
        d['time_of_day'] = {
            'early_04_08_pct': round(sum(hours_by_task[tk][h] for h in range(4, 8)) / th * 100, 1),
            'midday_11_15_pct': round(sum(hours_by_task[tk][h] for h in range(11, 15)) / th * 100, 1),
            'evening_16_19_pct': round(sum(hours_by_task[tk][h] for h in range(16, 19)) / th * 100, 1),
            'night_19_04_pct': round(sum(hours_by_task[tk][h] for h in list(range(19, 24)) + list(range(0, 4))) / th * 100, 1),
        }
        d['op_modes'] = dict(by_opmode_task[tk].most_common(10))
        out_tasks[tk] = d

    return {
        'total_records': len(rows),
        'date_min': min(dts).strftime('%Y-%m-%d') if dts else '',
        'date_max': max(dts).strftime('%Y-%m-%d') if dts else '',
        'active_days': len(days_set),
        'sorties_per_active_day': round(len(rows) / max(len(days_set), 1), 1),
        'n_drones': len(by_drone),
        'multi_drone_days': multi_drone_days,
        'multi_drone_day_pct': round(multi_drone_days / max(len(days_set), 1) * 100, 1),
        'top_drones': by_drone.most_common(8),
        'top_flyers': by_flyer.most_common(8),
        'top_towns': by_town.most_common(8),
        'by_year': dict(sorted(by_year.items())),
        'by_year_task': {y: dict(c) for y, c in sorted(year_task.items())},
        'by_year_height_mean': {k: round(float(np.mean(v)), 2) for k, v in sorted(year_height.items()) if len(v) >= 10},
        'by_task': dict(by_task),
        'by_opmode': dict(by_opmode.most_common(10)),
        'time_of_day_all': {
            'early_04_08_pct': round(early_morning * 100, 1),
            'midday_11_15_pct': round(midday_hot * 100, 1),
            'evening_16_19_pct': round(evening * 100, 1),
            'night_19_04_pct': round(night * 100, 1),
        },
        'tasks': out_tasks,
    }


def extract_kml_meta_from_zips(zip_paths: List[str], compute_track_speed: bool = True) -> Dict[str, Dict[str, Any]]:
    meta = {}
    for zp in zip_paths:
        with zipfile.ZipFile(zp) as zf:
            for nm in zf.namelist():
                if not nm.endswith('.kml'):
                    continue
                sn = None
                for part in Path(nm).stem.split('_'):
                    if part.startswith('R') and part[1:].isdigit():
                        sn = part
                        break
                if not sn:
                    continue
                try:
                    kv, pts = _parse_kml_coords(zf.read(nm))
                except Exception:
                    continue
                dur_ms = parse_float(kv.get('作业时间'))
                dur_s = dur_ms / 1000.0 if (dur_ms and dur_ms > 100) else dur_ms
                trk_spd = None
                if compute_track_speed and len(pts) >= 5 and dur_s and dur_s >= 15.0:
                    lat0 = float(np.median(pts[:, 1]))
                    m_lon, m_lat = wgs84_m_per_deg(lat0)
                    dx = np.diff(pts[:, 0]) * m_lon
                    dy = np.diff(pts[:, 1]) * m_lat
                    tlen = float(np.hypot(dx, dy).sum())
                    trk_spd = tlen / dur_s
                meta[sn] = {
                    'op_type': kv.get('操作类型', ''),
                    'height_m': parse_float(kv.get('相对作物高度')),
                    'speed_ms': parse_float(kv.get('飞行速度')),
                    'swath_m': parse_float(kv.get('作业行距')),
                    'area_mu': parse_float(kv.get('作业面积')),
                    'amt_raw': parse_float(kv.get('喷洒总量')),
                    'dur_s': dur_s,
                    'track_speed_ms': trk_spd,
                    'zip': zp,
                    'member': nm,
                }
    return meta


def compute_ordinary_pilots_population_baseline() -> Dict[str, Any]:
    """Compute exact full-population stats across ~185 OTHER pilots in dji_incremental_20261024."""
    pilot_dirs = sorted(glob.glob('/data/dji_incremental_20261024/outputs/*'))
    per_pilot = []
    for d in pilot_dirs:
        acct = os.path.basename(d)
        if acct in ('01000000000', '01000000001'):
            continue
        rp = os.path.join(d, 'incremental_records.json')
        if not os.path.exists(rp):
            continue
        try:
            recs = json.loads(open(rp).read())
        except Exception:
            continue
        if not isinstance(recs, list) or len(recs) < 30:
            continue

        n_tot = len(recs)
        n_sp = sum(1 for r in recs if r.get('usage_type') == 1)
        n_sr = sum(1 for r in recs if r.get('usage_type') == 0)
        n_lf = sum(1 for r in recs if r.get('usage_type') not in (0, 1))
        n_man_sr = sum(1 for r in recs if r.get('usage_type') == 0 and r.get('manual_mode'))
        n_man_sp = sum(1 for r in recs if r.get('usage_type') == 1 and r.get('manual_mode'))
        n_man = sum(1 for r in recs if r.get('manual_mode'))

        h_sr = [float(r['radar_height']) for r in recs if r.get('usage_type') == 0 and r.get('radar_height') and 0.5 <= float(r['radar_height']) <= 30.0]
        h_sp = [float(r['radar_height']) for r in recs if r.get('usage_type') == 1 and r.get('radar_height') and 0.5 <= float(r['radar_height']) <= 30.0]
        v_sr = [float(r['work_speed']) for r in recs if r.get('usage_type') == 0 and r.get('work_speed') and 0.5 <= float(r['work_speed']) <= 18.0]
        v_sp = [float(r['work_speed']) for r in recs if r.get('usage_type') == 1 and r.get('work_speed') and 0.5 <= float(r['work_speed']) <= 18.0]
        sw_sr = [float(r['spray_width']) for r in recs if r.get('usage_type') == 0 and r.get('spray_width') and 1.5 <= float(r['spray_width']) <= 15.0]
        sw_sp = [float(r['spray_width']) for r in recs if r.get('usage_type') == 1 and r.get('spray_width') and 1.5 <= float(r['spray_width']) <= 15.0]

        hrs_sr = []
        hrs_all = []
        days = set()
        drones = set()
        for r in recs:
            ts = r.get('start_timestamp')
            if ts:
                dt = datetime.fromtimestamp(float(ts), tz=CST)
                hrs_all.append(dt.hour)
                days.add(dt.strftime('%Y-%m-%d'))
                if r.get('usage_type') == 0:
                    hrs_sr.append(dt.hour)
            if r.get('nickname'):
                drones.add(str(r['nickname']))

        def frac_hr(hl, rng):
            return sum(1 for h in hl if h in rng) / max(len(hl), 1) * 100.0

        per_pilot.append({
            'acct_anon': acct[:3] + '****' + acct[-4:],
            'n_tot': n_tot,
            'active_days': len(days),
            'sorties_per_day': n_tot / max(len(days), 1),
            'n_drones_nick': len(drones),
            'spread_share_pct': n_sp / n_tot * 100.0,
            'spray_share_pct': n_sr / n_tot * 100.0,
            'lift_share_pct': n_lf / n_tot * 100.0,
            'manual_all_pct': n_man / n_tot * 100.0,
            'manual_spray_pct': n_man_sr / max(n_sr, 1) * 100.0 if n_sr >= 10 else np.nan,
            'manual_spread_pct': n_man_sp / max(n_sp, 1) * 100.0 if n_sp >= 10 else np.nan,
            'spray_height_mean': float(np.mean(h_sr)) if len(h_sr) >= 10 else np.nan,
            'spread_height_mean': float(np.mean(h_sp)) if len(h_sp) >= 10 else np.nan,
            'spray_height_gt5_pct': float(np.mean(np.array(h_sr) > 5.0) * 100.0) if len(h_sr) >= 10 else np.nan,
            'spread_height_gt5_pct': float(np.mean(np.array(h_sp) > 5.0) * 100.0) if len(h_sp) >= 10 else np.nan,
            'spray_speed_mean': float(np.mean(v_sr)) if len(v_sr) >= 10 else np.nan,
            'spread_speed_mean': float(np.mean(v_sp)) if len(v_sp) >= 10 else np.nan,
            'spray_swath_mean': float(np.mean(sw_sr)) if len(sw_sr) >= 10 else np.nan,
            'spread_swath_mean': float(np.mean(sw_sp)) if len(sw_sp) >= 10 else np.nan,
            'early_04_08_pct': frac_hr(hrs_all, range(4, 8)),
            'midday_11_15_pct': frac_hr(hrs_all, range(11, 15)),
            'night_19_04_pct': frac_hr(hrs_all, set(range(19, 24)) | set(range(0, 4))),
            'spray_midday_11_15_pct': frac_hr(hrs_sr, range(11, 15)) if len(hrs_sr) >= 10 else np.nan,
        })

    df = pd.DataFrame(per_pilot)
    out = {'n_ordinary_pilots': int(len(df)), 'metrics': {}}
    for col in df.columns:
        if col == 'acct_anon':
            continue
        s = df[col].dropna()
        if len(s):
            out['metrics'][col] = {
                'n': int(len(s)),
                'mean': round(float(s.mean()), 2),
                'median': round(float(s.median()), 2),
                'p25': round(float(s.quantile(0.25)), 2),
                'p75': round(float(s.quantile(0.75)), 2),
                'p90': round(float(s.quantile(0.90)), 2),
            }
    return out


def sim_worker(job: Tuple) -> Optional[Dict[str, Any]]:
    (pilot_name, task_type, sn, zp, member, h_m, v_ms, sw_m, amt_kg, area_mu, dur_s, op_type, pilot_dir_str, acct, plot_serial) = job
    try:
        with zipfile.ZipFile(zp) as zf:
            kv, pts = _parse_kml_coords(zf.read(member))
        if len(pts) < 15:
            return None
        lat0, lon0 = float(np.median(pts[:, 1])), float(np.median(pts[:, 0]))
        tx, ty = latlon_to_tile18(lat0, lon0)
        if find_bund_tile(tx, ty) is None:
            return None
        poly_enu = _load_pilot_parcel_poly(Path(pilot_dir_str), acct, plot_serial, lat0, lon0) if pilot_dir_str else None
        res = _simulate_kml_flight_on_real_bunds(
            task_type, pts,
            float(np.clip(h_m, 1.5, 22.0)),
            float(np.clip(v_ms, 1.5, 14.0)),
            float(np.clip(sw_m, 3.0, 12.0)),
            float(np.clip(amt_kg, 1.5, 100.0)),
            area_mu, dur_s, poly_enu, lat0, lon0,
        )
        if res is None:
            return None
        res['pilot_name'] = pilot_name
        res['record_id'] = sn
        res['op_type'] = op_type
        return res
    except Exception:
        return None


def main():
    t0 = time.time()
    print('Step 1: Reading Luo Chunmu (6,736) & Yu Xiaowei (42,659) full Excel archives...', flush=True)
    lcm_rows = read_xlsx_rows('/data/agri_mujoco_sim/data_pilot_cases/luochunmu_01000000001/飞行记录.xlsx')
    lcm_zips = sorted(glob.glob('/data/agri_mujoco_sim/data_pilot_cases/luochunmu_01000000001/飞行轨迹/*.zip'))
    lcm_kml_meta = extract_kml_meta_from_zips(lcm_zips, compute_track_speed=True)
    lcm_profile = summarize_excel_records(lcm_rows, lcm_kml_meta)
    print(f'  Luo Chunmu: {len(lcm_rows)} excel rows, {len(lcm_kml_meta)} kmls parsed ({time.time()-t0:.1f}s)', flush=True)

    yu_excels = sorted(glob.glob('/data/agri_mujoco_sim/data_pilot_cases/yuxiaowei_01000000000/excel/*.xlsx'))
    yu_rows = []
    for xp in yu_excels:
        yu_rows.extend(read_xlsx_rows(xp))
    yu_zips_16 = sorted(glob.glob('/data/dji_incremental_20261024/outputs/01000000000/飞手轨迹/01000000000/飞行轨迹/*.zip'))
    yu_kml_meta = extract_kml_meta_from_zips(yu_zips_16, compute_track_speed=True)
    # Also enrich Yu's 2025-2026 incremental_records.json (3,009 flights) for exact manual_mode & radar_height
    yu_inc_recs = json.loads(open('/data/dji_incremental_20261024/outputs/01000000000/incremental_records.json').read())
    yu_inc_by_sn = {r.get('serial_number'): r for r in yu_inc_recs if r.get('serial_number')}
    for sn, r in yu_inc_by_sn.items():
        if sn not in yu_kml_meta:
            yu_kml_meta[sn] = {}
        if not yu_kml_meta[sn].get('op_type'):
            yu_kml_meta[sn]['op_type'] = '手动' if r.get('manual_mode') else '自动'
        if yu_kml_meta[sn].get('height_m') is None and r.get('radar_height'):
            yu_kml_meta[sn]['height_m'] = parse_float(r.get('radar_height'))
        if yu_kml_meta[sn].get('speed_ms') is None and r.get('work_speed'):
            yu_kml_meta[sn]['speed_ms'] = parse_float(r.get('work_speed'))

    yu_profile = summarize_excel_records(yu_rows, yu_kml_meta)
    # Add Yu's incremental_records.json exact manual_mode stats (same schema as ordinary pilots!)
    n_inc = len(yu_inc_recs)
    n_inc_sr = sum(1 for r in yu_inc_recs if r.get('usage_type') == 0)
    n_inc_sp = sum(1 for r in yu_inc_recs if r.get('usage_type') == 1)
    yu_profile['inc_2025_2026_exact'] = {
        'n_records': n_inc,
        'n_spray': n_inc_sr,
        'n_spread': n_inc_sp,
        'n_lift': n_inc - n_inc_sr - n_inc_sp,
        'manual_all_pct': round(sum(1 for r in yu_inc_recs if r.get('manual_mode')) / max(n_inc, 1) * 100, 1),
        'manual_spray_pct': round(sum(1 for r in yu_inc_recs if r.get('usage_type') == 0 and r.get('manual_mode')) / max(n_inc_sr, 1) * 100, 1),
        'manual_spread_pct': round(sum(1 for r in yu_inc_recs if r.get('usage_type') == 1 and r.get('manual_mode')) / max(n_inc_sp, 1) * 100, 1),
    }
    print(f'  Yu Xiaowei: {len(yu_rows)} excel rows, {len(yu_kml_meta)} kml/inc enriched ({time.time()-t0:.1f}s)', flush=True)

    print('Step 2: Computing full-population baseline across ~185 ordinary pilots...', flush=True)
    pop_base = compute_ordinary_pilots_population_baseline()
    print(f'  Ordinary pilots baseline: n={pop_base["n_ordinary_pilots"]} ({time.time()-t0:.1f}s)', flush=True)

    print('Step 3: Building Agri-MuJoCo 500Hz real-bund simulation jobs for Yu Xiaowei & Luo Chunmu...', flush=True)
    # Build jobs for Luo Chunmu (up to 25 spread + 25 spray matched to real 0.5m bund tiles)
    lcm_by_sn = {r.get('飞行记录编号', ''): r for r in lcm_rows if r.get('飞行记录编号')}
    yu_by_sn = {r.get('飞行记录编号', ''): r for r in yu_rows if r.get('飞行记录编号')}

    def collect_jobs(pilot_name, row_by_sn, kml_meta, pilot_dir_str, acct, inc_by_sn, max_per_task=25):
        cands = {'spread': [], 'spray': []}
        for sn, km in kml_meta.items():
            if 'zip' not in km:
                continue
            r = row_by_sn.get(sn)
            ir = inc_by_sn.get(sn) if inc_by_sn else None
            if r:
                tk = norm_task(r.get('作业方式', ''))
            elif ir:
                tk = 'spread' if ir.get('usage_type') == 1 else ('spray' if ir.get('usage_type') == 0 else 'other')
            else:
                continue
            if tk not in ('spread', 'spray'):
                continue
            area = parse_float(r.get('作业面积')) if r else km.get('area_mu')
            amt = parse_float(r.get('总量(升/公斤)')) if r else None
            if amt is None and km.get('amt_raw'):
                amt = km['amt_raw'] / 1000.0 if km['amt_raw'] > 200.0 else km['amt_raw']
            if not area or area < 0.5 or not amt or amt < 2.0:
                continue
            h_m = (parse_float(r.get('高度')) if r else None) or km.get('height_m')
            v_ms = (parse_float(r.get('速度')) if r else None) or km.get('speed_ms') or km.get('track_speed_ms')
            sw_m = (parse_float(r.get('行距')) if r else None) or km.get('swath_m') or 7.0
            dur_s = (parse_dur_s(r.get('飞行时长（分:秒）', '')) if r else None) or km.get('dur_s') or 120.0
            op_type = km.get('op_type') or ('手动' if (ir and ir.get('manual_mode')) else '自动')
            # Fallback realistic height only if sensor/manual didn't record height
            if h_m is None or h_m <= 0.5:
                h_m = 4.2 if '手动' in op_type else 3.2
            if v_ms is None or v_ms <= 0.5:
                v_ms = 6.0 if tk == 'spread' else 4.8
            plot_serial = str((ir.get('land_serial_number') or ir.get('plot_serial_number') or '') if ir else '')
            cands[tk].append((pilot_name, tk, sn, km['zip'], km['member'], h_m, v_ms, sw_m, amt, area, dur_s, op_type, pilot_dir_str, acct, plot_serial))

        selected = []
        for tk in ('spread', 'spray'):
            lst = cands[tk]
            if not lst:
                continue
            # Evenly stride across full pool to take up to 3*max_per_task candidates (in case some lack bund tiles)
            take = min(len(lst), max_per_task * 4)
            idxs = np.linspace(0, len(lst) - 1, take, dtype=int)
            selected.extend([lst[i] for i in idxs])
            print(f'  {pilot_name} [{tk}]: {len(lst)} valid KMLs -> testing {take} strided candidates', flush=True)
        return selected

    jobs = []
    jobs.extend(collect_jobs('罗春木', lcm_by_sn, lcm_kml_meta, '', '01000000001', None, max_per_task=25))
    jobs.extend(collect_jobs('余晓伟', yu_by_sn, yu_kml_meta, '/data/dji_incremental_20261024/outputs/01000000000', '01000000000', yu_inc_by_sn, max_per_task=25))

    sim_results = []
    with cf.ProcessPoolExecutor(max_workers=16) as ex:
        for res in ex.map(sim_worker, jobs):
            if res is not None:
                sim_results.append(res)

    print(f'  Simulated {len(sim_results)} real-bund flights total in {time.time()-t0:.1f}s!', flush=True)

    # Load exp2 135-pilot benchmark for exact percentile comparison
    exp2 = json.loads(Path('/data/agri_mujoco_sim/outputs/exp2_multipilot_skill_real_bunds.json').read_text())

    def agg_sim(pname: str, tk: str) -> Dict[str, Any]:
        sub = [r for r in sim_results if r['pilot_name'] == pname and r['task'] == tk]
        if not sub:
            return {'n_sim': 0}
        df = pd.DataFrame(sub)
        res = {'n_sim': int(len(df))}
        for col in [
            'bund_density_pct', 'crop_area_mu', 'height_m', 'speed_ms', 'swath_m',
            'straight_frac', 'turn_sharp_frac', 'outside_track_frac', 'redundancy_ratio',
            'real_crop_eff_pct', 'real_bund_loss_pct', 'real_off_target_pct', 'real_cv_pct',
            'rl_crop_eff_pct', 'rl_bund_loss_pct', 'eff_gap_pp', 'bund_excess_pp',
            'real_canopy_pct', 'real_evap_pct', 'rl_canopy_pct', 'canopy_gain_pp',
        ]:
            if col in df.columns:
                res[col] = round(float(df[col].mean()), 2)
        res['op_mode_counts'] = dict(Counter(df['op_type']))
        # Percentile rank against exp2 leaderboard (lower eff_gap_pp / higher crop_eff is better)
        lb = exp2['pilot_leaderboard'].get(tk, [])
        if lb:
            gaps = np.array([x['eff_gap_pp'] for x in lb], dtype=float)
            effs = np.array([x['real_crop_eff_pct'] for x in lb], dtype=float)
            res['pct_rank_by_eff_gap_vs_135'] = round(float(np.mean(gaps >= res['eff_gap_pp']) * 100.0), 1)
            res['pct_rank_by_crop_eff_vs_135'] = round(float(np.mean(effs <= res['real_crop_eff_pct']) * 100.0), 1)
            if tk == 'spray' and 'real_canopy_pct' in res:
                cans = np.array([x['real_canopy_pct'] for x in lb], dtype=float)
                res['pct_rank_by_canopy_vs_135'] = round(float(np.mean(cans <= res['real_canopy_pct']) * 100.0), 1)
        return res

    final = {
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_s': round(time.time() - t0, 1),
        'yuxiaowei_profile': yu_profile,
        'luochunmu_profile': lcm_profile,
        'ordinary_pilots_population': pop_base,
        'real_bund_mujoco_sim': {
            'yuxiaowei': {
                'spread': agg_sim('余晓伟', 'spread'),
                'spray': agg_sim('余晓伟', 'spray'),
            },
            'luochunmu': {
                'spread': agg_sim('罗春木', 'spread'),
                'spray': agg_sim('罗春木', 'spray'),
            },
            'ordinary_135_benchmark': exp2['by_task'],
        },
    }
    OUT_JSON.write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'SAVED: {OUT_JSON}', flush=True)


if __name__ == '__main__':
    main()
