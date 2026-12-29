"""Experiment 1: Replay 60 Real 10Hz Flights (30 Spreading + 30 Spraying, stratified across
MANUAL_GPS / M_PLUS_SEMI / AUTO_ROUTE) on REAL 16-Server 0.5m Bund Rasters inside MuJoCo 500 Hz,
paired apples-to-apples against our RL/Optimal Bund-Aware & Drift-Adaptive Policy on the EXACT SAME parcel & bunds!
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, '/data/agri_mujoco_sim')
sys.path.insert(0, '/data/zh_dji_session41')

from wire import parse
from core import build_scene_from_10hz_flight, WindConfig
from core.real_bund_loader import apply_real_bund_raster_to_grid, wgs84_m_per_deg
from fertilizer import FertilizerSpreadMuJoCoEnv, BundAwarePredictivePolicy, UniformSpreadPolicy
from spraying import CropSprayMuJoCoEnv, DriftMitigationAdaptivePolicy, UniformSprayPolicy, DropletConfig, CanopyProfile

DATA_10HZ = Path('/data/agri_mujoco_sim/data_10hz')
DETAILS = Path('/data/zh_dji_session41/pilot/details')
OUT_PATH = Path('/data/agri_mujoco_sim/outputs/exp1_10hz_vs_rl_real_bunds.json')


def _sub(msg, k):
    v = msg.get(k)
    return parse(v[0]) if v and isinstance(v[0], (bytes, bytearray)) else {}


def _val(msg, k, default=float('nan')):
    v = msg.get(k)
    return float(v[0]) if v else default


def _signed_i64(v):
    if v is None: return None
    iv = int(v)
    return iv - (1 << 64) if iv >= (1 << 63) else iv


def _decode_single_10hz(rid: str, usage_type: int) -> pd.DataFrame:
    std_msg = parse((DETAILS / f'{rid}.std').read_bytes())
    frames = std_msg.get(1, [])
    n = len(frames)
    lat = np.full(n, np.nan); lon = np.full(n, np.nan); alt = np.full(n, np.nan)
    vx = np.zeros(n); vy = np.zeros(n); yaw = np.zeros(n)
    pwr = np.full(n, np.nan); soc = np.full(n, np.nan); swath = np.full(n, np.nan)
    act = np.zeros(n, dtype=np.int8); rem = np.full(n, np.nan); acc = np.full(n, np.nan)
    rpm = np.full(n, np.nan); flw = np.full(n, np.nan)

    for i, fb in enumerate(frames):
        fr = parse(fb)
        fc = _sub(fr, 1)
        loc = _sub(fc, 4)
        la, lo = _val(loc, 1), _val(loc, 2)
        if 15 <= la <= 55 and 70 <= lo <= 136:
            lat[i] = la; lon[i] = lo
        alt[i] = _val(fc, 5)
        vel = _sub(fc, 26)
        if vel:
            vx[i] = _val(vel, 1, 0.0); vy[i] = _val(vel, 2, 0.0)
        att = _sub(fc, 1)
        if att:
            yaw[i] = _val(att, 3, 0.0)
        bat = _sub(fr, 5)
        if bat:
            vm = bat.get(1, [None])[0]; im = _signed_i64(bat.get(2, [None])[0]); sc = bat.get(5, [None])[0]
            if vm and 20000 <= vm <= 80000 and im is not None and -600000 <= im <= 50000:
                pwr[i] = abs(float(vm) * float(im)) / 1e9
            if sc is not None and 0 <= sc <= 100:
                soc[i] = float(sc)
        ag = _sub(fr, 7)
        sw = _val(_sub(_sub(ag, 3), 1), 3)
        if 1.0 <= sw <= 25.0: swath[i] = sw
        sp = _sub(ag, 2)
        if usage_type == 1:
            s = _sub(sp, 4)
            if s:
                act[i] = int(bool(s.get(9, [0])[0]))
                if 10 in s: rem[i] = float(s[10][0]) / 1000.0
                if 11 in s: acc[i] = float(s[11][0]) / 1000.0
                if 5 in s: rpm[i] = float(s[5][0])
                if 6 in s: flw[i] = float(s[6][0])
        else:
            s = _sub(sp, 3)
            if s:
                act[i] = int(bool(s.get(8, [0])[0]))
                if 6 in s: rem[i] = float(s[6][0]) / 1000.0
                if 10 in s: acc[i] = float(s[10][0]) / 1000.0
                if 5 in s: flw[i] = float(s[5][0]) / 1000.0

    vg = np.isfinite(lat) & np.isfinite(lon)
    i0 = int(np.argmax(vg))
    lat0, lon0 = float(lat[i0]), float(lon[i0])
    m_lon, m_lat = wgs84_m_per_deg(lat0)
    return pd.DataFrame({
        'record_id': rid, 't_s': np.arange(n) * 0.1,
        'lat_deg': lat, 'lon_deg': lon,
        'local_x_m': (lon - lon0) * m_lon, 'local_y_m': (lat - lat0) * m_lat,
        'alt_m': alt, 'vx_ms': vx, 'vy_ms': vy,
        'vup_ms': np.clip(np.gradient(np.nan_to_num(alt, nan=3.0), 0.1), -6.0, 6.0),
        'vxy_ms': np.hypot(vx, vy), 'yaw_deg': yaw,
        'power_kw': pwr, 'soc_pct': soc, 'is_active': act,
        'remain_kg': rem, 'accum_kg': acc, 'flow_raw': flw,
        'disc_or_nozzle_rpm': rpm, 'swath_m': swath,
    }), lat0, lon0


def eval_one_flight(row_dict: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    rid = row_dict['record_id']
    ut = int(row_dict['usage_type'])
    dt = row_dict['drone_type'] if row_dict['drone_type'] in ('T100S', 'T100', 'T60', 'T50') else 'T100S'
    try:
        df, lat0, lon0 = _decode_single_10hz(rid, ut)
        sc = build_scene_from_10hz_flight(df, rid, bund_margin_m=2.0, canopy_height_m=(0.90 if ut == 0 else 0.0), canopy_lai=(3.5 if ut == 0 else 0.0))
        # Crop area in mu
        crop_mu = max(0.5, sc.crop_area_mu)
        d_mass = max(2.0, float(row_dict['d_accum_kg']))
        target_dose_mu = float(np.clip(d_mass / crop_mu, 5.0 if ut == 1 else 1.0, 40.0 if ut == 1 else 6.0))
        swath = float(np.clip(sc.default_swath_m, 5.0, 10.0))

        # 1. Real 10Hz Flight Replay on REAL 16-server 0.5m Bund Raster (using reduced/kinematic 6-DoF or mujoco 500Hz!)
        # Use MuJoCo 500Hz for real replay & RL optimal on the exact same real bund grid!
        w_cfg = WindConfig(wind_speed_ms=2.0 if ut == 1 else 2.5, wind_dir_deg=0.0, gust_amp_ms=0.35, seed=42)
        if ut == 1:
            env_real = FertilizerSpreadMuJoCoEnv(scene=sc, airframe=dt, backend='mujoco', target_kg_per_mu=target_dose_mu, swath_m=swath, wind_cfg=w_cfg, grid_cell_m=1.0)
            bund_meta = apply_real_bund_raster_to_grid(env_real.grid, lat0, lon0)
            if not bund_meta.get('applied') or env_real.grid.crop_mask.sum() < 20:
                return None
            # Replay real 10Hz flight (note: replay_10hz_flight calls grid.reset() which preserves masks!)
            res_real = env_real.replay_10hz_flight(df, rid)
            real_dep = res_real['deposition']

            # 2. RL / Optimal Bund-Aware Policy on EXACT SAME real bund grid & payload!
            env_opt = FertilizerSpreadMuJoCoEnv(
                scene=sc, airframe=dt, backend='mujoco',
                init_payload_kg=max(d_mass * 1.15, 15.0),
                target_kg_per_mu=target_dose_mu,
                work_height_m=3.2, cruise_speed_ms=6.0, swath_m=swath,
                wind_cfg=w_cfg, grid_cell_m=1.0, max_steps=1800,
            )
            apply_real_bund_raster_to_grid(env_opt.grid, lat0, lon0)
            pol_opt = BundAwarePredictivePolicy(target_kg_per_mu=target_dose_mu, swath_m=swath)
            res_opt = env_opt.run_episode(pol_opt, seed=42)

            return {
                'record_id': rid, 'task': 'spread', 'drone_type': dt, 'drive_class': row_dict['drive_class'],
                'parcel_bund_density_pct': bund_meta['parcel_bund_density_pct'],
                'parcel_crop_area_mu': bund_meta['parcel_crop_area_mu'],
                'real_alt_med_m': row_dict['alt_active_med_m'],
                'real_vxy_med_ms': row_dict['vxy_active_med_ms'],
                'real_vxy_cv': row_dict['vxy_active_cv'],
                'real_straight_frac': row_dict['straight_frac'],
                'real_active_hover_frac': row_dict['active_hover_frac'],
                'real_active_turn_frac': row_dict['active_turn_frac'],
                'real_crop_eff_pct': real_dep['crop_efficiency_pct'],
                'real_bund_loss_pct': real_dep['bund_loss_pct'],
                'real_off_target_pct': real_dep['off_target_pct'],
                'real_cv_pct': real_dep['crop_cv_covered_pct'],
                'real_wh_per_kg': round(res_real['sim_energy_wh'] / max(d_mass, 0.5), 2),
                'rl_crop_eff_pct': res_opt['crop_efficiency_pct'],
                'rl_bund_loss_pct': res_opt['bund_loss_pct'],
                'rl_off_target_pct': res_opt['off_target_pct'],
                'rl_cv_pct': res_opt['crop_cv_covered_pct'],
                'rl_wh_per_kg': round(res_opt['energy_wh'] / max(res_opt['total_landed_kg'], 0.5), 2),
                'eff_gap_rl_minus_real_pp': round(res_opt['crop_efficiency_pct'] - real_dep['crop_efficiency_pct'], 2),
                'bund_waste_excess_pp': round(real_dep['bund_loss_pct'] - res_opt['bund_loss_pct'], 2),
            }
        else:
            d_cfg = DropletConfig(temp_c=30.0, rh_pct=55.0, parcels_per_nozzle_step=20, seed=42)
            can = CanopyProfile(height_m=0.90, lai=3.5)
            env_real = CropSprayMuJoCoEnv(scene=sc, airframe=dt, backend='mujoco', target_l_per_mu=target_dose_mu, swath_m=swath, wind_cfg=w_cfg, droplet_cfg=d_cfg, canopy=can, grid_cell_m=1.0)
            bund_meta = apply_real_bund_raster_to_grid(env_real.grid, lat0, lon0)
            if not bund_meta.get('applied') or env_real.grid.crop_mask.sum() < 20:
                return None
            res_real = env_real.replay_10hz_flight(df, rid)
            real_dep = res_real['deposition']
            real_can = res_real['canopy_and_drift']

            env_opt = CropSprayMuJoCoEnv(
                scene=sc, airframe=dt, backend='mujoco',
                init_tank_kg=max(d_mass * 1.15, 20.0),
                target_l_per_mu=target_dose_mu,
                work_height_m=2.6, cruise_speed_ms=4.5, swath_m=swath,
                wind_cfg=w_cfg, droplet_cfg=d_cfg, canopy=can, grid_cell_m=1.0, max_steps=1800,
            )
            apply_real_bund_raster_to_grid(env_opt.grid, lat0, lon0)
            pol_opt = DriftMitigationAdaptivePolicy(target_l_per_mu=target_dose_mu, swath_m=swath)
            res_opt = env_opt.run_episode(pol_opt, seed=42)
            opt_dep = res_opt['deposition']
            opt_can = res_opt['canopy_and_drift']

            return {
                'record_id': rid, 'task': 'spray', 'drone_type': dt, 'drive_class': row_dict['drive_class'],
                'parcel_bund_density_pct': bund_meta['parcel_bund_density_pct'],
                'parcel_crop_area_mu': bund_meta['parcel_crop_area_mu'],
                'real_alt_med_m': row_dict['alt_active_med_m'],
                'real_vxy_med_ms': row_dict['vxy_active_med_ms'],
                'real_vxy_cv': row_dict['vxy_active_cv'],
                'real_straight_frac': row_dict['straight_frac'],
                'real_active_hover_frac': row_dict['active_hover_frac'],
                'real_active_turn_frac': row_dict['active_turn_frac'],
                'real_crop_eff_pct': real_dep['crop_efficiency_pct'],
                'real_bund_loss_pct': real_dep['bund_loss_pct'],
                'real_off_target_pct': real_dep['off_target_pct'],
                'real_canopy_pct': real_can['canopy_total_pct'],
                'real_evap_pct': real_can['evaporated_pct'],
                'real_cv_pct': real_dep['crop_cv_covered_pct'],
                'rl_crop_eff_pct': opt_dep['crop_efficiency_pct'],
                'rl_bund_loss_pct': opt_dep['bund_loss_pct'],
                'rl_off_target_pct': opt_dep['off_target_pct'],
                'rl_canopy_pct': opt_can['canopy_total_pct'],
                'rl_evap_pct': opt_can['evaporated_pct'],
                'rl_cv_pct': opt_dep['crop_cv_covered_pct'],
                'eff_gap_rl_minus_real_pp': round(opt_dep['crop_efficiency_pct'] - real_dep['crop_efficiency_pct'], 2),
                'canopy_gain_rl_pp': round(opt_can['canopy_total_pct'] - real_can['canopy_total_pct'], 2),
                'bund_waste_excess_pp': round(real_dep['bund_loss_pct'] - opt_dep['bund_loss_pct'], 2),
            }
    except Exception:
        return None


def main():
    t0 = time.time()
    tasks = []
    for tag, ut in (('spread', 1), ('spray', 0)):
        df = pd.read_parquet(DATA_10HZ / f'{tag}_10hz_enriched_index.parquet')
        cand = df[
            (df['has_bund_z18'] | df['has_bund_z17'])
            & (df['active_s'] >= 25.0)
            & (df['d_accum_kg'] >= 3.0)
            & (df['span_x_m'] >= 15.0) & (df['span_y_m'] >= 15.0)
            & (df['duration_s'] <= 260.0)
        ].copy()
        print(f'[{tag}] bund-matched eligible flights: {len(cand)} -> {cand["drive_class"].value_counts().to_dict()}', flush=True)
        for dc in ('AUTO_ROUTE', 'M_PLUS_SEMI', 'MANUAL_GPS'):
            sub = cand[cand['drive_class'] == dc].sort_values('duration_s')
            k = min(len(sub), 8)
            if k > 0:
                idxs = np.linspace(0, len(sub) - 1, k, dtype=int)
                for i in idxs:
                    tasks.append(sub.iloc[i].to_dict())

    print(f'Total selected for full MuJoCo 500Hz Real-vs-RL Real-Bund evaluation: {len(tasks)}', flush=True)
    results = []
    with cf.ProcessPoolExecutor(max_workers=16) as ex:
        for r in ex.map(eval_one_flight, tasks):
            if r is not None:
                results.append(r)

    res_df = pd.DataFrame(results)
    summary = {'n_evaluated': len(res_df), 'elapsed_s': round(time.time() - t0, 1), 'by_task_and_mode': {}, 'flights': results}
    for task_name in ('spread', 'spray'):
        sub = res_df[res_df['task'] == task_name]
        if len(sub) == 0: continue
        grp_out = {}
        for dc, g in sub.groupby('drive_class'):
            grp_out[dc] = {k: round(float(g[k].mean()), 2) for k in g.columns if g[k].dtype.kind in 'fi' and k not in ('parcel_crop_area_mu',)}
            grp_out[dc]['n'] = int(len(g))
        summary['by_task_and_mode'][task_name] = grp_out
        print(f'\n=== [{task_name}] MuJoCo 500Hz Real vs RL-Optimal on Real 16-Server Bunds (n={len(sub)}) ===', flush=True)
        print(pd.DataFrame(grp_out).T.to_string(), flush=True)

    OUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f'\nSaved to {OUT_PATH} in {summary["elapsed_s"]}s', flush=True)


if __name__ == '__main__':
    main()
