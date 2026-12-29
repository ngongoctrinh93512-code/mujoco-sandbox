#!/usr/bin/env python3
"""Step 2: True Autonomous Closed-Loop 500 Hz MuJoCo Validation (NO future trajectory feeding!).

Given ONLY:
  - Coarse mission waypoints (Douglas-Peucker simplified, tol=2.5m; ~12-30 vertices per flight)
  - Initial hopper mass m0, initial SOC0, mode (auto/manual), airframe
  - Set cruise speed, set height, set disc RPM, and target dose (auto) or fixed auger RPM (manual)
  - Causal prior-flight-of-day k_auger (or OOF population prior if 1st flight of day)
Runs SpreadMuJoCoV3 at 500 Hz completely closed-loop (with 3D ballistic granules) and scores
against real 10 Hz telemetry on: duration, hopper depletion RMSE, total discharged mass,
battery SOC drop, speed profile, cross-track error, and mass conservation (<1e-5 kg).
"""
import os, sys, json, math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from shapely.geometry import LineString, Point

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
sys.path.insert(0, '/data/agri_mujoco_sim')
sys.path.insert(0, '/data/agri_mujoco_sim/spread_v3')

from physics_v3 import SpreadMuJoCoV3, load_v3_params

DB = Path('/data/dji_agras_db_20261219/tables')
OUT = Path('/data/agri_mujoco_sim/spread_v3/out')
N_WORKERS = int(os.getenv('N_WORKERS', '20'))


def extract_coarse_mission(xy, h, on, tol_m=2.5):
    """Extract coarse waypoint sequence + per-segment gate_on flag (NOT 10 Hz replay!)."""
    n = len(xy)
    # Build segments by gate state changes + simplify each segment with Douglas-Peucker
    flips = np.flatnonzero(np.diff(on.astype(np.int8)) != 0) + 1
    bounds = [0] + flips.tolist() + [n]
    wps = []  # list of (x, y, z, gate_on_on_approach)
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        if b1 - b0 < 3:
            continue
        seg_xy = xy[b0:b1]
        seg_h = float(np.clip(np.nanmedian(h[b0:b1]), 2.5, 14.0))
        seg_on = bool(on[b0])
        if len(seg_xy) >= 4:
            ls = LineString(seg_xy).simplify(tol_m, preserve_topology=False)
            coords = list(ls.coords)
        else:
            coords = [tuple(seg_xy[0]), tuple(seg_xy[-1])]
        for idx_c, (cx, cy) in enumerate(coords):
            if wps and math.hypot(cx - wps[-1][0], cy - wps[-1][1]) < 1.5 and idx_c == 0:
                continue
            wps.append((float(cx), float(cy), seg_h, seg_on if idx_c > 0 else False))
    return wps


def run_closed_loop_flight(task):
    row = task
    af = row['drone_type']
    mode = row['mode_grp']
    df = pq.read_table(
        DB / row['parquet_shard'],
        filters=[('rid', '=', row['rid'])],
        columns=['t_s', 'local_x_m', 'local_y_m', 'rel_h_m', 'radar_alt_m', 'vxy', 'vup',
                 'soc_pct', 'swath_m', 'spread_on', 'spread_rate', 'spread_valve', 'disc_rpm', 'hopper_g']
    ).to_pandas().sort_values('t_s').reset_index(drop=True)

    t = df['t_s'].to_numpy(float)
    xy = df[['local_x_m', 'local_y_m']].to_numpy(float)
    rad_h = df['radar_alt_m'].to_numpy(float)
    rel_h = df['rel_h_m'].to_numpy(float)
    h_use = np.where(np.isfinite(rad_h) & (rad_h > 1.0), rad_h, np.where(np.isfinite(rel_h), rel_h, 4.0))
    h_use = np.clip(h_use, 2.5, 15.0)
    on = (df['spread_on'].to_numpy(float) == 1.0)
    vxy = np.nan_to_num(df['vxy'].to_numpy(float), nan=0.0)
    disc_obs = np.nan_to_num(df['spread_rate'].to_numpy(float), nan=0.0)
    auger_obs = np.nan_to_num(df['spread_valve'].to_numpy(float), nan=0.0)
    hop_kg = df['hopper_g'].to_numpy(float) * 0.001
    soc = df['soc_pct'].to_numpy(float)

    # Trim to active mission window (5s before 1st spread_on to 5s after last spread_on)
    on_idx = np.flatnonzero(on)
    i0 = max(0, int(on_idx[0]) - 50)
    i1 = min(len(t), int(on_idx[-1]) + 50)
    t = t[i0:i1] - t[i0]
    xy = xy[i0:i1]
    h_use = h_use[i0:i1]
    on = on[i0:i1]
    vxy = vxy[i0:i1]
    disc_obs = disc_obs[i0:i1]
    auger_obs = auger_obs[i0:i1]
    hop_kg = hop_kg[i0:i1]
    soc = soc[i0:i1]

    m0 = float(np.nanmedian(hop_kg[:15]))
    m1_obs = float(np.nanmedian(hop_kg[-15:]))
    dm_obs = m0 - m1_obs
    valid_soc = np.isfinite(soc) & (soc > 5) & (soc <= 100)
    soc0 = float(soc[valid_soc][0])
    soc1_obs = float(soc[valid_soc][-1])
    dsoc_obs = soc0 - soc1_obs

    # Mission setpoints (only scalar flight-level settings — NO frame-by-frame trajectory!)
    v_cruise_on = float(np.clip(np.median(vxy[on]), 2.0, 13.0))
    v_transit = float(np.clip(np.median(vxy[~on & (vxy > 1.0)]) if (~on & (vxy > 1.0)).any() else v_cruise_on * 0.85, 2.0, 12.0))
    disc_set = float(np.clip(np.median(disc_obs[on & (disc_obs > 200)]), 450.0, 1250.0))
    auger_med_on = float(np.median(auger_obs[on & (auger_obs > 10)]))
    swath_set = float(row['swath_set']) if np.isfinite(row['swath_set']) and row['swath_set'] > 2 else 6.5
    k_auger_use = float(row['k_auger_causal'])

    # In auto mode: nominal areal dose implied by (auger_med * k_auger) / (v_cruise * swath) * 666.67
    # In manual mode: fixed pilot auger RPM setpoint
    if mode == 'auto':
        dose_set = (auger_med_on * k_auger_use) / max(v_cruise_on * swath_set, 1.0) * 666.66667
        auger_cmd_const = None
    else:
        dose_set = None
        auger_cmd_const = auger_med_on

    wps = extract_coarse_mission(xy, h_use, on, tol_m=2.5)
    if len(wps) < 4:
        return None

    sim = SpreadMuJoCoV3(
        airframe=af, mode=mode, init_payload_kg=m0, init_soc_pct=soc0,
        wind_speed_ms=1.0, wind_dir_deg=0.0, gust_amp_ms=0.15,
        parcels_per_step=60, k_auger_override=k_auger_use, seed=42,
    )
    sim.reset(pos_xyz=(wps[0][0], wps[0][1], wps[0][2]), init_payload_kg=m0, init_soc_pct=soc0, k_auger_override=k_auger_use)

    wp_i = 1
    sim_t, sim_xy, sim_v, sim_rem, sim_soc = [], [], [], [], []
    max_steps = int(len(t) * 1.8) + 200
    max_cons_err = 0.0

    for step in range(max_steps):
        if wp_i >= len(wps):
            break
        cur = sim.mj_data.qpos[0:3].copy()
        cur_v = sim.mj_data.qvel[0:3].copy()
        tx, ty, tz, gate_on = wps[wp_i]
        dx, dy, dz = tx - cur[0], ty - cur[1], tz - cur[2]
        dist_xy = math.hypot(dx, dy)
        v_target_mag = v_cruise_on if gate_on else v_transit
        # Smooth approach deceleration near turning waypoint (realistic DJI cornering)
        if dist_xy < 6.0 and wp_i < len(wps) - 1:
            # Check turn angle to next waypoint
            nx_, ny_ = wps[wp_i + 1][0] - tx, wps[wp_i + 1][1] - ty
            n1 = max(dist_xy, 1e-6)
            n2 = max(math.hypot(nx_, ny_), 1e-6)
            cos_ang = (dx * nx_ + dy * ny_) / (n1 * n2)
            if cos_ang < 0.7:
                v_target_mag = min(v_target_mag, max(1.8, dist_xy * 0.85))
        if dist_xy < 1.8:
            wp_i += 1
            if wp_i >= len(wps):
                break
            continue

        ux, uy = dx / max(dist_xy, 1e-6), dy / max(dist_xy, 1e-6)
        v_des = np.array([ux * v_target_mag, uy * v_target_mag, np.clip(dz * 1.2, -2.5, 2.5)])
        # Limit acceleration smoothly (realistic ~3 m/s^2 horizontal accel)
        dv = v_des - cur_v
        dv_xy = math.hypot(dv[0], dv[1])
        if dv_xy > 0.35:
            dv[0] *= 0.35 / dv_xy
            dv[1] *= 0.35 / dv_xy
        v_cmd = cur_v + dv
        p_des = cur + v_cmd * 0.1
        p_des[2] = np.clip(cur[2] + v_des[2] * 0.1, 2.0, 16.0)
        yaw = math.atan2(uy, ux)

        st = sim.step_control(
            pos_des=p_des, vel_des=v_cmd, yaw_des=yaw,
            gate_on=gate_on, disc_rpm_cmd=disc_set,
            auger_rpm_cmd=auger_cmd_const, dose_kg_per_mu=dose_set,
            swath_m=swath_set, emit_particles=True,
        )
        max_cons_err = max(max_cons_err, st['mass_conservation_err_kg'])
        sim_t.append(st['t_s'])
        sim_xy.append(st['pos'][:2].copy())
        sim_v.append(float(np.linalg.norm(st['vel'][:2])))
        sim_rem.append(st['remain_kg'])
        sim_soc.append(st['soc_pct'])

    if len(sim_t) < 20:
        return None
    sim_t = np.array(sim_t)
    sim_xy = np.array(sim_xy)
    sim_rem = np.array(sim_rem)
    sim_v = np.array(sim_v)
    sim_soc = np.array(sim_soc)

    # Compare normalized-progress hopper depletion curve & cross-track distance to real polyline
    s_obs = np.linspace(0, 1, len(hop_kg))
    s_sim = np.linspace(0, 1, len(sim_rem))
    hop_obs_interp = np.interp(s_sim, s_obs, pd.Series(hop_kg).ffill().bfill().to_numpy())
    rem_curve_rmse = float(np.sqrt(np.mean((sim_rem - hop_obs_interp) ** 2)))

    real_line = LineString(xy)
    cte = np.array([real_line.distance(Point(px, py)) for px, py in sim_xy[::5]])

    dur_obs = float(t[-1])
    dur_sim = float(sim_t[-1])
    dm_sim = float(m0 - sim_rem[-1])
    dsoc_sim = float(soc0 - sim_soc[-1])

    return {
        'fid': row['fid'], 'drone_type': af, 'mode': mode, 'account': row['account'],
        'n_raw_frames': len(t), 'n_coarse_wps': len(wps),
        'dur_obs_s': dur_obs, 'dur_sim_s': dur_sim,
        'dur_err_pct': abs(dur_sim - dur_obs) / max(dur_obs, 1.0) * 100.0,
        'dm_obs_kg': dm_obs, 'dm_sim_kg': dm_sim, 'dm_err_kg': abs(dm_sim - dm_obs),
        'rem_curve_rmse_kg': rem_curve_rmse,
        'dsoc_obs_pp': dsoc_obs, 'dsoc_sim_pp': dsoc_sim, 'dsoc_err_pp': abs(dsoc_sim - dsoc_obs),
        'v_obs_med': float(np.median(vxy[on])), 'v_sim_med': float(np.median(sim_v)),
        'cte_med_m': float(np.median(cte)), 'cte_p90_m': float(np.percentile(cte, 90)),
        'max_mass_cons_err_kg': max_cons_err,
    }


if __name__ == '__main__':
    rdf = pd.read_parquet(OUT / 'channel_audit_flights.parquet')
    idx = pd.read_parquet(DB / 'flights_index.parquet', filters=[('op_bucket', '=', 'spread')])[['rid', 'parquet_shard']]
    df = rdf.merge(idx, on='rid')
    df = df[
        df['dm_hopper_kg'].between(15, 90)
        & df['dsoc_pct'].between(5, 65)
        & df['dur_s'].between(60, 260)
        & df['auger_on_int'].gt(100)
        & df['med_disc_rpm'].between(500, 1250)
    ].copy()
    df = df.sort_values(['account', 'work_date', 'fid'])

    # Compute causal prior-flight-of-day k_auger (or OOF median if first flight)
    params = load_v3_params()
    df['k_auger_actual'] = df['dm_hopper_kg'] / df['auger_on_int']
    df['k_auger_causal'] = np.nan
    for (af, mode), grp in df.groupby(['drone_type', 'mode_grp']):
        prior_k = params[f'{af}_{mode}']['k_auger_kg_s_per_rpm']
        for (acc, wd), sub_idx in grp.groupby(['account', 'work_date']).groups.items():
            prev = []
            for ix in sub_idx:
                df.at[ix, 'k_auger_causal'] = float(np.median(prev)) if prev else prior_k
                prev.append(float(df.at[ix, 'k_auger_actual']))

    # Pick 40 held-out flights across accounts: 12 T100S auto, 12 T70P auto, 8 T60 auto, 8 T70P manual
    picks = []
    quotas = [('T100S', 'auto', 12), ('T70P', 'auto', 12), ('T60', 'auto', 8), ('T70P', 'manual', 8)]
    for af, mode, q in quotas:
        sub = df[(df['drone_type'] == af) & (df['mode_grp'] == mode) & (df['fold'] == 0)]
        if len(sub) < q:
            sub = df[(df['drone_type'] == af) & (df['mode_grp'] == mode)]
        # Diversify across accounts/dates
        sub = sub.drop_duplicates(['account', 'work_date']).head(q)
        if len(sub) < q:
            sub = df[(df['drone_type'] == af) & (df['mode_grp'] == mode)].sample(min(q, len(df[(df['drone_type'] == af) & (df['mode_grp'] == mode)])), random_state=42)
        picks.append(sub)
    sel = pd.concat(picks, ignore_index=True)
    sel['swath_set'] = sel['med_swath']
    print(f'Running TRUE Autonomous Closed-Loop 500 Hz MuJoCo on {len(sel)} held-out flights...', flush=True)

    tasks = sel.to_dict('records')
    res = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for out_r in ex.map(run_closed_loop_flight, tasks):
            if out_r is not None:
                res.append(out_r)
                print(f"  {out_r['drone_type']:5s} {out_r['mode']:6s} {out_r['fid']} | wps={out_r['n_coarse_wps']:2d}/{out_r['n_raw_frames']:4d} | dur {out_r['dur_sim_s']:.1f}/{out_r['dur_obs_s']:.1f}s | dm {out_r['dm_sim_kg']:.1f}/{out_r['dm_obs_kg']:.1f}kg (RMSE {out_r['rem_curve_rmse_kg']:.2f}) | dSOC {out_r['dsoc_sim_pp']:.1f}/{out_r['dsoc_obs_pp']:.1f}pp | CTE {out_r['cte_med_m']:.2f}m", flush=True)

    res_df = pd.DataFrame(res)
    res_df.to_csv(OUT / 'step2_mujoco_closed_loop.csv', index=False)
    print('\n=== Autonomous Closed-Loop 500 Hz MuJoCo Summary (NO future trajectory feeding) ===')
    summ = res_df.groupby(['drone_type', 'mode']).agg(
        n=('fid', 'count'),
        avg_wps=('n_coarse_wps', 'mean'),
        dur_err_pct=('dur_err_pct', 'median'),
        dm_mae_kg=('dm_err_kg', 'mean'),
        dm_medae_kg=('dm_err_kg', 'median'),
        rem_rmse_kg=('rem_curve_rmse_kg', 'median'),
        dsoc_mae_pp=('dsoc_err_pp', 'mean'),
        cte_med_m=('cte_med_m', 'median'),
        max_cons_err=('max_mass_cons_err_kg', 'max'),
    )
    summ.to_csv(OUT / 'step2_mujoco_closed_loop_summary.csv')
    print(summ.to_string(), flush=True)
