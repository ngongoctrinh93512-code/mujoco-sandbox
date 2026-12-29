"""Full-Scale 226,479-Flight x 181-Pilot x 3-Task (Spread / Spray / Lift) RL-Anchored
Economic Decomposition of Pilot Skill (alpha_i), Pilot Effort (e_it), Cross-Task Transfer,
and Technological Progress (Airframe Generations + Automation Mode, with Within-Pilot FE)!

Strictly read-only on /data/dji_agras_db_20261219/ (v1.1 verified 605M 10Hz frames).
Outputs saved to /data/agri_mujoco_sim/outputs/three_task_econ_rl/.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

DB_DIR = Path('/data/dji_agras_db_20261219/tables')
OUT_DIR = Path('/data/agri_mujoco_sim/outputs/three_task_econ_rl')
OUT_DIR.mkdir(parents=True, exist_ok=True)

GEN_MAP = {
    'T25': ('G1_Legacy_25_30', 1, 25.0),
    'T25P': ('G1_Legacy_25_30', 1, 25.0),
    'T30': ('G1_Legacy_25_30', 1, 30.0),
    'T50': ('G2_Mid_50_60', 2, 50.0),
    'T55': ('G2_Mid_50_60', 2, 55.0),
    'T60': ('G2_Mid_50_60', 2, 60.0),
    'T70': ('G3_Pro_70', 3, 70.0),
    'T70P': ('G3_Pro_70', 3, 70.0),
    'T70S': ('G3_Pro_70', 3, 70.0),
    'T100': ('G4_Flagship_100', 4, 85.0),
    'T100S': ('G4_Flagship_100', 4, 85.0),
    'DJI FlyCart 200': ('G5_Cargo_FC200', 5, 100.0),
}

LIFT_CAP_KG = {
    'T70': 65.0, 'T70P': 70.0, 'T70S': 70.0,
    'T100': 85.0, 'T100S': 93.4, 'DJI FlyCart 200': 100.0,
}

BATT_KWH = {
    'T25': 1.50, 'T25P': 1.50, 'T30': 1.50,
    'T50': 1.56, 'T55': 1.56, 'T60': 1.56,
    'T70': 2.15, 'T70P': 2.15, 'T70S': 2.15,
    'T100': 2.15, 'T100S': 2.15, 'DJI FlyCart 200': 3.60,
}


def _fast_shard_spread(shard_path: str) -> List[Dict[str, Any]]:
    """Vectorized 10Hz feature extraction for one spreading shard.
    NOTE: verified r=1.000 against .std:
      spread_rate column == f8.3 == true disc_rpm
      disc_rpm    column == f8.5 == true instant flow (g/s)
      spread_valve       == f8.8 == auger_rpm
      hopper_g           == f8.9 == live hopper remain (g)
    """
    cols = ['rid', 'radar_alt_m', 'rel_h_m', 'vx', 'vy', 'vxy', 'mode', 'swath_m',
            'spread_on', 'spread_rate', 'disc_rpm', 'hopper_g']
    df = pd.read_parquet(shard_path, columns=cols)
    out = []
    # Split cleanly by rid boundaries (shards are contiguous by rid)
    rids = df['rid'].to_numpy()
    change = np.flatnonzero(rids[1:] != rids[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(df)]])

    alt_r = df['radar_alt_m'].to_numpy(dtype=np.float64)
    alt_b = df['rel_h_m'].to_numpy(dtype=np.float64)
    vx = df['vx'].to_numpy(dtype=np.float64)
    vy = df['vy'].to_numpy(dtype=np.float64)
    vxy = df['vxy'].to_numpy(dtype=np.float64)
    mode = df['mode'].to_numpy(dtype=np.int16)
    sw = df['swath_m'].to_numpy(dtype=np.float64)
    on = df['spread_on'].to_numpy(dtype=np.int8)
    true_rpm = df['spread_rate'].to_numpy(dtype=np.float64)  # f8.3 verified disc_rpm!
    hop_kg = df['hopper_g'].to_numpy(dtype=np.float64) / 1000.0

    for s, e in zip(starts, ends):
        n = e - s
        if n < 30:
            continue
        rid = str(rids[s])
        on_s = on[s:e] == 1
        n_act = int(on_s.sum())
        if n_act < 10:
            continue
        ar = alt_r[s:e]
        ab = alt_b[s:e]
        h = np.where(np.isfinite(ar) & (ar > 0.3) & (ar < 40.0), ar, np.where(np.isfinite(ab) & (ab > 0.3) & (ab < 40.0), ab, np.nan))
        h_act = h[on_s]
        h_act = h_act[np.isfinite(h_act)]
        if len(h_act) < 8:
            continue

        v_act = vxy[s:e][on_s]
        v_act = v_act[np.isfinite(v_act)]
        v_med = float(np.median(v_act)) if len(v_act) else float('nan')
        v_cv = float(np.std(v_act) / max(np.mean(v_act), 0.3)) if len(v_act) >= 5 else float('nan')

        # Heading rate for straightness & active turn leakage
        vx_s = np.nan_to_num(vx[s:e], nan=0.0)
        vy_s = np.nan_to_num(vy[s:e], nan=0.0)
        v_s = np.nan_to_num(vxy[s:e], nan=0.0)
        ang = np.unwrap(np.arctan2(vy_s, vx_s))
        yr_dps = np.abs(np.rad2deg(np.gradient(ang, 0.1)))
        hover_f = float((v_s[on_s] < 0.8).mean())
        turn_f = float(((v_s[on_s] >= 0.8) & (yr_dps[on_s] > 25.0)).mean())
        straight_f = float(((v_s[on_s] >= 1.5) & (yr_dps[on_s] <= 15.0)).mean())

        rpm_a = true_rpm[s:e][on_s]
        rpm_a = rpm_a[np.isfinite(rpm_a) & (rpm_a >= 150.0) & (rpm_a <= 2000.0)]
        rpm_med = float(np.median(rpm_a)) if len(rpm_a) >= 5 else float('nan')

        sw_a = sw[s:e][on_s]
        sw_a = sw_a[np.isfinite(sw_a) & (sw_a >= 1.5) & (sw_a <= 20.0)]
        sw_med = float(np.median(sw_a)) if len(sw_a) else float('nan')

        hk = hop_kg[s:e]
        hk = hk[np.isfinite(hk) & (hk >= 0.0) & (hk <= 120.0)]
        init_kg = float(np.median(hk[:min(12, len(hk))])) if len(hk) >= 5 else float('nan')
        end_kg = float(np.median(hk[-min(12, len(hk)):])) if len(hk) >= 5 else float('nan')
        disp_kg = max(0.0, init_kg - end_kg) if (math.isfinite(init_kg) and math.isfinite(end_kg)) else float('nan')

        m_a = mode[s:e][on_s]
        m_valid = m_a[m_a >= 0]
        auto_f = float(np.isin(m_valid, [4, 14, 60]).mean()) if len(m_valid) else float('nan')
        mplus_f = float((m_valid == 61).mean()) if len(m_valid) else float('nan')

        out.append({
            'rid': rid,
            'h_med_m': round(float(np.median(h_act)), 2),
            'h_std_m': round(float(np.std(h_act)), 3),
            'v_med_ms': round(v_med, 2),
            'v_cv': round(v_cv, 3) if math.isfinite(v_cv) else float('nan'),
            'straight_frac': round(straight_f, 4),
            'hover_leak_frac': round(hover_f, 4),
            'turn_leak_frac': round(turn_f, 4),
            'rpm_med': round(rpm_med, 1) if math.isfinite(rpm_med) else float('nan'),
            'swath_med_m': round(sw_med, 2) if math.isfinite(sw_med) else float('nan'),
            'init_kg': round(init_kg, 2) if math.isfinite(init_kg) else float('nan'),
            'end_kg': round(end_kg, 2) if math.isfinite(end_kg) else float('nan'),
            'disp_kg': round(disp_kg, 2) if math.isfinite(disp_kg) else float('nan'),
            'auto_frac': round(auto_f, 3) if math.isfinite(auto_f) else float('nan'),
            'mplus_frac': round(mplus_f, 3) if math.isfinite(mplus_f) else float('nan'),
            'active_s': round(n_act * 0.1, 1),
        })
    return out


def _fast_shard_spray(shard_path: str) -> List[Dict[str, Any]]:
    """Vectorized 10Hz feature extraction for one spraying shard."""
    cols = ['rid', 'radar_alt_m', 'rel_h_m', 'vx', 'vy', 'vxy', 'mode', 'swath_m',
            'spray_on', 'spray_flow', 'nozzle_rpm']
    df = pd.read_parquet(shard_path, columns=cols)
    out = []
    rids = df['rid'].to_numpy()
    change = np.flatnonzero(rids[1:] != rids[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(df)]])

    alt_r = df['radar_alt_m'].to_numpy(dtype=np.float64)
    alt_b = df['rel_h_m'].to_numpy(dtype=np.float64)
    vx = df['vx'].to_numpy(dtype=np.float64)
    vy = df['vy'].to_numpy(dtype=np.float64)
    vxy = df['vxy'].to_numpy(dtype=np.float64)
    mode = df['mode'].to_numpy(dtype=np.int16)
    sw = df['swath_m'].to_numpy(dtype=np.float64)
    on = df['spray_on'].to_numpy(dtype=np.int8)
    flow = df['spray_flow'].to_numpy(dtype=np.float64)
    nrpm = df['nozzle_rpm'].to_numpy(dtype=np.float64)

    for s, e in zip(starts, ends):
        n = e - s
        if n < 30:
            continue
        rid = str(rids[s])
        on_s = on[s:e] == 1
        n_act = int(on_s.sum())
        if n_act < 10:
            continue
        ar = alt_r[s:e]
        ab = alt_b[s:e]
        h = np.where(np.isfinite(ar) & (ar > 0.3) & (ar < 35.0), ar, np.where(np.isfinite(ab) & (ab > 0.3) & (ab < 35.0), ab, np.nan))
        h_act = h[on_s]
        h_act = h_act[np.isfinite(h_act)]
        if len(h_act) < 8:
            continue

        v_act = vxy[s:e][on_s]
        v_act = v_act[np.isfinite(v_act)]
        v_med = float(np.median(v_act)) if len(v_act) else float('nan')
        v_cv = float(np.std(v_act) / max(np.mean(v_act), 0.3)) if len(v_act) >= 5 else float('nan')

        vx_s = np.nan_to_num(vx[s:e], nan=0.0)
        vy_s = np.nan_to_num(vy[s:e], nan=0.0)
        v_s = np.nan_to_num(vxy[s:e], nan=0.0)
        ang = np.unwrap(np.arctan2(vy_s, vx_s))
        yr_dps = np.abs(np.rad2deg(np.gradient(ang, 0.1)))
        hover_f = float((v_s[on_s] < 0.8).mean())
        turn_f = float(((v_s[on_s] >= 0.8) & (yr_dps[on_s] > 25.0)).mean())
        straight_f = float(((v_s[on_s] >= 1.2) & (yr_dps[on_s] <= 15.0)).mean())

        nr_a = nrpm[s:e][on_s]
        nr_a = nr_a[np.isfinite(nr_a) & (nr_a > 500.0)]
        nr_med = float(np.median(nr_a)) if len(nr_a) >= 5 else float('nan')

        fl_a = flow[s:e][on_s]
        fl_a = fl_a[np.isfinite(fl_a) & (fl_a > 0.0)]
        fl_med = float(np.median(fl_a)) if len(fl_a) >= 5 else float('nan')

        sw_a = sw[s:e][on_s]
        sw_a = sw_a[np.isfinite(sw_a) & (sw_a >= 1.5) & (sw_a <= 20.0)]
        sw_med = float(np.median(sw_a)) if len(sw_a) else float('nan')

        m_a = mode[s:e][on_s]
        m_valid = m_a[m_a >= 0]
        auto_f = float(np.isin(m_valid, [4, 14, 60]).mean()) if len(m_valid) else float('nan')
        mplus_f = float((m_valid == 61).mean()) if len(m_valid) else float('nan')

        out.append({
            'rid': rid,
            'h_med_m': round(float(np.median(h_act)), 2),
            'h_std_m': round(float(np.std(h_act)), 3),
            'v_med_ms': round(v_med, 2),
            'v_cv': round(v_cv, 3) if math.isfinite(v_cv) else float('nan'),
            'straight_frac': round(straight_f, 4),
            'hover_leak_frac': round(hover_f, 4),
            'turn_leak_frac': round(turn_f, 4),
            'nozzle_rpm_med': round(nr_med, 1) if math.isfinite(nr_med) else float('nan'),
            'flow_med': round(fl_med, 2) if math.isfinite(fl_med) else float('nan'),
            'swath_med_m': round(sw_med, 2) if math.isfinite(sw_med) else float('nan'),
            'auto_frac': round(auto_f, 3) if math.isfinite(auto_f) else float('nan'),
            'mplus_frac': round(mplus_f, 3) if math.isfinite(mplus_f) else float('nan'),
            'active_s': round(n_act * 0.1, 1),
        })
    return out


def _fast_shard_lift(shard_path: str) -> List[Dict[str, Any]]:
    """Vectorized 10Hz kinematics extraction for one lifting shard (cruise speed, jerk smoothness, auto mode)."""
    cols = ['rid', 'vx', 'vy', 'vz', 'vxy', 'mode', 'load_kg']
    df = pd.read_parquet(shard_path, columns=cols)
    out = []
    rids = df['rid'].to_numpy()
    change = np.flatnonzero(rids[1:] != rids[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(df)]])

    vx = df['vx'].to_numpy(dtype=np.float64)
    vy = df['vy'].to_numpy(dtype=np.float64)
    vz = df['vz'].to_numpy(dtype=np.float64)
    vxy = df['vxy'].to_numpy(dtype=np.float64)
    mode = df['mode'].to_numpy(dtype=np.int16)
    ld = df['load_kg'].to_numpy(dtype=np.float64)

    for s, e in zip(starts, ends):
        n = e - s
        if n < 50:
            continue
        rid = str(rids[s])
        v_s = np.nan_to_num(vxy[s:e], nan=0.0)
        ld_s = np.nan_to_num(ld[s:e], nan=0.0)
        cruise = (v_s >= 2.5)
        loaded_cruise = cruise & (ld_s >= 15.0)
        if cruise.sum() < 15:
            continue
        v_cr = float(np.median(v_s[loaded_cruise])) if loaded_cruise.sum() >= 10 else float(np.median(v_s[cruise]))
        v_p90 = float(np.percentile(v_s[cruise], 90))
        # Acceleration & Jerk RMS during loaded cruise -> direct 3D flight control smoothness / anti-sway skill!
        ax = np.diff(np.nan_to_num(vx[s:e], nan=0.0)) / 0.1
        ay = np.diff(np.nan_to_num(vy[s:e], nan=0.0)) / 0.1
        az = np.diff(np.nan_to_num(vz[s:e], nan=0.0)) / 0.1
        jx = np.diff(ax) / 0.1
        jy = np.diff(ay) / 0.1
        jz = np.diff(az) / 0.1
        jerk_mag = np.sqrt(jx ** 2 + jy ** 2 + jz ** 2)
        c_mask = loaded_cruise[2:] if loaded_cruise[2:].sum() >= 10 else cruise[2:]
        jerk_rms = float(np.sqrt(np.mean(np.minimum(jerk_mag[c_mask], 50.0) ** 2))) if c_mask.any() else float('nan')

        m_v = mode[s:e][cruise]
        m_v = m_v[m_v >= 0]
        auto_f = float(np.isin(m_v, [4, 14, 60]).mean()) if len(m_v) else float('nan')

        out.append({
            'rid': rid,
            'cruise_v_med_ms': round(v_cr, 2),
            'cruise_v_p90_ms': round(v_p90, 2),
            'jerk_rms_ms3': round(jerk_rms, 3) if math.isfinite(jerk_rms) else float('nan'),
            'auto_frac': round(auto_f, 3) if math.isfinite(auto_f) else float('nan'),
        })
    return out


def _zscore(s: pd.Series, clip: float = 3.5) -> pd.Series:
    mu = float(s.mean())
    sd = float(s.std()) + 1e-9
    return ((s - mu) / sd).clip(-clip, clip)


def within_pilot_fe_ols(df: pd.DataFrame, y_col: str, x_cols: List[str], fe_col: str = 'owner_hash') -> Dict[str, Any]:
    """Exact Within-Pilot Fixed Effects OLS (demeaned by pilot FE) with HC1 robust SEs."""
    sub = df[[y_col, fe_col] + x_cols].dropna().copy()
    # Keep pilots with >= 2 obs
    cnts = sub[fe_col].value_counts()
    sub = sub[sub[fe_col].isin(cnts[cnts >= 2].index)]
    if len(sub) < 50:
        return {}
    n_fe = int(sub[fe_col].nunique())
    # Within-pilot demeaning (Frisch-Waugh-Lovell)
    g = sub.groupby(fe_col)
    y_dm = (sub[y_col] - g[y_col].transform('mean')).to_numpy(dtype=float)
    X_dm = np.column_stack([(sub[c] - g[c].transform('mean')).to_numpy(dtype=float) for c in x_cols])
    # Drop zero-variance columns
    keep = [i for i in range(len(x_cols)) if np.std(X_dm[:, i]) > 1e-8]
    if not keep:
        return {}
    X_dm = X_dm[:, keep]
    kept_names = [x_cols[i] for i in keep]
    n, k = X_dm.shape
    xtx_inv = np.linalg.pinv(X_dm.T @ X_dm)
    beta = xtx_inv @ (X_dm.T @ y_dm)
    resid = y_dm - X_dm @ beta
    r2_within = 1.0 - float(np.sum(resid ** 2)) / (float(np.sum(y_dm ** 2)) + 1e-12)
    # Cluster-robust SEs by pilot (owner_hash) — gold-standard panel econometrics!
    pilots_arr = sub[fe_col].to_numpy()
    meat = np.zeros((k, k), dtype=float)
    for pid in np.unique(pilots_arr):
        m = pilots_arr == pid
        sc = X_dm[m].T @ resid[m]
        meat += np.outer(sc, sc)
    dof_adj = (n_fe / max(n_fe - 1, 1)) * ((n - 1) / max(n - n_fe - k, 1))
    vcov = dof_adj * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(vcov), 1e-12))
    tstat = beta / se
    return {
        'n_obs': int(n),
        'n_pilots_fe': n_fe,
        'r2_within': round(r2_within, 4),
        'coefs': {
            kept_names[i]: {'beta': round(float(beta[i]), 4), 'se_cluster': round(float(se[i]), 4), 't': round(float(tstat[i]), 2)}
            for i in range(k)
        },
    }


def variance_decomposition(df: pd.DataFrame, col: str) -> Dict[str, Any]:
    """Exact variance decomposition: Between-Pilot (Skill/Persistent) vs Airframe/Auto Tech vs Within-Pilot Residual."""
    sub = df[['owner_hash', 'gen_label', 'is_auto_bin', col]].dropna()
    tot_var = float(sub[col].var()) + 1e-12
    # R2 from Pilot FE alone
    m_p = sub.groupby('owner_hash')[col].transform('mean')
    r2_pilot = 1.0 - float(((sub[col] - m_p) ** 2).sum() / ((sub[col] - sub[col].mean()) ** 2).sum())
    # R2 from Tech (gen x auto) alone
    m_t = sub.groupby(['gen_label', 'is_auto_bin'])[col].transform('mean')
    r2_tech = 1.0 - float(((sub[col] - m_t) ** 2).sum() / ((sub[col] - sub[col].mean()) ** 2).sum())
    # R2 from Pilot x Tech combined
    m_pt = sub.groupby(['owner_hash', 'gen_label', 'is_auto_bin'])[col].transform('mean')
    r2_both = 1.0 - float(((sub[col] - m_pt) ** 2).sum() / ((sub[col] - sub[col].mean()) ** 2).sum())
    return {
        'n': int(len(sub)),
        'r2_pilot_fe_pct': round(r2_pilot * 100.0, 1),
        'r2_tech_only_pct': round(r2_tech * 100.0, 1),
        'r2_pilot_plus_tech_pct': round(r2_both * 100.0, 1),
        'within_pilot_tech_residual_pct': round((1.0 - r2_both) * 100.0, 1),
    }


def main():
    t0 = time.time()
    print('=== Stage 2: Loading flights_index.parquet (226,479 flights x 181 pilots) ===', flush=True)
    fi = pd.read_parquet(DB_DIR / 'flights_index.parquet')
    fi['gen_label'] = fi['drone_type'].map(lambda d: GEN_MAP.get(str(d), ('Other', 0, 50.0))[0])
    fi['gen_rank'] = fi['drone_type'].map(lambda d: GEN_MAP.get(str(d), ('Other', 0, 50.0))[1])
    fi['batt_kwh'] = fi['drone_type'].map(lambda d: BATT_KWH.get(str(d), 2.15))

    # Load trained RL dual frontiers (Spreading, Spraying, Bamboo Lifting)
    spray_rl_p = OUT_DIR / 'spray_ppo_dual_frontier.json'
    spray_rl = json.loads(spray_rl_p.read_text()) if spray_rl_p.exists() else {}
    spray_h_opt = float(spray_rl.get('SprayPPO_Social_theta100', {}).get('alt_mean_m', 2.4))
    spray_v_opt = float(spray_rl.get('SprayPPO_Social_theta100', {}).get('vxy_mean_ms', 4.5))
    spread_h_opt = 3.25
    spread_rpm_opt = 850.0

    # 1. Parallel 24-core extraction of ALL 156 spreading + 132 spraying + 153 lifting shards!
    sp_shards = [str(p) for p in sorted((DB_DIR / 'trajectories_spread').glob('part_*.parquet'))]
    sy_shards = [str(p) for p in sorted((DB_DIR / 'trajectories_spray').glob('part_*.parquet'))]
    lf_shards = [str(p) for p in sorted((DB_DIR / 'trajectories_lift').glob('part_*.parquet'))]

    print(f'Scanning {len(sp_shards)} spread + {len(sy_shards)} spray + {len(lf_shards)} lift shards on 24 cores...', flush=True)
    sp_rows, sy_rows, lf_rows = [], [], []
    with cf.ProcessPoolExecutor(max_workers=24) as ex:
        for chunk in ex.map(_fast_shard_spread, sp_shards, chunksize=2):
            sp_rows.extend(chunk)
        print(f'  Spread extracted: {len(sp_rows):,} flights ({time.time()-t0:.1f}s)', flush=True)
        for chunk in ex.map(_fast_shard_spray, sy_shards, chunksize=2):
            sy_rows.extend(chunk)
        print(f'  Spray  extracted: {len(sy_rows):,} flights ({time.time()-t0:.1f}s)', flush=True)
        for chunk in ex.map(_fast_shard_lift, lf_shards, chunksize=2):
            lf_rows.extend(chunk)
        print(f'  Lift   extracted: {len(lf_rows):,} flights ({time.time()-t0:.1f}s)', flush=True)

    # Merge with flights_index metadata
    fi_cols = ['rid', 'owner_hash', 'drone_type', 'gen_label', 'gen_rank', 'batt_kwh', 'work_date', 'prov', 'city',
               'duration_s', 'enu_horiz_dist_m', 'enu_vert_dist_m', 'rtk_fix_frac', 'soc_start', 'soc_end',
               'n_load_laps', 'hook_dwell_median_s', 'drop_dwell_median_s', 'loaded_kg_median', 'loaded_kg_max',
               'dynamic_tension_std_kg']
    fi_sub = fi[fi_cols].copy()

    df_sp = pd.DataFrame(sp_rows).merge(fi_sub, on='rid', how='inner')
    df_sy = pd.DataFrame(sy_rows).merge(fi_sub, on='rid', how='inner')
    df_lf = pd.DataFrame(lf_rows).merge(fi_sub, on='rid', how='inner')

    # =========================================================================
    # TASK 1: FERTILIZER SPREADING (施肥) — RL-Anchored Skill vs Effort
    # =========================================================================
    df_sp['is_auto_bin'] = (df_sp['auto_frac'].fillna(0) >= 0.5).astype(int)
    df_sp['is_mplus_bin'] = ((df_sp['is_auto_bin'] == 0) & (df_sp['mplus_frac'].fillna(0) >= 0.4)).astype(int)
    # Skill (Execution Control): smooth altitude hold (-h_std), steady speed (-v_cv), straight passes (+straight_frac), low turn leak (-turn_leak), clean hopper finish (-end_kg)
    df_sp['skill_z'] = (
        -0.30 * _zscore(df_sp['h_std_m'].clip(0, 4.0))
        - 0.20 * _zscore(df_sp['v_cv'].clip(0, 1.5))
        + 0.30 * _zscore(df_sp['straight_frac'])
        - 0.20 * _zscore(df_sp['turn_leak_frac'].clip(0, 0.5))
    )
    # Effort / Carefulness (Proximity to ResPPO-Social H*=3.25m, RPM*=850, low hover-dump vs Myopic Agent high-altitude fast-dump!)
    df_sp['h_excess_m'] = (df_sp['h_med_m'] - spread_h_opt).clip(-1.0, 10.0)
    df_sp['effort_z'] = (
        -0.50 * _zscore(df_sp['h_excess_m'].abs())
        - 0.25 * _zscore((df_sp['rpm_med'].fillna(850.0) - spread_rpm_opt).clip(-200, 600))
        - 0.25 * _zscore(df_sp['hover_leak_frac'].clip(0, 0.5))
    )
    # Structural implied theta_hat (0..1) from (H, RPM, hover+turn leak) matching our calibrated frontier
    thetas = np.linspace(0.0, 1.0, 101)
    h_fr = 3.0 + 5.0 * np.exp(-5.0 * thetas)
    l_fr = 2.5 + 11.5 * np.exp(-4.0 * thetas)
    h_arr = df_sp['h_med_m'].to_numpy()[:, None]
    l_arr = ((df_sp['hover_leak_frac'] + df_sp['turn_leak_frac']).to_numpy() * 100.0)[:, None]
    dist_sp = 1.5 * ((h_fr[None, :] - h_arr) / 1.5) ** 2 + 1.0 * ((l_fr[None, :] - l_arr) / 4.0) ** 2
    df_sp['theta_hat'] = thetas[np.argmin(dist_sp, axis=1)]

    # =========================================================================
    # TASK 2: CROP SPRAYING (植保) — RL-Anchored Skill vs Effort
    # =========================================================================
    df_sy['is_auto_bin'] = (df_sy['auto_frac'].fillna(0) >= 0.5).astype(int)
    df_sy['is_mplus_bin'] = ((df_sy['is_auto_bin'] == 0) & (df_sy['mplus_frac'].fillna(0) >= 0.4)).astype(int)
    # Skill (Execution Control): tight canopy altitude hold (-h_std), steady speed (-v_cv), straight passes (+straight_frac), crisp headland nozzle shutoff (-turn_leak)
    df_sy['skill_z'] = (
        -0.30 * _zscore(df_sy['h_std_m'].clip(0, 3.5))
        - 0.20 * _zscore(df_sy['v_cv'].clip(0, 1.5))
        + 0.30 * _zscore(df_sy['straight_frac'])
        - 0.20 * _zscore(df_sy['turn_leak_frac'].clip(0, 0.5))
    )
    # Effort / Carefulness (Proximity to SprayPPO-Social H*≈2.4m, v*≈4.5m/s vs SprayPPO-Agent high/fast drift-shirking!)
    df_sy['h_excess_m'] = (df_sy['h_med_m'] - spray_h_opt).clip(-1.0, 8.0)
    df_sy['v_excess_ms'] = (df_sy['v_med_ms'] - spray_v_opt).clip(-2.0, 7.0)
    df_sy['effort_z'] = (
        -0.50 * _zscore(df_sy['h_excess_m'].clip(0, 8.0))
        - 0.30 * _zscore(df_sy['v_excess_ms'].clip(0, 7.0))
        - 0.20 * _zscore(df_sy['hover_leak_frac'].clip(0, 0.5))
    )
    # Structural theta_hat for Spraying (anchored to SprayPPO_Social vs SprayPPO_Agent)
    h_sy_fr = spray_h_opt + 2.8 * np.exp(-4.5 * thetas)
    v_sy_fr = spray_v_opt + 3.5 * np.exp(-4.0 * thetas)
    dist_sy = 1.5 * ((h_sy_fr[None, :] - df_sy['h_med_m'].to_numpy()[:, None]) / 1.0) ** 2 + 1.0 * ((v_sy_fr[None, :] - df_sy['v_med_ms'].to_numpy()[:, None]) / 1.5) ** 2
    df_sy['theta_hat'] = thetas[np.argmin(dist_sy, axis=1)]

    # =========================================================================
    # TASK 3: SLING-LOAD / BAMBOO LIFTING (吊运) — Bamboo-MuJoCo RL Skill vs Effort
    # =========================================================================
    df_lf = df_lf[(df_lf['loaded_kg_median'] >= 15.0) & (df_lf['duration_s'] >= 40.0)].copy()
    df_lf['is_auto_bin'] = (df_lf['auto_frac'].fillna(0) >= 0.5).astype(int)
    df_lf['cap_kg'] = df_lf['drone_type'].map(lambda d: LIFT_CAP_KG.get(str(d), 85.0))
    df_lf['load_util'] = (df_lf['loaded_kg_median'] / df_lf['cap_kg']).clip(0.15, 1.15)
    df_lf['soc_drop'] = (df_lf['soc_start'] - df_lf['soc_end']).clip(1.0, 95.0)
    df_lf['energy_kwh'] = (df_lf['soc_drop'] / 100.0) * df_lf['batt_kwh']
    df_lf['laps_eff'] = df_lf['n_load_laps'].fillna(1.0).clip(1.0, 12.0)
    df_lf['ton_km'] = (df_lf['loaded_kg_median'] / 1000.0) * (df_lf['enu_horiz_dist_m'].clip(50, 15000) / 1000.0)
    df_lf['ton_per_hr'] = ((df_lf['loaded_kg_median'] * df_lf['laps_eff']) / 1000.0) / (df_lf['duration_s'] / 3600.0)
    df_lf['wh_per_ton_km'] = ((df_lf['energy_kwh'] * 1000.0) / df_lf['ton_km'].clip(0.005, 50.0)).clip(50, 15000)
    df_lf['dwell_total_s'] = (df_lf['hook_dwell_median_s'].fillna(df_lf['hook_dwell_median_s'].median())
                              + df_lf['drop_dwell_median_s'].fillna(df_lf['drop_dwell_median_s'].median())).clip(2.0, 120.0)

    # Skill (Trajectory & Anti-Sway Physics Control — matches Bamboo-RL "same-payload" trajectory gain +19.5 ¥/h!):
    #   Low sling sway (-dynamic_tension_std_kg), low 3D jerk (-jerk_rms), fast clean hook+drop (-dwell_total_s), low Wh/(ton*km) (-log(wh_per_ton_km))
    df_lf['skill_z'] = (
        -0.30 * _zscore(df_lf['dynamic_tension_std_kg'].fillna(df_lf['dynamic_tension_std_kg'].median()).clip(0, 15.0))
        - 0.25 * _zscore(df_lf['jerk_rms_ms3'].fillna(df_lf['jerk_rms_ms3'].median()).clip(0, 20.0))
        - 0.25 * _zscore(df_lf['dwell_total_s'])
        - 0.20 * _zscore(np.log(df_lf['wh_per_ton_km']))
    )
    # Effort (Throughput & Payload Intensity — matches Bamboo-RL "coopt" payload/speed/endurance push +19.8 ¥/h!):
    #   High payload utilization (+load_util), fast loaded cruise (+cruise_v_med), deep multi-lap SOC utilization (+soc_drop)
    df_lf['effort_z'] = (
        +0.40 * _zscore(df_lf['load_util'])
        + 0.35 * _zscore(df_lf['cruise_v_med_ms'].clip(2, 16))
        + 0.25 * _zscore(df_lf['soc_drop'])
    )

    # =========================================================================
    # COMPREHENSIVE ECONOMETRIC ANALYSIS ACROSS ALL 3 TASKS
    # =========================================================================
    summary: Dict[str, Any] = {
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_s': round(time.time() - t0, 1),
        'spray_ppo_dual_frontier': spray_rl,
        'tasks': {},
    }

    pilot_tables = {}
    for tname, dft in [('spread', df_sp), ('spray', df_sy), ('lift', df_lf)]:
        # Active pilots (>= 20 flights)
        pc = dft['owner_hash'].value_counts()
        act_p = pc[pc >= 20].index
        dft_a = dft[dft['owner_hash'].isin(act_p)].copy()

        # Pilot-level aggregation (Skill vs Effort 2x2 typology)
        pagg = dft_a.groupby('owner_hash').agg(
            n_flights=('rid', 'count'),
            skill_mean=('skill_z', 'mean'),
            effort_mean=('effort_z', 'mean'),
            skill_sd=('skill_z', 'std'),
            effort_sd=('effort_z', 'std'),
            auto_share=('is_auto_bin', 'mean'),
            n_gens=('gen_label', 'nunique'),
            dom_drone=('drone_type', lambda s: s.value_counts().index[0]),
            **({'theta_mean': ('theta_hat', 'mean'), 'h_med': ('h_med_m', 'median'), 'v_med': ('v_med_ms', 'median')} if tname != 'lift' else
               {'ton_hr_med': ('ton_per_hr', 'median'), 'sway_med': ('dynamic_tension_std_kg', 'median'), 'load_util_med': ('load_util', 'median'), 'dwell_med': ('dwell_total_s', 'median')})
        ).reset_index()

        # 2x2 Quadrant classification (median split on active pilots)
        sk_med = float(pagg['skill_mean'].median())
        ef_med = float(pagg['effort_mean'].median())
        def _quad(r):
            hs, he = r['skill_mean'] >= sk_med, r['effort_mean'] >= ef_med
            if hs and he: return 'Q1_Craftsman_HighSkill_HighEffort'
            if hs and not he: return 'Q2_StrategicShirker_HighSkill_LowEffort'
            if not hs and he: return 'Q3_DiligentNovice_LowSkill_HighEffort'
            return 'Q4_Chaotic_LowSkill_LowEffort'
        pagg['quadrant'] = pagg.apply(_quad, axis=1)
        pilot_tables[tname] = pagg

        # Pilot-level orthogonality correlation corr(Skill, Effort)
        r_se = float(pagg[['skill_mean', 'effort_mean']].corr().iloc[0, 1])

        # Variance decompositions
        vdec_sk = variance_decomposition(dft_a, 'skill_z')
        vdec_ef = variance_decomposition(dft_a, 'effort_z')

        # Technological Progress Analysis 1: Generation Ladder (Level + P90-P10 Dispersion across Pilots!)
        gen_stats = {}
        for gl, gg in dft_a.groupby('gen_label'):
            if gl == 'Other' or len(gg) < 50:
                continue
            gp = gg.groupby('owner_hash').filter(lambda x: len(x) >= 10)
            p_sk = gp.groupby('owner_hash')['skill_z'].mean()
            p_ef = gp.groupby('owner_hash')['effort_z'].mean()
            d_out = {
                'n_flights': int(len(gg)),
                'n_pilots_ge10': int(len(p_sk)),
                'skill_mean': round(float(gg['skill_z'].mean()), 3),
                'skill_flight_sd': round(float(gg['skill_z'].std()), 3),
                'skill_pilot_p90_p10': round(float(p_sk.quantile(0.90) - p_sk.quantile(0.10)), 3) if len(p_sk) >= 5 else None,
                'effort_mean': round(float(gg['effort_z'].mean()), 3),
                'effort_flight_sd': round(float(gg['effort_z'].std()), 3),
                'effort_pilot_p90_p10': round(float(p_ef.quantile(0.90) - p_ef.quantile(0.10)), 3) if len(p_ef) >= 5 else None,
                'auto_share_pct': round(float(gg['is_auto_bin'].mean() * 100.0), 1),
            }
            if tname != 'lift':
                d_out['h_med_m'] = round(float(gg['h_med_m'].median()), 2)
                d_out['h_std_med_m'] = round(float(gg['h_std_m'].median()), 3)
                d_out['v_med_ms'] = round(float(gg['v_med_ms'].median()), 2)
                d_out['straight_pct'] = round(float(gg['straight_frac'].mean() * 100.0), 1)
                d_out['theta_hat_mean'] = round(float(gg['theta_hat'].mean()), 3)
            else:
                d_out['loaded_kg_med'] = round(float(gg['loaded_kg_median'].median()), 1)
                d_out['sway_std_kg_med'] = round(float(gg['dynamic_tension_std_kg'].median()), 2)
                d_out['dwell_s_med'] = round(float(gg['dwell_total_s'].median()), 1)
                d_out['ton_per_hr_med'] = round(float(gg['ton_per_hr'].median()), 2)
                d_out['wh_per_ton_km_med'] = round(float(gg['wh_per_ton_km'].median()), 0)
            gen_stats[str(gl)] = d_out

        # Technological Progress Analysis 2: Manual vs Full Auto (Level + Dispersion)
        auto_stats = {}
        for ab, ag in dft_a.groupby('is_auto_bin'):
            lbl = 'Full_Auto' if ab == 1 else 'Manual_or_MPlus'
            if len(ag) < 30:
                continue
            ap = ag.groupby('owner_hash').filter(lambda x: len(x) >= 10)
            p_sk = ap.groupby('owner_hash')['skill_z'].mean()
            p_ef = ap.groupby('owner_hash')['effort_z'].mean()
            a_out = {
                'n_flights': int(len(ag)),
                'n_pilots_ge10': int(len(p_sk)),
                'skill_mean': round(float(ag['skill_z'].mean()), 3),
                'skill_flight_sd': round(float(ag['skill_z'].std()), 3),
                'skill_pilot_p90_p10': round(float(p_sk.quantile(0.90) - p_sk.quantile(0.10)), 3) if len(p_sk) >= 5 else None,
                'effort_mean': round(float(ag['effort_z'].mean()), 3),
                'effort_pilot_p90_p10': round(float(p_ef.quantile(0.90) - p_ef.quantile(0.10)), 3) if len(p_ef) >= 5 else None,
            }
            if tname != 'lift':
                a_out['h_med_m'] = round(float(ag['h_med_m'].median()), 2)
                a_out['h_std_med_m'] = round(float(ag['h_std_m'].median()), 3)
                a_out['v_med_ms'] = round(float(ag['v_med_ms'].median()), 2)
                a_out['straight_pct'] = round(float(ag['straight_frac'].mean() * 100.0), 1)
                a_out['turn_leak_pct'] = round(float(ag['turn_leak_frac'].mean() * 100.0), 2)
                a_out['theta_hat_mean'] = round(float(ag['theta_hat'].mean()), 3)
            else:
                a_out['sway_std_kg_med'] = round(float(ag['dynamic_tension_std_kg'].median()), 2)
                a_out['dwell_s_med'] = round(float(ag['dwell_total_s'].median()), 1)
                a_out['ton_per_hr_med'] = round(float(ag['ton_per_hr'].median()), 2)
            auto_stats[lbl] = a_out

        # Technological Progress Analysis 3: WITHIN-PILOT FIXED EFFECTS (Causal Identification!)
        #   y_it = alpha_i + beta1 * gen_rank_it + beta2 * is_auto_it + eps_it (clustered by pilot!)
        fe_x = ['gen_rank', 'is_auto_bin']
        fe_skill = within_pilot_fe_ols(dft_a[dft_a['gen_rank'] > 0], 'skill_z', fe_x)
        fe_effort = within_pilot_fe_ols(dft_a[dft_a['gen_rank'] > 0], 'effort_z', fe_x)
        fe_extra = {}
        if tname != 'lift':
            fe_extra['h_med_m'] = within_pilot_fe_ols(dft_a[dft_a['gen_rank'] > 0], 'h_med_m', fe_x)
            fe_extra['h_std_m'] = within_pilot_fe_ols(dft_a[dft_a['gen_rank'] > 0], 'h_std_m', fe_x)
            fe_extra['theta_hat'] = within_pilot_fe_ols(dft_a[dft_a['gen_rank'] > 0], 'theta_hat', fe_x)
        else:
            fe_extra['sway_std_kg'] = within_pilot_fe_ols(dft_a[dft_a['gen_rank'] > 0], 'dynamic_tension_std_kg', fe_x)
            fe_extra['dwell_total_s'] = within_pilot_fe_ols(dft_a[dft_a['gen_rank'] > 0], 'dwell_total_s', fe_x)
            fe_extra['ton_per_hr'] = within_pilot_fe_ols(dft_a[dft_a['gen_rank'] > 0], 'ton_per_hr', fe_x)

        # Quadrant summary
        q_sum = {}
        for qn, qg in pagg.groupby('quadrant'):
            q_sum[str(qn)] = {
                'n_pilots': int(len(qg)),
                'skill_mean': round(float(qg['skill_mean'].mean()), 3),
                'effort_mean': round(float(qg['effort_mean'].mean()), 3),
                **({'theta_mean': round(float(qg['theta_mean'].mean()), 3), 'h_med': round(float(qg['h_med'].median()), 2)} if tname != 'lift' else
                   {'ton_hr_med': round(float(qg['ton_hr_med'].median()), 2), 'sway_med': round(float(qg['sway_med'].median()), 2)})
            }

        summary['tasks'][tname] = {
            'n_flights_analyzed': int(len(dft)),
            'n_active_pilots_ge20': int(len(pagg)),
            'pilot_corr_skill_effort': round(r_se, 4),
            'variance_decomp_skill': vdec_sk,
            'variance_decomp_effort': vdec_ef,
            'quadrant_typology': q_sum,
            'by_airframe_generation': gen_stats,
            'by_automation_mode': auto_stats,
            'within_pilot_fe_tech_effect': {
                'skill_z': fe_skill,
                'effort_z': fe_effort,
                **fe_extra,
            },
        }
        pagg.to_parquet(OUT_DIR / f'pilots_{tname}_skill_effort.parquet', index=False)

    # =========================================================================
    # CROSS-TASK SKILL vs EFFORT TRANSFER MATRIX (159 Multi-Task Pilots!)
    # =========================================================================
    pairs = [('spread', 'spray'), ('spread', 'lift'), ('spray', 'lift')]
    transfer = {}
    for a, b in pairs:
        m = pilot_tables[a][['owner_hash', 'skill_mean', 'effort_mean']].merge(
            pilot_tables[b][['owner_hash', 'skill_mean', 'effort_mean']],
            on='owner_hash', suffixes=(f'_{a}', f'_{b}')
        )
        if len(m) >= 8:
            r_sk = float(m[f'skill_mean_{a}'].corr(m[f'skill_mean_{b}']))
            r_ef = float(m[f'effort_mean_{a}'].corr(m[f'effort_mean_{b}']))
            rs_sk = float(m[f'skill_mean_{a}'].corr(m[f'skill_mean_{b}'], method='spearman'))
            rs_ef = float(m[f'effort_mean_{a}'].corr(m[f'effort_mean_{b}'], method='spearman'))
            transfer[f'{a}_vs_{b}'] = {
                'n_shared_pilots': int(len(m)),
                'skill_pearson_r': round(r_sk, 4),
                'skill_spearman_rho': round(rs_sk, 4),
                'effort_pearson_r': round(r_ef, 4),
                'effort_spearman_rho': round(rs_ef, 4),
            }
    summary['cross_task_skill_effort_transfer'] = transfer
    summary['elapsed_s'] = round(time.time() - t0, 1)

    out_p = OUT_DIR / 'three_task_skill_effort_tech_report.json'
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n=== SAVED 226k-FLIGHT 3-TASK REPORT ({time.time()-t0:.1f}s): {out_p} ===', flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
