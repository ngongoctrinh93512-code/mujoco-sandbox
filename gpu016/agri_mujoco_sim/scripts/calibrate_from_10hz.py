"""Empirical physics & actuator calibration from 2.51M 10Hz spreading & spraying telemetry rows."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

DATA_DIR = Path('/data/agri_mujoco_sim/data_10hz')
OUT_PATH = DATA_DIR / 'empirical_10hz_calibration.json'

EMPTY_MASS_KG = {
    'T100S': 54.9,
    'T100': 64.9,
    'T60': 57.5,
    'T50': 47.0,
    'T70': 48.0,
    'T70P': 50.0,
}


def fit_power_model(df: pd.DataFrame, meta: pd.DataFrame, tag: str) -> Dict[str, Any]:
    out = {}
    m_map = meta.set_index('record_id')['drone_type'].to_dict()
    df = df.copy()
    df['drone_type'] = df['record_id'].map(m_map)
    for dt_name, grp in df.groupby('drone_type'):
        m_empty = EMPTY_MASS_KG.get(dt_name, 55.0)
        sub = grp[
            np.isfinite(grp['power_kw']) & (grp['power_kw'] > 1.5) & (grp['power_kw'] < 35.0)
            & np.isfinite(grp['remain_kg']) & (grp['remain_kg'] >= 0.0) & (grp['remain_kg'] <= 120.0)
            & np.isfinite(grp['vxy_ms']) & (grp['vxy_ms'] <= 20.0)
            & np.isfinite(grp['vup_ms']) & (np.abs(grp['vup_ms']) <= 8.0)
            & np.isfinite(grp['pitch_deg']) & np.isfinite(grp['roll_deg'])
            & (grp['alt_m'] > 1.0)
        ]
        if len(sub) < 500:
            continue
        # Flight-level train/test split (80/20 by record_id)
        rids = np.array(sorted(sub['record_id'].unique()))
        if len(rids) < 5:
            continue
        n_tr = max(3, int(0.8 * len(rids)))
        tr_rids = set(rids[:n_tr])
        tr = sub[sub['record_id'].isin(tr_rids)]
        te = sub[~sub['record_id'].isin(tr_rids)]

        def build_X(d: pd.DataFrame):
            m_tot = m_empty + d['remain_kg'].to_numpy(dtype=np.float64)
            tilt = np.deg2rad(np.hypot(d['pitch_deg'].to_numpy(dtype=np.float64),
                                       d['roll_deg'].to_numpy(dtype=np.float64)))
            cos_t = np.clip(np.cos(tilt), 0.70, 1.0)
            thrust_kn = (m_tot * 9.81 / cos_t) / 1000.0
            vxy = d['vxy_ms'].to_numpy(dtype=np.float64)
            vup = d['vup_ms'].to_numpy(dtype=np.float64)
            act = d['is_active'].to_numpy(dtype=np.float64)
            # Induced thrust^(3/2), profile const, translational lift relief (1/(1+v/v_h)), parasite drag v^3, climb m*g*vup, descent, aux
            v_h = 8.0
            f_trans = 1.0 / np.sqrt(1.0 + (vxy / v_h) ** 2)
            X = np.column_stack([
                (thrust_kn ** 1.5) * f_trans,
                (thrust_kn ** 1.5) * (1.0 - f_trans),
                np.ones_like(vxy),
                (vxy ** 3) / 1000.0,
                np.maximum(vup, 0.0) * m_tot * 9.81 / 1000.0,
                np.minimum(vup, 0.0) * m_tot * 9.81 / 1000.0,
                act,
            ])
            y = d['power_kw'].to_numpy(dtype=np.float64)
            return X, y

        X_tr, y_tr = build_X(tr)
        X_te, y_te = build_X(te)
        # Non-negative / bounded least squares
        lb = [0.5, 0.2, 0.0, 0.0, 0.2, 0.0, 0.0]
        ub = [40.0, 40.0, 12.0, 5.0, 3.0, 1.2, 3.0]
        res = least_squares(lambda p: X_tr @ p - y_tr, x0=[8.0, 5.0, 1.5, 0.3, 1.2, 0.4, 0.3], bounds=(lb, ub))
        p = res.x
        pred_te = X_te @ p
        ss_res = float(np.sum((y_te - pred_te) ** 2))
        ss_tot = float(np.sum((y_te - np.mean(y_te)) ** 2))
        r2_frame = 1.0 - ss_res / max(ss_tot, 1e-9)
        rmse_kw = float(np.sqrt(np.mean((y_te - pred_te) ** 2)))
        mae_kw = float(np.mean(np.abs(y_te - pred_te)))

        # Also flight-level total energy Wh accuracy on test flights
        te_c = te[['record_id', 'power_kw']].copy()
        te_c['pred_kw'] = pred_te
        fl_e = te_c.groupby('record_id').agg(
            true_wh=('power_kw', lambda s: float(s.sum() * 0.1 / 3.6)),
            pred_wh=('pred_kw', lambda s: float(s.sum() * 0.1 / 3.6)),
        )
        e_r2 = 1.0 - float(np.sum((fl_e['true_wh'] - fl_e['pred_wh']) ** 2)) / max(float(np.sum((fl_e['true_wh'] - fl_e['true_wh'].mean()) ** 2)), 1e-9)
        e_mre = float(np.mean(np.abs(fl_e['true_wh'] - fl_e['pred_wh']) / np.maximum(fl_e['true_wh'], 1.0)))

        # LiPo Wh per SOC pct
        mf = meta[(meta['drone_type'] == dt_name) & (meta['soc_drop_pct'] >= 5.0) & np.isfinite(meta['energy_wh']) & (meta['energy_wh'] > 50)]
        wh_per_pp = float(np.median(mf['energy_wh'] / mf['soc_drop_pct'])) if len(mf) >= 5 else float('nan')

        out[dt_name] = {
            'n_train_rows': int(len(tr)),
            'n_test_rows': int(len(te)),
            'n_test_flights': int(len(fl_e)),
            'm_empty_kg': m_empty,
            'params': {
                'k_ind_hover': round(float(p[0]), 4),
                'k_ind_fwd': round(float(p[1]), 4),
                'p_profile_kw': round(float(p[2]), 4),
                'c_parasite_kw_per_1000v3': round(float(p[3]), 4),
                'eta_climb_inv': round(float(p[4]), 4),
                'eta_descent': round(float(p[5]), 4),
                'p_aux_active_kw': round(float(p[6]), 4),
            },
            'test_frame_r2': round(r2_frame, 4),
            'test_frame_rmse_kw': round(rmse_kw, 3),
            'test_frame_mae_kw': round(mae_kw, 3),
            'test_flight_energy_r2': round(e_r2, 4),
            'test_flight_energy_mre_pct': round(e_mre * 100.0, 2),
            'wh_per_soc_pp_median': round(wh_per_pp, 2) if math.isfinite(wh_per_pp) else None,
        }
    return out


def identify_actuator_dynamics(df: pd.DataFrame, meta: pd.DataFrame, tag: str) -> Dict[str, Any]:
    m_map = meta.set_index('record_id')['drone_type'].to_dict()
    df = df.copy()
    df['drone_type'] = df['record_id'].map(m_map)
    res = {}

    for dt_name, grp in df.groupby('drone_type'):
        # 1. Step transitions 0->1 and 1->0 to measure actuator first-order lag tau
        rise_taus, fall_taus = [], []
        disc_rise_taus = []
        k_auger_samples = []
        flow_mass_ratios = []
        actual_rates_kg_s = []

        for rid, fg in grp.groupby('record_id', sort=False):
            if len(fg) < 60:
                continue
            act = fg['is_active'].to_numpy(dtype=np.int8)
            if act.sum() < 20:
                continue
            acc = fg['accum_kg'].to_numpy(dtype=np.float64)
            flw = fg['flow_raw'].to_numpy(dtype=np.float64)
            rpm = fg['disc_or_nozzle_rpm'].to_numpy(dtype=np.float64)
            auger = fg['auger_or_pump_rpm'].to_numpy(dtype=np.float64)

            # True mass rate (smoothed 0.5s centered diff on accum_kg)
            if np.isfinite(acc).sum() > 20:
                dm_dt = np.gradient(acc, 0.1)
                valid = (act == 1) & np.isfinite(dm_dt) & (dm_dt > 0.02) & (dm_dt < 15.0)
                if valid.sum() > 10:
                    actual_rates_kg_s.append(float(np.median(dm_dt[valid])))
                    # Auger kg/s per rpm
                    v_aug = valid & np.isfinite(auger) & (auger > 10.0)
                    if v_aug.sum() > 10:
                        k_auger_samples.append(float(np.median(dm_dt[v_aug] / auger[v_aug])))
                    v_flw = valid & np.isfinite(flw) & (flw > 1.0)
                    if v_flw.sum() > 10:
                        flow_mass_ratios.append(float(np.median(dm_dt[v_flw] / flw[v_flw])))

            # Step-response lag estimation on flow_raw (for spray) or dm_dt / auger (for spread)
            sig = flw if tag == 'spray' else (auger if np.nanmax(np.nan_to_num(auger)) > 10 else flw)
            if not np.isfinite(sig).any():
                continue
            sig = np.nan_to_num(sig, nan=0.0)
            diff_act = np.diff(act)
            rises = np.where(diff_act == 1)[0] + 1
            falls = np.where(diff_act == -1)[0] + 1
            for idx in rises:
                if idx + 30 < len(sig) and act[idx:idx+25].all():
                    ss = float(np.median(sig[idx+15:idx+30]))
                    if ss > 5.0:
                        # Time to reach 63.2% of steady-state
                        target = 0.632 * ss
                        hit = np.where(sig[idx:idx+30] >= target)[0]
                        if len(hit) > 0:
                            rise_taus.append(float(hit[0]) * 0.1)
            for idx in falls:
                if idx >= 15 and idx + 30 < len(sig) and (act[idx:idx+20] == 0).all():
                    ss = float(np.median(sig[idx-15:idx]))
                    if ss > 5.0:
                        target = 0.368 * ss
                        hit = np.where(sig[idx:idx+30] <= target)[0]
                        if len(hit) > 0:
                            fall_taus.append(float(hit[0]) * 0.1)
            # Disc spin-up tau
            if tag == 'spread' and np.isfinite(rpm).any():
                rpm0 = np.nan_to_num(rpm, nan=0.0)
                for idx in rises:
                    if idx + 30 < len(rpm0) and act[idx:idx+25].all() and rpm0[max(0, idx-3)] < 200:
                        ss = float(np.median(rpm0[idx+15:idx+30]))
                        if ss > 600:
                            hit = np.where(rpm0[idx:idx+30] >= 0.632 * ss)[0]
                            if len(hit) > 0:
                                disc_rise_taus.append(float(hit[0]) * 0.1)

        m_dt = meta[(meta['drone_type'] == dt_name) & (meta['active_s'] > 5.0)]
        res[dt_name] = {
            'n_active_flights': int(len(m_dt)),
            'alt_active_p25_p50_p75_m': [round(float(x), 2) for x in np.nanpercentile(m_dt['alt_active_med_m'].dropna(), [25, 50, 75])] if len(m_dt['alt_active_med_m'].dropna()) >= 3 else None,
            'vxy_active_p25_p50_p75_ms': [round(float(x), 2) for x in np.nanpercentile(m_dt['vxy_active_med_ms'].dropna(), [25, 50, 75])] if len(m_dt['vxy_active_med_ms'].dropna()) >= 3 else None,
            'swath_p25_p50_p75_m': [round(float(x), 2) for x in np.nanpercentile(m_dt['swath_med_m'].dropna(), [25, 50, 75])] if len(m_dt['swath_med_m'].dropna()) >= 3 else None,
            'disc_or_nozzle_rpm_p50': round(float(np.nanmedian(m_dt['disc_or_nozzle_rpm_med'])), 1) if m_dt['disc_or_nozzle_rpm_med'].notna().any() else None,
            'auger_or_pump_rpm_p50': round(float(np.nanmedian(m_dt['auger_or_pump_rpm_med'])), 1) if m_dt['auger_or_pump_rpm_med'].notna().any() else None,
            'hatch_pct_p50': round(float(np.nanmedian(m_dt['hatch_pct_med'])), 1) if m_dt['hatch_pct_med'].notna().any() else None,
            'discharge_rate_kg_s_p25_p50_p75': [round(float(x), 4) for x in np.percentile(actual_rates_kg_s, [25, 50, 75])] if len(actual_rates_kg_s) >= 3 else None,
            'k_mass_per_auger_rpm_kg_s_per_rpm': round(float(np.median(k_auger_samples)), 6) if len(k_auger_samples) >= 3 else None,
            'k_mass_per_flow_unit': round(float(np.median(flow_mass_ratios)), 6) if len(flow_mass_ratios) >= 3 else None,
            'tau_rise_s_median': round(float(np.median(rise_taus)), 3) if len(rise_taus) >= 5 else None,
            'tau_fall_s_median': round(float(np.median(fall_taus)), 3) if len(fall_taus) >= 5 else None,
            'n_step_transitions': int(len(rise_taus) + len(fall_taus)),
            'tau_disc_spinup_s_median': round(float(np.median(disc_rise_taus)), 3) if len(disc_rise_taus) >= 3 else None,
        }
    return res


def select_benchmark_flights(meta: pd.DataFrame, n_pick: int = 12) -> List[Dict[str, Any]]:
    good = meta[
        (meta['active_s'] >= 30.0)
        & (meta['d_accum_kg'] >= 5.0)
        & (meta['span_x_m'] >= 20.0)
        & (meta['span_y_m'] >= 20.0)
        & (meta['alt_active_med_m'] >= 1.5)
        & (meta['alt_active_med_m'] <= 30.0)
        & (meta['vxy_active_med_ms'] >= 2.0)
        & np.isfinite(meta['soc_drop_pct']) & (meta['soc_drop_pct'] >= 3.0)
    ].copy()
    if len(good) == 0:
        good = meta[(meta['active_s'] >= 20.0) & (meta['d_accum_kg'] >= 3.0)].copy()
    # Stratified pick across drone_type and duration quantiles
    picked = []
    for dt_name, grp in good.groupby('drone_type'):
        grp = grp.sort_values('duration_s')
        k = max(2, min(len(grp), int(round(n_pick * len(grp) / max(len(good), 1)))))
        idxs = np.linspace(0, len(grp) - 1, k, dtype=int)
        for i in idxs:
            picked.append(grp.iloc[i].to_dict())
    return picked[:n_pick]


def main():
    out = {}
    for tag in ('spread', 'spray'):
        meta = pd.read_parquet(DATA_DIR / f'{tag}_10hz_index.parquet')
        df = pd.read_parquet(DATA_DIR / f'{tag}_10hz_trajectories.parquet')
        out[tag] = {
            'n_flights': int(len(meta)),
            'n_rows': int(len(df)),
            'power_calibration': fit_power_model(df, meta, tag),
            'actuator_calibration': identify_actuator_dynamics(df, meta, tag),
            'benchmark_flights': select_benchmark_flights(meta, n_pick=10),
        }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
