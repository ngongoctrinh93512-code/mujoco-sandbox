"""Systematic Parcel/Site-Level Comparison (Within-Parcel FE across Spread/Spray/Lift)
AND 5-Timescale Empirical Audit of Human Pilot Decision Failures
(Second / 10-Second / Minute / Hour / Daily) across ALL 218,674 real 10Hz flights!
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, '/data/agri_mujoco_sim')
from rl.analyze_three_task_skill_effort_tech import (  # noqa: E402
    BATT_KWH,
    DB_DIR,
    GEN_MAP,
    LIFT_CAP_KG,
    OUT_DIR,
    _fast_shard_lift,
    _fast_shard_spray,
    _fast_shard_spread,
    _zscore,
    within_pilot_fe_ols,
)


def make_site_id(lat: pd.Series, lon: pd.Series) -> pd.Series:
    """Quantize GPS to ~200m x 200m physical parcel/mountain-site grid cell."""
    la_q = np.floor(lat.to_numpy(dtype=float) * 500.0)
    lo_q = np.floor(lon.to_numpy(dtype=float) * 450.0)
    valid = np.isfinite(la_q) & np.isfinite(lo_q) & (lat.to_numpy(dtype=float) > 15.0)
    out = np.where(valid, [f'{int(a) if v else 0}_{int(b) if v else 0}' for a, b, v in zip(la_q, lo_q, valid)], '')
    return pd.Series(out, index=lat.index)


def extract_shard_latlon(shard_path: str) -> List[Dict[str, Any]]:
    df = pd.read_parquet(shard_path, columns=['rid', 'lat', 'lon'])
    rids = df['rid'].to_numpy()
    change = np.flatnonzero(rids[1:] != rids[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(df)]])
    lat = df['lat'].to_numpy(dtype=np.float64)
    lon = df['lon'].to_numpy(dtype=np.float64)
    out = []
    for s, e in zip(starts, ends):
        la = lat[s:e]
        lo = lon[s:e]
        ok = np.isfinite(la) & np.isfinite(lo) & (la > 15.0) & (la < 55.0) & (lo > 70.0) & (lo < 136.0)
        if ok.any():
            out.append({'rid': str(rids[s]), 'lat_med': float(np.median(la[ok])), 'lon_med': float(np.median(lo[ok]))})
    return out


def parcel_level_analysis(df: pd.DataFrame, task: str) -> Dict[str, Any]:
    """Systematic Parcel/Site-Level Comparison:
      1. Site FE vs Pilot FE Variance Decomposition
      2. Same-Parcel Multi-Pilot Gap (exact same 200m site flown by >=2 pilots!)
      3. Same-Parcel Manual vs Auto Gap (Within-Site FE!)
      4. Terrain / Complexity Stratification (Small/Fragmented vs Large/Flat for Spread/Spray; Gentle vs Steep Mountain for Lift)
    """
    sub = df[df['site_id'] != ''].copy()
    site_cnts = sub['site_id'].value_counts()
    sub_s = sub[sub['site_id'].isin(site_cnts[site_cnts >= 5].index)].copy()

    def _vdec_site_pilot(col: str) -> Dict[str, Any]:
        s = sub_s[['site_id', 'owner_hash', col]].dropna()
        if len(s) < 100:
            return {}
        ss_tot = float(((s[col] - s[col].mean()) ** 2).sum()) + 1e-12
        r2_site = 1.0 - float(((s[col] - s.groupby('site_id')[col].transform('mean')) ** 2).sum() / ss_tot)
        r2_pilot = 1.0 - float(((s[col] - s.groupby('owner_hash')[col].transform('mean')) ** 2).sum() / ss_tot)
        r2_sp = 1.0 - float(((s[col] - s.groupby(['site_id', 'owner_hash'])[col].transform('mean')) ** 2).sum() / ss_tot)
        return {
            'n_flights': int(len(s)),
            'n_sites_ge5': int(s['site_id'].nunique()),
            'r2_site_fe_pct': round(r2_site * 100.0, 1),
            'r2_pilot_fe_pct': round(r2_pilot * 100.0, 1),
            'r2_site_x_pilot_pct': round(r2_sp * 100.0, 1),
            'within_site_pilot_residual_pct': round((1.0 - r2_sp) * 100.0, 1),
        }

    # Multi-pilot sites (same exact physical parcel/site worked by >= 2 pilots, each >= 5 flights)
    ps_cnt = sub_s.groupby(['site_id', 'owner_hash']).size().reset_index(name='cnt')
    ps_ok = ps_cnt[ps_cnt['cnt'] >= 5]
    multi_sites = ps_ok.groupby('site_id').filter(lambda x: len(x) >= 2)['site_id'].unique()
    ms_df = sub_s[sub_s['site_id'].isin(multi_sites)].copy()

    same_site_pilot_gap = {'n_multi_pilot_sites': int(len(multi_sites)), 'n_flights': int(len(ms_df))}
    if len(multi_sites) >= 5:
        metric_cols = ['skill_z', 'effort_z', 'h_med_m', 'v_med_ms', 'theta_hat'] if task != 'lift' else ['skill_z', 'effort_z', 'ton_per_hr', 'dynamic_tension_std_kg', 'dwell_total_s']
        for mc in metric_cols:
            if mc not in ms_df.columns:
                continue
            pm = ms_df.groupby(['site_id', 'owner_hash'])[mc].mean().reset_index()
            spans = pm.groupby('site_id')[mc].agg(lambda x: float(x.max() - x.min()))
            same_site_pilot_gap[f'same_site_max_minus_min_{mc}_med'] = round(float(spans.median()), 3)
            same_site_pilot_gap[f'same_site_max_minus_min_{mc}_p75'] = round(float(spans.quantile(0.75)), 3)

    # Within-Site FE effect of Automation & Hardware Generation (holding exact physical parcel/mountain FIXED!)
    within_site_fe = {}
    for ycol in (['skill_z', 'effort_z', 'h_med_m', 'h_std_m', 'theta_hat'] if task != 'lift' else ['skill_z', 'effort_z', 'ton_per_hr', 'dynamic_tension_std_kg', 'dwell_total_s']):
        if ycol in sub_s.columns:
            within_site_fe[ycol] = within_pilot_fe_ols(sub_s[sub_s['gen_rank'] > 0], ycol, ['gen_rank', 'is_auto_bin'], fe_col='site_id')

    # Terrain / Site Complexity Stratification
    site_strata = {}
    if task != 'lift':
        # Proxy parcel fragmentation by site-level turn intensity / pass length (distance / duration vs turn_leak)
        s_agg = sub_s.groupby('site_id').agg(
            n=('rid', 'count'),
            h_med=('h_med_m', 'median'),
            v_med=('v_med_ms', 'median'),
            dist_med=('enu_horiz_dist_m', 'median'),
            straight_m=('straight_frac', 'mean'),
        )
        # Small/Fragmented (<500m horiz track or low straightness) vs Medium vs Large/Open
        sub_s = sub_s.merge(s_agg[['dist_med', 'straight_m']], on='site_id', how='left')
        sub_s['parcel_complexity'] = np.where(
            sub_s['straight_m'] < 0.75, 'Fragmented_Complex_Terrace',
            np.where(sub_s['dist_med'] >= 650.0, 'Large_Open_Flat_Block', 'Medium_Regular_Paddy')
        )
        for pc_lbl, g in sub_s.groupby('parcel_complexity'):
            site_strata[str(pc_lbl)] = {
                'n_flights': int(len(g)),
                'n_sites': int(g['site_id'].nunique()),
                'auto_share_pct': round(float(g['is_auto_bin'].mean() * 100.0), 1),
                'h_med_m': round(float(g['h_med_m'].median()), 2),
                'h_std_med_m': round(float(g['h_std_m'].median()), 3),
                'v_med_ms': round(float(g['v_med_ms'].median()), 2),
                'straight_pct': round(float(g['straight_frac'].mean() * 100.0), 1),
                'leak_pct': round(float((g['hover_leak_frac'] + g['turn_leak_frac']).mean() * 100.0), 2),
                'skill_mean': round(float(g['skill_z'].mean()), 3),
                'effort_mean': round(float(g['effort_z'].mean()), 3),
                'theta_hat_mean': round(float(g['theta_hat'].mean()), 3),
            }
    else:
        # Mountain slope complexity: vertical drop & horizontal radius
        sub_s['mountain_terrain'] = np.where(
            (sub_s['enu_max_h_m'] >= 100.0) | (sub_s['enu_max_r_m'] >= 450.0), 'Steep_Long_Mountain_Ridge',
            np.where((sub_s['enu_max_h_m'] <= 45.0) & (sub_s['enu_max_r_m'] <= 250.0), 'Gentle_Short_Slope', 'Medium_Hill_Slope')
        )
        for mt_lbl, g in sub_s.groupby('mountain_terrain'):
            site_strata[str(mt_lbl)] = {
                'n_flights': int(len(g)),
                'n_sites': int(g['site_id'].nunique()),
                'auto_share_pct': round(float(g['is_auto_bin'].mean() * 100.0), 1),
                'loaded_kg_med': round(float(g['loaded_kg_median'].median()), 1),
                'sway_std_kg_med': round(float(g['dynamic_tension_std_kg'].median()), 2),
                'dwell_s_med': round(float(g['dwell_total_s'].median()), 1),
                'ton_per_hr_med': round(float(g['ton_per_hr'].median()), 2),
                'wh_per_ton_km_med': round(float(g['wh_per_ton_km'].median()), 0),
                'soc_end_le15_pct': round(float((g['soc_end'] <= 15.0).mean() * 100.0), 1),
                'skill_mean': round(float(g['skill_z'].mean()), 3),
                'effort_mean': round(float(g['effort_z'].mean()), 3),
            }

    return {
        'variance_decomp_skill_site_vs_pilot': _vdec_site_pilot('skill_z'),
        'variance_decomp_effort_site_vs_pilot': _vdec_site_pilot('effort_z'),
        'same_site_multi_pilot_gap': same_site_pilot_gap,
        'within_site_fe_tech_effect': within_site_fe,
        'by_parcel_terrain_complexity': site_strata,
    }


def five_timescale_errors(df_sp: pd.DataFrame, df_sy: pd.DataFrame, df_lf: pd.DataFrame) -> Dict[str, Any]:
    """Quantify human pilot decision failures across ALL 5 time horizons with hard 10Hz empirical evidence."""
    out: Dict[str, Any] = {}

    # 1. SECOND-SCALE (0.1 - 3 s): micro-control, switch lag, altitude jitter, sling sway/jerk
    out['1_second_scale_0p1_to_3s'] = {
        'spread_active_hover_turn_leak_pct': {
            'mean_pct': round(float((df_sp['hover_leak_frac'] + df_sp['turn_leak_frac']).mean() * 100.0), 2),
            'p90_bad_pilots_pct': round(float((df_sp['hover_leak_frac'] + df_sp['turn_leak_frac']).quantile(0.90) * 100.0), 2),
            'flights_gt_15pct_leak': round(float(((df_sp['hover_leak_frac'] + df_sp['turn_leak_frac']) > 0.15).mean() * 100.0), 1),
            'rl_benchmark_pct': 0.0,
        },
        'spray_active_hover_turn_leak_pct': {
            'mean_pct': round(float((df_sy['hover_leak_frac'] + df_sy['turn_leak_frac']).mean() * 100.0), 2),
            'p90_bad_pilots_pct': round(float((df_sy['hover_leak_frac'] + df_sy['turn_leak_frac']).quantile(0.90) * 100.0), 2),
            'flights_gt_15pct_leak': round(float(((df_sy['hover_leak_frac'] + df_sy['turn_leak_frac']) > 0.15).mean() * 100.0), 1),
            'rl_benchmark_pct': 0.0,
        },
        'altitude_jitter_manual_vs_auto_m': {
            'spread_manual_h_std_med': round(float(df_sp[df_sp['is_auto_bin'] == 0]['h_std_m'].median()), 3),
            'spread_auto_h_std_med': round(float(df_sp[df_sp['is_auto_bin'] == 1]['h_std_m'].median()), 3),
            'spray_manual_h_std_med': round(float(df_sy[df_sy['is_auto_bin'] == 0]['h_std_m'].median()), 3),
            'spray_auto_h_std_med': round(float(df_sy[df_sy['is_auto_bin'] == 1]['h_std_m'].median()), 3),
        },
        'lift_sling_sway_and_jerk': {
            'sway_std_kg_p10_best': round(float(df_lf['dynamic_tension_std_kg'].quantile(0.10)), 2),
            'sway_std_kg_med': round(float(df_lf['dynamic_tension_std_kg'].median()), 2),
            'sway_std_kg_p90_worst': round(float(df_lf['dynamic_tension_std_kg'].quantile(0.90)), 2),
            'sway_severe_gt5kg_pct': round(float((df_lf['dynamic_tension_std_kg'] > 5.0).mean() * 100.0), 1),
            'jerk_rms_p10_best': round(float(df_lf['jerk_rms_ms3'].quantile(0.10)), 2),
            'jerk_rms_p90_worst': round(float(df_lf['jerk_rms_ms3'].quantile(0.90)), 2),
        },
    }

    # 2. TEN-SECOND SCALE (5 - 30 s): hook/drop hover dwell, crooked passes, pass speed dispersion
    out['2_ten_second_scale_5_to_30s'] = {
        'lift_hook_plus_drop_dwell_s': {
            'p10_fast_expert_s': round(float(df_lf['dwell_total_s'].quantile(0.10)), 1),
            'median_s': round(float(df_lf['dwell_total_s'].median()), 1),
            'p90_slow_waste_s': round(float(df_lf['dwell_total_s'].quantile(0.90)), 1),
            'flights_gt_60s_dwell_pct': round(float((df_lf['dwell_total_s'] > 60.0).mean() * 100.0), 1),
        },
        'pass_straightness_p10_vs_p90_pct': {
            'spread_p10_crooked_pct': round(float(df_sp['straight_frac'].quantile(0.10) * 100.0), 1),
            'spread_p90_straight_pct': round(float(df_sp['straight_frac'].quantile(0.90) * 100.0), 1),
            'spray_p10_crooked_pct': round(float(df_sy['straight_frac'].quantile(0.10) * 100.0), 1),
            'spray_p90_straight_pct': round(float(df_sy['straight_frac'].quantile(0.90) * 100.0), 1),
        },
        'speed_instability_v_cv': {
            'spread_v_cv_med': round(float(df_sp['v_cv'].median()), 3),
            'spread_v_cv_p90': round(float(df_sp['v_cv'].quantile(0.90)), 3),
            'spray_v_cv_med': round(float(df_sy['v_cv'].median()), 3),
            'spray_v_cv_p90': round(float(df_sy['v_cv'].quantile(0.90)), 3),
        },
    }

    # 3. MINUTE SCALE (1 - 15 min): sortie height/speed shirking, dead-weight return, SOC over-discharge / under-utilization, ground turnaround!
    def _turnaround_stats(df: pd.DataFrame) -> Dict[str, Any]:
        s = df[['owner_hash', 'work_date', 'start_ts_ms', 'duration_s']].dropna().sort_values(['owner_hash', 'start_ts_ms'])
        same_pd = (s['owner_hash'].values[1:] == s['owner_hash'].values[:-1]) & (s['work_date'].values[1:] == s['work_date'].values[:-1])
        gap_s = (s['start_ts_ms'].values[1:] - s['start_ts_ms'].values[:-1]) / 1000.0 - s['duration_s'].values[:-1]
        g_ok = gap_s[same_pd & (gap_s >= 15.0) & (gap_s <= 600.0)]
        if len(g_ok) < 50:
            return {}
        return {
            'n_turnarounds': int(len(g_ok)),
            'p10_fast_s': round(float(np.percentile(g_ok, 10)), 1),
            'median_s': round(float(np.median(g_ok)), 1),
            'p90_slow_s': round(float(np.percentile(g_ok, 90)), 1),
            'slow_gt_180s_pct': round(float((g_ok > 180.0).mean() * 100.0), 1),
        }

    out['3_minute_scale_1_to_15min'] = {
        'spread_excessive_height_and_dead_return': {
            'h_gt_6m_pct': round(float((df_sp['h_med_m'] > 6.0).mean() * 100.0), 1),
            'h_gt_8m_pct': round(float((df_sp['h_med_m'] > 8.0).mean() * 100.0), 1),
            'dead_return_gt5kg_pct': round(float((df_sp['end_kg'].dropna() > 5.0).mean() * 100.0), 1),
            'dead_return_gt10kg_pct': round(float((df_sp['end_kg'].dropna() > 10.0).mean() * 100.0), 1),
            'dead_return_med_kg': round(float(df_sp['end_kg'].dropna().median()), 2),
        },
        'spray_high_drift_and_fast_rush': {
            'h_gt_3p5m_drift_risk_pct': round(float((df_sy['h_med_m'] > 3.5).mean() * 100.0), 1),
            'h_gt_5m_severe_drift_pct': round(float((df_sy['h_med_m'] > 5.0).mean() * 100.0), 1),
            'v_gt_6p5ms_rush_pct': round(float((df_sy['v_med_ms'] > 6.5).mean() * 100.0), 1),
        },
        'lift_battery_and_payload_errors': {
            'soc_overdischarge_le15pct': round(float((df_lf['soc_end'] <= 15.0).mean() * 100.0), 1),
            'soc_severe_le10pct': round(float((df_lf['soc_end'] <= 10.0).mean() * 100.0), 1),
            'soc_conservative_waste_ge40pct': round(float((df_lf['soc_end'] >= 40.0).mean() * 100.0), 1),
            'underloaded_lt65pct_cap': round(float((df_lf['load_util'] < 0.65).mean() * 100.0), 1),
            'overloaded_gt100pct_cap': round(float((df_lf['load_util'] > 1.00).mean() * 100.0), 1),
        },
        'ground_turnaround_s': {
            'spread': _turnaround_stats(df_sp),
            'spray': _turnaround_stats(df_sy),
            'lift': _turnaround_stats(df_lf),
        },
    }

    # 4. HOUR SCALE (0.5 - 4 h): Within-pilot-day shift fatigue (sortie #1-10 vs #21-40 vs #41+)!
    def _fatigue_analysis(df: pd.DataFrame, task: str) -> Dict[str, Any]:
        s = df.sort_values(['owner_hash', 'work_date', 'start_ts_ms']).copy()
        s['sortie_seq'] = s.groupby(['owner_hash', 'work_date']).cumcount() + 1
        s['shift_bin'] = pd.cut(s['sortie_seq'], bins=[0, 10, 25, 45, 500], labels=['Early_1_10', 'Mid_11_25', 'Late_26_45', 'Exhausted_46plus'])
        res = {}
        for sb, g in s.groupby('shift_bin', observed=False):
            if len(g) < 50: continue
            d = {'n': int(len(g)), 'skill_z': round(float(g['skill_z'].mean()), 3), 'effort_z': round(float(g['effort_z'].mean()), 3)}
            if task != 'lift':
                d['h_med_m'] = round(float(g['h_med_m'].median()), 2)
                d['leak_pct'] = round(float((g['hover_leak_frac'] + g['turn_leak_frac']).mean() * 100.0), 2)
            else:
                d['sway_med'] = round(float(g['dynamic_tension_std_kg'].median()), 2)
                d['dwell_med'] = round(float(g['dwell_total_s'].median()), 1)
                d['soc_le15_pct'] = round(float((g['soc_end'] <= 15.0).mean() * 100.0), 1)
            res[str(sb)] = d
        # Within-pilot-day FE regression on sortie_seq_10 (per +10 sorties in same shift!)
        s['pilot_day'] = s['owner_hash'] + '_' + s['work_date'].astype(str)
        s['seq_10'] = s['sortie_seq'] / 10.0
        fe_sk = within_pilot_fe_ols(s, 'skill_z', ['seq_10'], fe_col='pilot_day')
        fe_ef = within_pilot_fe_ols(s, 'effort_z', ['seq_10'], fe_col='pilot_day')
        return {'by_shift_bin': res, 'within_day_fe_per_10_sorties': {'skill_z': fe_sk.get('coefs', {}), 'effort_z': fe_ef.get('coefs', {})}}

    out['4_hour_scale_0p5_to_4h_shift_fatigue'] = {
        'spread': _fatigue_analysis(df_sp, 'spread'),
        'spray': _fatigue_analysis(df_sy, 'spray'),
        'lift': _fatigue_analysis(df_lf, 'lift'),
    }

    # 5. DAILY SCALE (1 day / cross-day): Midday heat/wind spraying (11:00-15:00 BJT), RTK outage days, daily airborne utilization!
    def _daily_patterns(df: pd.DataFrame, task: str) -> Dict[str, Any]:
        ts_bjt = pd.to_datetime(df['start_ts_ms'], unit='ms', utc=True) + pd.Timedelta(hours=8)
        hr = ts_bjt.dt.hour
        midday = (hr >= 11) & (hr <= 14)
        morning = (hr >= 5) & (hr <= 9)
        evening = (hr >= 16) & (hr <= 19)
        night = (hr >= 20) | (hr <= 4)

        # Daily utilization: sum(flight duration) / (last_end - first_start) on days with >= 5 sorties
        dg = df.groupby(['owner_hash', 'work_date']).agg(
            n_sorties=('rid', 'count'),
            air_s=('duration_s', 'sum'),
            t0=('start_ts_ms', 'min'),
            t1=('start_ts_ms', 'max'),
            n_sites=('site_id', 'nunique'),
            rtk_bad=('rtk_fix_frac', lambda x: float((x < 0.8).mean())),
        )
        dg = dg[dg['n_sorties'] >= 5].copy()
        dg['span_s'] = ((dg['t1'] - dg['t0']) / 1000.0).clip(lower=600.0)
        dg['air_util_pct'] = (dg['air_s'] / dg['span_s'] * 100.0).clip(0, 100)

        res = {
            'time_of_day_share_pct': {
                'morning_05_09': round(float(morning.mean() * 100.0), 1),
                'midday_high_evap_11_15': round(float(midday.mean() * 100.0), 1),
                'evening_16_19': round(float(evening.mean() * 100.0), 1),
                'night_20_04': round(float(night.mean() * 100.0), 1),
            },
            'daily_shift_stats_ge5_sorties': {
                'n_pilot_days': int(len(dg)),
                'sorties_per_day_med': round(float(dg['n_sorties'].median()), 1),
                'sorties_per_day_p90': round(float(dg['n_sorties'].quantile(0.90)), 1),
                'air_hours_per_day_med': round(float(dg['air_s'].median() / 3600.0), 2),
                'airborne_utilization_med_pct': round(float(dg['air_util_pct'].median()), 1),
                'multi_site_days_ge2_pct': round(float((dg['n_sites'] >= 2).mean() * 100.0), 1),
            },
        }
        if task != 'lift':
            res['midday_vs_morning_h_med_m'] = {
                'morning_h_m': round(float(df.loc[morning, 'h_med_m'].median()), 2) if morning.any() else None,
                'midday_h_m': round(float(df.loc[midday, 'h_med_m'].median()), 2) if midday.any() else None,
                'night_h_m': round(float(df.loc[night, 'h_med_m'].median()), 2) if night.any() else None,
            }
        else:
            res['rtk_degraded_flights_lt80pct'] = round(float((df['rtk_fix_frac'] < 0.80).mean() * 100.0), 1)
            res['extreme_overload_days_ge35_sorties_pct'] = round(float((dg['n_sorties'] >= 35).mean() * 100.0), 1)
        return res

    out['5_daily_scale_1day_and_weather_routing'] = {
        'spread': _daily_patterns(df_sp, 'spread'),
        'spray': _daily_patterns(df_sy, 'spray'),
        'lift': _daily_patterns(df_lf, 'lift'),
    }
    return out


def main():
    t0 = time.time()
    print('=== Running Parcel-Level Systematic Comparison + 5-Timescale Error Audit (218k flights) ===', flush=True)
    fi = pd.read_parquet(DB_DIR / 'flights_index.parquet')
    fi['gen_label'] = fi['drone_type'].map(lambda d: GEN_MAP.get(str(d), ('Other', 0, 50.0))[0])
    fi['gen_rank'] = fi['drone_type'].map(lambda d: GEN_MAP.get(str(d), ('Other', 0, 50.0))[1])
    fi['batt_kwh'] = fi['drone_type'].map(lambda d: BATT_KWH.get(str(d), 2.15))

    sp_shards = [str(p) for p in sorted((DB_DIR / 'trajectories_spread').glob('part_*.parquet'))]
    sy_shards = [str(p) for p in sorted((DB_DIR / 'trajectories_spray').glob('part_*.parquet'))]
    lf_shards = [str(p) for p in sorted((DB_DIR / 'trajectories_lift').glob('part_*.parquet'))]

    sp_rows, sy_rows, lf_rows, ll_rows = [], [], [], []
    with cf.ProcessPoolExecutor(max_workers=24) as ex:
        for ch in ex.map(_fast_shard_spread, sp_shards, chunksize=2): sp_rows.extend(ch)
        for ch in ex.map(_fast_shard_spray, sy_shards, chunksize=2): sy_rows.extend(ch)
        for ch in ex.map(_fast_shard_lift, lf_shards, chunksize=2): lf_rows.extend(ch)
        for ch in ex.map(extract_shard_latlon, sp_shards + sy_shards + lf_shards, chunksize=4): ll_rows.extend(ch)
    print(f'Extracted all features + lat/lon for {len(ll_rows):,} flights in {time.time()-t0:.1f}s', flush=True)

    ll_df = pd.DataFrame(ll_rows).drop_duplicates('rid')
    fi_cols = ['rid', 'owner_hash', 'drone_type', 'gen_label', 'gen_rank', 'batt_kwh', 'work_date', 'start_ts_ms',
               'duration_s', 'enu_horiz_dist_m', 'enu_vert_dist_m', 'enu_max_r_m', 'enu_max_h_m', 'rtk_fix_frac',
               'soc_start', 'soc_end', 'n_load_laps', 'hook_dwell_median_s', 'drop_dwell_median_s',
               'loaded_kg_median', 'loaded_kg_max', 'dynamic_tension_std_kg']
    fi_m = fi[fi_cols].merge(ll_df, on='rid', how='left')
    fi_m['site_id'] = make_site_id(fi_m['lat_med'], fi_m['lon_med'])

    df_sp = pd.DataFrame(sp_rows).merge(fi_m, on='rid', how='inner')
    df_sy = pd.DataFrame(sy_rows).merge(fi_m, on='rid', how='inner')
    df_lf = pd.DataFrame(lf_rows).merge(fi_m, on='rid', how='inner')

    # Recompute exact same Skill & Effort indices
    thetas = np.linspace(0.0, 1.0, 101)
    df_sp['is_auto_bin'] = (df_sp['auto_frac'].fillna(0) >= 0.5).astype(int)
    df_sp['skill_z'] = -0.30*_zscore(df_sp['h_std_m'].clip(0,4)) - 0.20*_zscore(df_sp['v_cv'].clip(0,1.5)) + 0.30*_zscore(df_sp['straight_frac']) - 0.20*_zscore(df_sp['turn_leak_frac'].clip(0,0.5))
    df_sp['effort_z'] = -0.50*_zscore((df_sp['h_med_m']-3.25).clip(-1,10).abs()) - 0.25*_zscore((df_sp['rpm_med'].fillna(850)-850).clip(-200,600)) - 0.25*_zscore(df_sp['hover_leak_frac'].clip(0,0.5))
    h_fr, l_fr = 3.0 + 5.0*np.exp(-5*thetas), 2.5 + 11.5*np.exp(-4*thetas)
    df_sp['theta_hat'] = thetas[np.argmin(1.5*((h_fr[None,:]-df_sp['h_med_m'].to_numpy()[:,None])/1.5)**2 + ((l_fr[None,:]-((df_sp['hover_leak_frac']+df_sp['turn_leak_frac']).to_numpy()*100)[:,None])/4.0)**2, axis=1)]

    df_sy['is_auto_bin'] = (df_sy['auto_frac'].fillna(0) >= 0.5).astype(int)
    df_sy['skill_z'] = -0.30*_zscore(df_sy['h_std_m'].clip(0,3.5)) - 0.20*_zscore(df_sy['v_cv'].clip(0,1.5)) + 0.30*_zscore(df_sy['straight_frac']) - 0.20*_zscore(df_sy['turn_leak_frac'].clip(0,0.5))
    df_sy['effort_z'] = -0.50*_zscore((df_sy['h_med_m']-2.4).clip(0,8)) - 0.30*_zscore((df_sy['v_med_ms']-4.5).clip(0,7)) - 0.20*_zscore(df_sy['hover_leak_frac'].clip(0,0.5))
    h_sy_fr, v_sy_fr = 2.4 + 2.8*np.exp(-4.5*thetas), 4.5 + 3.5*np.exp(-4*thetas)
    df_sy['theta_hat'] = thetas[np.argmin(1.5*((h_sy_fr[None,:]-df_sy['h_med_m'].to_numpy()[:,None])/1.0)**2 + ((v_sy_fr[None,:]-df_sy['v_med_ms'].to_numpy()[:,None])/1.5)**2, axis=1)]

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
    df_lf['dwell_total_s'] = (df_lf['hook_dwell_median_s'].fillna(df_lf['hook_dwell_median_s'].median()) + df_lf['drop_dwell_median_s'].fillna(df_lf['drop_dwell_median_s'].median())).clip(2.0, 120.0)
    df_lf['skill_z'] = -0.30*_zscore(df_lf['dynamic_tension_std_kg'].fillna(df_lf['dynamic_tension_std_kg'].median()).clip(0,15)) - 0.25*_zscore(df_lf['jerk_rms_ms3'].fillna(df_lf['jerk_rms_ms3'].median()).clip(0,20)) - 0.25*_zscore(df_lf['dwell_total_s']) - 0.20*_zscore(np.log(df_lf['wh_per_ton_km']))
    df_lf['effort_z'] = 0.40*_zscore(df_lf['load_util']) + 0.35*_zscore(df_lf['cruise_v_med_ms'].clip(2,16)) + 0.25*_zscore(df_lf['soc_drop'])

    parcel_res = {
        'spread': parcel_level_analysis(df_sp, 'spread'),
        'spray': parcel_level_analysis(df_sy, 'spray'),
        'lift': parcel_level_analysis(df_lf, 'lift'),
    }
    timescale_res = five_timescale_errors(df_sp, df_sy, df_lf)

    final = {
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_s': round(time.time() - t0, 1),
        'parcel_site_systematic_comparison': parcel_res,
        'five_timescale_human_decision_errors': timescale_res,
    }
    out_p = OUT_DIR / 'parcel_and_5timescale_errors_report.json'
    out_p.write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n=== SAVED PARCEL + 5-TIMESCALE REPORT ({time.time()-t0:.1f}s): {out_p} ===', flush=True)
    print(json.dumps(final, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
