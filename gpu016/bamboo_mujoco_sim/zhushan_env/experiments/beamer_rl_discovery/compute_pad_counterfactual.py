#!/usr/bin/env python3
"""Compute pad-placement counterfactuals and 2D (d_m, dh_m) integer-lap cliff map.

Grounded strictly in:
  - Track 1 20-site 500 Hz MuJoCo 1-lap table (mujoco_1lap_table_20sites_T100S.json)
  - Track 1 20-site verified results (results_20sites_500hz.json)
  - Track 3 aligned reduced-order physics engine (zhushan_env.env_gym)
  - Exact piecewise-linear LiPo voltage-sag knee (v5_wh_to_soc_drop: 20.4/18.0 Wh/pp @ 55% SoC)
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, '/data/bamboo_mujoco_sim')
from zhushan_env import env_gym, site_library
from v5_irl.mujoco_v5.airframes_v5 import v5_wh_to_soc_drop

ROOT = pathlib.Path('/data/bamboo_mujoco_sim/zhushan_env/experiments')
TRACK1_DIR = ROOT / 'track1_20sites_multipilot'
OUT_DIR = ROOT / 'beamer_rl_discovery'
FIG_DIR = OUT_DIR / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

START_SOC = 98.0
PLAN_SOC_FLOOR = 15.8
HARD_SOC_FLOOR = 15.0
LOADS_KG = [60.0, 75.0, 93.4]
SPEEDS_MS = [9.5, 11.2, 12.6]


def load_inputs():
    r20 = json.loads((TRACK1_DIR / 'results_20sites_500hz.json').read_text())
    tbl = json.loads((TRACK1_DIR / 'mujoco_1lap_table_20sites_T100S.json').read_text())
    manifest = {s['site_id']: s for s in site_library.load_site_manifest()}
    return r20, tbl, manifest


def fit_500hz_surface(tbl: List[Dict[str, Any]], manifest: Dict[str, Any]) -> Dict[Tuple[float, float], Dict[str, Any]]:
    """Fit 20-site 500 Hz OLS response surfaces: e_wh, tau_s = f(1, d_m, dh+, dh-)."""
    clean = [
        r for r in tbl
        if r['ok'] and r['swing_deg'] < 30.0 and r['min_clearance_m'] > 3.0
        and r['q_kg'] in LOADS_KG and r['v_ms'] in SPEEDS_MS
    ]
    models: Dict[Tuple[float, float], Dict[str, Any]] = {}
    for q in LOADS_KG:
        for v in SPEEDS_MS:
            sub = [r for r in clean if abs(r['q_kg'] - q) < 0.05 and abs(r['v_ms'] - v) < 0.05]
            d = np.array([manifest[r['scene_id']]['d_m'] for r in sub], dtype=float)
            dh = np.array([manifest[r['scene_id']]['dh_m'] for r in sub], dtype=float)
            X = np.column_stack([np.ones_like(d), d, np.maximum(dh, 0.0), np.minimum(dh, 0.0)])
            e = np.array([r['e_wh'] for r in sub], dtype=float)
            t = np.array([r['tau_s'] for r in sub], dtype=float)
            be, *_ = np.linalg.lstsq(X, e, rcond=None)
            bt, *_ = np.linalg.lstsq(X, t, rcond=None)
            pe, pt = X @ be, X @ bt
            r2_e = float(1.0 - np.sum((e - pe) ** 2) / np.sum((e - e.mean()) ** 2))
            r2_t = float(1.0 - np.sum((t - pt) ** 2) / np.sum((t - t.mean()) ** 2))
            models[(q, v)] = {
                'n': len(sub),
                'beta_e': [float(x) for x in be],
                'beta_t': [float(x) for x in bt],
                'r2_e': round(r2_e, 4),
                'r2_t': round(r2_t, 4),
                'mae_e_wh': round(float(np.mean(np.abs(e - pe))), 2),
                'mae_t_s': round(float(np.mean(np.abs(t - pt))), 2),
            }
    return models


def eval_ols(models, q: float, v: float, d_m: float, dh_m: float) -> Tuple[float, float]:
    m = models[(q, v)]
    x = np.array([1.0, d_m, max(dh_m, 0.0), min(dh_m, 0.0)], dtype=float)
    tau_s = float(np.dot(x, m['beta_t']))
    e_wh = float(np.dot(x, m['beta_e']))
    return tau_s, e_wh


def eval_reduced(env: env_gym.ZhushanSlingEnv, s_meta: Dict[str, Any], q: float, v: float, d_m: float, dh_m: float) -> Tuple[float, float]:
    env.d_m = float(d_m)
    env.dh_m = float(dh_m)
    env.slope_far_deg = float(s_meta['slope_far_deg'])
    env.elev_base_m = float(s_meta['elev_base_m'] + (s_meta['dh_m'] - dh_m))
    env.wind_ms = 2.0
    tau_b, e_b = env_gym.pl.predict_lap_physics(
        env.d_m, env.dh_m, env.slope_far_deg, env.elev_base_m, 2.0, float(q), env._phi
    )
    tm, em = env._compute_aero_speed_multipliers(float(tau_b), float(q), float(v) / 11.2)
    return float(tau_b) * float(tm), float(e_b) * float(em)


def eval_schedule(schedule: List[Tuple[float, float]], lap_lookup: Dict[Tuple[float, float], Tuple[float, float]], econ: Dict[str, Any]) -> Dict[str, Any]:
    soc = START_SOC
    t_flight = 0.0
    total_kg = 0.0
    total_e_wh = 0.0
    total_rev = 0.0
    total_time_cost = 0.0
    total_elec_cost = 0.0
    for q, v in schedule:
        tau_s, e_wh = lap_lookup[(q, v)]
        dsoc = float(v5_wh_to_soc_drop(e_wh, soc, nominal_kwh=econ['nominal_kwh']))
        soc -= dsoc
        t_flight += tau_s
        total_kg += q
        total_e_wh += e_wh
        total_rev += econ['rev_yuan_per_ton'] * (q / 1000.0)
        total_time_cost += econ['w_time_yuan_h'] * (tau_s / 3600.0)
        total_elec_cost += econ['c_elec_yuan_kwh'] * (e_wh / 1000.0)
    swap_cost = econ['c_swap_yuan'] + econ['w_time_yuan_h'] * (econ['tau_swap_s'] / 3600.0)
    total_cost = total_time_cost + total_elec_cost + swap_cost
    net_profit = total_rev - total_cost
    total_time_s = t_flight + econ['tau_swap_s']
    pph = net_profit / (total_time_s / 3600.0) if total_time_s > 0 else 0.0
    yuan_per_ton = total_cost / (total_kg / 1000.0) if total_kg > 0 else 0.0
    ton_per_hour = (total_kg / 1000.0) / (total_time_s / 3600.0) if total_time_s > 0 else 0.0
    return {
        'n_laps': len(schedule),
        'schedule': [[q, v] for q, v in schedule],
        'total_kg': round(total_kg, 1),
        'flight_s': round(t_flight, 1),
        'total_time_s': round(total_time_s, 1),
        'end_soc_pct': round(soc, 2),
        'total_e_wh': round(total_e_wh, 1),
        'net_profit_yuan': round(net_profit, 2),
        'profit_per_hour': round(pph, 2),
        'yuan_per_ton': round(yuan_per_ton, 2),
        'ton_per_hour': round(ton_per_hour, 3),
    }


def optimize_field3x3(lap_lookup: Dict[Tuple[float, float], Tuple[float, float]], econ: Dict[str, Any], allowed_gears: List[Tuple[float, float]], soc_floor: float = PLAN_SOC_FLOOR, max_laps: int = 7) -> Dict[str, Any]:
    """Exact search over non-decreasing/multisets of gears (order doesn't change total_e_wh under piecewise knee? Wait: order DOES affect knee slightly -> search sorted schedules & exact best permutation of heavy/light!)."""
    # Actually under piecewise linear LiPo sag (20.4 above 55%, 18.0 below 55%), total_dsoc depends ONLY on total_e_wh!
    # Proof: any energy spent above 55% uses 20.4 Wh/pp (up to (98-55)*20.4 = 877.2 Wh), and remaining energy uses 18.0 Wh/pp!
    # So total_dsoc is strictly a function of sum(e_wh) — permutation-invariant!
    best = None
    gears = list(allowed_gears)

    def dfs(idx: int, cur_sched: List[Tuple[float, float]], cur_soc: float):
        nonlocal best
        if cur_sched:
            ev = eval_schedule(cur_sched, lap_lookup, econ)
            if best is None or ev['profit_per_hour'] > best['profit_per_hour'] + 1e-6:
                best = ev
        if len(cur_sched) >= max_laps:
            return
        for i in range(idx, len(gears)):
            q, v = gears[i]
            _, e_wh = lap_lookup[(q, v)]
            dsoc = float(v5_wh_to_soc_drop(e_wh, cur_soc, nominal_kwh=econ['nominal_kwh']))
            if cur_soc - dsoc >= soc_floor - 1e-6:
                cur_sched.append((q, v))
                dfs(i, cur_sched, cur_soc - dsoc)
                cur_sched.pop()

    dfs(0, [], START_SOC)
    return best


def optimize_greedy(lap_lookup: Dict[Tuple[float, float], Tuple[float, float]], econ: Dict[str, Any], v_std: float = 11.2, soc_floor: float = PLAN_SOC_FLOOR) -> Dict[str, Any]:
    sched = []
    soc = START_SOC
    q = 93.4
    _, e_wh = lap_lookup[(q, v_std)]
    while len(sched) < 7:
        dsoc = float(v5_wh_to_soc_drop(e_wh, soc, nominal_kwh=econ['nominal_kwh']))
        if soc - dsoc >= soc_floor - 1e-6:
            sched.append((q, v_std))
            soc -= dsoc
        else:
            break
    return eval_schedule(sched, lap_lookup, econ)


def main():
    r20, tbl, manifest = load_inputs()
    econ = r20['econ_params_T100S']
    r20_map = {s['site_id']: s for s in r20['per_site_verified_20sites']}
    tbl_map = {(r['scene_id'], r['q_kg'], r['v_ms']): r for r in tbl if r['ok'] and r['swing_deg'] < 30.0 and r['min_clearance_m'] > 3.0}

    ols_models = fit_500hz_surface(tbl, manifest)
    env = env_gym.ZhushanSlingEnv(backend='reduced', airframe='T100S', scene_id='A0060_S0047')

    # Target cliff-edge sites requested + interesting scenarios
    # Note: dh_m = elev_far - elev_base. Raising landing pad by +dz decreases dh_m by dz (for uphill sites dh > 0).
    # For downhill sites (dh < 0), pad is above pickup; moving along road decreases d_m (and lowering pad reduces |dh|).
    scenarios_spec = [
        {
            'site_id': 'A0048_S0035',
            'label_cn': '竹山中距缓坡断崖 (3→4趟)',
            'moves': [
                {'name': 'road_closer_40m', 'desc': '沿路拉近 40 m', 'delta_d_m': -40.0, 'delta_pad_elev_m': 0.0},
                {'name': 'road_closer_60m', 'desc': '沿路拉近 60 m', 'delta_d_m': -60.0, 'delta_pad_elev_m': 0.0},
                {'name': 'road_closer_80m', 'desc': '沿路拉近 80 m', 'delta_d_m': -80.0, 'delta_pad_elev_m': 0.0},
            ],
        },
        {
            'site_id': 'A0023_S0006',
            'label_cn': '陡坡中距高差断崖 (3→4趟)',
            'moves': [
                {'name': 'road_closer_50m', 'desc': '沿路拉近 50 m', 'delta_d_m': -50.0, 'delta_pad_elev_m': 0.0},
                {'name': 'pad_up_30m', 'desc': '起降点抬高 30 m', 'delta_d_m': 0.0, 'delta_pad_elev_m': 30.0},
                {'name': 'closer_50m_up_30m', 'desc': '拉近 50 m + 抬高 30 m', 'delta_d_m': -50.0, 'delta_pad_elev_m': 30.0},
                {'name': 'closer_80m_up_40m', 'desc': '拉近 80 m + 抬高 40 m', 'delta_d_m': -80.0, 'delta_pad_elev_m': 40.0},
            ],
        },
        {
            'site_id': 'A0058_S0132',
            'label_cn': '极端长陡坡断崖 (2→3趟)',
            'moves': [
                {'name': 'road_closer_60m', 'desc': '沿路拉近 60 m', 'delta_d_m': -60.0, 'delta_pad_elev_m': 0.0},
                {'name': 'road_closer_80m', 'desc': '沿路拉近 80 m', 'delta_d_m': -80.0, 'delta_pad_elev_m': 0.0},
                {'name': 'closer_60m_up_30m', 'desc': '拉近 60 m + 抬高 30 m', 'delta_d_m': -60.0, 'delta_pad_elev_m': 30.0},
                {'name': 'closer_80m_up_40m', 'desc': '拉近 80 m + 抬高 40 m', 'delta_d_m': -80.0, 'delta_pad_elev_m': 40.0},
            ],
        },
        {
            'site_id': 'A0034_S0115',
            'label_cn': '短距陡坡高频断崖 (4→5趟)',
            'moves': [
                {'name': 'road_closer_40m', 'desc': '沿路拉近 40 m', 'delta_d_m': -40.0, 'delta_pad_elev_m': 0.0},
                {'name': 'road_closer_60m', 'desc': '沿路拉近 60 m', 'delta_d_m': -60.0, 'delta_pad_elev_m': 0.0},
                {'name': 'closer_40m_lower_20m', 'desc': '拉近 40 m + 降高差 20 m', 'delta_d_m': -40.0, 'delta_pad_elev_m': -20.0},
            ],
        },
        {
            'site_id': 'A0058_S0019',
            'label_cn': '缓坡短距断崖 (4→5趟)',
            'moves': [
                {'name': 'road_closer_40m', 'desc': '沿路拉近 40 m', 'delta_d_m': -40.0, 'delta_pad_elev_m': 0.0},
                {'name': 'road_closer_60m', 'desc': '沿路拉近 60 m', 'delta_d_m': -60.0, 'delta_pad_elev_m': 0.0},
            ],
        },
        {
            'site_id': 'A0029_S0014',
            'label_cn': '陡坡长距断崖 (3→4趟)',
            'moves': [
                {'name': 'closer_60m_up_30m', 'desc': '拉近 60 m + 抬高 30 m', 'delta_d_m': -60.0, 'delta_pad_elev_m': 30.0},
                {'name': 'closer_80m_up_40m', 'desc': '拉近 80 m + 抬高 40 m', 'delta_d_m': -80.0, 'delta_pad_elev_m': 40.0},
            ],
        },
    ]

    move_cost_yuan_nominal = 10.0  # 15 min @ 40.01 RMB/h = 10.00 RMB (range 10-15 min -> 6.67-10.00 RMB)
    move_cost_range = [round(econ['w_time_yuan_h'] * (10.0 / 60.0), 2), round(econ['w_time_yuan_h'] * (15.0 / 60.0), 2)]

    site_results = []
    for spec in scenarios_spec:
        sid = spec['site_id']
        s_meta = manifest[sid]
        s_ver = r20_map[sid]
        d0 = float(s_meta['d_m'])
        dh0 = float(s_meta['dh_m'])
        soc_floor = float(s_ver['plan_soc_floor_used'])

        # Valid gears for this site from 500 Hz MuJoCo table
        base_gears = [(q, v) for q in LOADS_KG for v in SPEEDS_MS if (sid, q, v) in tbl_map]
        # Build baseline 500 Hz anchored lookup
        base_lookup = {
            (q, v): (float(tbl_map[(sid, q, v)]['tau_s']), float(tbl_map[(sid, q, v)]['e_wh']))
            for (q, v) in base_gears
        }
        base_rl = optimize_field3x3(base_lookup, econ, base_gears, soc_floor=soc_floor)
        # Note: for A0058_S0132, v=11.2 had terrain snag at q=75/93.4 so check greedy fallback
        base_1lap_93 = base_lookup.get((93.4, 12.6)) or base_lookup.get((93.4, 11.2))
        base_1lap_dsoc_93 = round(base_1lap_93[1] / 20.4, 2)

        moves_out = []
        for mv in spec['moves']:
            d1 = max(70.0, d0 + mv['delta_d_m'])
            dh1 = dh0 - mv['delta_pad_elev_m']  # dh = elev_far - elev_base
            # Compute shifted lookup using BOTH:
            # (A) Primary: 500 Hz site anchor + aligned reduced-order physics differential
            # (B) Cross-check: 500 Hz site anchor + 20-site 500 Hz OLS regression differential
            shifted_red = {}
            shifted_ols = {}
            for (q, v) in base_gears:
                t0_mj, e0_mj = base_lookup[(q, v)]
                tr0, er0 = eval_reduced(env, s_meta, q, v, d0, dh0)
                tr1, er1 = eval_reduced(env, s_meta, q, v, d1, dh1)
                shifted_red[(q, v)] = (max(40.0, t0_mj + (tr1 - tr0)), max(120.0, e0_mj + (er1 - er0)))

                to0, eo0 = eval_ols(ols_models, q, v, d0, dh0)
                to1, eo1 = eval_ols(ols_models, q, v, d1, dh1)
                shifted_ols[(q, v)] = (max(40.0, t0_mj + (to1 - to0)), max(120.0, e0_mj + (eo1 - eo0)))

            res_red = optimize_field3x3(shifted_red, econ, base_gears, soc_floor=soc_floor)
            res_ols = optimize_field3x3(shifted_ols, econ, base_gears, soc_floor=soc_floor)

            # Use 500 Hz OLS-anchored differential as primary? Let's inspect difference between red and ols!
            # Actually let's check both and report primary = 500 Hz OLS differential (directly fitted on 20-site 500 Hz truth)
            # AND cross-check = aligned reduced-order engine! Wait: let's inspect both numbers first!
            def calc_payback(after: Dict[str, Any], before: Dict[str, Any], lookup_after):
                lap93_after = lookup_after.get((93.4, 12.6)) or lookup_after.get((93.4, 11.2))
                dsoc_93_after = round(lap93_after[1] / 20.4, 2)
                delta_dsoc_1lap = round(dsoc_93_after - base_1lap_dsoc_93, 2)
                delta_laps = after['n_laps'] - before['n_laps']
                delta_net_bat = round(after['net_profit_yuan'] - before['net_profit_yuan'], 2)
                delta_pph = round(after['profit_per_hour'] - before['profit_per_hour'], 2)
                delta_pph_pct = round(100.0 * delta_pph / max(abs(before['profit_per_hour']), 1.0), 1)
                delta_cost_ton = round(before['yuan_per_ton'] - after['yuan_per_ton'], 2)

                # Payback thresholds for 10 RMB (15 min wage opportunity cost) and 6.67 RMB (10 min)
                payback_bats_10 = round(move_cost_yuan_nominal / delta_net_bat, 2) if delta_net_bat > 0.05 else None
                payback_bats_min = round(move_cost_range[0] / delta_net_bat, 2) if delta_net_bat > 0.05 else None
                # Tonnage needed to recover 10 RMB via unit transport cost savings
                payback_tons_cost_10 = round(move_cost_yuan_nominal / delta_cost_ton, 2) if delta_cost_ton > 0.05 else None
                payback_tons_cost_min = round(move_cost_range[0] / delta_cost_ton, 2) if delta_cost_ton > 0.05 else None
                # Tonnage handled across payback_bats batteries
                payback_tons_bat_10 = round(payback_bats_10 * (after['total_kg'] / 1000.0), 2) if payback_bats_10 is not None else None
                # Conservative payback if relocation costs full forgone hourly profit (pph_before * 15/60)
                full_opp_cost_15m = round(max(before['profit_per_hour'], econ['w_time_yuan_h']) * (15.0 / 60.0), 2)
                payback_hours_full = round(full_opp_cost_15m / delta_pph, 2) if delta_pph > 0.5 else None
                payback_tons_full = round(payback_hours_full * after['ton_per_hour'], 2) if payback_hours_full is not None else None
                return {
                    'lap93_e_wh_after': round(lap93_after[1], 1),
                    'lap93_dsoc_pp_after': dsoc_93_after,
                    'delta_lap93_dsoc_pp': delta_dsoc_1lap,
                    'after': after,
                    'delta_laps': delta_laps,
                    'delta_net_profit_yuan_per_bat': delta_net_bat,
                    'delta_profit_per_hour_yuan': delta_pph,
                    'delta_profit_per_hour_pct': delta_pph_pct,
                    'delta_yuan_per_ton_saved': delta_cost_ton,
                    'payback_10yuan_batteries': payback_bats_10,
                    'payback_range_10_15min_batteries': [payback_bats_min, payback_bats_10] if payback_bats_10 else None,
                    'payback_10yuan_tons_by_unit_cost': payback_tons_cost_10,
                    'payback_range_10_15min_tons_by_unit_cost': [payback_tons_cost_min, payback_tons_cost_10] if payback_tons_cost_10 else None,
                    'payback_10yuan_tons_by_bat_profit': payback_tons_bat_10,
                    'conservative_full_opp_15min_yuan': full_opp_cost_15m,
                    'conservative_payback_hours': payback_hours_full,
                    'conservative_payback_tons': payback_tons_full,
                }

            moves_out.append({
                'name': mv['name'],
                'desc': mv['desc'],
                'd_after_m': round(d1, 1),
                'dh_after_m': round(dh1, 1),
                'delta_d_m': mv['delta_d_m'],
                'delta_pad_elev_m': mv['delta_pad_elev_m'],
                'primary_500hz_ols': calc_payback(res_ols, base_rl, shifted_ols),
                'crosscheck_reduced_physics': calc_payback(res_red, base_rl, shifted_red),
            })

        site_results.append({
            'site_id': sid,
            'label_cn': spec['label_cn'],
            'slope_bin': s_ver['slope_bin'],
            'slope_far_deg': round(float(s_meta['slope_far_deg']), 1),
            'd0_m': round(d0, 1),
            'dh0_m': round(dh0, 1),
            'elev_base0_m': round(float(s_meta['elev_base_m']), 1),
            'elev_far_m': round(float(s_meta['elev_far_m']), 1),
            'lap93_e_wh_base': round(base_1lap_93[1], 1),
            'lap93_dsoc_pp_base': base_1lap_dsoc_93,
            'baseline_500hz_verified_rl': {
                'n_laps': s_ver['mujoco_rl_field3gear']['n_laps'],
                'total_kg': s_ver['mujoco_rl_field3gear']['total_kg'],
                'end_soc_pct': s_ver['mujoco_rl_field3gear']['end_soc_pct'],
                'net_profit_yuan': s_ver['mujoco_rl_field3gear']['net_profit_yuan'],
                'profit_per_hour': s_ver['mujoco_rl_field3gear']['profit_per_hour'],
                'yuan_per_ton': s_ver['mujoco_rl_field3gear']['yuan_per_ton'],
            },
            'baseline_dp_anchor': base_rl,
            'moves': moves_out,
        })

    # Compute 2D integer-lap cliff grid over (d_m, dh_m) using 20-site 500 Hz OLS surface
    d_grid = np.arange(80.0, 665.0, 5.0)
    dh_grid = np.arange(-80.0, 225.0, 5.0)
    full_laps_grid = np.zeros((len(dh_grid), len(d_grid)), dtype=int)
    rl_laps_grid = np.zeros((len(dh_grid), len(d_grid)), dtype=int)
    rl_pph_grid = np.zeros((len(dh_grid), len(d_grid)), dtype=float)
    gears_126 = [(60.0, 12.6), (75.0, 12.6), (93.4, 12.6)]

    for i, dh in enumerate(dh_grid):
        for j, d in enumerate(d_grid):
            # Full-load 93.4 kg @ 12.6 m/s max laps with end_soc >= 15.8%
            _, e93 = eval_ols(ols_models, 93.4, 12.6, float(d), float(dh))
            soc = START_SOC
            n_full = 0
            while n_full < 7:
                ds = float(v5_wh_to_soc_drop(e93, soc, nominal_kwh=econ['nominal_kwh']))
                if soc - ds >= PLAN_SOC_FLOOR - 1e-6:
                    soc -= ds
                    n_full += 1
                else:
                    break
            full_laps_grid[i, j] = n_full

            # Field 3x3 RL (60/75/93.4 @ 12.6 m/s)
            lk = {g: eval_ols(ols_models, g[0], g[1], float(d), float(dh)) for g in gears_126}
            best_rl = optimize_field3x3(lk, econ, gears_126, soc_floor=PLAN_SOC_FLOOR, max_laps=6)
            rl_laps_grid[i, j] = best_rl['n_laps']
            rl_pph_grid[i, j] = best_rl['profit_per_hour']

    out = {
        'generated_at_utc': '2026-12-16',
        'methodology': {
            'anchor': 'Exact 500 Hz MuJoCo 1-lap truth per site (mujoco_1lap_table_20sites_T100S.json)',
            'primary_sensitivity': '20-site 500 Hz OLS response surface e_wh, tau_s = f(1, d_m, dh+, dh-)',
            'crosscheck_sensitivity': 'Track 3 aligned momentum-theory reduced-order physics engine (tau MAPE 2.60%, dsoc MAE 0.73 pp across all 20 sites)',
            'battery_model': 'Exact MuJoCo V5 piecewise-linear LiPo knee (20.4 Wh/pp above 55% SoC, 18.0 Wh/pp below 55% SoC)',
            'relocation_cost_assumption': {
                'time_min_range': [10.0, 15.0],
                'wage_yuan_h': round(econ['w_time_yuan_h'], 2),
                'direct_opp_cost_yuan_range': move_cost_range,
                'nominal_move_cost_yuan': move_cost_yuan_nominal,
            },
        },
        'ols_surface_500hz_20sites': {f'q{q}_v{v}': m for (q, v), m in ols_models.items()},
        'sites': site_results,
        'cliff_grid_meta': {
            'd_grid_m': [float(x) for x in d_grid],
            'dh_grid_m': [float(x) for x in dh_grid],
            'full_laps_grid': full_laps_grid.tolist(),
            'rl_laps_grid': rl_laps_grid.tolist(),
            'rl_pph_grid': np.round(rl_pph_grid, 1).tolist(),
        },
    }

    for p in [FIG_DIR / 'pad_counterfactual.json', OUT_DIR / 'pad_counterfactual.json']:
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2))

    # Print crisp summary
    for sr in site_results:
        b = sr['baseline_dp_anchor']
        print(f"\n=== {sr['site_id']} ({sr['label_cn']}) d0={sr['d0_m']}m dh0={sr['dh0_m']:+.1f}m | Base: {b['n_laps']}L, {b['end_soc_pct']}% SoC, {b['net_profit_yuan']} RMB/bat, {b['profit_per_hour']} RMB/h, {b['yuan_per_ton']} RMB/t ===")
        for mv in sr['moves']:
            p = mv['primary_500hz_ols']
            c = mv['crosscheck_reduced_physics']
            a = p['after']
            ca = c['after']
            print(f"  [{mv['desc']:22s}] OLS: 1L dSoC {p['delta_lap93_dsoc_pp']:+.2f}pp -> {a['n_laps']}L ({p['delta_laps']:+d}L) soc={a['end_soc_pct']:4.1f}% | "
                  f"net={a['net_profit_yuan']:5.2f}({p['delta_net_profit_yuan_per_bat']:+5.2f}) | pph={a['profit_per_hour']:5.1f}({p['delta_profit_per_hour_yuan']:+5.1f}, {p['delta_profit_per_hour_pct']:+5.1f}%) | "
                  f"payback(10元): {p['payback_10yuan_batteries']}bat / {p['payback_10yuan_tons_by_unit_cost']}t (bat_t={p['payback_10yuan_tons_by_bat_profit']}t) | "
                  f"[RedCheck: {ca['n_laps']}L, {ca['profit_per_hour']:.1f} RMB/h]")

if __name__ == '__main__':
    main()
