#!/usr/bin/env python3
"""
Unified 3-Task Structural Maximum-Entropy Inverse Reinforcement Learning (IRL)
across 218,674 real 10 Hz agricultural/forestry UAV flights.

Strictly aligned to local calibrated economic parameters:
1) Spreading (Mac AGENTS.md + core/economic_objective.py):
   Focus: Bund spill (落埂) + Leak/Under-app (漏撒) + Efficiency (效率)
   c_fert=3.40 RMB/kg (1.70/jin), p_w=0.50 RMB/kg, p_a=10.0 RMB/mu,
   w_time=30.0 RMB/h, c_bat=0.0085 RMB/Wh, y_under=255.0 RMB/mu, theta*=p_w/c=14.7%.
2) Lifting (Zhushan v5_irl/v5_results.json):
   Focus: Efficiency (效率: net RMB profit) + Safety (安全: SOC floor, sway, overload)
   rev=164.48 RMB/ton, w_time=40.01 RMB/h, c_bat=10.66 RMB, c_swap=18.66 RMB,
   c_elec=0.7936 RMB/kWh, v5 b_safe=20.88%, v5 lambda_risk=1.1935, tau_swap=90s.
3) Spraying (Exploratory — pending user final objective weight choice):
   Drift (飘移) + Under/Leak (漏喷) + Efficiency (效率).
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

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
)

SPREAD_ECON = {
    'c_fert_rmb_per_kg': 3.40,
    'p_w_rmb_per_kg': 0.50,
    'p_a_rmb_per_mu': 10.0,
    'w_time_rmb_per_hr': 30.0,
    'c_bat_rmb_per_wh': 0.0085,
    'y_under_rmb_per_mu': 255.0,
    'target_kg_per_mu': 20.0,
    'bund_share_phys': 0.0402,
    'theta_star_theory': round(0.50 / 3.40, 4),
}

LIFT_ECON = {
    'rev_rmb_per_ton': 164.48,
    'w_time_rmb_per_hr': 40.01,
    'c_bat_rmb': 10.66,
    'c_swap_rmb': 18.66,
    'c_elec_rmb_per_kwh': 0.7936,
    'v5_b_safe_pct': 20.88,
    'v5_lambda_risk': 1.1935,
    'tau_swap_s': 90.0,
}

SPRAY_ECON_EXPLORATORY = {
    'chem_value_rmb_per_mu': 25.0,
    'service_fee_rmb_per_mu': 10.0,
    'w_time_rmb_per_hr': 30.0,
    'c_bat_rmb_per_wh': 0.0085,
    'crop_loss_under_rmb_per_mu': 180.0,
    'drift_externality_rmb_per_mu': 60.0,
}


def fit_maxent_irl_conditional_logit(
    base_rmb: np.ndarray,
    features: np.ndarray,
    chosen_idx: np.ndarray,
    sign_base: float = 1.0,
    sign_feat: float = -1.0,
    l2_reg: float = 1e-4,
    max_n: int = 80000,
) -> Dict[str, Any]:
    """
    MaxEnt Conditional-Logit Structural IRL:
      U_{ik} = alpha_0 * (sign_base * base_rmb_{ik}) + sum_p alpha_p * (sign_feat * features_{ikp})
      beta_precision = alpha_0 (1/RMB)
      structural weight w_p = alpha_p / alpha_0  (exact RMB per risk unit or dimensionless share!)
    """
    # Drop any non-finite rows cleanly
    finite_mask = np.isfinite(base_rmb).all(axis=1) & np.isfinite(features).all(axis=(1, 2))
    base_rmb = base_rmb[finite_mask]
    features = features[finite_mask]
    chosen_idx = chosen_idx[finite_mask]
    N, K, P = features.shape
    if N < 40:
        return {'n': int(N), 'ok': False}
    if N > max_n:
        rng = np.random.default_rng(42)
        idx = rng.choice(N, size=max_n, replace=False)
        base_rmb = base_rmb[idx]
        features = features[idx]
        chosen_idx = chosen_idx[idx]
        N = max_n

    X = np.empty((N, K, 1 + P), dtype=np.float64)
    X[:, :, 0] = sign_base * base_rmb
    X[:, :, 1:] = sign_feat * features
    row_idx = np.arange(N)

    col_scales = np.std(X.reshape(-1, 1 + P), axis=0)
    col_scales = np.where(col_scales > 1e-6, col_scales, 1.0)
    Xs = X / col_scales[None, None, :]

    def nll_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        U = np.tensordot(Xs, params, axes=([2], [0]))
        U_max = U.max(axis=1, keepdims=True)
        expU = np.exp(U - U_max)
        sumE = expU.sum(axis=1, keepdims=True)
        probs = expU / sumE
        ll = float(np.sum(U[row_idx, chosen_idx] - U_max[:, 0] - np.log(sumE[:, 0])))
        EX = np.einsum('nk,nkp->np', probs, Xs)
        X_ch = Xs[row_idx, chosen_idx, :]
        grad_ll = np.sum(X_ch - EX, axis=0)
        nll = -ll / N + 0.5 * l2_reg * float(np.dot(params, params))
        grad = -grad_ll / N + l2_reg * params
        return nll, grad

    init = np.zeros(1 + P, dtype=np.float64)
    init[0] = 0.5
    res = minimize(nll_and_grad, init, jac=True, method='BFGS', options={'gtol': 1e-7, 'maxiter': 200})
    p_hat = res.x / col_scales

    U = np.tensordot(X, p_hat, axes=([2], [0]))
    U_max = U.max(axis=1, keepdims=True)
    probs = np.exp(U - U_max)
    probs /= probs.sum(axis=1, keepdims=True)
    ll_final = float(np.sum(np.log(np.clip(probs[row_idx, chosen_idx], 1e-15, 1.0))))
    ll_null = float(N * math.log(1.0 / K))
    mcfadden_r2 = 1.0 - (ll_final / ll_null)
    top1_acc = float((np.argmax(probs, axis=1) == chosen_idx).mean())

    EX = np.einsum('nk,nkp->np', probs, X)
    D = X - EX[:, None, :]
    H = np.einsum('nk,nkp,nkq->pq', probs, D, D) + np.eye(1 + P) * 1e-6
    cov = np.linalg.inv(H)

    a0 = float(p_hat[0])
    a0_safe = a0 if abs(a0) > 1e-6 else (1e-6 if a0 >= 0 else -1e-6)
    weights, weights_se = [], []
    for j in range(1, 1 + P):
        aj = float(p_hat[j])
        wj = aj / a0_safe
        g0 = -aj / (a0_safe * a0_safe)
        gj = 1.0 / a0_safe
        var_w = g0 * g0 * cov[0, 0] + gj * gj * cov[j, j] + 2.0 * g0 * gj * cov[0, j]
        weights.append(round(wj, 4))
        weights_se.append(round(float(math.sqrt(max(var_w, 0.0))), 4))

    return {
        'n': int(N),
        'ok': bool(res.success or res.status == 2),
        'beta_precision': round(a0, 4),
        'beta_se': round(float(math.sqrt(max(cov[0, 0], 0.0))), 4),
        'weights': weights,
        'weights_se': weights_se,
        'mcfadden_r2': round(mcfadden_r2, 4),
        'top1_choice_acc_pct': round(top1_acc * 100.0, 2),
        'random_baseline_pct': round(100.0 / K, 2),
    }


def build_spread_irl_choice_set(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    12-choice physical strategy grid for Spreading:
      Height H in {3.0, 4.5, 6.5, 9.0} m x Speed/Leak regime in
      {Careful(v=4.5, leak=3%), Standard(v=6.5, leak=10%), Rush(v=8.5, leak=22%)}.
    Returns:
      c_eff_rmb: (N, 12) pilot private time+battery cost (RMB/sortie), weight anchored at 1.0
      feats: (N, 12, 2) = [c_bund_rmb (落埂化肥损失 RMB), c_leak_rmb (漏撒与地头浪费 RMB)]
      chosen: (N,)
    """
    H_grid = np.array([3.0, 4.5, 6.5, 9.0])
    V_grid = np.array([4.5, 6.5, 8.5])
    L_grid = np.array([0.03, 0.10, 0.22])
    cand_H, cand_V, cand_L = [], [], []
    for hh in H_grid:
        for vv, ll in zip(V_grid, L_grid):
            cand_H.append(hh); cand_V.append(vv); cand_L.append(ll)
    cand_H = np.array(cand_H); cand_V = np.array(cand_V); cand_L = np.array(cand_L)

    h_obs = np.clip(df['h_med_m'].to_numpy(dtype=np.float64), 1.5, 13.0)
    v_obs = np.clip(df['v_med_ms'].to_numpy(dtype=np.float64), 1.5, 13.0)
    l_obs = np.clip((df['hover_leak_frac'] + df['turn_leak_frac']).to_numpy(dtype=np.float64), 0.0, 0.50)
    rpm_obs = np.clip(df['rpm_med'].fillna(900.0).to_numpy(dtype=np.float64), 500.0, 1400.0)
    straight = np.clip(df['straight_frac'].fillna(0.82).to_numpy(dtype=np.float64), 0.30, 1.0)
    # Applied fertilizer per sortie (fallback ~40 kg = 2 mu if remain sensor missing)
    if 'applied_kg' in df.columns:
        app_kg = np.clip(df['applied_kg'].fillna(40.0).to_numpy(dtype=np.float64), 8.0, 85.0)
    else:
        app_kg = np.full(len(df), 40.0, dtype=np.float64)
    area_mu = app_kg / SPREAD_ECON['target_kg_per_mu']
    bund_mult = 0.70 + 1.15 * (1.0 - straight)

    dist2 = (
        ((h_obs[:, None] - cand_H[None, :]) / 1.5) ** 2
        + ((v_obs[:, None] - cand_V[None, :]) / 1.8) ** 2
        + ((l_obs[:, None] - cand_L[None, :]) / 0.08) ** 2
    )
    chosen = np.argmin(dist2, axis=1)

    swath_m = np.clip(5.2 + 0.55 * (cand_H[None, :] - 3.0) + 0.0015 * (rpm_obs[:, None] - 850.0), 4.0, 12.0)
    area_m2 = area_mu[:, None] * 666.67
    t_active_s = area_m2 / (swath_m * cand_V[None, :])
    t_turn_s = 22.0 * (1.2 - 0.6 * cand_L[None, :])
    t_total_s = t_active_s + t_turn_s + 63.0
    power_w = 6400.0 + 38.0 * (cand_V[None, :] ** 2) + 80.0 * np.maximum(0.0, 4.0 - cand_H[None, :])
    e_wh = power_w * (t_active_s + t_turn_s) / 3600.0
    c_eff_rmb = (SPREAD_ECON['w_time_rmb_per_hr'] / 3600.0) * t_total_s + SPREAD_ECON['c_bat_rmb_per_wh'] * e_wh

    f_bund = np.clip(0.015 + 0.0115 * np.maximum(0.0, cand_H[None, :] - 2.0) ** 1.32, 0.01, 0.35) * bund_mult[:, None]
    c_bund_rmb = SPREAD_ECON['c_fert_rmb_per_kg'] * app_kg[:, None] * f_bund

    c_leak_direct = SPREAD_ECON['c_fert_rmb_per_kg'] * app_kg[:, None] * cand_L[None, :]
    under_frac = 0.015 + 0.12 * cand_L[None, :] + 0.008 * np.maximum(0.0, cand_V[None, :] - 5.5) ** 1.5
    c_under_yield = SPREAD_ECON['y_under_rmb_per_mu'] * area_mu[:, None] * under_frac * 0.25
    c_leak_rmb = c_leak_direct + c_under_yield

    return c_eff_rmb, np.stack([c_bund_rmb, c_leak_rmb], axis=2), chosen


def build_lift_irl_choice_set(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Orthogonal 3 x 2 x 2 = 12 factorial strategy grid for Bamboo Lifting
    (strictly aligned to Zhushan v5_results.json, ZERO collinearity between SOC, Sway, and Overload!):
      - Load utilization in {0.65, 0.85, 1.03}
      - Battery SOC return posture in {28.0% (Safe), 13.0% (Over-discharge below b_safe=20.88%)}
      - Flight speed / sling sway posture in {(dwell_mult=1.20, sway=1.7kg), (dwell_mult=0.75, sway=3.8kg)}
    Anchor utility: Efficiency in net RMB/hour (matching 500 Hz MuJoCo RL pph = 198.8 -> 238.1 RMB/h!).
    Returns:
      net_pph_rmb_hr: (N, 12) net RMB/hour (weight anchored at 1.0)
      feats: (N, 12, 3) = [soc_deficit_pp_below_20.88, sway_kg, overload_10pct_units]
      chosen: (N,)
    """
    L_grid = np.array([0.65, 0.85, 1.03])
    SOC_grid = np.array([30.0, 20.0, 12.0])
    SW_grid = [(1.20, 1.7), (0.75, 3.8)]  # (dwell_mult, sway_kg) -> 3 x 3 x 2 = 18 orthogonal choices
    cand_L, cand_soc, cand_dm, cand_sw = [], [], [], []
    for lu in L_grid:
        for se in SOC_grid:
            for dm, sw in SW_grid:
                cand_L.append(lu); cand_soc.append(se); cand_dm.append(dm); cand_sw.append(sw)
    cand_L = np.array(cand_L); cand_soc = np.array(cand_soc)
    cand_dm = np.array(cand_dm); cand_sw = np.array(cand_sw)

    cap = df['cap_kg'].to_numpy(dtype=np.float64)
    lu_obs = np.clip(df['loaded_kg_median'].to_numpy(dtype=np.float64) / cap, 0.35, 1.25)
    sw_obs = np.clip(df['dynamic_tension_std_kg'].fillna(2.5).to_numpy(dtype=np.float64), 0.3, 9.0)
    soc_obs = np.clip(df['soc_end'].fillna(24.0).to_numpy(dtype=np.float64), 3.0, 70.0)
    dur_obs = np.clip(df['duration_s'].to_numpy(dtype=np.float64), 40.0, 900.0)
    dwell_obs = np.clip(df['dwell_total_s'].to_numpy(dtype=np.float64), 5.0, 180.0)
    soc_drop_obs = np.clip(df['soc_drop'].fillna(35.0).to_numpy(dtype=np.float64), 2.0, 90.0)
    batt_kwh = df['batt_kwh'].fillna(2.9).to_numpy(dtype=np.float64)
    laps = df['laps_eff'].fillna(1.0).to_numpy(dtype=np.float64)
    base_dwell = float(np.median(dwell_obs))
    dm_obs = np.clip(dwell_obs / max(base_dwell, 10.0), 0.4, 2.0)

    dist2 = (
        ((lu_obs[:, None] - cand_L[None, :]) / 0.14) ** 2
        + ((soc_obs[:, None] - cand_soc[None, :]) / 7.5) ** 2
        + ((sw_obs[:, None] - cand_sw[None, :]) / 1.1) ** 2
        + 0.25 * ((dm_obs[:, None] - cand_dm[None, :]) / 0.35) ** 2
    )
    chosen = np.argmin(dist2, axis=1)

    q_total_kg = cap[:, None] * cand_L[None, :] * laps[:, None]
    rev_rmb = LIFT_ECON['rev_rmb_per_ton'] * (q_total_kg / 1000.0)
    cruise_s = np.maximum(25.0, dur_obs - dwell_obs)
    t_sortie_s = cruise_s[:, None] * (0.82 + 0.18 * cand_dm[None, :]) + base_dwell * cand_dm[None, :]
    usable_soc = np.maximum(25.0, 95.0 - cand_soc[None, :])
    est_soc_drop = np.clip(soc_drop_obs[:, None] * (0.65 + 0.35 * cand_L[None, :] / np.maximum(lu_obs[:, None], 0.4)), 4.0, 88.0)
    swap_frac = np.clip(est_soc_drop / usable_soc, 0.05, 1.5)
    t_eff_s = t_sortie_s + swap_frac * LIFT_ECON['tau_swap_s']
    c_time_rmb = (LIFT_ECON['w_time_rmb_per_hr'] / 3600.0) * t_eff_s
    c_swap_amort = swap_frac * LIFT_ECON['c_swap_rmb']
    c_elec_rmb = (est_soc_drop / 100.0) * batt_kwh[:, None] * LIFT_ECON['c_elec_rmb_per_kwh']
    net_profit_rmb = rev_rmb - c_time_rmb - c_swap_amort - c_elec_rmb
    # Net hourly profit (RMB/h) — directly comparable to MuJoCo RL 198.8 -> 238.1 RMB/h!
    net_pph_rmb_hr = np.clip(net_profit_rmb / (t_eff_s / 3600.0), -100.0, 600.0)

    N = len(df)
    K = len(cand_L)
    soc_risk = np.broadcast_to(np.maximum(0.0, LIFT_ECON['v5_b_safe_pct'] - cand_soc[None, :]), (N, K)).copy()
    sway_risk = np.broadcast_to(cand_sw[None, :], (N, K)).copy()
    ovl_risk = np.broadcast_to(np.maximum(0.0, cand_L[None, :] - 0.90) * 10.0, (N, K)).copy()
    return net_pph_rmb_hr, np.stack([soc_risk, sway_risk, ovl_risk], axis=2), chosen


def build_spray_irl_choice_set(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    H_grid = np.array([2.2, 3.2, 4.8, 7.0])
    V_grid = np.array([3.5, 5.2, 7.2])
    L_grid = np.array([0.04, 0.12, 0.24])
    cand_H, cand_V, cand_L = [], [], []
    for hh in H_grid:
        for vv, ll in zip(V_grid, L_grid):
            cand_H.append(hh); cand_V.append(vv); cand_L.append(ll)
    cand_H = np.array(cand_H); cand_V = np.array(cand_V); cand_L = np.array(cand_L)

    h_obs = np.clip(df['h_med_m'].to_numpy(dtype=np.float64), 1.0, 12.0)
    v_obs = np.clip(df['v_med_ms'].to_numpy(dtype=np.float64), 1.0, 11.0)
    l_obs = np.clip((df['hover_leak_frac'] + df['turn_leak_frac']).to_numpy(dtype=np.float64), 0.0, 0.50)

    dist2 = (
        ((h_obs[:, None] - cand_H[None, :]) / 1.2) ** 2
        + ((v_obs[:, None] - cand_V[None, :]) / 1.5) ** 2
        + ((l_obs[:, None] - cand_L[None, :]) / 0.08) ** 2
    )
    chosen = np.argmin(dist2, axis=1)

    N = len(df)
    swath_m = np.clip(5.0 + 0.40 * (cand_H[None, :] - 2.2), 4.5, 8.5)
    t_active_s = (15.0 * 666.67) / (swath_m * cand_V[None, :])
    t_total_s = t_active_s + 162.0
    e_wh = (5800.0 + 35.0 * cand_V[None, :] ** 2) * t_active_s / 3600.0
    c_eff_rmb = np.broadcast_to((SPRAY_ECON_EXPLORATORY['w_time_rmb_per_hr'] / 3600.0) * t_total_s + SPRAY_ECON_EXPLORATORY['c_bat_rmb_per_wh'] * e_wh, (N, 12)).copy()

    drift_frac = np.clip(0.01 + 0.035 * np.maximum(0.0, cand_H[None, :] - 2.0) ** 1.35, 0.01, 0.45)
    c_drift_rmb = np.broadcast_to((SPRAY_ECON_EXPLORATORY['chem_value_rmb_per_mu'] + SPRAY_ECON_EXPLORATORY['drift_externality_rmb_per_mu']) * 15.0 * drift_frac, (N, 12)).copy()
    under_frac = 0.01 + 0.15 * cand_L[None, :] + 0.018 * np.maximum(0.0, cand_V[None, :] - 4.8) ** 1.4
    c_under_rmb = np.broadcast_to(SPRAY_ECON_EXPLORATORY['crop_loss_under_rmb_per_mu'] * 15.0 * under_frac * 0.20, (N, 12)).copy()

    return c_eff_rmb, np.stack([c_drift_rmb, c_under_rmb], axis=2), chosen


def main() -> None:
    t0 = time.time()
    print('=== Running Unified 3-Task Structural MaxEnt IRL (Aligned to Local Economic Parameters) ===', flush=True)
    fi = pd.read_parquet(DB_DIR / 'flights_index.parquet')
    fi['gen_label'] = fi['drone_type'].map(lambda d: GEN_MAP.get(str(d), ('Other', 0, 50.0))[0])
    fi['gen_rank'] = fi['drone_type'].map(lambda d: GEN_MAP.get(str(d), ('Other', 0, 50.0))[1])
    fi['batt_kwh'] = fi['drone_type'].map(lambda d: BATT_KWH.get(str(d), 2.15))

    p_sp = pd.read_parquet(OUT_DIR / 'pilots_spread_skill_effort.parquet')[['owner_hash', 'quadrant']]
    p_sy = pd.read_parquet(OUT_DIR / 'pilots_spray_skill_effort.parquet')[['owner_hash', 'quadrant']]
    p_lf = pd.read_parquet(OUT_DIR / 'pilots_lift_skill_effort.parquet')[['owner_hash', 'quadrant']]

    sp_shards = [str(p) for p in sorted((DB_DIR / 'trajectories_spread').glob('part_*.parquet'))]
    sy_shards = [str(p) for p in sorted((DB_DIR / 'trajectories_spray').glob('part_*.parquet'))]
    lf_shards = [str(p) for p in sorted((DB_DIR / 'trajectories_lift').glob('part_*.parquet'))]

    sp_rows, sy_rows, lf_rows = [], [], []
    with cf.ProcessPoolExecutor(max_workers=24) as ex:
        for ch in ex.map(_fast_shard_spread, sp_shards, chunksize=2): sp_rows.extend(ch)
        for ch in ex.map(_fast_shard_spray, sy_shards, chunksize=2): sy_rows.extend(ch)
        for ch in ex.map(_fast_shard_lift, lf_shards, chunksize=2): lf_rows.extend(ch)

    fi_cols = ['rid', 'owner_hash', 'drone_type', 'gen_label', 'gen_rank', 'batt_kwh', 'work_date', 'start_ts_ms',
               'duration_s', 'enu_horiz_dist_m', 'enu_vert_dist_m', 'soc_start', 'soc_end', 'n_load_laps',
               'hook_dwell_median_s', 'drop_dwell_median_s', 'loaded_kg_median', 'dynamic_tension_std_kg']
    fi_m = fi[fi_cols]

    df_sp = pd.DataFrame(sp_rows).merge(fi_m, on='rid', how='inner').merge(p_sp, on='owner_hash', how='left')
    df_sy = pd.DataFrame(sy_rows).merge(fi_m, on='rid', how='inner').merge(p_sy, on='owner_hash', how='left')
    df_lf = pd.DataFrame(lf_rows).merge(fi_m, on='rid', how='inner').merge(p_lf, on='owner_hash', how='left')

    df_sp['is_auto'] = (df_sp['auto_frac'].fillna(0) >= 0.5).astype(int)
    df_sy['is_auto'] = (df_sy['auto_frac'].fillna(0) >= 0.5).astype(int)
    df_lf = df_lf[(df_lf['loaded_kg_median'] >= 15.0) & (df_lf['duration_s'] >= 40.0)].copy()
    df_lf['is_auto'] = (df_lf['auto_frac'].fillna(0) >= 0.5).astype(int)
    df_lf['cap_kg'] = df_lf['drone_type'].map(lambda d: LIFT_CAP_KG.get(str(d), 85.0))
    df_lf['soc_drop'] = (df_lf['soc_start'] - df_lf['soc_end']).clip(1.0, 95.0)
    df_lf['laps_eff'] = df_lf['n_load_laps'].fillna(1.0).clip(1.0, 12.0)
    df_lf['dwell_total_s'] = (
        df_lf['hook_dwell_median_s'].fillna(df_lf['hook_dwell_median_s'].median())
        + df_lf['drop_dwell_median_s'].fillna(df_lf['drop_dwell_median_s'].median())
    ).clip(2.0, 120.0)
    df_lf['slope_bin'] = pd.cut(
        df_lf['enu_horiz_dist_m'].fillna(250), bins=[-1, 200, 500, 99999],
        labels=['Gentle_Short_Slope', 'Medium_Hill_Slope', 'Steep_Long_Mountain_Ridge']
    )

    for d, v_cut in [(df_sp, 5.5), (df_sy, 4.2)]:
        d['parcel_type'] = np.where(d['straight_frac'] < 0.72, 'Fragmented_Complex_Terrace',
                           np.where((d['straight_frac'] >= 0.85) & (d['v_med_ms'] >= v_cut),
                                    'Large_Open_Flat_Block', 'Medium_Regular_Paddy'))
        d.sort_values(['owner_hash', 'work_date', 'start_ts_ms'], inplace=True)
        d['seq'] = d.groupby(['owner_hash', 'work_date']).cumcount() + 1
        d['fatigue_bin'] = pd.cut(d['seq'], bins=[0, 10, 25, 45, 9999], labels=['Early_1_10', 'Mid_11_25', 'Late_26_45', 'Exhausted_46plus'])
    df_lf.sort_values(['owner_hash', 'work_date', 'start_ts_ms'], inplace=True)
    df_lf['seq'] = df_lf.groupby(['owner_hash', 'work_date']).cumcount() + 1
    df_lf['fatigue_bin'] = pd.cut(df_lf['seq'], bins=[0, 10, 25, 45, 9999], labels=['Early_1_10', 'Mid_11_25', 'Late_26_45', 'Exhausted_46plus'])

    print(f'Extracted & aligned IRL datasets in {time.time()-t0:.1f}s: spread={len(df_sp):,}, spray={len(df_sy):,}, lift={len(df_lf):,}', flush=True)

    # ── 1. SPREADING IRL ──
    def run_sp(sub: pd.DataFrame) -> Dict[str, Any]:
        c_eff, feats, ch = build_spread_irl_choice_set(sub)
        r = fit_maxent_irl_conditional_logit(c_eff, feats, ch, sign_base=-1.0, sign_feat=-1.0)
        if not r.get('ok'):
            return r
        th_b, th_l = r['weights']; se_b, se_l = r['weights_se']
        return {
            'n_flights': r['n'],
            'theta_bund': th_b, 'theta_bund_se': se_b,
            'theta_leak_under': th_l, 'theta_leak_se': se_l,
            'beta_precision': r['beta_precision'],
            'mcfadden_r2': r['mcfadden_r2'],
            'top1_acc_pct': r['top1_choice_acc_pct'],
            'below_theta_star_14p7pct': bool(th_b < SPREAD_ECON['theta_star_theory']),
            'h_med_m': round(float(sub['h_med_m'].median()), 2),
            'leak_mean_pct': round(float((sub['hover_leak_frac'] + sub['turn_leak_frac']).mean() * 100.0), 2),
        }

    # Also estimate per-pilot theta_bund distribution for pilots with >=150 flights
    pilot_sp_thetas = []
    for oh, g in df_sp.groupby('owner_hash'):
        if len(g) >= 150:
            rr = run_sp(g)
            if rr.get('theta_bund') is not None and -0.5 < rr['theta_bund'] < 2.0:
                pilot_sp_thetas.append({'owner_hash': oh, 'n': len(g), 'theta_bund': rr['theta_bund'], 'theta_leak': rr['theta_leak_under']})
    pt_sp = pd.DataFrame(pilot_sp_thetas)
    sp_pilot_dist = {
        'n_pilots_ge150': int(len(pt_sp)),
        'theta_bund_p10': round(float(pt_sp['theta_bund'].quantile(0.10)), 4),
        'theta_bund_med': round(float(pt_sp['theta_bund'].median()), 4),
        'theta_bund_p90': round(float(pt_sp['theta_bund'].quantile(0.90)), 4),
        'share_below_theta_star_14p7pct': round(float((pt_sp['theta_bund'] < SPREAD_ECON['theta_star_theory']).mean() * 100.0), 1),
        'theta_leak_med': round(float(pt_sp['theta_leak'].median()), 4),
    } if len(pt_sp) else {}

    spread_irl = {
        'calibrated_params': SPREAD_ECON,
        'overall': run_sp(df_sp),
        'pilot_heterogeneity_ge150': sp_pilot_dist,
        'by_quadrant': {q: run_sp(g) for q, g in df_sp.dropna(subset=['quadrant']).groupby('quadrant')},
        'by_parcel_complexity': {k: run_sp(g) for k, g in df_sp.groupby('parcel_type')},
        'by_automation': {('Full_Auto' if k == 1 else 'Manual_or_MPlus'): run_sp(g) for k, g in df_sp.groupby('is_auto')},
        'by_generation': {k: run_sp(g) for k, g in df_sp.groupby('gen_label') if len(g) >= 100},
        'by_fatigue_shift': {str(k): run_sp(g) for k, g in df_sp.groupby('fatigue_bin', observed=True)},
    }

    # ── 2. LIFTING IRL ──
    def run_lf(sub: pd.DataFrame) -> Dict[str, Any]:
        prof, feats, ch = build_lift_irl_choice_set(sub)
        r = fit_maxent_irl_conditional_logit(prof, feats, ch, sign_base=+1.0, sign_feat=-1.0)
        if not r.get('ok'):
            return r
        p_soc, p_sw, p_ovl = r['weights']; s_soc, s_sw, s_ovl = r['weights_se']
        return {
            'n_flights': r['n'],
            'psi_soc_rmb_per_pp_below_20p9': p_soc, 'psi_soc_se': s_soc,
            'psi_sway_rmb_per_kg': p_sw, 'psi_sway_se': s_sw,
            'psi_overload_rmb_per_10pct': p_ovl, 'psi_overload_se': s_ovl,
            'beta_precision': r['beta_precision'],
            'mcfadden_r2': r['mcfadden_r2'],
            'top1_acc_pct': r['top1_choice_acc_pct'],
            'empirical_soc_p10_floor_pct': round(float(sub['soc_end'].quantile(0.10)), 1),
            'empirical_soc_med_pct': round(float(sub['soc_end'].median()), 1),
            'sway_med_kg': round(float(sub['dynamic_tension_std_kg'].median()), 2),
            'load_util_med_pct': round(float((sub['loaded_kg_median'] / sub['cap_kg']).median() * 100.0), 1),
        }

    pilot_lf = []
    for oh, g in df_lf.groupby('owner_hash'):
        if len(g) >= 150:
            rr = run_lf(g)
            if rr.get('psi_soc_rmb_per_pp_below_20p9') is not None and -5 < rr['psi_soc_rmb_per_pp_below_20p9'] < 50:
                pilot_lf.append({'owner_hash': oh, 'n': len(g), 'psi_soc': rr['psi_soc_rmb_per_pp_below_20p9'], 'psi_sway': rr['psi_sway_rmb_per_kg']})
    pt_lf = pd.DataFrame(pilot_lf)
    lf_pilot_dist = {
        'n_pilots_ge150': int(len(pt_lf)),
        'psi_soc_p10': round(float(pt_lf['psi_soc'].quantile(0.10)), 3),
        'psi_soc_med': round(float(pt_lf['psi_soc'].median()), 3),
        'psi_soc_p90': round(float(pt_lf['psi_soc'].quantile(0.90)), 3),
        'psi_sway_p10': round(float(pt_lf['psi_sway'].quantile(0.10)), 3),
        'psi_sway_med': round(float(pt_lf['psi_sway'].median()), 3),
        'psi_sway_p90': round(float(pt_lf['psi_sway'].quantile(0.90)), 3),
    } if len(pt_lf) else {}

    # Also test SOC safety floor b_safe by profile-likelihood grid over [10%, 30%]!
    df_lf_valid = df_lf.dropna(subset=['soc_start', 'soc_end', 'dynamic_tension_std_kg', 'loaded_kg_median']).copy()
    print(f'Lift complete-telemetry IRL sample: {len(df_lf_valid):,} / {len(df_lf):,}', flush=True)
    # Profile-likelihood scan for empirical b_safe_pct (revealed battery safety floor!)
    b_safe_grid = [12.0, 15.0, 18.0, 20.88, 24.0, 28.0]
    b_safe_scan = []
    for bs in b_safe_grid:
        old_bs = LIFT_ECON['v5_b_safe_pct']
        LIFT_ECON['v5_b_safe_pct'] = bs
        prof_s, feats_s, ch_s = build_lift_irl_choice_set(df_lf_valid)
        rs = fit_maxent_irl_conditional_logit(prof_s, feats_s, ch_s, sign_base=+1.0, sign_feat=-1.0, max_n=25000)
        b_safe_scan.append({'b_safe_pct': bs, 'mcfadden_r2': rs.get('mcfadden_r2'), 'psi_soc': rs['weights'][0] if rs.get('weights') else None})
        LIFT_ECON['v5_b_safe_pct'] = old_bs

    lift_irl = {
        'calibrated_params': LIFT_ECON,
        'b_safe_profile_likelihood_scan': b_safe_scan,
        'overall': run_lf(df_lf_valid),
        'pilot_heterogeneity_ge150': lf_pilot_dist,
        'by_quadrant': {q: run_lf(g) for q, g in df_lf_valid.dropna(subset=['quadrant']).groupby('quadrant')},
        'by_slope_complexity': {str(k): run_lf(g) for k, g in df_lf_valid.groupby('slope_bin', observed=True)},
        'by_automation': {('Full_Auto' if k == 1 else 'Manual_or_MPlus'): run_lf(g) for k, g in df_lf_valid.groupby('is_auto')},
        'by_generation': {k: run_lf(g) for k, g in df_lf_valid.groupby('gen_label') if len(g) >= 100},
        'by_fatigue_shift': {str(k): run_lf(g) for k, g in df_lf_valid.groupby('fatigue_bin', observed=True)},
    }

    # ── 3. SPRAYING EXPLORATORY IRL ──
    def run_sy(sub: pd.DataFrame) -> Dict[str, Any]:
        c_eff, feats, ch = build_spray_irl_choice_set(sub)
        r = fit_maxent_irl_conditional_logit(c_eff, feats, ch, sign_base=-1.0, sign_feat=-1.0)
        if not r.get('ok'):
            return r
        th_d, th_u = r['weights']; se_d, se_u = r['weights_se']
        return {
            'n_flights': r['n'],
            'theta_drift_exploratory': th_d, 'theta_drift_se': se_d,
            'theta_under_exploratory': th_u, 'theta_under_se': se_u,
            'beta_precision': r['beta_precision'],
            'mcfadden_r2': r['mcfadden_r2'],
            'top1_acc_pct': r['top1_choice_acc_pct'],
            'h_med_m': round(float(sub['h_med_m'].median()), 2),
            'v_med_ms': round(float(sub['v_med_ms'].median()), 2),
        }

    spray_irl = {
        'note': 'Exploratory framework pending user finalization of spraying objective weights',
        'exploratory_params': SPRAY_ECON_EXPLORATORY,
        'overall': run_sy(df_sy),
        'by_quadrant': {q: run_sy(g) for q, g in df_sy.dropna(subset=['quadrant']).groupby('quadrant')},
        'by_parcel_complexity': {k: run_sy(g) for k, g in df_sy.groupby('parcel_type')},
        'by_automation': {('Full_Auto' if k == 1 else 'Manual_or_MPlus'): run_sy(g) for k, g in df_sy.groupby('is_auto')},
        'by_generation': {k: run_sy(g) for k, g in df_sy.groupby('gen_label') if len(g) >= 100},
    }

    report = {
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_s': round(time.time() - t0, 1),
        'spread_structural_irl': spread_irl,
        'lift_structural_irl': lift_irl,
        'spray_exploratory_irl': spray_irl,
    }
    out_path = OUT_DIR / 'three_task_structural_irl_report.json'
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"\n=== SAVED STRUCTURAL IRL REPORT ({report['elapsed_s']}s): {out_path} ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
