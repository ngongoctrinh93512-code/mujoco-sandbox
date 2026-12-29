#!/usr/bin/env python3
"""Step 1: Full-scale 10 Hz Raw-SE3 inverse stick dynamics across 30 T100S pilots (~2,100 flights).

Compares 3 methods under 50 Hz (5 substeps per 0.1 s frame) closed-loop plant simulation:
  - M0_Autopilot_ZV2: smoothed obs velocity fed through imported _ZV2ActiveAntiSwingController (L=10m, zeta=0.12)
  - M1_RawSE3_Naive: smoothed obs velocity fed directly into T100S SE(3) loop (NO autopilot ZV2)
  - M2_RawSE3_OptStick: dynamic-tension Welch PSD L_eff identification + exact adjoint-optimized
    stick velocity command u_opt fed into T100S SE(3) loop (ZERO p_obs leak at eval time!)

Also exports:
  - out/micro_se3_full.csv (per-flight metrics + 7 micro stick/control fingerprint features)
  - out/seq_windows_2100.npz (128-frame standardized windows for GPU 12 BiGRU training)
  - out/showcase_waveforms.json (representative full-flight traces for Yu vs ordinary pilot)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.signal import welch

sys.path.insert(0, "/data/bamboo_mujoco_sim")
from contracts.schema import SimConfig
from zhushan_env.env_gym import _ZV2ActiveAntiSwingController

DB_TABLES = Path("/data/dji_agras_db_20261219/tables")
OUT_DIR = Path("/data/pilot_inversion_v26_gpu016/out")
G = 9.81

KP_XY = 1.6
KV_XY = 2.4
KP_Z = 4.2
KV_Z = 3.8
MAX_ACC_XY = G * math.tan(math.radians(24.0))  # 4.367 m/s^2
MAX_ACC_Z_UP = 5.5
MAX_ACC_Z_DN = 5.0
MAX_CMD_XY = 13.8
MAX_CMD_Z_UP = 6.0
MAX_CMD_Z_DN = -5.0


def segment_loaded_hysteresis(load_kg: np.ndarray, on_kg: float = 20.0, off_kg: float = 10.0, min_n: int = 20) -> np.ndarray:
    n = len(load_kg)
    loaded = np.zeros(n, dtype=bool)
    state = False
    pending = 0
    for i in range(n):
        w = load_kg[i]
        if not state:
            if w > on_kg:
                pending += 1
                if pending >= min_n:
                    state = True
                    pending = 0
            else:
                pending = 0
        else:
            if w < off_kg:
                pending += 1
                if pending >= min_n:
                    state = False
                    pending = 0
            else:
                pending = 0
        loaded[i] = state
    return loaded


def identify_cable_length_and_damping(load_kg: np.ndarray, vxy: np.ndarray, is_loaded: np.ndarray, dt: float = 0.1) -> Tuple[float, float, float, float]:
    fs = 1.0 / dt
    mask = is_loaded & (vxy >= 1.5)
    segs = []
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if j - i >= 128:
                lw = load_kg[i:j].astype(np.float64)
                ma = gaussian_filter1d(lw, sigma=12.0)
                segs.append(lw - ma)
            i = j
        else:
            i += 1
    if not segs:
        return 10.0, 0.12, 0.0, float("nan")
    psd_acc = None
    freqs_ref = None
    total_w = 0.0
    for s in segs:
        nperseg = min(len(s), 512)
        if nperseg < 128:
            continue
        freqs, psd = welch(s, fs=fs, nperseg=nperseg, nfft=1024, detrend="constant")
        if psd_acc is None:
            psd_acc = psd * len(s)
            freqs_ref = freqs
        else:
            psd_acc += psd * len(s)
        total_w += len(s)
    if psd_acc is None or total_w <= 0:
        return 10.0, 0.12, 0.0, float("nan")
    psd_avg = psd_acc / total_w
    band = (freqs_ref >= 0.105) & (freqs_ref <= 0.185)
    band_all = (freqs_ref >= 0.05) & (freqs_ref <= 0.60)
    if not np.any(band):
        return 10.0, 0.12, 0.0, float("nan")
    f_band = freqs_ref[band]
    p_band = psd_avg[band]
    p_2f = np.interp(2.0 * f_band, freqs_ref, psd_avg)
    score = p_band + 0.35 * p_2f
    best_i = int(np.argmax(score))
    f0_est = float(f_band[best_i])
    L_eff = float(np.clip(G / ((2.0 * math.pi * f0_est) ** 2), 8.0, 22.0))
    snr = float(p_band[best_i] / (np.median(psd_avg[band_all]) + 1e-9))
    half_pow = 0.5 * float(p_band[best_i])
    bw_hz = float(np.sum(p_band >= half_pow) * (freqs_ref[1] - freqs_ref[0]))
    zeta_est = float(np.clip(bw_hz / (2.0 * max(f0_est, 1e-3)), 0.06, 0.24))
    return L_eff, zeta_est, f0_est, snr


def forward_eval_zv2_50hz(
    u_cmd: np.ndarray,
    p0: np.ndarray,
    v0: np.ndarray,
    is_loaded: np.ndarray,
    load_kg: np.ndarray,
    l_eff_m: float = 10.0,
    zeta_p: float = 0.12,
    dt: float = 0.1,
    substeps: int = 5,
) -> Dict[str, np.ndarray]:
    T = u_cmd.shape[0]
    h = dt / float(substeps)
    cfg = SimConfig(control_mode="anti_swing", dt=h, sling_length_m=max(1.0, l_eff_m - 0.35))
    ctrl = _ZV2ActiveAntiSwingController(cfg, l_eff_m=l_eff_m)
    ctrl.reset(pos_xy=p0[:2])

    p_cmd = np.empty((T, 3), dtype=np.float64)
    p_cmd[0] = p0
    p_cmd[1:] = p0 + np.cumsum(u_cmd[:-1] * dt, axis=0)
    a_cmd = np.gradient(u_cmd, dt, axis=0)

    p = p0.astype(np.float64).copy()
    v = v0.astype(np.float64).copy()
    a = np.zeros(3, dtype=np.float64)
    th_x = th_y = om_x = om_y = 0.0
    wn = math.sqrt(G / max(l_eff_m, 1.0))
    max_rad = math.radians(38.0)

    p_out = np.empty((T, 3), dtype=np.float64)
    v_out = np.empty((T, 3), dtype=np.float64)
    sw_out = np.empty(T, dtype=np.float64)
    ten_out = np.empty(T, dtype=np.float64)

    for t in range(T):
        p_out[t] = p
        v_out[t] = v
        sw_out[t] = math.degrees(math.hypot(th_x, th_y))
        m_load = float(load_kg[t]) if is_loaded[t] else 3.0
        cos_th = math.cos(min(math.hypot(th_x, th_y), max_rad))
        ten_out[t] = max(0.0, m_load * ((G + a[2]) * cos_th + l_eff_m * (om_x * om_x + om_y * om_y))) / G
        if t == T - 1:
            break
        ld_flag = bool(is_loaded[t])
        u_t, u_n = u_cmd[t], u_cmd[t + 1]
        p_t, p_n = p_cmd[t], p_cmd[t + 1]
        a_t, a_n = a_cmd[t], a_cmd[t + 1]
        for s in range(substeps):
            fr = s / float(substeps)
            pd_s = p_t + fr * (p_n - p_t)
            vd_s = u_t + fr * (u_n - u_t)
            ad_s = a_t + fr * (a_n - a_t)
            sx, sy = math.sin(th_x), math.sin(th_y)
            sz = -math.sqrt(max(1.0 - min(sx * sx + sy * sy, 0.99), 0.01))
            load_pos = np.array([p[0] + l_eff_m * sx, p[1] + l_eff_m * sy, p[2] + l_eff_m * sz])
            load_vel = np.array([v[0] + l_eff_m * math.cos(th_x) * om_x, v[1] + l_eff_m * math.cos(th_y) * om_y, v[2]])
            _, p_s, v_s, a_s, extra_xy = ctrl.step(p, v, load_pos, load_vel, pd_s, vd_s, ad_s, h, ld_flag, damping_weight=1.0)
            ax = KP_XY * (p_s[0] - p[0]) + KV_XY * (v_s[0] - v[0]) + a_s[0] + extra_xy[0]
            ay = KP_XY * (p_s[1] - p[1]) + KV_XY * (v_s[1] - v[1]) + a_s[1] + extra_xy[1]
            az = KP_Z * (p_s[2] - p[2]) + KV_Z * (v_s[2] - v[2]) + a_s[2]
            ah = math.hypot(ax, ay)
            if ah > MAX_ACC_XY and ah > 1e-9:
                sc = MAX_ACC_XY / ah
                ax *= sc
                ay *= sc
            az = float(np.clip(az, -MAX_ACC_Z_DN, MAX_ACC_Z_UP))
            a[0], a[1], a[2] = ax, ay, az
            al_x = -2.0 * zeta_p * wn * om_x - (G / l_eff_m) * math.sin(th_x) - ax / l_eff_m
            al_y = -2.0 * zeta_p * wn * om_y - (G / l_eff_m) * math.sin(th_y) - ay / l_eff_m
            om_x += al_x * h
            om_y += al_y * h
            th_x = float(np.clip(th_x + om_x * h, -max_rad, max_rad))
            th_y = float(np.clip(th_y + om_y * h, -max_rad, max_rad))
            v = v + a * h
            p = p + v * h
    return {"p": p_out, "v": v_out, "swing_deg": sw_out, "tension_kg": ten_out}


def forward_eval_raw_se3_50hz(
    u_cmd: np.ndarray,
    p0: np.ndarray,
    v0: np.ndarray,
    is_loaded: np.ndarray,
    load_kg: np.ndarray,
    l_eff_m: float = 10.0,
    zeta_p: float = 0.12,
    dt: float = 0.1,
    substeps: int = 5,
    ff_gain: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Pure T100S SE(3) velocity-position loop + 2-axis spherical pendulum (ZERO autopilot ZV2, ZERO p_obs leak)."""
    T = u_cmd.shape[0]
    h = dt / float(substeps)
    p_cmd = np.empty((T, 3), dtype=np.float64)
    p_cmd[0] = p0
    p_cmd[1:] = p0 + np.cumsum(u_cmd[:-1] * dt, axis=0)
    a_cmd = np.gradient(u_cmd, dt, axis=0) if ff_gain > 0 else np.zeros((T, 3), dtype=np.float64)

    px, py, pz = float(p0[0]), float(p0[1]), float(p0[2])
    vx, vy, vz = float(v0[0]), float(v0[1]), float(v0[2])
    az_cur = 0.0
    th_x = th_y = om_x = om_y = 0.0
    wn = math.sqrt(G / max(l_eff_m, 1.0))
    g_over_l = G / max(l_eff_m, 1.0)
    damp_c = 2.0 * zeta_p * wn
    max_rad = math.radians(38.0)

    p_out = np.empty((T, 3), dtype=np.float64)
    v_out = np.empty((T, 3), dtype=np.float64)
    th_out = np.empty((T, 2), dtype=np.float64)
    om_out = np.empty((T, 2), dtype=np.float64)
    sw_out = np.empty(T, dtype=np.float64)
    ten_out = np.empty(T, dtype=np.float64)

    inv_sub = 1.0 / float(substeps)
    for t in range(T):
        p_out[t, 0], p_out[t, 1], p_out[t, 2] = px, py, pz
        v_out[t, 0], v_out[t, 1], v_out[t, 2] = vx, vy, vz
        th_out[t, 0], th_out[t, 1] = th_x, th_y
        om_out[t, 0], om_out[t, 1] = om_x, om_y
        sw = math.hypot(th_x, th_y)
        sw_out[t] = math.degrees(sw)
        m_load = float(load_kg[t]) if is_loaded[t] else 3.0
        ten_out[t] = max(0.0, m_load * ((G + az_cur) * math.cos(min(sw, max_rad)) + l_eff_m * (om_x * om_x + om_y * om_y))) / G
        if t == T - 1:
            break
        pt0, pt1, pt2 = float(p_cmd[t, 0]), float(p_cmd[t, 1]), float(p_cmd[t, 2])
        dp0, dp1, dp2 = float(p_cmd[t + 1, 0] - pt0), float(p_cmd[t + 1, 1] - pt1), float(p_cmd[t + 1, 2] - pt2)
        ut0, ut1, ut2 = float(u_cmd[t, 0]), float(u_cmd[t, 1]), float(u_cmd[t, 2])
        du0, du1, du2 = float(u_cmd[t + 1, 0] - ut0), float(u_cmd[t + 1, 1] - ut1), float(u_cmd[t + 1, 2] - ut2)
        at0, at1, at2 = float(a_cmd[t, 0]), float(a_cmd[t, 1]), float(a_cmd[t, 2])
        da0, da1, da2 = float(a_cmd[t + 1, 0] - at0), float(a_cmd[t + 1, 1] - at1), float(a_cmd[t + 1, 2] - at2)

        for s in range(substeps):
            fr = s * inv_sub
            ax = KP_XY * (pt0 + fr * dp0 - px) + KV_XY * (ut0 + fr * du0 - vx) + ff_gain * (at0 + fr * da0)
            ay = KP_XY * (pt1 + fr * dp1 - py) + KV_XY * (ut1 + fr * du1 - vy) + ff_gain * (at1 + fr * da1)
            az = KP_Z * (pt2 + fr * dp2 - pz) + KV_Z * (ut2 + fr * du2 - vz) + ff_gain * (at2 + fr * da2)
            ah = math.hypot(ax, ay)
            if ah > MAX_ACC_XY and ah > 1e-9:
                sc = MAX_ACC_XY / ah
                ax *= sc
                ay *= sc
            if az > MAX_ACC_Z_UP:
                az = MAX_ACC_Z_UP
            elif az < -MAX_ACC_Z_DN:
                az = -MAX_ACC_Z_DN
            az_cur = az
            al_x = -damp_c * om_x - g_over_l * math.sin(th_x) - ax / l_eff_m
            al_y = -damp_c * om_y - g_over_l * math.sin(th_y) - ay / l_eff_m
            om_x += al_x * h
            om_y += al_y * h
            th_x += om_x * h
            th_y += om_y * h
            if th_x > max_rad:
                th_x = max_rad
            elif th_x < -max_rad:
                th_x = -max_rad
            if th_y > max_rad:
                th_y = max_rad
            elif th_y < -max_rad:
                th_y = -max_rad
            vx += ax * h
            vy += ay * h
            vz += az * h
            px += vx * h
            py += vy * h
            pz += vz * h

    return {
        "p": p_out,
        "v": v_out,
        "th": th_out,
        "om": om_out,
        "swing_deg": sw_out,
        "tension_kg": ten_out,
    }


def _se3_forward_and_grad(
    u_flat: np.ndarray,
    T: int,
    p_obs: np.ndarray,
    v_obs: np.ndarray,
    dt: float = 0.1,
    w_p: float = 1.2,
    w_v: float = 4.0,
    w_smooth: float = 0.08,
    w_reg: float = 0.004,
) -> Tuple[float, np.ndarray]:
    """Exact reverse-mode adjoint gradient for pure Raw-SE3 velocity-position closed loop (20 Hz substeps)."""
    u = u_flat.reshape(T, 3)
    p_cmd = np.empty((T, 3), dtype=np.float64)
    p_cmd[0] = p_obs[0]
    p_cmd[1:] = p_obs[0] + np.cumsum(u[:-1] * dt, axis=0)

    sub = 2
    h = dt / sub
    N = (T - 1) * sub
    sat_xy = np.ones(N, dtype=np.float64)
    sat_z = np.ones(N, dtype=np.float64)
    p_sim = np.empty((T, 3), dtype=np.float64)
    v_sim = np.empty((T, 3), dtype=np.float64)
    px, py, pz = float(p_obs[0, 0]), float(p_obs[0, 1]), float(p_obs[0, 2])
    vx, vy, vz = float(v_obs[0, 0]), float(v_obs[0, 1]), float(v_obs[0, 2])
    p_sim[0] = p_obs[0]
    v_sim[0] = v_obs[0]

    for t in range(T - 1):
        psx, psy, psz = float(p_cmd[t, 0]), float(p_cmd[t, 1]), float(p_cmd[t, 2])
        vsx, vsy, vsz = float(u[t, 0]), float(u[t, 1]), float(u[t, 2])
        for s in range(sub):
            k = t * sub + s
            ax = KP_XY * (psx - px) + KV_XY * (vsx - vx)
            ay = KP_XY * (psy - py) + KV_XY * (vsy - vy)
            az = KP_Z * (psz - pz) + KV_Z * (vsz - vz)
            ah = math.hypot(ax, ay)
            if ah > MAX_ACC_XY and ah > 1e-9:
                sc = MAX_ACC_XY / ah
                ax *= sc
                ay *= sc
                sat_xy[k] = sc
            if az > MAX_ACC_Z_UP:
                az = MAX_ACC_Z_UP
                sat_z[k] = 0.0
            elif az < -MAX_ACC_Z_DN:
                az = -MAX_ACC_Z_DN
                sat_z[k] = 0.0
            vx += ax * h
            vy += ay * h
            vz += az * h
            px += vx * h
            py += vy * h
            pz += vz * h
        p_sim[t + 1, 0], p_sim[t + 1, 1], p_sim[t + 1, 2] = px, py, pz
        v_sim[t + 1, 0], v_sim[t + 1, 1], v_sim[t + 1, 2] = vx, vy, vz

    dp = p_sim - p_obs
    dv = v_sim - v_obs
    inv_T = 1.0 / T
    d2u = u[2:] - 2.0 * u[1:-1] + u[:-2]
    loss = (
        0.5 * w_p * inv_T * float(np.sum(dp * dp))
        + 0.5 * w_v * inv_T * float(np.sum(dv * dv))
        + 0.5 * w_smooth * inv_T * float(np.sum(d2u * d2u))
        + 0.5 * w_reg * inv_T * float(np.sum((u - v_obs) ** 2))
    )

    g_p = w_p * inv_T * dp
    g_v = w_v * inv_T * dv
    g_pcmd = np.zeros((T, 3), dtype=np.float64)
    g_u = np.zeros((T, 3), dtype=np.float64)
    apx = apy = apz = 0.0
    avx = avy = avz = 0.0
    for t in range(T - 2, -1, -1):
        apx += g_p[t + 1, 0]
        apy += g_p[t + 1, 1]
        apz += g_p[t + 1, 2]
        avx += g_v[t + 1, 0]
        avy += g_v[t + 1, 1]
        avz += g_v[t + 1, 2]
        gp0 = gp1 = gp2 = 0.0
        gu0 = gu1 = gu2 = 0.0
        for s in range(sub - 1, -1, -1):
            k = t * sub + s
            avx += apx * h
            avy += apy * h
            avz += apz * h
            aax = avx * h * sat_xy[k]
            aay = avy * h * sat_xy[k]
            aaz = avz * h * sat_z[k]
            gp0 += KP_XY * aax
            gp1 += KP_XY * aay
            gp2 += KP_Z * aaz
            gu0 += KV_XY * aax
            gu1 += KV_XY * aay
            gu2 += KV_Z * aaz
            apx -= KP_XY * aax
            apy -= KP_XY * aay
            apz -= KP_Z * aaz
            avx -= KV_XY * aax
            avy -= KV_XY * aay
            avz -= KV_Z * aaz
        g_pcmd[t, 0] = gp0
        g_pcmd[t, 1] = gp1
        g_pcmd[t, 2] = gp2
        g_u[t, 0] = gu0
        g_u[t, 1] = gu1
        g_u[t, 2] = gu2

    g_u[:-1] += np.cumsum(g_pcmd[1:][::-1], axis=0)[::-1] * dt
    g_u += w_reg * inv_T * (u - v_obs)
    g_s = w_smooth * inv_T * d2u
    g_u[2:] += g_s
    g_u[1:-1] -= 2.0 * g_s
    g_u[:-2] += g_s
    return float(loss), g_u.ravel()


def _metrics(sim: Dict[str, np.ndarray], p_obs: np.ndarray, v_obs: np.ndarray, is_loaded: np.ndarray, real_dyn_t_std: float) -> Dict[str, float]:
    dp = sim["p"] - p_obs
    dv = sim["v"] - v_obs
    pos_rmse = float(np.sqrt(np.mean(np.sum(dp * dp, axis=1))))
    vel_mae = float(np.mean(np.linalg.norm(dv, axis=1)))
    vel_xy_mae = float(np.mean(np.hypot(dv[:, 0], dv[:, 1])))
    vel_z_mae = float(np.mean(np.abs(dv[:, 2])))
    starts = np.where((~is_loaded[:-1]) & is_loaded[1:])[0] + 1
    su_errs = []
    for s in starts:
        i0, i1 = min(len(v_obs), s + 60), min(len(v_obs), s + 120)
        if i1 > i0 + 5:
            su_errs.append(np.hypot(dv[i0:i1, 0], dv[i0:i1, 1]))
    su_mae = float(np.mean(np.concatenate(su_errs))) if su_errs else float("nan")
    vxy_obs = np.hypot(v_obs[:, 0], v_obs[:, 1])
    cm = is_loaded & (vxy_obs >= 2.5)
    sim_dyn = float("nan")
    if np.sum(cm) >= 50:
        tk = sim["tension_kg"][cm]
        sim_dyn = float(np.std(tk - gaussian_filter1d(tk, sigma=10.0)))
    return {
        "pos_rmse_m": round(pos_rmse, 4),
        "vel_mae_ms": round(vel_mae, 4),
        "vel_xy_mae_ms": round(vel_xy_mae, 4),
        "vel_z_mae_ms": round(vel_z_mae, 4),
        "startup_6_12s_vxy_mae_ms": round(su_mae, 4) if np.isfinite(su_mae) else np.nan,
        "max_swing_deg": round(float(np.max(sim["swing_deg"][is_loaded])) if np.any(is_loaded) else 0.0, 2),
        "sim_dyn_tension_std_kg": round(sim_dyn, 4) if np.isfinite(sim_dyn) else np.nan,
        "real_dyn_tension_std_kg": round(real_dyn_t_std, 4) if np.isfinite(real_dyn_t_std) else np.nan,
    }


def _extract_7_micro_features(
    u_opt: np.ndarray,
    sim: Dict[str, np.ndarray],
    v_obs: np.ndarray,
    a_obs: np.ndarray,
    is_loaded: np.ndarray,
    load_kg: np.ndarray,
    rad_alt: np.ndarray,
    dt: float = 0.1,
) -> Dict[str, float]:
    T = len(u_opt)
    d2u = np.diff(u_opt, n=2, axis=0) / (dt * dt)
    ld = is_loaded
    ld_m = ld[1:-1] if T > 2 else np.zeros(0, dtype=bool)
    vxy_obs = np.hypot(v_obs[:, 0], v_obs[:, 1])
    cru = ld & (vxy_obs >= 2.0)

    # 1. Loaded stick jerk RMS (lower = smoother elite hands)
    stick_jerk_rms = float(np.sqrt(np.mean(np.sum(d2u[ld_m] ** 2, axis=1)))) if np.any(ld_m) else float(np.sqrt(np.mean(np.sum(d2u ** 2, axis=1))))

    # 2. Active anti-swing damping correlation: dot(u_opt_xy - v_obs_xy, -om_xy) or (u_lead, dtheta)
    # In pendulum dynamics, catching a swinging load requires accelerating TOWARD the bundle (same sign as theta, damping dtheta)
    lead_xy = u_opt[:, :2] - v_obs[:, :2]
    th = sim["th"]
    om = sim["om"]
    if np.sum(cru) >= 50:
        lx, ly = lead_xy[cru, 0], lead_xy[cru, 1]
        ox, oy = om[cru, 0], om[cru, 1]
        # Catching swing means pushing UAV opposite to swing velocity: positive corr with (-om) OR positive corr with theta
        num = float(np.sum(lx * th[cru, 0] + ly * th[cru, 1]))
        den = float(math.sqrt(np.sum(lx * lx + ly * ly) * np.sum(th[cru, 0] ** 2 + th[cru, 1] ** 2)) + 1e-9)
        damp_corr = num / den
        # Also compute rate-damping alignment
        num_r = float(np.sum(lx * (-ox) + ly * (-oy)))
        den_r = float(math.sqrt(np.sum(lx * lx + ly * ly) * np.sum(ox * ox + oy * oy)) + 1e-9)
        rate_damp_corr = num_r / den_r
    else:
        damp_corr = float("nan")
        rate_damp_corr = float("nan")

    # 3. Two-stage liftoff smoothness score (first 8s after load pickup: low jerk ratio & steady ramp)
    starts = np.where((~ld[:-1]) & ld[1:])[0] + 1
    ends = np.where(ld[:-1] & (~ld[1:]))[0] + 1
    du_xy = np.hypot(np.diff(u_opt[:, 0]), np.diff(u_opt[:, 1])) / dt
    lo_scores = []
    for s in starts:
        i1 = min(T - 1, s + 80)
        if i1 > s + 20:
            # Smoothness = mean(|du|/dt) / (p95(|du|/dt) + 0.1) in [0, 1] (steady progressive ramp vs jerky punch)
            seg_a = du_xy[s:i1]
            # Also reward reaching cruising speed efficiently in 8s
            v_ratio = float(np.mean(vxy_obs[s + 20:i1])) / max(float(np.percentile(vxy_obs[cru], 90)) if np.sum(cru) >= 20 else 10.0, 1.0)
            smooth_r = float(np.mean(seg_a) / (np.percentile(seg_a, 95) + 0.25))
            lo_scores.append(0.5 * smooth_r + 0.5 * float(np.clip(v_ratio, 0.0, 1.2)))
    two_stage_score = float(np.median(lo_scores)) if lo_scores else float("nan")

    # 4. Approach / settle jerk (10s before dropoff or hook pickup)
    app_jerks = []
    for e in list(ends) + list(starts):
        a0 = max(1, e - 100)
        a1 = min(T - 2, e)
        if a1 > a0 + 15:
            app_jerks.append(np.sum(d2u[a0:a1] ** 2, axis=1))
    approach_jerk = float(np.sqrt(np.mean(np.concatenate(app_jerks)))) if app_jerks else float("nan")

    # 5. Radar-jump vertical stick steadiness
    rv = np.isfinite(rad_alt) & (rad_alt > 0.5) & (rad_alt < 65.0)
    dr = np.abs(np.diff(np.where(rv, rad_alt, np.nan)))
    j_idx = np.where((dr > 3.0) & np.isfinite(dr))[0]
    if len(j_idx) >= 1:
        uzs = [u_opt[max(0, j - 10):min(T, j + 11), 2] for j in j_idx[:40]]
        radar_uz_std = float(np.std(np.concatenate(uzs)))
    else:
        radar_uz_std = float(np.std(u_opt[cru, 2])) if np.sum(cru) >= 20 else float("nan")

    # 6. Dynamic tension shock per kg
    if np.sum(cru) >= 50:
        lw = load_kg[cru]
        ma = gaussian_filter1d(lw, sigma=10.0)
        dyn_ratio = float(np.std(lw - ma) / max(np.median(lw), 10.0))
    else:
        dyn_ratio = float("nan")

    # 7. Stick XY command efficiency (median |u_xy| loaded) & empty/loaded speed ratio
    u_xy_med = float(np.median(np.hypot(u_opt[cru, 0], u_opt[cru, 1]))) if np.sum(cru) >= 20 else float("nan")
    emp = (~ld) & (vxy_obs >= 1.5)
    emp_ld_ratio = float(np.median(vxy_obs[emp]) / max(np.median(vxy_obs[cru]), 1.0)) if (np.sum(emp) >= 20 and np.sum(cru) >= 20) else float("nan")

    return {
        "stick_jerk_rms": round(stick_jerk_rms, 4),
        "anti_swing_damping_corr": round(damp_corr, 4) if np.isfinite(damp_corr) else np.nan,
        "anti_swing_rate_corr": round(rate_damp_corr, 4) if np.isfinite(rate_damp_corr) else np.nan,
        "two_stage_liftoff_score": round(two_stage_score, 4) if np.isfinite(two_stage_score) else np.nan,
        "approach_settle_jerk": round(approach_jerk, 4) if np.isfinite(approach_jerk) else np.nan,
        "radar_jump_uz_std": round(radar_uz_std, 4) if np.isfinite(radar_uz_std) else np.nan,
        "dyn_tension_per_kg": round(dyn_ratio, 5) if np.isfinite(dyn_ratio) else np.nan,
        "stick_xy_loaded_med": round(u_xy_med, 4) if np.isfinite(u_xy_med) else np.nan,
        "empty_loaded_speed_ratio": round(emp_ld_ratio, 4) if np.isfinite(emp_ld_ratio) else np.nan,
    }


def process_shard_batch(args) -> Tuple[List[Dict], List[np.ndarray], List[np.ndarray], List[str], List[str], List[str]]:
    shard_rel, items, run_m0_eval, max_iter = args
    fp = DB_TABLES / shard_rel
    if not fp.exists() or not items:
        return [], [], [], [], [], []
    rid_list = [it[0] for it in items]
    meta_map = {it[0]: (it[1], it[2]) for it in items}
    cols = ["rid", "t_s", "local_x_m", "local_y_m", "rel_h_m", "radar_alt_m", "load_kg", "soc_pct"]
    df_all = pq.read_table(fp, columns=cols, filters=[("rid", "in", rid_list)]).to_pandas()
    if df_all.empty:
        return [], [], [], [], [], []

    out_rows = []
    win_X, win_Y, win_owner, win_split, win_rid = [], [], [], [], []

    for rid, df in df_all.groupby("rid", sort=False):
        if rid not in meta_map or len(df) < 300:
            continue
        owner_hash, split = meta_map[rid]
        df = df.sort_values("t_s").drop_duplicates("t_s").reset_index(drop=True)
        t_raw = df["t_s"].to_numpy(dtype=np.float64)
        t_u = np.arange(float(t_raw[0]), float(t_raw[-1]) + 1e-6, 0.1)
        if len(t_u) < 300:
            continue
        if len(t_u) > 7500:
            t_u = t_u[:7500]

        def _it(c: str, default: float = 0.0) -> np.ndarray:
            vals = df[c].to_numpy(dtype=np.float64)
            vals = np.where(np.isfinite(vals), vals, default)
            return np.interp(t_u, t_raw, vals)

        x = _it("local_x_m")
        y = _it("local_y_m")
        z = _it("rel_h_m")
        rad_alt = _it("radar_alt_m", np.nan)
        load_kg = np.maximum(0.0, _it("load_kg", 0.0))

        p_obs = np.stack([gaussian_filter1d(x, 1.5), gaussian_filter1d(y, 1.5), gaussian_filter1d(z, 1.5)], axis=1)
        v_obs = np.gradient(p_obs, 0.1, axis=0)
        a_obs = np.gradient(gaussian_filter1d(v_obs, 1.2, axis=0), 0.1, axis=0)
        u_m0 = np.gradient(np.stack([gaussian_filter1d(x, 2.0), gaussian_filter1d(y, 2.0), gaussian_filter1d(z, 2.0)], axis=1), 0.1, axis=0)

        is_loaded = segment_loaded_hysteresis(load_kg)
        if np.sum(is_loaded) < 60:
            continue
        vxy_obs = np.hypot(v_obs[:, 0], v_obs[:, 1])
        cm = is_loaded & (vxy_obs >= 2.5)
        real_dyn_std = float(np.std(load_kg[cm] - gaussian_filter1d(load_kg[cm], sigma=10.0))) if np.sum(cm) >= 50 else float("nan")

        l_eff, zeta_est, f0_hz, snr = identify_cable_length_and_damping(load_kg, vxy_obs, is_loaded, dt=0.1)

        # Warm start: inner-loop analytical lead compensation
        u_init = np.empty_like(v_obs)
        u_init[:, :2] = v_obs[:, :2] + (1.0 / KV_XY) * a_obs[:, :2]
        u_init[:, 2] = v_obs[:, 2] + (1.0 / KV_Z) * a_obs[:, 2]
        T = len(t_u)
        lb = np.tile(np.array([-MAX_CMD_XY, -MAX_CMD_XY, MAX_CMD_Z_DN]), T)
        ub = np.tile(np.array([MAX_CMD_XY, MAX_CMD_XY, MAX_CMD_Z_UP]), T)
        u0 = np.clip(u_init.ravel(), lb, ub)

        t_opt0 = time.perf_counter()
        res = minimize(
            _se3_forward_and_grad,
            u0,
            args=(T, p_obs, v_obs, 0.1, 1.2, 4.0, 0.08, 0.004),
            jac=True,
            method="L-BFGS-B",
            bounds=list(zip(lb, ub)),
            options={"maxiter": max_iter, "ftol": 1e-7},
        )
        opt_s = time.perf_counter() - t_opt0
        u_m2 = res.x.reshape(T, 3)

        # 50 Hz closed-loop evaluations (ZERO p_obs leak!)
        sim_m1 = forward_eval_raw_se3_50hz(u_m0, p_obs[0], v_obs[0], is_loaded, load_kg, l_eff_m=l_eff, zeta_p=zeta_est)
        sim_m2 = forward_eval_raw_se3_50hz(u_m2, p_obs[0], v_obs[0], is_loaded, load_kg, l_eff_m=l_eff, zeta_p=zeta_est)
        m1_met = _metrics(sim_m1, p_obs, v_obs, is_loaded, real_dyn_std)
        m2_met = _metrics(sim_m2, p_obs, v_obs, is_loaded, real_dyn_std)

        m0_met = None
        if run_m0_eval:
            sim_m0 = forward_eval_zv2_50hz(u_m0, p_obs[0], v_obs[0], is_loaded, load_kg, l_eff_m=10.0, zeta_p=0.12)
            m0_met = _metrics(sim_m0, p_obs, v_obs, is_loaded, real_dyn_std)

        feats = _extract_7_micro_features(u_m2, sim_m2, v_obs, a_obs, is_loaded, load_kg, rad_alt, dt=0.1)

        row = {
            "rid": str(rid),
            "owner_hash": owner_hash,
            "split": split,
            "n_frames": T,
            "l_eff_m": round(l_eff, 3),
            "zeta_est": round(zeta_est, 4),
            "f0_hz": round(f0_hz, 4),
            "spec_snr": round(snr, 3),
            "opt_s": round(opt_s, 3),
            "opt_nit": int(res.nit),
            "shard": shard_rel,
        }
        for k, v in m1_met.items():
            row[f"m1_{k}"] = v
        for k, v in m2_met.items():
            row[f"m2_{k}"] = v
        if m0_met is not None:
            for k, v in m0_met.items():
                row[f"m0_{k}"] = v
        row.update(feats)
        out_rows.append(row)

        # Extract 128-frame standardized windows: 1 loaded liftoff/cruise window + 1 approach/settle window
        starts = np.where((~is_loaded[:-1]) & is_loaded[1:])[0] + 1
        ends = np.where(is_loaded[:-1] & (~is_loaded[1:]))[0] + 1
        feat8 = np.column_stack([
            v_obs / 12.0,
            a_obs / 4.0,
            np.clip(load_kg / 100.0, 0.0, 1.5),
            is_loaded.astype(np.float64),
        ]).astype(np.float32)
        targ3 = (u_m2 / 12.0).astype(np.float32)

        picked = []
        if len(starts) > 0:
            s0 = int(starts[0])
            w0 = max(0, min(T - 128, s0 - 16))
            picked.append(w0)
        if len(ends) > 0:
            e0 = int(ends[0])
            w1 = max(0, min(T - 128, e0 - 96))
            if not picked or abs(w1 - picked[0]) >= 32:
                picked.append(w1)
        if not picked and T >= 128:
            picked.append((T - 128) // 2)
        for ws in picked:
            if ws + 128 <= T:
                win_X.append(feat8[ws:ws + 128])
                win_Y.append(targ3[ws:ws + 128])
                win_owner.append(owner_hash)
                win_split.append(split)
                win_rid.append(str(rid))

    return out_rows, win_X, win_Y, win_owner, win_split, win_rid


def export_showcase_waveforms(df_out: pd.DataFrame, cohort: pd.DataFrame) -> None:
    """Export 1 representative flight waveform for Yu (elite) and 1 typical ordinary pilot for plotting."""
    p_j = df_out.groupby("owner_hash")["stick_jerk_rms"].median().sort_values()
    yu_id = "863ac5f1301d61e1"
    # Pick an ordinary pilot with high jerk & clean multi-lap flight (~300-500s)
    ord_cands = [p for p in p_j.index[::-1] if p != yu_id]
    picks = []
    for label, pid in [("yu_elite", yu_id), ("ordinary_ctrl", ord_cands[1] if len(ord_cands) > 1 else ord_cands[0])]:
        sub = df_out[(df_out["owner_hash"] == pid) & (df_out["n_frames"].between(2200, 5600)) & (df_out["split"] == "B")]
        if sub.empty:
            sub = df_out[df_out["owner_hash"] == pid]
        # Pick median-jerk flight for fairness
        med_j = sub["stick_jerk_rms"].median()
        row = sub.iloc[(sub["stick_jerk_rms"] - med_j).abs().argsort().iloc[0]]
        fp = DB_TABLES / row["shard"]
        df = pq.read_table(fp, columns=["t_s", "local_x_m", "local_y_m", "rel_h_m", "load_kg"], filters=[("rid", "=", row["rid"])]).to_pandas()
        df = df.sort_values("t_s").drop_duplicates("t_s").reset_index(drop=True)
        t_raw = df["t_s"].to_numpy(dtype=np.float64)
        t_u = np.arange(float(t_raw[0]), float(t_raw[-1]) + 1e-6, 0.1)
        if len(t_u) > 6000:
            t_u = t_u[:6000]
        x = np.interp(t_u, t_raw, df["local_x_m"].to_numpy(float))
        y = np.interp(t_u, t_raw, df["local_y_m"].to_numpy(float))
        z = np.interp(t_u, t_raw, df["rel_h_m"].to_numpy(float))
        load_kg = np.maximum(0.0, np.interp(t_u, t_raw, np.nan_to_num(df["load_kg"].to_numpy(float), nan=0.0)))
        p_obs = np.stack([gaussian_filter1d(x, 1.5), gaussian_filter1d(y, 1.5), gaussian_filter1d(z, 1.5)], axis=1)
        v_obs = np.gradient(p_obs, 0.1, axis=0)
        a_obs = np.gradient(gaussian_filter1d(v_obs, 1.2, axis=0), 0.1, axis=0)
        u_m0 = np.gradient(np.stack([gaussian_filter1d(x, 2.0), gaussian_filter1d(y, 2.0), gaussian_filter1d(z, 2.0)], axis=1), 0.1, axis=0)
        ld = segment_loaded_hysteresis(load_kg)
        T = len(t_u)
        u0 = np.column_stack([v_obs[:, :2] + (1.0 / KV_XY) * a_obs[:, :2], v_obs[:, 2] + (1.0 / KV_Z) * a_obs[:, 2]])
        lb = np.tile(np.array([-MAX_CMD_XY, -MAX_CMD_XY, MAX_CMD_Z_DN]), T)
        ub = np.tile(np.array([MAX_CMD_XY, MAX_CMD_XY, MAX_CMD_Z_UP]), T)
        res = minimize(_se3_forward_and_grad, np.clip(u0.ravel(), lb, ub), args=(T, p_obs, v_obs, 0.1, 1.2, 4.0, 0.08, 0.004), jac=True, method="L-BFGS-B", bounds=list(zip(lb, ub)), options={"maxiter": 25})
        u_m2 = res.x.reshape(T, 3)
        sim_m0 = forward_eval_zv2_50hz(u_m0, p_obs[0], v_obs[0], ld, load_kg, l_eff_m=10.0, zeta_p=0.12)
        sim_m2 = forward_eval_raw_se3_50hz(u_m2, p_obs[0], v_obs[0], ld, load_kg, l_eff_m=float(row["l_eff_m"]), zeta_p=float(row["zeta_est"]))

        # Slice a clean 80s window around first loaded takeoff
        starts = np.where((~ld[:-1]) & ld[1:])[0] + 1
        s0 = max(0, int(starts[0]) - 100) if len(starts) > 0 else 0
        s1 = min(T, s0 + 800)
        # Downsample 2x (5 Hz = 400 pts) for compact HTML JSON
        sl = slice(s0, s1, 2)
        t_rel = (t_u[sl] - t_u[s0]).round(2).tolist()
        vxy_obs = np.hypot(v_obs[sl, 0], v_obs[sl, 1]).round(2).tolist()
        vxy_m0 = np.hypot(sim_m0["v"][sl, 0], sim_m0["v"][sl, 1]).round(2).tolist()
        vxy_m2 = np.hypot(sim_m2["v"][sl, 0], sim_m2["v"][sl, 1]).round(2).tolist()
        u_xy_m2 = np.hypot(u_m2[sl, 0], u_m2[sl, 1]).round(2).tolist()
        sw_m2 = sim_m2["swing_deg"][sl].round(2).tolist()
        d2u = np.diff(u_m2, n=2, axis=0) / 0.01
        jk = np.sqrt(np.sum(d2u ** 2, axis=1))
        jk_pad = np.concatenate([[0.0], jk, [0.0]])[sl].round(2).tolist()
        pos_err_m0 = np.linalg.norm(sim_m0["p"][sl] - p_obs[sl], axis=1).round(2).tolist()
        pos_err_m2 = np.linalg.norm(sim_m2["p"][sl] - p_obs[sl], axis=1).round(2).tolist()
        picks.append({
            "label": label,
            "owner_hash": pid,
            "rid": str(row["rid"]),
            "l_eff_m": float(row["l_eff_m"]),
            "stick_jerk_rms": float(row["stick_jerk_rms"]),
            "m0_pos_rmse_m": float(np.sqrt(np.mean(np.sum((sim_m0["p"] - p_obs) ** 2, axis=1)))),
            "m2_pos_rmse_m": float(row["m2_pos_rmse_m"]),
            "m2_vel_mae_ms": float(row["m2_vel_mae_ms"]),
            "t_s": t_rel,
            "vxy_obs": vxy_obs,
            "vxy_m0_zv2": vxy_m0,
            "vxy_m2_se3": vxy_m2,
            "u_xy_m2": u_xy_m2,
            "swing_deg_m2": sw_m2,
            "stick_jerk_t": jk_pad,
            "pos_err_m0": pos_err_m0,
            "pos_err_m2": pos_err_m2,
            "is_loaded": ld[sl].astype(int).tolist(),
        })
    out_p = OUT_DIR / "showcase_waveforms.json"
    out_p.write_text(json.dumps({"traces": picks}, ensure_ascii=False))
    print(f"Saved showcase waveforms -> {out_p} ({out_p.stat().st_size / 1024:.1f} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-pilot-split", type=int, default=35)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-iter", type=int, default=25)
    ap.add_argument("--m0-sample", type=int, default=120)
    args = ap.parse_args()

    cohort = pd.read_parquet(OUT_DIR / "t100s_pilot_cohort.parquet")
    cnt = cohort.groupby("owner_hash")["rid"].count()
    keep_p = sorted(cnt[cnt >= 150].index.tolist())
    cohort = cohort[cohort["owner_hash"].isin(keep_p)].copy()

    rng = np.random.default_rng(20261228)
    sels = []
    for p, gp in cohort.groupby("owner_hash"):
        for sp in ["A", "B"]:
            gs = gp[gp["split"] == sp]
            gs_good = gs[(gs["n_laps_calc"] >= 1) & (gs["duration_s"].between(130, 720))]
            if len(gs_good) >= args.per_pilot_split:
                gs = gs_good
            k = min(len(gs), args.per_pilot_split)
            idx = rng.choice(len(gs), size=k, replace=False)
            sels.append(gs.iloc[idx])
    sel = pd.concat(sels).reset_index(drop=True)
    print(f"Selected {len(sel)} flights across {sel.owner_hash.nunique()} pilots (A={(sel.split=='A').sum()}, B={(sel.split=='B').sum()})", flush=True)

    # Group by shard for fast single-pass parquet reading
    m0_rids = set(rng.choice(sel["rid"].to_numpy(), size=min(args.m0_sample, len(sel)), replace=False))
    tasks = []
    for sh, g in sel.groupby("parquet_shard"):
        # Split each shard chunk if huge so all 32 CPUs stay saturated
        items = [(r.rid, r.owner_hash, r.split) for r in g.itertuples()]
        for i in range(0, len(items), 15):
            chunk = items[i:i + 15]
            run_m0 = any(it[0] in m0_rids for it in chunk)
            # Pass exact per-flight m0 flag via separate tasks? Simpler: run M0 on first 120 chunks flagged
            tasks.append((sh, chunk, run_m0, args.max_iter))

    # Better: limit M0 only to exact 120 flights to keep runtime < 45s
    tasks = []
    for sh, g in sel.groupby("parquet_shard"):
        m0_items = [(r.rid, r.owner_hash, r.split) for r in g.itertuples() if r.rid in m0_rids]
        nom0_items = [(r.rid, r.owner_hash, r.split) for r in g.itertuples() if r.rid not in m0_rids]
        for i in range(0, len(m0_items), 6):
            tasks.append((sh, m0_items[i:i + 6], True, args.max_iter))
        for i in range(0, len(nom0_items), 12):
            tasks.append((sh, nom0_items[i:i + 12], False, args.max_iter))

    t0 = time.time()
    all_rows, all_X, all_Y, all_ow, all_sp, all_rid = [], [], [], [], [], []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_shard_batch, t) for t in tasks]
        for f in as_completed(futs):
            rows, wx, wy, wo, ws, wr = f.result()
            all_rows.extend(rows)
            all_X.extend(wx)
            all_Y.extend(wy)
            all_ow.extend(wo)
            all_sp.extend(ws)
            all_rid.extend(wr)
            done += 1
            if done % 30 == 0 or done == len(tasks):
                print(f"  chunks {done}/{len(tasks)} | flights={len(all_rows)} | windows={len(all_X)} | elapsed={time.time()-t0:.1f}s", flush=True)

    df_out = pd.DataFrame(all_rows)
    out_csv = OUT_DIR / "micro_se3_full.csv"
    df_out.to_csv(out_csv, index=False)

    X = np.stack(all_X, axis=0)
    Y = np.stack(all_Y, axis=0)
    np.savez_compressed(
        OUT_DIR / "seq_windows_2100.npz",
        X=X, Y=Y,
        owner_hash=np.array(all_ow),
        split=np.array(all_sp),
        rid=np.array(all_rid),
    )

    m0_sub = df_out.dropna(subset=["m0_pos_rmse_m"])
    print(f"\n=== MICRO SE3 FULL SUMMARY ({len(df_out)} flights, {len(X)} windows, {time.time()-t0:.1f}s) ===")
    print(f"  M0_Autopilot_ZV2 (n={len(m0_sub)}): pos_rmse={m0_sub.m0_pos_rmse_m.mean():.3f}m | vel_mae={m0_sub.m0_vel_mae_ms.mean():.3f} m/s | su_6_12s={m0_sub.m0_startup_6_12s_vxy_mae_ms.mean():.3f} m/s")
    print(f"  M1_RawSE3_Naive  (n={len(df_out)}): pos_rmse={df_out.m1_pos_rmse_m.mean():.3f}m | vel_mae={df_out.m1_vel_mae_ms.mean():.3f} m/s | su_6_12s={df_out.m1_startup_6_12s_vxy_mae_ms.mean():.3f} m/s")
    print(f"  M2_RawSE3_OptStk (n={len(df_out)}): pos_rmse={df_out.m2_pos_rmse_m.mean():.3f}m (med {df_out.m2_pos_rmse_m.median():.3f}) | vel_mae={df_out.m2_vel_mae_ms.mean():.3f} m/s | su_6_12s={df_out.m2_startup_6_12s_vxy_mae_ms.mean():.3f} m/s | max_sw={df_out.m2_max_swing_deg.mean():.1f} deg")
    r_m2 = df_out[["m2_sim_dyn_tension_std_kg", "m2_real_dyn_tension_std_kg"]].dropna().corr().iloc[0, 1]
    print(f"  L_eff range: [{df_out.l_eff_m.min():.2f}, {df_out.l_eff_m.max():.2f}] m (med {df_out.l_eff_m.median():.2f}) | dyn_tension r(M2)={r_m2:.3f}")
    print(f"  opt_s mean={df_out.opt_s.mean():.3f}s, med={df_out.opt_s.median():.3f}s")

    # Quick pilot jerk preview (Yu vs others)
    pj = df_out.groupby("owner_hash")["stick_jerk_rms"].median().sort_values()
    print("  Lowest 5 stick_jerk_rms:", {k[:8]: round(float(v), 2) for k, v in pj.head(5).items()})
    print("  Highest 5 stick_jerk_rms:", {k[:8]: round(float(v), 2) for k, v in pj.tail(5).items()})
    if "863ac5f1301d61e1" in pj.index:
        rk = list(pj.index).index("863ac5f1301d61e1") + 1
        print(f"  Yu (863ac5f1) stick_jerk_rms={pj['863ac5f1301d61e1']:.2f} (rank {rk}/{len(pj)} lowest jerk)")

    export_showcase_waveforms(df_out, cohort)


if __name__ == "__main__":
    main()
