#!/usr/bin/env python3
"""Micro 10 Hz inverse dynamics (stick/velocity-command inversion) for zhushan_env v2.6 (zv2_active).

Compares:
  - M0_OpenLoop_Smooth: smoothed obs velocity fed directly into v2.6 closed loop (L=10m, zeta=0.12)
  - M1_Physics_ZV2_Deconv: FFT/Welch dynamic-tension L_eff identification + lead compensation + ZV2 Wiener/Tikhonov deconvolution
  - M2_ClosedLoop_Opt_Inv: L-BFGS-B closed-loop optimal inverse control with exact adjoint gradient

Also validates inverted commands directly through the imported zhushan_env.env_gym._ZV2ActiveAntiSwingController
+ coupled SE(3)-style velocity loop + 2-axis spherical pendulum at 50 Hz (substeps=5 per 0.1 s frame).
"""
from __future__ import annotations

import argparse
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
from zhushan_env.env_gym import ANTI_SWING_MODES, _ZV2ActiveAntiSwingController

DB_TABLES = Path("/data/dji_agras_db_20261219/tables")
OUT_DIR = Path("/data/pilot_inversion_v26_gpu016/out")
G = 9.81

# Default T100S closed-loop tracking parameters (matched to SE3 outer loop + tilt envelope)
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
    """Identify effective cable length L_eff in [8, 22] m and damping zeta from 10 Hz dynamic tension spectrum."""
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


def get_zv2_params(l_eff_m: float) -> Tuple[float, float, float]:
    cfg = ANTI_SWING_MODES["zv2_active"]
    zeta_eff = float(cfg["zv_zeta_eff"])
    delay_scale = float(cfg["zv_delay_scale"])
    omega_n = math.sqrt(G / max(l_eff_m, 1.0))
    omega_d = omega_n * math.sqrt(max(1.0 - zeta_eff * zeta_eff, 1e-6))
    half_period = (math.pi / omega_d) * delay_scale
    K = math.exp(-zeta_eff * math.pi / math.sqrt(max(1.0 - zeta_eff * zeta_eff, 1e-6)))
    A1 = 1.0 / (1.0 + K)
    A2 = K / (1.0 + K)
    return A1, A2, half_period


def forward_eval_v26_imported(
    u_cmd: np.ndarray,
    p0: np.ndarray,
    v0: np.ndarray,
    is_loaded: np.ndarray,
    load_kg: np.ndarray,
    l_eff_m: float,
    zeta_p: float = 0.12,
    dt: float = 0.1,
    substeps: int = 5,
    use_real_zv2: bool = True,
) -> Dict[str, np.ndarray]:
    """Validate command sequence u_cmd (T, 3) through the REAL imported _ZV2ActiveAntiSwingController."""
    T = u_cmd.shape[0]
    h = dt / float(substeps)
    cfg = SimConfig(control_mode="anti_swing" if use_real_zv2 else "baseline", dt=h, sling_length_m=max(1.0, l_eff_m - 0.35))
    ctrl = _ZV2ActiveAntiSwingController(cfg, l_eff_m=l_eff_m)
    ctrl.reset(pos_xy=p0[:2])

    p_cmd_traj = np.empty((T, 3), dtype=np.float64)
    p_cmd_traj[0] = p0
    for t in range(1, T):
        p_cmd_traj[t] = p_cmd_traj[t - 1] + u_cmd[t - 1] * dt
    a_cmd_traj = np.gradient(u_cmd, dt, axis=0)

    p = p0.astype(np.float64).copy()
    v = v0.astype(np.float64).copy()
    a = np.zeros(3, dtype=np.float64)
    th_x = th_y = om_x = om_y = 0.0
    wn = math.sqrt(G / max(l_eff_m, 1.0))

    p_out = np.empty((T, 3), dtype=np.float64)
    v_out = np.empty((T, 3), dtype=np.float64)
    a_out = np.empty((T, 3), dtype=np.float64)
    sw_out = np.empty(T, dtype=np.float64)
    ten_out = np.empty(T, dtype=np.float64)

    max_rad = math.radians(38.0)
    for t in range(T):
        p_out[t] = p
        v_out[t] = v
        a_out[t] = a
        sw_out[t] = math.degrees(math.hypot(th_x, th_y))
        m_load = float(load_kg[t]) if is_loaded[t] else 3.0
        cos_th = math.cos(min(math.hypot(th_x, th_y), max_rad))
        a_cent = l_eff_m * (om_x * om_x + om_y * om_y)
        ten_out[t] = max(0.0, m_load * ((G + a[2]) * cos_th + a_cent))

        if t == T - 1:
            break

        ld_flag = bool(is_loaded[t])
        u_t = u_cmd[t]
        u_n = u_cmd[t + 1]
        p_t = p_cmd_traj[t]
        p_n = p_cmd_traj[t + 1]
        a_t = a_cmd_traj[t]
        a_n = a_cmd_traj[t + 1]

        for s in range(substeps):
            frac = s / float(substeps)
            pd_s = p_t + frac * (p_n - p_t)
            vd_s = u_t + frac * (u_n - u_t)
            ad_s = a_t + frac * (a_n - a_t)

            sx, sy = math.sin(th_x), math.sin(th_y)
            sz = -math.sqrt(max(1.0 - min(sx * sx + sy * sy, 0.99), 0.01))
            load_pos = np.array([p[0] + l_eff_m * sx, p[1] + l_eff_m * sy, p[2] + l_eff_m * sz])
            load_vel = np.array([
                v[0] + l_eff_m * math.cos(th_x) * om_x,
                v[1] + l_eff_m * math.cos(th_y) * om_y,
                v[2],
            ])

            _, p_s, v_s, a_s, extra_xy = ctrl.step(
                p, v, load_pos, load_vel, pd_s, vd_s, ad_s, h, ld_flag, damping_weight=1.0
            )
            ax_des = KP_XY * (p_s[0] - p[0]) + KV_XY * (v_s[0] - v[0]) + a_s[0] + extra_xy[0]
            ay_des = KP_XY * (p_s[1] - p[1]) + KV_XY * (v_s[1] - v[1]) + a_s[1] + extra_xy[1]
            az_des = KP_Z * (p_s[2] - p[2]) + KV_Z * (v_s[2] - v[2]) + a_s[2]

            ah = math.hypot(ax_des, ay_des)
            if ah > MAX_ACC_XY and ah > 1e-9:
                sc = MAX_ACC_XY / ah
                ax_des *= sc
                ay_des *= sc
            az_des = float(np.clip(az_des, -MAX_ACC_Z_DN, MAX_ACC_Z_UP))

            a[0], a[1], a[2] = ax_des, ay_des, az_des
            al_x = -2.0 * zeta_p * wn * om_x - (G / l_eff_m) * math.sin(th_x) - ax_des / l_eff_m
            al_y = -2.0 * zeta_p * wn * om_y - (G / l_eff_m) * math.sin(th_y) - ay_des / l_eff_m
            om_x += al_x * h
            om_y += al_y * h
            th_x = float(np.clip(th_x + om_x * h, -max_rad, max_rad))
            th_y = float(np.clip(th_y + om_y * h, -max_rad, max_rad))

            v = v + a * h
            p = p + v * h

    return {
        "p": p_out,
        "v": v_out,
        "a": a_out,
        "swing_deg": sw_out,
        "tension_kg": ten_out / G,
    }


def _forward_and_grad_fast(
    u_flat: np.ndarray,
    T: int,
    p_obs: np.ndarray,
    v_obs: np.ndarray,
    is_loaded: np.ndarray,
    l_eff_m: float,
    zeta_p: float = 0.12,
    dt: float = 0.1,
    w_p: float = 0.8,
    w_v: float = 2.5,
    w_smooth: float = 0.35,
    w_vel_cmd_reg: float = 0.008,
) -> Tuple[float, np.ndarray]:
    """Fast closed-loop forward simulation (20 Hz substeps) + exact reverse-mode adjoint gradient."""
    u = u_flat.reshape(T, 3)
    A1, A2, half_period = get_zv2_params(l_eff_m)
    idx2 = max(1, int(round(half_period / dt)))
    cfg = ANTI_SWING_MODES["zv2_active"]
    k_theta = float(cfg["k_theta"])
    k_dtheta = float(cfg["k_dtheta"])
    k_v_comp = float(cfg["k_v_comp"])
    tau_p_comp = float(cfg["tau_p_comp"])
    wn = math.sqrt(G / max(l_eff_m, 1.0))
    wn2 = G / max(l_eff_m, 1.0)
    damp_c = 2.0 * zeta_p * wn

    ld = is_loaded.astype(np.float64)
    p_cmd = np.empty((T, 3), dtype=np.float64)
    p_cmd[0] = p_obs[0]
    p_cmd[1:] = p_obs[0] + np.cumsum(u[:-1] * dt, axis=0)

    idx_shift = np.clip(np.arange(T) - idx2, 0, T - 1)
    v_s = u.copy()
    p_s = p_cmd.copy()
    if np.any(is_loaded):
        v_s[is_loaded, :2] = A1 * u[is_loaded, :2] + A2 * u[idx_shift[is_loaded], :2]
        p_s[is_loaded, :2] = A1 * p_cmd[is_loaded, :2] + A2 * p_cmd[idx_shift[is_loaded], :2]

    sub = 2
    h = dt / sub
    N = (T - 1) * sub
    p_sim = np.empty((T, 3), dtype=np.float64)
    v_sim = np.empty((T, 3), dtype=np.float64)
    gate_hist = np.empty(N, dtype=np.float64)
    ld_hist = np.empty(N, dtype=np.float64)
    sat_xy_hist = np.empty(N, dtype=np.float64)
    sat_z_hist = np.empty(N, dtype=np.float64)

    px, py, pz = float(p_obs[0, 0]), float(p_obs[0, 1]), float(p_obs[0, 2])
    vx, vy, vz = float(v_obs[0, 0]), float(v_obs[0, 1]), float(v_obs[0, 2])
    thx = thy = omx = omy = pcx = pcy = 0.0

    u_xy_norm = np.hypot(u[:, 0], u[:, 1])
    gate_t = np.clip((u_xy_norm - 0.5) / 2.0, 0.0, 1.0)

    p_sim[0] = p_obs[0]
    v_sim[0] = v_obs[0]

    for t in range(T - 1):
        ldf = float(ld[t])
        gt = float(gate_t[t])
        psx, psy, psz = float(p_s[t, 0]), float(p_s[t, 1]), float(p_s[t, 2])
        vsx, vsy, vsz = float(v_s[t, 0]), float(v_s[t, 1]), float(v_s[t, 2])
        inv_tau = 1.0 / (tau_p_comp if u_xy_norm[t] > 1.5 else 0.8)
        for s in range(sub):
            k = t * sub + s
            ld_hist[k] = ldf
            gate_hist[k] = gt

            if ldf > 0.5:
                vcx = gt * k_v_comp * thx - pcx * inv_tau
                vcy = gt * k_v_comp * thy - pcy * inv_tau
                pcx_n = pcx + vcx * h
                pcy_n = pcy + vcy * h
                ext_x = k_theta * thx + k_dtheta * omx
                ext_y = k_theta * thy + k_dtheta * omy
                ax = KP_XY * (psx + pcx - px) + KV_XY * (vsx + vcx - vx) + ext_x
                ay = KP_XY * (psy + pcy - py) + KV_XY * (vsy + vcy - vy) + ext_y
            else:
                vcx = -pcx * inv_tau
                vcy = -pcy * inv_tau
                pcx_n = pcx + vcx * h
                pcy_n = pcy + vcy * h
                ax = KP_XY * (psx - px) + KV_XY * (vsx - vx)
                ay = KP_XY * (psy - py) + KV_XY * (vsy - vy)

            az = KP_Z * (psz - pz) + KV_Z * (vsz - vz)
            ah = math.hypot(ax, ay)
            if ah > MAX_ACC_XY and ah > 1e-9:
                sc = MAX_ACC_XY / ah
                ax *= sc
                ay *= sc
                sat_xy_hist[k] = sc
            else:
                sat_xy_hist[k] = 1.0
            if az > MAX_ACC_Z_UP:
                az = MAX_ACC_Z_UP
                sat_z_hist[k] = 0.0
            elif az < -MAX_ACC_Z_DN:
                az = -MAX_ACC_Z_DN
                sat_z_hist[k] = 0.0
            else:
                sat_z_hist[k] = 1.0

            alx = -damp_c * omx - wn2 * thx - ax / l_eff_m
            aly = -damp_c * omy - wn2 * thy - ay / l_eff_m
            omx += alx * h
            omy += aly * h
            thx += omx * h
            thy += omy * h
            vx += ax * h
            vy += ay * h
            vz += az * h
            px += vx * h
            py += vy * h
            pz += vz * h
            pcx, pcy = pcx_n, pcy_n

        p_sim[t + 1, 0], p_sim[t + 1, 1], p_sim[t + 1, 2] = px, py, pz
        v_sim[t + 1, 0], v_sim[t + 1, 1], v_sim[t + 1, 2] = vx, vy, vz

    dp = p_sim - p_obs
    dv = v_sim - v_obs
    inv_T = 1.0 / T
    loss_p = 0.5 * w_p * inv_T * float(np.sum(dp * dp))
    loss_v = 0.5 * w_v * inv_T * float(np.sum(dv * dv))
    d2u = u[2:] - 2.0 * u[1:-1] + u[:-2]
    loss_s = 0.5 * w_smooth * inv_T * float(np.sum(d2u * d2u))
    loss_r = 0.5 * w_vel_cmd_reg * inv_T * float(np.sum((u - v_obs) ** 2))
    loss = loss_p + loss_v + loss_s + loss_r

    g_p = w_p * inv_T * dp
    g_v = w_v * inv_T * dv
    g_ps = np.zeros((T, 3), dtype=np.float64)
    g_vs = np.zeros((T, 3), dtype=np.float64)

    apx = apy = apz = 0.0
    avx = avy = avz = 0.0
    athx = athy = aomx = aomy = apcx = apcy = 0.0

    for t in range(T - 2, -1, -1):
        apx += g_p[t + 1, 0]
        apy += g_p[t + 1, 1]
        apz += g_p[t + 1, 2]
        avx += g_v[t + 1, 0]
        avy += g_v[t + 1, 1]
        avz += g_v[t + 1, 2]
        inv_tau = 1.0 / (tau_p_comp if u_xy_norm[t] > 1.5 else 0.8)
        for s in range(sub - 1, -1, -1):
            k = t * sub + s
            ldf = ld_hist[k]
            gt = gate_hist[k]
            sxy = sat_xy_hist[k]
            sz = sat_z_hist[k]

            avx += apx * h
            avy += apy * h
            avz += apz * h
            aax = avx * h
            aay = avy * h
            aaz = avz * h

            aomx += athx * h
            aomy += athy * h
            aalx = aomx * h
            aaly = aomy * h
            athx += -wn2 * aalx
            athy += -wn2 * aaly
            aomx += -damp_c * aalx
            aomy += -damp_c * aaly
            aax += -(1.0 / l_eff_m) * aalx
            aay += -(1.0 / l_eff_m) * aaly

            aax *= sxy
            aay *= sxy
            aaz *= sz

            g_ps[t, 2] += KP_Z * aaz
            g_vs[t, 2] += KV_Z * aaz
            apz += -KP_Z * aaz
            avz += -KV_Z * aaz

            avcx = apcx * h
            avcy = apcy * h
            if ldf > 0.5:
                g_ps[t, 0] += KP_XY * aax
                g_ps[t, 1] += KP_XY * aay
                g_vs[t, 0] += KV_XY * aax
                g_vs[t, 1] += KV_XY * aay
                apx += -KP_XY * aax
                apy += -KP_XY * aay
                avx += -KV_XY * aax
                avy += -KV_XY * aay
                apcx += KP_XY * aax
                apcy += KP_XY * aay
                avcx += KV_XY * aax
                avcy += KV_XY * aay
                athx += k_theta * aax
                athy += k_theta * aay
                aomx += k_dtheta * aax
                aomy += k_dtheta * aay
                athx += gt * k_v_comp * avcx
                athy += gt * k_v_comp * avcy
            else:
                g_ps[t, 0] += KP_XY * aax
                g_ps[t, 1] += KP_XY * aay
                g_vs[t, 0] += KV_XY * aax
                g_vs[t, 1] += KV_XY * aay
                apx += -KP_XY * aax
                apy += -KP_XY * aay
                avx += -KV_XY * aax
                avy += -KV_XY * aay
            apcx += -inv_tau * avcx
            apcy += -inv_tau * avcy

    g_u = g_vs.copy()
    g_pcmd = g_ps.copy()
    if np.any(is_loaded):
        g_u[is_loaded, :2] = A1 * g_vs[is_loaded, :2]
        np.add.at(g_u[:, :2], idx_shift[is_loaded], A2 * g_vs[is_loaded, :2])
        g_pcmd[is_loaded, :2] = A1 * g_ps[is_loaded, :2]
        np.add.at(g_pcmd[:, :2], idx_shift[is_loaded], A2 * g_ps[is_loaded, :2])

    rev_cs = np.cumsum(g_pcmd[1:][::-1], axis=0)[::-1] * dt
    g_u[:-1] += rev_cs

    g_u += w_vel_cmd_reg * inv_T * (u - v_obs)
    g_s = w_smooth * inv_T * d2u
    g_u[2:] += g_s
    g_u[1:-1] -= 2.0 * g_s
    g_u[:-2] += g_s
    return float(loss), g_u.ravel()


def m1_physics_zv2_deconv(
    v_obs: np.ndarray,
    a_obs: np.ndarray,
    is_loaded: np.ndarray,
    l_eff_m: float,
    dt: float = 0.1,
) -> np.ndarray:
    """Analytical inner-loop lead compensation + frequency-domain Wiener deconvolution for ZV2 shaper."""
    T = v_obs.shape[0]
    tau_xy = 1.0 / KV_XY
    tau_z = 1.0 / KV_Z
    v_post = v_obs.copy()
    v_post[:, :2] = v_obs[:, :2] + tau_xy * a_obs[:, :2]
    v_post[:, 2] = v_obs[:, 2] + tau_z * a_obs[:, 2]

    A1, A2, half_period = get_zv2_params(l_eff_m)
    idx2 = max(1, int(round(half_period / dt)))
    u_out = v_post.copy()

    freqs = np.fft.rfftfreq(T, d=dt)
    omega = 2.0 * math.pi * freqs
    delay_s = idx2 * dt
    H = A1 + A2 * np.exp(-1j * omega * delay_s)
    reg = 0.08 + 0.35 * (freqs / 1.5) ** 2
    W = np.conj(H) / (np.abs(H) ** 2 + reg)
    u_deconv_xy = np.empty((T, 2), dtype=np.float64)
    for c in range(2):
        sig = v_post[:, c]
        u_deconv_xy[:, c] = np.fft.irfft(np.fft.rfft(sig) * W, n=T)

    ld_w = gaussian_filter1d(is_loaded.astype(np.float64), sigma=3.0)
    u_out[:, :2] = (1.0 - ld_w[:, None]) * v_post[:, :2] + ld_w[:, None] * u_deconv_xy
    vh = np.hypot(u_out[:, 0], u_out[:, 1])
    over = vh > MAX_CMD_XY
    if np.any(over):
        u_out[over, :2] *= (MAX_CMD_XY / vh[over, None])
    u_out[:, 2] = np.clip(u_out[:, 2], MAX_CMD_Z_DN, MAX_CMD_Z_UP)
    return u_out


def _metrics(sim: Dict[str, np.ndarray], p_obs: np.ndarray, v_obs: np.ndarray, is_loaded: np.ndarray, load_kg: np.ndarray, real_dyn_t_std: float) -> Dict[str, float]:
    dp = sim["p"] - p_obs
    dv = sim["v"] - v_obs
    pos_rmse = float(np.sqrt(np.mean(np.sum(dp * dp, axis=1))))
    pos_mae = float(np.mean(np.linalg.norm(dp, axis=1)))
    vel_mae = float(np.mean(np.linalg.norm(dv, axis=1)))
    vel_xy_mae = float(np.mean(np.hypot(dv[:, 0], dv[:, 1])))
    vel_z_mae = float(np.mean(np.abs(dv[:, 2])))
    starts = np.where((~is_loaded[:-1]) & is_loaded[1:])[0] + 1
    su_errs = []
    for s in starts:
        i0, i1 = min(len(v_obs), s + 60), min(len(v_obs), s + 120)
        if i1 > i0 + 5:
            su_errs.append(np.hypot(dv[i0:i1, 0], dv[i0:i1, 1]))
    startup_vxy_mae = float(np.mean(np.concatenate(su_errs))) if su_errs else float("nan")
    vxy_obs = np.hypot(v_obs[:, 0], v_obs[:, 1])
    cm = is_loaded & (vxy_obs >= 2.5)
    sim_dyn_std = float("nan")
    if np.sum(cm) >= 50:
        tk = sim["tension_kg"][cm]
        ma = gaussian_filter1d(tk, sigma=10.0)
        sim_dyn_std = float(np.std(tk - ma))
    return {
        "pos_rmse_m": round(pos_rmse, 4),
        "pos_mae_m": round(pos_mae, 4),
        "vel_mae_ms": round(vel_mae, 4),
        "vel_xy_mae_ms": round(vel_xy_mae, 4),
        "vel_z_mae_ms": round(vel_z_mae, 4),
        "startup_6_12s_vxy_mae_ms": round(startup_vxy_mae, 4) if np.isfinite(startup_vxy_mae) else np.nan,
        "max_swing_deg": round(float(np.max(sim["swing_deg"][is_loaded])) if np.any(is_loaded) else 0.0, 2),
        "sim_dyn_tension_std_kg": round(sim_dyn_std, 4) if np.isfinite(sim_dyn_std) else np.nan,
        "real_dyn_tension_std_kg": round(real_dyn_t_std, 4) if np.isfinite(real_dyn_t_std) else np.nan,
    }


def _extract_behavior_features(u_opt: np.ndarray, sim: Dict[str, np.ndarray], p_obs: np.ndarray, v_obs: np.ndarray, a_obs: np.ndarray, is_loaded: np.ndarray, load_kg: np.ndarray, rad_alt: np.ndarray, dt: float = 0.1) -> Dict[str, float]:
    """Compute 6 core micro stick/control fingerprint features from inverted u_opt."""
    d2u = np.diff(u_opt, n=2, axis=0) / (dt * dt)
    ld = is_loaded
    ld_m = ld[1:-1] if len(ld) > 2 else np.zeros(0, dtype=bool)
    stick_jerk_rms = float(np.sqrt(np.mean(np.sum(d2u[ld_m] ** 2, axis=1)))) if np.any(ld_m) else float(np.sqrt(np.mean(np.sum(d2u ** 2, axis=1))))

    lead_xy = u_opt[:, :2] - v_obs[:, :2]
    cru = ld & (np.hypot(v_obs[:, 0], v_obs[:, 1]) >= 2.0)
    if np.sum(cru) >= 40:
        lx = lead_xy[cru, 0]
        ly = lead_xy[cru, 1]
        ax = a_obs[cru, 0]
        ay = a_obs[cru, 1]
        num = float(np.sum(lx * ax + ly * ay))
        den = float(math.sqrt(np.sum(lx * lx + ly * ly) * np.sum(ax * ax + ay * ay)) + 1e-9)
        phase_corr = num / den
    else:
        phase_corr = float("nan")

    starts = np.where((~ld[:-1]) & ld[1:])[0] + 1
    effs = []
    vxy_obs = np.hypot(v_obs[:, 0], v_obs[:, 1])
    p90_v = float(np.percentile(vxy_obs[cru], 90)) if np.sum(cru) >= 20 else 10.0
    for s in starts:
        i0, i1 = min(len(vxy_obs), s + 60), min(len(vxy_obs), s + 120)
        if i1 > i0 + 5:
            effs.append(float(np.mean(vxy_obs[i0:i1])) / max(p90_v, 1.0))
    startup_eff = float(np.median(effs)) if effs else float("nan")

    rv = np.isfinite(rad_alt) & (rad_alt > 0.5) & (rad_alt < 65.0)
    dr = np.abs(np.diff(np.where(rv, rad_alt, np.nan)))
    j_idx = np.where((dr > 3.0) & np.isfinite(dr))[0]
    if len(j_idx) >= 1:
        u_zs = [u_opt[max(0, j - 10):min(len(u_opt), j + 11), 2] for j in j_idx[:40]]
        radar_stab = float(np.std(np.concatenate(u_zs)))
    else:
        radar_stab = float(np.std(u_opt[cru, 2])) if np.sum(cru) >= 20 else float("nan")

    if np.sum(cru) >= 50:
        lw = load_kg[cru]
        ma = gaussian_filter1d(lw, sigma=10.0)
        dyn_ratio = float(np.std(lw - ma) / max(np.median(lw), 10.0))
    else:
        dyn_ratio = float("nan")

    emp = (~ld) & (vxy_obs >= 1.5)
    emp_ld_ratio = float(np.median(vxy_obs[emp]) / max(np.median(vxy_obs[cru]), 1.0)) if (np.sum(emp) >= 20 and np.sum(cru) >= 20) else float("nan")

    return {
        "stick_jerk_rms": round(stick_jerk_rms, 4),
        "anti_swing_phase_corr": round(phase_corr, 4) if np.isfinite(phase_corr) else np.nan,
        "startup_6_12s_eff": round(startup_eff, 4) if np.isfinite(startup_eff) else np.nan,
        "radar_jump_uz_std": round(radar_stab, 4) if np.isfinite(radar_stab) else np.nan,
        "dyn_tension_per_kg": round(dyn_ratio, 5) if np.isfinite(dyn_ratio) else np.nan,
        "empty_loaded_speed_ratio": round(emp_ld_ratio, 4) if np.isfinite(emp_ld_ratio) else np.nan,
    }


def invert_single_flight(
    rid: str,
    shard_rel: str,
    owner_hash: str,
    split: str,
    max_opt_iter: int = 35,
    save_trace_dir: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    t0 = time.perf_counter()
    fp = DB_TABLES / shard_rel
    if not fp.exists():
        return None
    cols = ["t_s", "local_x_m", "local_y_m", "rel_h_m", "radar_alt_m", "vx", "vy", "vz", "load_kg", "soc_pct"]
    df = pq.read_table(fp, columns=cols, filters=[("rid", "=", rid)]).to_pandas()
    if len(df) < 300:
        return None
    df = df.sort_values("t_s").drop_duplicates("t_s").reset_index(drop=True)
    t_raw = df["t_s"].to_numpy(dtype=np.float64)
    t_u = np.arange(float(t_raw[0]), float(t_raw[-1]) + 1e-6, 0.1)
    if len(t_u) > 9000:
        t_u = t_u[:9000]

    def _it(c: str, default: float = 0.0) -> np.ndarray:
        vals = df[c].to_numpy(dtype=np.float64)
        vals = np.where(np.isfinite(vals), vals, default)
        return np.interp(t_u, t_raw, vals)

    x = _it("local_x_m")
    y = _it("local_y_m")
    z = _it("rel_h_m")
    rad_alt = _it("radar_alt_m", np.nan)
    load_kg = np.maximum(0.0, _it("load_kg", 0.0))
    xs = gaussian_filter1d(x, sigma=1.5)
    ys = gaussian_filter1d(y, sigma=1.5)
    zs = gaussian_filter1d(z, sigma=1.5)
    p_obs = np.stack([xs, ys, zs], axis=1)
    v_obs = np.gradient(p_obs, 0.1, axis=0)
    a_obs = np.gradient(gaussian_filter1d(v_obs, sigma=1.2, axis=0), 0.1, axis=0)
    p_m0 = np.stack([gaussian_filter1d(x, 2.0), gaussian_filter1d(y, 2.0), gaussian_filter1d(z, 2.0)], axis=1)
    u_m0 = np.gradient(p_m0, 0.1, axis=0)

    is_loaded = segment_loaded_hysteresis(load_kg)
    if np.sum(is_loaded) < 60:
        return None
    vxy_obs = np.hypot(v_obs[:, 0], v_obs[:, 1])
    cm = is_loaded & (vxy_obs >= 2.5)
    real_dyn_t_std = float(np.std(load_kg[cm] - gaussian_filter1d(load_kg[cm], sigma=10.0))) if np.sum(cm) >= 50 else float("nan")

    l_eff, zeta_est, f0_hz, snr = identify_cable_length_and_damping(load_kg, vxy_obs, is_loaded, dt=0.1)
    u_m1 = m1_physics_zv2_deconv(v_obs, a_obs, is_loaded, l_eff_m=l_eff, dt=0.1)

    T = len(t_u)
    lb = np.tile(np.array([-MAX_CMD_XY, -MAX_CMD_XY, MAX_CMD_Z_DN]), T)
    ub = np.tile(np.array([MAX_CMD_XY, MAX_CMD_XY, MAX_CMD_Z_UP]), T)
    bounds = list(zip(lb, ub))
    u0 = np.clip(u_m1.ravel(), lb, ub)

    t_opt0 = time.perf_counter()
    res = minimize(
        _forward_and_grad_fast,
        u0,
        args=(T, p_obs, v_obs, is_loaded, l_eff, zeta_est, 0.1, 0.8, 2.5, 0.35, 0.008),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": max_opt_iter, "ftol": 1e-7, "gtol": 1e-4},
    )
    opt_s = time.perf_counter() - t_opt0
    u_m2 = res.x.reshape(T, 3)

    # Validate ALL THREE through REAL imported _ZV2ActiveAntiSwingController at 50 Hz!
    sim_m0 = forward_eval_v26_imported(u_m0, p_obs[0], v_obs[0], is_loaded, load_kg, l_eff_m=10.0, zeta_p=0.12, dt=0.1, substeps=5)
    sim_m1 = forward_eval_v26_imported(u_m1, p_obs[0], v_obs[0], is_loaded, load_kg, l_eff_m=l_eff, zeta_p=zeta_est, dt=0.1, substeps=5)
    sim_m2 = forward_eval_v26_imported(u_m2, p_obs[0], v_obs[0], is_loaded, load_kg, l_eff_m=l_eff, zeta_p=zeta_est, dt=0.1, substeps=5)

    m0_met = _metrics(sim_m0, p_obs, v_obs, is_loaded, load_kg, real_dyn_t_std)
    m1_met = _metrics(sim_m1, p_obs, v_obs, is_loaded, load_kg, real_dyn_t_std)
    m2_met = _metrics(sim_m2, p_obs, v_obs, is_loaded, load_kg, real_dyn_t_std)

    feats = _extract_behavior_features(u_m2, sim_m2, p_obs, v_obs, a_obs, is_loaded, load_kg, rad_alt, dt=0.1)

    if save_trace_dir is not None:
        save_trace_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_trace_dir / f"{rid}.npz",
            t_u=t_u.astype(np.float32),
            p_obs=p_obs.astype(np.float32),
            v_obs=v_obs.astype(np.float32),
            a_obs=a_obs.astype(np.float32),
            load_kg=load_kg.astype(np.float32),
            is_loaded=is_loaded.astype(np.uint8),
            u_m0=u_m0.astype(np.float32),
            u_m1=u_m1.astype(np.float32),
            u_m2=u_m2.astype(np.float32),
            p_m0=sim_m0["p"].astype(np.float32),
            v_m0=sim_m0["v"].astype(np.float32),
            p_m2=sim_m2["p"].astype(np.float32),
            v_m2=sim_m2["v"].astype(np.float32),
            sw_m2=sim_m2["swing_deg"].astype(np.float32),
            owner_hash=owner_hash,
            split=split,
            l_eff=np.float32(l_eff),
            zeta_est=np.float32(zeta_est),
        )

    out = {
        "rid": rid,
        "owner_hash": owner_hash,
        "split": split,
        "n_frames": T,
        "l_eff_m": round(l_eff, 3),
        "zeta_est": round(zeta_est, 4),
        "f0_hz": round(f0_hz, 4),
        "spec_snr": round(snr, 3),
        "opt_s": round(opt_s, 3),
        "total_s": round(time.perf_counter() - t0, 3),
        "opt_nit": int(res.nit),
    }
    for prefix, d in [("m0", m0_met), ("m1", m1_met), ("m2", m2_met)]:
        for k, v in d.items():
            out[f"{prefix}_{k}"] = v
    out.update(feats)
    return out


def _worker_call(args):
    rid, shard, owner, split, max_iter, save_dir = args
    return invert_single_flight(rid, shard, owner, split, max_opt_iter=max_iter, save_trace_dir=Path(save_dir) if save_dir else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stage1", "full"], default="stage1")
    ap.add_argument("--per-pilot-split", type=int, default=30)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max-iter", type=int, default=40)
    args = ap.parse_args()

    cohort = pd.read_parquet(OUT_DIR / "t100s_pilot_cohort.parquet")
    pstats = pd.read_csv(OUT_DIR / "pilot_split_summary.csv").sort_values("raw_yuan_h_med", ascending=False)

    if args.mode == "stage1":
        chosen_pilots = ["863ac5f1301d61e1"]
        others = [p for p in pstats["owner_hash"].tolist() if p != "863ac5f1301d61e1"]
        chosen_pilots.extend([others[0], others[len(others) // 2], others[-1]])
        rows_sel = []
        for p in chosen_pilots:
            gp = cohort[(cohort["owner_hash"] == p) & (cohort["n_laps_calc"] >= 2) & (cohort["duration_s"].between(220, 620))]
            if len(gp) < 4:
                gp = cohort[cohort["owner_hash"] == p]
            ga = gp[gp["split"] == "A"].head(2)
            gb = gp[gp["split"] == "B"].head(2)
            rows_sel.append(pd.concat([ga, gb]))
        sel = pd.concat(rows_sel).reset_index(drop=True)
        save_dir = str(OUT_DIR / "stage1_traces")
        out_csv = OUT_DIR / "stage1_micro_16flights.csv"
    else:
        rng = np.random.default_rng(42)
        rows_sel = []
        for p, gp in cohort.groupby("owner_hash"):
            for sp in ["A", "B"]:
                gs = gp[gp["split"] == sp]
                gs_good = gs[(gs["n_laps_calc"] >= 1) & (gs["duration_s"].between(140, 750))]
                if len(gs_good) >= args.per_pilot_split:
                    gs = gs_good
                k = min(len(gs), args.per_pilot_split)
                idx = rng.choice(len(gs), size=k, replace=False)
                rows_sel.append(gs.iloc[idx])
        sel = pd.concat(rows_sel).reset_index(drop=True)
        save_dir = str(OUT_DIR / "micro_traces")
        out_csv = OUT_DIR / "micro_inverted_full.csv"

    tasks = [(r.rid, r.parquet_shard, r.owner_hash, r.split, args.max_iter, save_dir) for r in sel.itertuples()]
    print(f"Running {args.mode}: {len(tasks)} flights across {sel.owner_hash.nunique()} pilots with {args.workers} workers...", flush=True)
    t0 = time.time()
    out_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker_call, t) for t in tasks]
        done = 0
        for f in as_completed(futs):
            res = f.result()
            if res is not None:
                out_rows.append(res)
            done += 1
            if args.mode == "stage1" or done % 200 == 0 or done == len(tasks):
                print(f"  done {done}/{len(tasks)} (ok={len(out_rows)}, elapsed={time.time()-t0:.1f}s)", flush=True)

    df_out = pd.DataFrame(out_rows)
    df_out.to_csv(out_csv, index=False)

    print(f"\n=== {args.mode.upper()} SUMMARY ({len(df_out)} flights, {time.time()-t0:.1f}s) ===")
    for m in ["m0", "m1", "m2"]:
        print(
            f"  {m.upper()}: pos_rmse={df_out[f'{m}_pos_rmse_m'].mean():.3f}m (med {df_out[f'{m}_pos_rmse_m'].median():.3f}) | "
            f"vel_mae={df_out[f'{m}_vel_mae_ms'].mean():.3f} m/s | "
            f"startup_6_12s_vxy_mae={df_out[f'{m}_startup_6_12s_vxy_mae_ms'].mean():.3f} m/s | "
            f"max_sw={df_out[f'{m}_max_swing_deg'].mean():.1f} deg"
        )
    r_m0 = df_out[["m0_sim_dyn_tension_std_kg", "m0_real_dyn_tension_std_kg"]].dropna().corr().iloc[0, 1]
    r_m2 = df_out[["m2_sim_dyn_tension_std_kg", "m2_real_dyn_tension_std_kg"]].dropna().corr().iloc[0, 1]
    red_rmse = (1.0 - df_out["m2_pos_rmse_m"].mean() / df_out["m0_pos_rmse_m"].mean()) * 100.0
    red_vel = (1.0 - df_out["m2_vel_mae_ms"].mean() / df_out["m0_vel_mae_ms"].mean()) * 100.0
    print(f"  IMPROVEMENT M2 vs M0: pos_rmse -{red_rmse:.1f}%, vel_mae -{red_vel:.1f}% | dyn_tension r: M0={r_m0:.3f} -> M2={r_m2:.3f}")
    print(f"  L_eff range: [{df_out.l_eff_m.min():.2f}, {df_out.l_eff_m.max():.2f}] m (med {df_out.l_eff_m.median():.2f} m)")
    print(f"  opt_s mean={df_out.opt_s.mean():.3f}s, med={df_out.opt_s.median():.3f}s, max={df_out.opt_s.max():.3f}s")
    if args.mode == "stage1":
        print("\nPer-flight table:")
        print(df_out[["rid", "owner_hash", "split", "l_eff_m", "m0_pos_rmse_m", "m1_pos_rmse_m", "m2_pos_rmse_m", "m0_vel_mae_ms", "m2_vel_mae_ms", "m0_startup_6_12s_vxy_mae_ms", "m2_startup_6_12s_vxy_mae_ms", "opt_s"]].to_string(index=False))


if __name__ == "__main__":
    main()
