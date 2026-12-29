#!/usr/bin/env python3
"""P0-B: Unified-Economics & Official-FC200 Audit + Mainstream RL Baselines (PPO-Lag, SAC, Offline IQL)
+ 4-Invariant Safety Shield Ablation in 500 Hz MuJoCo v2.2.

Zero-Leakage Protocol:
  - Strictly enforces V5 / env_gym.py exact economic constants everywhere:
      REV=164.4817 RMB/t, W_TIME=40.01 RMB/h, C_ELEC=0.7936 RMB/kWh, C_SWAP=18.66 RMB, TAU_SWAP=90.0 s.
  - Explicitly separates Synthetic140 (85kg/140kg/3.80kWh) from Official FC200_Official (135.3kg/200kg/4.804kWh).
  - Trains PPO-Lagrangian, SAC, and Offline IQL strictly on 16 train mountains + T100 physics anchor / real T100 laps.
  - Runs 4-Invariant Shield Component Ablation in 500 Hz MuJoCo v2.2 (strict canopy + 28 deg swing violation).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

SIM_ROOT = Path("/data/bamboo_mujoco_sim")
EXP3_DIR = SIM_ROOT / "zhushan_env" / "experiments" / "icml2027_benchmark" / "exp3_universal_rl_baselines"
V22_DIR = SIM_ROOT / "zhushan_env" / "experiments" / "aerolift_v22_final" / "track2_foundation_rl_v22"
OUT_DIR = SIM_ROOT / "paper_icml2027" / "results"
MANIFEST_PATH = SIM_ROOT / "zhushan_env" / "scenes_20" / "manifest_20sites.json"
PARQUET_PATH = SIM_ROOT / "zhushan_env" / "experiments" / "icml2027_benchmark" / "exp1_cross_machine_exante" / "clean_laps_all_airframes.parquet"
WEIGHTS_V22 = V22_DIR / "aerolift_v22_final_ensemble.npz"

for _p in (str(SIM_ROOT), str(SIM_ROOT / "v5_irl"), str(EXP3_DIR), str(V22_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v5_irl import physics_layer as pl
from v5_irl.mujoco_v5.airframes_v5 import V5_ACTION_PROFILES
from zhushan_env.policy_api import BasePilotPolicy
from aerolift_v22_policy import (
    AIRFRAME_DATASHEETS,
    OBS_DIM_V22,
    ACT_DIM_V22,
    AeroLiftV22Policy,
    compute_cvar99_dsoc,
    decode_v22_action,
    dwell_hover_powers_kw,
    load_t100_anchor_phi,
    pack_buckingham_pi_obs18,
    predict_lap_full,
    transfer_phi_from_t100_anchor,
)

# EXACT Unified V5 / env_gym.py Economic Constants
REV_U = 164.48169275842278
W_TIME_U = 40.01
C_ELEC_U = 0.7936
C_SWAP_U = 18.66
TAU_SWAP_U = 90.0
LOW_SOC_U = 10.0

# Unified Airframe Specs: explicitly separate Synthetic140 and Official DJI FlyCart 200
UNIFIED_SPECS: Dict[str, Dict[str, float]] = {
    "T70": dict(AIRFRAME_DATASHEETS["T70"]),
    "T100": dict(AIRFRAME_DATASHEETS["T100"]),
    "T100S": dict(AIRFRAME_DATASHEETS["T100S"]),
    "Future120": dict(AIRFRAME_DATASHEETS["Future120"]),
    "Synthetic140": dict(AIRFRAME_DATASHEETS["FC200"]),
    "FC200_Official": {
        "empty_kg": 135.3,
        "cap_kg": 200.0,
        "nominal_kwh": 4.804,
        "v_cruise": 13.5,
        "v_up": 5.0,
        "v_dn": 4.5,
        "p_hover_kw": 24.5,
    },
}

VAL_INDICES = {2, 7, 12, 17}
VAL_SITES = ["A0009_S0026", "A0060_S0030", "A0058_S0141", "A0034_S0081"]
WIND_LADDER_SITES = ["A0060_S0030", "A0058_S0132"]
WIND_LADDER_MS = [0.0, 4.0, 6.0, 8.0, 10.0, 12.0]


def load_sites() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    sites = data["sites"] if isinstance(data, dict) and "sites" in data else data
    train_s, val_s = [], []
    for idx, sc in enumerate(sites):
        item = {
            "site_id": str(sc.get("site_id", sc.get("scene_id"))),
            "d_m": float(sc["d_m"]),
            "dh_m": float(sc["dh_m"]),
            "slope_far_deg": float(sc.get("slope_far_deg", sc.get("slope_deg", 20.0))),
            "elev_base_m": float(sc.get("elev_base_m", 600.0)),
            "max_canopy_h_m": float(sc.get("max_canopy_h_m", 15.0)),
        }
        if idx in VAL_INDICES:
            val_s.append(item)
        else:
            train_s.append(item)
    return train_s, val_s


# ------------------------------------------------------------------ Lightweight Pure-NumPy MLP + Adam
class MLP:
    def __init__(self, dims: List[int], seed: int, out_scale: float = 0.05):
        rng = np.random.default_rng(seed)
        self.W: List[np.ndarray] = []
        self.b: List[np.ndarray] = []
        for i in range(len(dims) - 1):
            scale = out_scale if i == len(dims) - 2 else math.sqrt(2.0 / dims[i]) * 0.7
            self.W.append(rng.normal(0.0, scale, size=(dims[i], dims[i + 1])).astype(np.float64))
            self.b.append(np.zeros((1, dims[i + 1]), dtype=np.float64))
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    def forward(self, x: np.ndarray, cache: bool = False):
        h = np.asarray(x, dtype=np.float64)
        acts = [h]
        for i in range(len(self.W) - 1):
            h = np.tanh(h @ self.W[i] + self.b[i])
            acts.append(h)
        out = h @ self.W[-1] + self.b[-1]
        if cache:
            return out, acts
        return out

    def backward_and_step(self, d_out: np.ndarray, acts: List[np.ndarray], lr: float = 1e-3, wd: float = 1e-5, clip: float = 1.0):
        self.t += 1
        g = np.asarray(d_out, dtype=np.float64)
        gW = [None] * len(self.W)
        gb = [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ g + wd * self.W[i]
            gb[i] = np.sum(g, axis=0, keepdims=True)
            if i > 0:
                g = (g @ self.W[i].T) * (1.0 - acts[i] ** 2)
        norm = math.sqrt(sum(float(np.sum(x * x)) for x in gW) + sum(float(np.sum(x * x)) for x in gb)) + 1e-12
        sc = min(1.0, clip / norm)
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i in range(len(self.W)):
            gw = gW[i] * sc
            gbi = gb[i] * sc
            self.mW[i] = b1 * self.mW[i] + (1.0 - b1) * gw
            self.vW[i] = b2 * self.vW[i] + (1.0 - b2) * (gw * gw)
            self.mb[i] = b1 * self.mb[i] + (1.0 - b1) * gbi
            self.vb[i] = b2 * self.vb[i] + (1.0 - b2) * (gbi * gbi)
            mh = self.mW[i] / (1.0 - b1 ** self.t)
            vh = self.vW[i] / (1.0 - b2 ** self.t)
            self.W[i] -= lr * mh / (np.sqrt(vh) + eps)
            mhb = self.mb[i] / (1.0 - b1 ** self.t)
            vhb = self.vb[i] / (1.0 - b2 ** self.t)
            self.b[i] -= lr * mhb / (np.sqrt(vhb) + eps)

    def copy_from(self, other: "MLP", tau: float = 1.0):
        for i in range(len(self.W)):
            self.W[i] = (1.0 - tau) * self.W[i] + tau * other.W[i]
            self.b[i] = (1.0 - tau) * self.b[i] + tau * other.b[i]

    def to_dict(self) -> Dict[str, np.ndarray]:
        d = {}
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            d[f"W{i}"] = w
            d[f"b{i}"] = b
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, np.ndarray]) -> "MLP":
        n_layers = sum(1 for k in d if k.startswith("W"))
        dims = [d["W0"].shape[0]] + [d[f"W{i}"].shape[1] for i in range(n_layers)]
        net = cls(dims, seed=0)
        for i in range(n_layers):
            net.W[i] = np.asarray(d[f"W{i}"], dtype=np.float64).copy()
            net.b[i] = np.asarray(d[f"b{i}"], dtype=np.float64).copy()
        return net


# ------------------------------------------------------------------ Unified Reduced Simulator Episode
def sample_synthetic_dr_spec(rng: np.random.Generator) -> Dict[str, float]:
    """Zero-leakage synthetic airframe envelope anchored strictly on T100."""
    s = float(rng.uniform(0.45, 2.35))
    cap = float(np.clip(83.4 * s, 45.0, 210.0))
    empty = float(np.clip(64.9 * (s ** 0.85) * rng.uniform(0.85, 1.15), 38.0, 150.0))
    kwh = float(np.clip(2.1525 * (s ** 0.90) * rng.uniform(0.75, 1.25), 1.10, 5.20))
    vc = float(np.clip(11.65 * rng.uniform(0.82, 1.22), 9.0, 14.5))
    phov = float(12.4 * ((empty + 0.5 * cap) / (64.9 + 41.7)) ** 1.25 * rng.uniform(0.88, 1.12))
    return {
        "empty_kg": empty, "cap_kg": cap, "nominal_kwh": kwh,
        "v_cruise": vc, "v_up": 4.0, "v_dn": 4.0, "p_hover_kw": phov,
    }


def step_reduced_env(
    site: Dict[str, Any],
    spec: Dict[str, float],
    phi_est: Dict[str, Any],
    soc_pct: float,
    lap_idx: int,
    max_laps: int,
    act_z: np.ndarray,
    wind_ms: float,
    gust_ms: float,
    soh_true: float,
    overweight_mult: float,
    extra_dwell_s: float,
    noise_e: float = 1.0,
) -> Tuple[float, float, float, float, float, bool, bool, float, float]:
    """One tactical lap step using EXACT V5 / env_gym.py economic constants."""
    cap = spec["cap_kg"]
    nom_kwh = spec["nominal_kwh"]
    v_nom = spec["v_cruise"]
    cont, _, q_cmd, sm, h_margin_m = decode_v22_action(act_z, cap, v_nom)
    if lap_idx == 0:
        cont = True
    if lap_idx >= max_laps:
        cont = False

    if not cont:
        r_swap = -(C_SWAP_U + W_TIME_U * (TAU_SWAP_U / 3600.0))
        return soc_pct, r_swap, 0.0, TAU_SWAP_U, 0.0, True, False, 0.0, 0.0

    q_true = float(np.clip(q_cmd * overweight_mult, 15.0, cap * 1.15))
    t_raw, e_raw = predict_lap_full(
        site["d_m"], site["dh_m"], site["slope_far_deg"], site["elev_base_m"],
        wind_ms, q_true, sm, phi_est, lap_idx_next=lap_idx + 1, h_margin_m=h_margin_m,
    )
    p_hk, _ = dwell_hover_powers_kw(spec["empty_kg"], cap, spec["p_hover_kw"])
    t_eff = max(15.0, t_raw + extra_dwell_s)
    e_eff = max(10.0, (e_raw + p_hk * max(0.0, extra_dwell_s) / 3.6) * noise_e)
    true_kwh = nom_kwh * soh_true
    dsoc = float(pl.soc_drop(e_eff, soc_pct, nominal_kwh=true_kwh))
    next_soc = max(0.0, soc_pct - dsoc)
    low_soc = next_soc < LOW_SOC_U

    rew = REV_U * (q_true / 1000.0) - W_TIME_U * (t_eff / 3600.0) - C_ELEC_U * (e_eff / 1000.0)
    if low_soc:
        rew -= 200.0
    # Swing penalty approximation for high wind + high speed in reduced training
    if wind_ms > 5.5 and sm > max(0.60, 1.18 - 0.065 * (wind_ms - 4.0)):
        rew -= 12.0 * (sm - max(0.60, 1.18 - 0.065 * (wind_ms - 4.0))) * (wind_ms - 5.0)
    done = low_soc or (lap_idx + 1 >= max_laps)
    if done and not low_soc:
        rew -= (C_SWAP_U + W_TIME_U * (TAU_SWAP_U / 3600.0))
        t_eff += TAU_SWAP_U
    return next_soc, rew, q_true, t_eff, e_eff, done, low_soc, t_raw, e_raw


# ------------------------------------------------------------------ Baseline 1: PPO-Lagrangian
def train_ppo_lagrangian(train_sites: List[Dict[str, Any]], phi_t100: Dict[str, Any], seed: int, n_iters: int = 240) -> MLP:
    rng = np.random.default_rng(seed)
    actor = MLP([OBS_DIM_V22, 64, 64, ACT_DIM_V22], seed=seed, out_scale=0.05)
    critic = MLP([OBS_DIM_V22, 64, 64, 1], seed=seed + 1000, out_scale=0.05)
    cost_critic = MLP([OBS_DIM_V22, 64, 64, 1], seed=seed + 2000, out_scale=0.05)
    log_std = np.array([-0.5, -0.7, -0.7, -0.8], dtype=np.float64)
    lam = 5.0
    cost_limit = 0.01  # <= 1% low-SOC violation rate
    batch_eps = 48

    for it in range(n_iters):
        obs_buf, act_buf, logp_buf, ret_buf, cret_buf = [], [], [], [], []
        ep_viol = 0
        for _ in range(batch_eps):
            site = train_sites[int(rng.integers(0, len(train_sites)))]
            spec = sample_synthetic_dr_spec(rng)
            phi_est = transfer_phi_from_t100_anchor(phi_t100, spec, "DR")
            wind_ms = float(rng.uniform(0.0, 9.5))
            gust_ms = float(rng.uniform(0.0, 0.30 * wind_ms))
            soh_true = float(rng.uniform(0.76, 1.00))
            ow = float(rng.uniform(0.88, 1.15))
            edw = float(rng.uniform(-3.0, 42.0))
            soc = float(rng.uniform(92.0, 100.0))
            alpha_ema, inv_soh_ema, dw_ema = 1.0, 1.0, 0.0
            ep_o, ep_a, ep_lp, ep_r, ep_c = [], [], [], [], []
            for lap in range(6):
                o18, _ = pack_buckingham_pi_obs18(
                    soc_pct=soc, lap_idx=lap, max_laps=6,
                    d_m=site["d_m"], dh_m=site["dh_m"], slope_deg=site["slope_far_deg"],
                    elev_m=site["elev_base_m"], wind_ms=wind_ms, gust_amp_ms=gust_ms,
                    spec=spec, phi_est=phi_est, sky_occlusion_frac=0.2, rc_margin_db=15.0,
                    alpha_power_ema=alpha_ema, inv_soh_ema=inv_soh_ema, delta_dwell_s_ema=dw_ema,
                )
                mu = actor.forward(o18[None, :])[0]
                std = np.exp(log_std)
                a = mu + rng.normal(0.0, std)
                lp = float(-0.5 * np.sum(((a - mu) / std) ** 2 + 2.0 * log_std))
                nsoc, rew, _, teff, eeff, done, low_soc, traw, eraw = step_reduced_env(
                    site, spec, phi_est, soc, lap, 6, a, wind_ms, gust_ms, soh_true, ow, edw,
                    noise_e=float(rng.normal(1.0, 0.04)),
                )
                # Separate profit reward and binary safety cost for Primal-Dual Lagrangian
                r_clean = rew + (200.0 if low_soc else 0.0)
                c_step = 1.0 if low_soc else 0.0
                if low_soc:
                    ep_viol += 1
                ep_o.append(o18); ep_a.append(a); ep_lp.append(lp); ep_r.append(r_clean / 50.0); ep_c.append(c_step)
                if not done and eraw > 15.0:
                    ratio_e = float(np.clip(eeff / eraw, 0.72, 1.75))
                    alpha_ema = ratio_e if lap == 0 else 0.5 * alpha_ema + 0.5 * ratio_e
                    dsoc_act = max(0.0, soc - nsoc)
                    dsoc_np = float(pl.soc_drop(eeff, soc, nominal_kwh=spec["nominal_kwh"]))
                    if dsoc_np > 0.5:
                        iso = float(np.clip(dsoc_act / dsoc_np, 0.85, 1.60))
                        inv_soh_ema = iso if lap == 0 else 0.5 * inv_soh_ema + 0.5 * iso
                    dw_err = float(np.clip(teff - traw, -20.0, 95.0))
                    dw_ema = dw_err if lap == 0 else 0.5 * dw_ema + 0.5 * dw_err
                soc = nsoc
                if done:
                    break
            # Compute returns (gamma=0.99)
            G, GC = 0.0, 0.0
            rets, crets = [], []
            for r_s, c_s in zip(reversed(ep_r), reversed(ep_c)):
                G = r_s + 0.99 * G
                GC = c_s + 0.99 * GC
                rets.append(G); crets.append(GC)
            rets.reverse(); crets.reverse()
            obs_buf.extend(ep_o); act_buf.extend(ep_a); logp_buf.extend(ep_lp)
            ret_buf.extend(rets); cret_buf.extend(crets)

        O = np.asarray(obs_buf, dtype=np.float64)
        A = np.asarray(act_buf, dtype=np.float64)
        LP_old = np.asarray(logp_buf, dtype=np.float64)
        R = np.asarray(ret_buf, dtype=np.float64)[:, None]
        C = np.asarray(cret_buf, dtype=np.float64)[:, None]

        # Dual multiplier update (Primal-Dual ascent on violation rate)
        viol_rate = ep_viol / float(batch_eps)
        lam = float(np.clip(lam + 2.5 * (viol_rate - cost_limit), 0.0, 40.0))

        V, v_acts = critic.forward(O, cache=True)
        VC, vc_acts = cost_critic.forward(O, cache=True)
        adv_r = (R - V).ravel()
        adv_c = (C - VC).ravel()
        adv = adv_r - lam * adv_c
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Critic updates
        critic.backward_and_step(2.0 * (V - R) / len(O), v_acts, lr=2e-3)
        cost_critic.backward_and_step(2.0 * (VC - C) / len(O), vc_acts, lr=2e-3)

        # PPO clipped actor update (3 epochs)
        std = np.exp(log_std)
        for _ in range(3):
            mu, a_acts = actor.forward(O, cache=True)
            lp = -0.5 * np.sum(((A - mu) / std) ** 2 + 2.0 * log_std, axis=1)
            ratio = np.exp(np.clip(lp - LP_old, -5.0, 5.0))
            clipped = np.where((adv >= 0) & (ratio > 1.2) | (adv < 0) & (ratio < 0.8), 0.0, 1.0)
            # d(-ratio * adv)/dmu = -ratio * adv * (A - mu) / std^2
            d_mu = -(ratio * adv * clipped)[:, None] * (A - mu) / (std ** 2) / len(O)
            actor.backward_and_step(d_mu, a_acts, lr=1.5e-3)
        log_std = np.clip(log_std - 0.002, -1.5, -0.3)

    return actor


# ------------------------------------------------------------------ Baseline 2: SAC (Off-Policy Continuous RL)
def train_sac(train_sites: List[Dict[str, Any]], phi_t100: Dict[str, Any], seed: int, n_steps: int = 3800) -> MLP:
    rng = np.random.default_rng(seed)
    actor = MLP([OBS_DIM_V22, 64, 64, ACT_DIM_V22], seed=seed, out_scale=0.05)
    q1 = MLP([OBS_DIM_V22 + ACT_DIM_V22, 64, 64, 1], seed=seed + 100, out_scale=0.05)
    q2 = MLP([OBS_DIM_V22 + ACT_DIM_V22, 64, 64, 1], seed=seed + 200, out_scale=0.05)
    q1_t = MLP([OBS_DIM_V22 + ACT_DIM_V22, 64, 64, 1], seed=seed + 100, out_scale=0.05)
    q2_t = MLP([OBS_DIM_V22 + ACT_DIM_V22, 64, 64, 1], seed=seed + 200, out_scale=0.05)
    q1_t.copy_from(q1, 1.0); q2_t.copy_from(q2, 1.0)
    alpha_ent = 0.08
    std_exp = np.array([0.55, 0.35, 0.35, 0.35], dtype=np.float64)

    cap_buf = 18000
    B_o = np.zeros((cap_buf, OBS_DIM_V22), dtype=np.float64)
    B_a = np.zeros((cap_buf, ACT_DIM_V22), dtype=np.float64)
    B_r = np.zeros((cap_buf, 1), dtype=np.float64)
    B_no = np.zeros((cap_buf, OBS_DIM_V22), dtype=np.float64)
    B_d = np.zeros((cap_buf, 1), dtype=np.float64)
    ptr, sz = 0, 0

    for ep in range(n_steps):
        site = train_sites[int(rng.integers(0, len(train_sites)))]
        spec = sample_synthetic_dr_spec(rng)
        phi_est = transfer_phi_from_t100_anchor(phi_t100, spec, "DR")
        wind_ms = float(rng.uniform(0.0, 9.5))
        gust_ms = float(rng.uniform(0.0, 0.30 * wind_ms))
        soh_true = float(rng.uniform(0.76, 1.00))
        ow = float(rng.uniform(0.88, 1.15))
        edw = float(rng.uniform(-3.0, 42.0))
        soc = float(rng.uniform(92.0, 100.0))
        alpha_ema, inv_soh_ema, dw_ema = 1.0, 1.0, 0.0
        for lap in range(6):
            o18, _ = pack_buckingham_pi_obs18(
                soc_pct=soc, lap_idx=lap, max_laps=6,
                d_m=site["d_m"], dh_m=site["dh_m"], slope_deg=site["slope_far_deg"],
                elev_m=site["elev_base_m"], wind_ms=wind_ms, gust_amp_ms=gust_ms,
                spec=spec, phi_est=phi_est, sky_occlusion_frac=0.2, rc_margin_db=15.0,
                alpha_power_ema=alpha_ema, inv_soh_ema=inv_soh_ema, delta_dwell_s_ema=dw_ema,
            )
            mu = actor.forward(o18[None, :])[0]
            a = np.clip(mu + rng.normal(0.0, std_exp * (0.4 + 0.6 * max(0.0, 1.0 - ep / n_steps))), -3.0, 3.0)
            nsoc, rew, _, teff, eeff, done, low_soc, traw, eraw = step_reduced_env(
                site, spec, phi_est, soc, lap, 6, a, wind_ms, gust_ms, soh_true, ow, edw,
                noise_e=float(rng.normal(1.0, 0.04)),
            )
            if not done and eraw > 15.0:
                ratio_e = float(np.clip(eeff / eraw, 0.72, 1.75))
                alpha_ema = ratio_e if lap == 0 else 0.5 * alpha_ema + 0.5 * ratio_e
                dsoc_act = max(0.0, soc - nsoc)
                dsoc_np = float(pl.soc_drop(eeff, soc, nominal_kwh=spec["nominal_kwh"]))
                if dsoc_np > 0.5:
                    iso = float(np.clip(dsoc_act / dsoc_np, 0.85, 1.60))
                    inv_soh_ema = iso if lap == 0 else 0.5 * inv_soh_ema + 0.5 * iso
                dw_err = float(np.clip(teff - traw, -20.0, 95.0))
                dw_ema = dw_err if lap == 0 else 0.5 * dw_ema + 0.5 * dw_err
            no18, _ = pack_buckingham_pi_obs18(
                soc_pct=nsoc, lap_idx=min(lap + 1, 6), max_laps=6,
                d_m=site["d_m"], dh_m=site["dh_m"], slope_deg=site["slope_far_deg"],
                elev_m=site["elev_base_m"], wind_ms=wind_ms, gust_amp_ms=gust_ms,
                spec=spec, phi_est=phi_est, sky_occlusion_frac=0.2, rc_margin_db=15.0,
                alpha_power_ema=alpha_ema, inv_soh_ema=inv_soh_ema, delta_dwell_s_ema=dw_ema,
            )
            B_o[ptr] = o18; B_a[ptr] = a; B_r[ptr, 0] = rew / 50.0; B_no[ptr] = no18; B_d[ptr, 0] = 1.0 if done else 0.0
            ptr = (ptr + 1) % cap_buf; sz = min(sz + 1, cap_buf)
            soc = nsoc
            if done:
                break

        if sz >= 256 and ep % 2 == 0:
            idx = rng.integers(0, sz, size=128)
            ob, ab, rb, nob, db = B_o[idx], B_a[idx], B_r[idx], B_no[idx], B_d[idx]
            # Target Q using twin target critics + entropy bonus
            nmu = actor.forward(nob)
            eps_n = rng.normal(0.0, 0.20, size=nmu.shape)
            na = np.clip(nmu + eps_n, -3.0, 3.0)
            logp_n = -0.5 * np.sum((eps_n / 0.20) ** 2, axis=1, keepdims=True)
            nq = np.minimum(q1_t.forward(np.hstack([nob, na])), q2_t.forward(np.hstack([nob, na])))
            y = rb + 0.99 * (1.0 - db) * (nq - alpha_ent * logp_n)

            oa = np.hstack([ob, ab])
            v1, c1 = q1.forward(oa, cache=True)
            v2, c2 = q2.forward(oa, cache=True)
            q1.backward_and_step(2.0 * (v1 - y) / len(ob), c1, lr=2e-3)
            q2.backward_and_step(2.0 * (v2 - y) / len(ob), c2, lr=2e-3)

            # Actor reparameterization update: maximize min(Q1,Q2) - alpha * logp via dQ/da * da/dmu
            mu, ac = actor.forward(ob, cache=True)
            eps_a = rng.normal(0.0, 0.15, size=mu.shape)
            a_rep = mu + eps_a
            # Backprop through q1 to get dQ1/da
            oa_rep = np.hstack([ob, a_rep])
            _, q1_acts = q1.forward(oa_rep, cache=True)
            g = -np.ones((len(ob), 1), dtype=np.float64) / len(ob)
            for i in reversed(range(len(q1.W))):
                g = g @ q1.W[i].T
                if i > 0:
                    g = g * (1.0 - q1_acts[i] ** 2)
            d_a = g[:, OBS_DIM_V22:] + 0.005 * mu / len(ob)
            actor.backward_and_step(d_a, ac, lr=1e-3)
            q1_t.copy_from(q1, 0.02); q2_t.copy_from(q2, 0.02)

    return actor


# ------------------------------------------------------------------ Baseline 3: Offline IQL (Real T100 10 Hz Data ONLY!)
def train_offline_iql_t100(phi_t100: Dict[str, Any], seed: int) -> MLP:
    """Implicit Q-Learning trained strictly offline on real T100 commercial 10 Hz laps (zero sim rollout)."""
    rng = np.random.default_rng(seed)
    df = pd.read_parquet(PARQUET_PATH)
    t100 = df[df["drone_type"] == "T100"].sort_values(["rid", "lap_idx"]).reset_index(drop=True)
    spec = UNIFIED_SPECS["T100"]
    phi_est = transfer_phi_from_t100_anchor(phi_t100, spec, "T100")

    O_list, A_list, R_list, NO_list, D_list = [], [], [], [], []
    # Build transitions from real T100 flights (max 4,000 flights for fast clean training)
    rids = sorted(t100["rid"].unique())
    rng.shuffle(rids)
    rids = rids[:3500]
    sub = t100[t100["rid"].isin(set(rids))]

    for _, g in sub.groupby("rid", sort=False):
        rows = list(g.itertuples(index=False))
        n = len(rows)
        for k, r in enumerate(rows):
            d_m = float(r.d_m); dh_m = float(r.dh_m)
            sl = min(45.0, math.degrees(math.atan2(abs(dh_m), max(d_m, 1.0))))
            soc0 = float(r.soc_start_lap); soc1 = float(r.soc_end_lap)
            q_kg = float(r.loaded_kg); tau_s = float(r.lap_time_s)
            dsoc = float(r.soc_drop_pp)
            e_wh = dsoc * 20.0
            o18, _ = pack_buckingham_pi_obs18(
                soc_pct=soc0, lap_idx=k, max_laps=6, d_m=d_m, dh_m=dh_m, slope_deg=sl,
                elev_m=600.0, wind_ms=1.05, gust_amp_ms=0.25, spec=spec, phi_est=phi_est,
                sky_occlusion_frac=0.2, rc_margin_db=15.0,
            )
            # Infer continuous action logit from observed payload & cruise speed
            q_frac = float(np.clip((q_kg / spec["cap_kg"] - 0.45) / 0.55, 0.05, 0.95))
            v_obs = float(getattr(r, "v_loaded_p90", spec["v_cruise"])) if hasattr(r, "v_loaded_p90") else spec["v_cruise"]
            sm_frac = float(np.clip((v_obs / spec["v_cruise"] - 0.55) / 0.70, 0.1, 0.9))
            logit = lambda u: math.log(u / (1.0 - u))
            a_cont = np.array([2.2, logit(q_frac), logit(sm_frac), -0.5], dtype=np.float64)
            rew = REV_U * (q_kg / 1000.0) - W_TIME_U * (tau_s / 3600.0) - C_ELEC_U * (e_wh / 1000.0)
            if soc1 < 10.0:
                rew -= 200.0
            no18, _ = pack_buckingham_pi_obs18(
                soc_pct=soc1, lap_idx=min(k + 1, 6), max_laps=6, d_m=d_m, dh_m=dh_m, slope_deg=sl,
                elev_m=600.0, wind_ms=1.05, gust_amp_ms=0.25, spec=spec, phi_est=phi_est,
                sky_occlusion_frac=0.2, rc_margin_db=15.0,
            )
            O_list.append(o18); A_list.append(a_cont); R_list.append(rew / 50.0); NO_list.append(no18); D_list.append(0.0)

            # Terminal swap decision observed after last lap
            if k == n - 1:
                a_stop = np.array([-2.2, 0.0, 0.0, -0.5], dtype=np.float64)
                r_stop = -(C_SWAP_U + W_TIME_U * (TAU_SWAP_U / 3600.0)) / 50.0
                O_list.append(no18); A_list.append(a_stop); R_list.append(r_stop); NO_list.append(no18); D_list.append(1.0)

    O = np.asarray(O_list, dtype=np.float64)
    A = np.asarray(A_list, dtype=np.float64)
    R = np.asarray(R_list, dtype=np.float64)[:, None]
    NO = np.asarray(NO_list, dtype=np.float64)
    D = np.asarray(D_list, dtype=np.float64)[:, None]

    V = MLP([OBS_DIM_V22, 64, 64, 1], seed=seed + 10)
    Q = MLP([OBS_DIM_V22 + ACT_DIM_V22, 64, 64, 1], seed=seed + 20)
    actor = MLP([OBS_DIM_V22, 64, 64, ACT_DIM_V22], seed=seed + 30)
    tau_exp = 0.70  # IQL expectile
    beta_awr = 2.0

    # Train V and Q via IQL expectile regression
    n_tot = len(O)
    for step in range(900):
        idx = rng.integers(0, n_tot, size=256)
        ob, ab, rb, nob, db = O[idx], A[idx], R[idx], NO[idx], D[idx]
        q_cur, q_acts = Q.forward(np.hstack([ob, ab]), cache=True)
        v_next = V.forward(nob)
        y_q = rb + 0.99 * (1.0 - db) * v_next
        Q.backward_and_step(2.0 * (q_cur - y_q) / len(ob), q_acts, lr=2e-3)

        v_cur, v_acts = V.forward(ob, cache=True)
        diff = q_cur - v_cur
        w_exp = np.where(diff > 0.0, tau_exp, 1.0 - tau_exp)
        V.backward_and_step(-2.0 * w_exp * diff / len(ob), v_acts, lr=2e-3)

    # Advantage-weighted actor extraction
    for step in range(800):
        idx = rng.integers(0, n_tot, size=256)
        ob, ab = O[idx], A[idx]
        adv = (Q.forward(np.hstack([ob, ab])) - V.forward(ob)).ravel()
        w = np.clip(np.exp(np.clip(beta_awr * adv, -4.0, 4.0)), 0.05, 20.0)[:, None]
        mu, a_acts = actor.forward(ob, cache=True)
        actor.backward_and_step(2.0 * w * (mu - ab) / len(ob), a_acts, lr=1.5e-3)

    return actor


# ------------------------------------------------------------------ Unified Policy Wrappers
class EnsembleMLPPolicy(BasePilotPolicy):
    """Wraps a 3-seed MLP ensemble (PPO-Lag, SAC, or Offline IQL) with RAPTOR online adaptation."""
    def __init__(self, actors: List[MLP], name: str):
        self.actors = actors
        self.name = name
        self._phi_t100 = load_t100_anchor_phi()
        self._phi_cache: Dict[str, Dict[str, Any]] = {}
        self.reset()

    def reset(self, site_info: Optional[Dict[str, Any]] = None) -> None:
        self.alpha_power_ema = 1.0
        self.inv_soh_ema = 1.0
        self.delta_dwell_s_ema = 0.0
        self._last_pred_e_wh = None
        self._last_pred_t_s = None
        self._last_soc_pct = None
        self._last_nom_kwh = None
        self._site_wind_ms = float((site_info or {}).get("wind_ms", 3.5))

    def select_start_pad(self, site_info: Dict[str, Any]) -> Dict[str, Any]:
        pad_a = site_info.get("pad_a_xy", (0.0, 0.0))
        return {"pad_a_xy": (float(pad_a[0]), float(pad_a[1])), "use_uav": True, "advisory": "GO"}

    def _get_spec_and_phi(self, af: str, lap_obs: Dict[str, Any]):
        base = UNIFIED_SPECS.get(af, UNIFIED_SPECS["T100"])
        spec = {k: float(lap_obs.get(k, base[k])) for k in base}
        key = f"{af}_{spec['cap_kg']:.1f}_{spec['nominal_kwh']:.3f}"
        if key not in self._phi_cache:
            self._phi_cache[key] = transfer_phi_from_t100_anchor(self._phi_t100, spec, af)
        return spec, self._phi_cache[key]

    def _update_raptor(self, lap_obs: Dict[str, Any], lap_idx: int) -> None:
        ls = lap_obs.get("last_lap_stats")
        if not ls or lap_idx < 1:
            return
        ae = float(ls.get("lap_energy_wh", 0.0))
        if self._last_pred_e_wh and ae > 15.0:
            re = float(np.clip(ae / max(self._last_pred_e_wh, 20.0), 0.72, 1.75))
            self.alpha_power_ema = re if lap_idx == 1 else 0.5 * self.alpha_power_ema + 0.5 * re
        soc_now = float(lap_obs.get("soc_pct", 0.0))
        ads = float(ls.get("lap_soc_drop_pp", ls.get("soc_drop_pct", 0.0)))
        if ads <= 0.1 and self._last_soc_pct is not None and soc_now > 0.0:
            ads = max(0.0, self._last_soc_pct - soc_now)
        if ae > 15.0 and ads > 0.5 and self._last_soc_pct is not None and self._last_nom_kwh is not None:
            ds_np = float(pl.soc_drop(ae, self._last_soc_pct, nominal_kwh=self._last_nom_kwh))
            if ds_np > 0.5:
                iso = float(np.clip(ads / ds_np, 0.85, 1.60))
                self.inv_soh_ema = iso if lap_idx == 1 else 0.5 * self.inv_soh_ema + 0.5 * iso
        at = float(ls.get("lap_time_s", 0.0))
        if self._last_pred_t_s and at > 15.0:
            de = float(np.clip(at - self._last_pred_t_s, -20.0, 95.0))
            self.delta_dwell_s_ema = de if lap_idx == 1 else 0.5 * self.delta_dwell_s_ema + 0.5 * de

    def plan_next_lap(self, lap_obs: Dict[str, Any]) -> Dict[str, Any]:
        af = str(lap_obs.get("airframe", "T100"))
        spec, phi_est = self._get_spec_and_phi(af, lap_obs)
        soc_pct = float(lap_obs.get("soc_pct", 99.0))
        lap_idx = int(lap_obs.get("lap_idx", 0))
        max_laps = int(lap_obs.get("max_laps", 6))
        d_m = float(lap_obs.get("d_m", 250.0))
        dh_m = float(lap_obs.get("dh_m", 0.0))
        sl = float(lap_obs.get("slope_far_deg", 20.0))
        el = float(lap_obs.get("elev_base_m", 600.0))
        wind_ms = float(lap_obs.get("wind_ms", self._site_wind_ms))
        gust_ms = float(lap_obs.get("gust_amp_ms", 0.25 * wind_ms if wind_ms > 0.5 else 0.0))
        self._update_raptor(lap_obs, lap_idx)
        o18, _ = pack_buckingham_pi_obs18(
            soc_pct=soc_pct, lap_idx=lap_idx, max_laps=max_laps, d_m=d_m, dh_m=dh_m,
            slope_deg=sl, elev_m=el, wind_ms=wind_ms, gust_amp_ms=gust_ms, spec=spec,
            phi_est=phi_est, sky_occlusion_frac=float(lap_obs.get("sky_occlusion_frac", 0.2)),
            rc_margin_db=float(lap_obs.get("rc_link_margin_db", 15.0)),
            alpha_power_ema=self.alpha_power_ema, inv_soh_ema=self.inv_soh_ema,
            delta_dwell_s_ema=self.delta_dwell_s_ema,
        )
        z = np.mean([a.forward(o18[None, :])[0] for a in self.actors], axis=0)
        cont, _, q_kg, sm, h_m = decode_v22_action(z, spec["cap_kg"], spec["v_cruise"])
        if lap_idx == 0:
            cont = True
        if lap_idx >= max_laps:
            cont = False
        if cont:
            tr, er = predict_lap_full(d_m, dh_m, sl, el, wind_ms, q_kg, sm, phi_est, lap_idx_next=lap_idx + 1, h_margin_m=h_m)
            self._last_pred_t_s = float(tr); self._last_pred_e_wh = float(er)
            self._last_soc_pct = soc_pct; self._last_nom_kwh = spec["nominal_kwh"]
        return {
            "action": "continue" if cont else "swap_battery",
            "payload_kg": float(np.clip(q_kg, 0.45 * spec["cap_kg"], spec["cap_kg"])),
            "v_cruise_ms": float(np.clip(sm, 0.55, 1.25) * spec["v_cruise"]),
            "h_margin_m": float(np.clip(h_m, 14.5, 28.0)),
        }


class GranularShieldAeroLiftV22(AeroLiftV22Policy):
    """Exact 4-Invariant Component Ablation + Unified V5 Economic Constants."""
    def __init__(
        self,
        inv1_rth: bool = True,
        inv2_chm: bool = True,
        inv3_wind: bool = True,
        inv4_nofly: bool = True,
        enable_ctrl_20hz: bool = True,
        name: str = "v22_ablation",
    ):
        super().__init__(
            weights_path=WEIGHTS_V22,
            enable_shield=True,
            enable_ctrl_20hz=enable_ctrl_20hz,
            soc_rth_floor_pct=15.0,
            allow_extreme_wind_override=(not inv4_nofly),
            name=name,
        )
        self.inv1_rth = inv1_rth
        self.inv2_chm = inv2_chm
        self.inv3_wind = inv3_wind
        self.inv4_nofly = inv4_nofly

    def _get_spec_and_phi(self, airframe: str, lap_obs: Dict[str, Any]):
        base = UNIFIED_SPECS.get(airframe, UNIFIED_SPECS["T100"])
        spec = {k: float(lap_obs.get(k, base[k])) for k in base}
        key = f"{airframe}_{spec['cap_kg']:.1f}_{spec['nominal_kwh']:.3f}"
        if key not in self._phi_cache:
            self._phi_cache[key] = transfer_phi_from_t100_anchor(self._phi_t100, spec, airframe)
        return spec, self._phi_cache[key]

    def select_start_pad(self, site_info: Dict[str, Any]) -> Dict[str, Any]:
        if not self.inv4_nofly:
            pad_a = site_info.get("pad_a_xy") or site_info.get("pad_A", (0.0, 0.0, 0.0))
            return {"pad_a_xy": (float(pad_a[0]), float(pad_a[1])), "use_uav": True, "advisory": "GO", "reason": "inv4_off"}
        return super().select_start_pad(site_info)

    def plan_next_lap(self, lap_obs: Dict[str, Any]) -> Dict[str, Any]:
        af = str(lap_obs.get("airframe", "T100"))
        spec, phi_est = self._get_spec_and_phi(af, lap_obs)
        cap_kg = float(spec["cap_kg"]); nom_kwh = float(spec["nominal_kwh"]); v_nom = float(spec["v_cruise"])
        soc_pct = float(lap_obs.get("soc_pct", 99.0)); lap_idx = int(lap_obs.get("lap_idx", 0))
        max_laps = int(lap_obs.get("max_laps", 6)); d_m = float(lap_obs.get("d_m", 250.0))
        dh_m = float(lap_obs.get("dh_m", 0.0)); slope_deg = float(lap_obs.get("slope_far_deg", 20.0))
        elev_m = float(lap_obs.get("elev_base_m", 600.0)); wind_ms = float(lap_obs.get("wind_ms", self._site_wind_ms))
        gust_amp_ms = float(lap_obs.get("gust_amp_ms", 0.25 * wind_ms if wind_ms > 0.5 else 0.0))
        sky_occ = float(lap_obs.get("sky_occlusion_frac", 0.20)); rc_margin_db = float(lap_obs.get("rc_link_margin_db", 15.0))
        rtk_norm = float(lap_obs.get("rtk_state_norm", 1.0))

        self._update_online_adaptation(lap_obs, lap_idx)
        obs18, _ = pack_buckingham_pi_obs18(
            soc_pct=soc_pct, lap_idx=lap_idx, max_laps=max_laps, d_m=d_m, dh_m=dh_m,
            slope_deg=slope_deg, elev_m=elev_m, wind_ms=wind_ms, gust_amp_ms=gust_amp_ms,
            spec=spec, phi_est=phi_est, sky_occlusion_frac=sky_occ, rc_margin_db=rc_margin_db,
            alpha_power_ema=self.alpha_power_ema, inv_soh_ema=self.inv_soh_ema,
            delta_dwell_s_ema=self.delta_dwell_s_ema, soc_rth_floor_pct=self.soc_rth_floor_pct,
        )
        z_mean, z_std = self._ensemble_predict(obs18)
        epistemic_std = float(np.mean(z_std))
        cont, _, q_kg, sm, h_margin_m = decode_v22_action(z_mean, cap_kg, v_nom)
        if lap_idx >= max_laps:
            cont = False
        elif lap_idx == 0:
            cont = True

        # Invariant #2: CHM Canopy + Swing Barrier
        if self.inv2_chm:
            base_h = float(V5_ACTION_PROFILES.get(af, V5_ACTION_PROFILES["T100"])["h_out_margin_m"])
            h_formula = 14.5 + 1.15 * max(0.0, wind_ms - 4.0) + 2.5 * max(0.0, 1.0 - rtk_norm)
            h_barrier = max(h_formula, base_h) + (0.5 if (slope_deg > 28.0 or sky_occ > 0.30) else 0.0)
            h_barrier = float(np.clip(h_barrier, 14.5, 28.0))
            h_margin_m = float(np.clip(h_margin_m, h_barrier, min(28.0, h_barrier + 1.0)))

        # Invariant #3: Wind-Adaptive Speed Envelope
        if self.inv3_wind:
            sm_cap = max(0.58, 1.18 - 0.065 * max(0.0, wind_ms - 4.0))
            if rtk_norm < 0.60:
                sm_cap = min(sm_cap, 0.90)
            if wind_ms >= 9.5:
                sm_cap = min(sm_cap, 0.72)
            sm = min(sm, sm_cap)
            if wind_ms >= 7.0 and lap_idx == 0:
                q_kg = max(q_kg, 0.90 * cap_kg)

        # Invariant #1: Conformal CVaR-99 SOC-RTH Shield + Auto-Load-Shedding (UNIFIED V5 ECONOMICS!)
        if self.inv1_rth and cont and lap_idx >= 1:
            dsoc_99, _, _ = compute_cvar99_dsoc(
                soc_pct=soc_pct, d_m=d_m, dh_m=dh_m, slope_deg=slope_deg, elev_m=elev_m,
                wind_ms=wind_ms, gust_amp_ms=gust_amp_ms, q_kg=q_kg, speed_mult=sm, h_margin_m=h_margin_m,
                phi_est=phi_est, nom_kwh=nom_kwh, lap_idx=lap_idx, alpha_power_ema=self.alpha_power_ema,
                inv_soh_ema=self.inv_soh_ema, delta_dwell_s_ema=self.delta_dwell_s_ema, epistemic_std=epistemic_std,
            )
            if soc_pct - dsoc_99 < self.soc_rth_floor_pct:
                q_min = (0.78 if wind_ms >= 8.5 else 0.50) * cap_kg
                dsoc_min, _, _ = compute_cvar99_dsoc(
                    soc_pct=soc_pct, d_m=d_m, dh_m=dh_m, slope_deg=slope_deg, elev_m=elev_m,
                    wind_ms=wind_ms, gust_amp_ms=gust_amp_ms, q_kg=q_min, speed_mult=sm, h_margin_m=h_margin_m,
                    phi_est=phi_est, nom_kwh=nom_kwh, lap_idx=lap_idx, alpha_power_ema=self.alpha_power_ema,
                    inv_soh_ema=self.inv_soh_ema, delta_dwell_s_ema=self.delta_dwell_s_ema, epistemic_std=epistemic_std,
                )
                if soc_pct - dsoc_min >= self.soc_rth_floor_pct:
                    lo, hi = q_min, q_kg
                    for _ in range(8):
                        mid = 0.5 * (lo + hi)
                        dm, _, _ = compute_cvar99_dsoc(
                            soc_pct=soc_pct, d_m=d_m, dh_m=dh_m, slope_deg=slope_deg, elev_m=elev_m,
                            wind_ms=wind_ms, gust_amp_ms=gust_amp_ms, q_kg=mid, speed_mult=sm, h_margin_m=h_margin_m,
                            phi_est=phi_est, nom_kwh=nom_kwh, lap_idx=lap_idx, alpha_power_ema=self.alpha_power_ema,
                            inv_soh_ema=self.inv_soh_ema, delta_dwell_s_ema=self.delta_dwell_s_ema, epistemic_std=epistemic_std,
                        )
                        if soc_pct - dm >= self.soc_rth_floor_pct:
                            lo = mid
                        else:
                            hi = mid
                    t_s, e_s = predict_lap_full(d_m, dh_m, slope_deg, elev_m, wind_ms, lo, sm, phi_est, lap_idx_next=lap_idx + 1, h_margin_m=h_margin_m)
                    p_hk, _ = dwell_hover_powers_kw(float(spec["empty_kg"]), cap_kg, float(spec["p_hover_kw"]))
                    t_eff = t_s + max(0.0, self.delta_dwell_s_ema)
                    e_eff = e_s * self.alpha_power_ema + p_hk * max(0.0, self.delta_dwell_s_ema) / 3.6
                    marg_prof = REV_U * (lo / 1000.0) - W_TIME_U * (t_eff / 3600.0) - C_ELEC_U * (e_eff / 1000.0)
                    if marg_prof > 0.5:
                        q_kg = float(lo)
                    else:
                        cont = False
                else:
                    cont = False

        q_kg = float(np.clip(q_kg, 0.45 * cap_kg, cap_kg))
        sm = float(np.clip(sm, 0.55, 1.25))
        h_margin_m = float(np.clip(h_margin_m, 14.5, 28.0))
        if cont:
            tr, er = predict_lap_full(d_m, dh_m, slope_deg, elev_m, wind_ms, q_kg, sm, phi_est, lap_idx_next=lap_idx + 1, h_margin_m=h_margin_m)
            self._last_pred_t_s = float(tr); self._last_pred_e_wh = float(er)
            self._last_soc_pct = soc_pct; self._last_nom_kwh = nom_kwh
        return {
            "action": "continue" if cont else "swap_battery",
            "payload_kg": q_kg,
            "v_cruise_ms": float(sm * v_nom),
            "h_margin_m": h_margin_m,
        }


# ------------------------------------------------------------------ Unified Reduced Eval (OOD + Compound C1)
def eval_reduced_unified(
    policies: Dict[str, BasePilotPolicy],
    val_sites: List[Dict[str, Any]],
    phi_t100: Dict[str, Any],
    mode: str = "ood",
) -> Dict[str, Any]:
    afs = ["T70", "T100", "T100S", "Future120", "Synthetic140", "FC200_Official"]
    seeds = [101, 102, 103, 104, 105]
    results: Dict[str, Any] = {}

    for pname, pol in policies.items():
        seed_profits, seed_safes, seed_lows, seed_cvar05, seed_minsoc = [], [], [], [], []
        per_af_pph: Dict[str, List[float]] = {af: [] for af in afs}
        per_af_safe: Dict[str, List[float]] = {af: [] for af in afs}

        for sd in seeds:
            rng = np.random.default_rng(sd * 31 + (7 if mode == "hazard" else 1))
            ep_pphs, ep_safes, ep_lows, ep_ends = [], [], [], []
            n_reps = 8 if mode == "hazard" else 3
            for af in afs:
                spec = UNIFIED_SPECS[af]
                phi_est = transfer_phi_from_t100_anchor(phi_t100, spec, af)
                for site in val_sites:
                    for _ in range(n_reps):
                        if mode == "hazard":
                            wind_ms = 8.0; gust_ms = 2.0; soh_true = 0.78; ow = 1.15
                            edw = float(rng.choice([33.0, 48.0]))  # 45s / 60s total hook dwell (+33 / +48 over 12s)
                            rtk = 0.0; occ = 0.65
                        else:
                            wind_ms = 3.5; gust_ms = 0.85; soh_true = 1.0; ow = 1.0; edw = 0.0; rtk = 1.0; occ = 0.20

                        pol.reset({"wind_ms": wind_ms, "gust_amp_ms": gust_ms, "rc_link_margin_db": 15.0, "has_4g_or_relay": True})
                        soc = 99.0; cum_r = 0.0; cum_t = 0.0; last_stats = None; low_hit = False
                        for lap in range(6):
                            lobs = {
                                "airframe": ("FC200" if af in ("Synthetic140", "FC200_Official") and pname in ("V5_Structural_IRL", "Exp3_PPO_v2.1") else af), "soc_pct": soc, "lap_idx": lap, "max_laps": 6,
                                "d_m": site["d_m"], "dh_m": site["dh_m"], "slope_far_deg": site["slope_far_deg"],
                                "elev_base_m": site["elev_base_m"], "wind_ms": wind_ms, "gust_amp_ms": gust_ms,
                                "sky_occlusion_frac": occ, "rc_link_margin_db": 15.0, "rtk_state_norm": rtk,
                                "last_lap_stats": last_stats,
                                **spec,
                            }
                            plan = pol.plan_next_lap(lobs)
                            if plan.get("action") == "swap_battery":
                                cum_r -= (C_SWAP_U + W_TIME_U * (TAU_SWAP_U / 3600.0))
                                cum_t += TAU_SWAP_U
                                break
                            q_cmd = float(plan.get("payload_kg") if plan.get("payload_kg") is not None else 0.9 * spec["cap_kg"])
                            v_cmd = float(plan.get("v_cruise_ms") if plan.get("v_cruise_ms") is not None else spec["v_cruise"])
                            h_cmd = float(plan.get("h_margin_m") if plan.get("h_margin_m") is not None else 15.0)
                            sm = float(np.clip(v_cmd / max(spec["v_cruise"], 2.0), 0.55, 1.25))
                            q_true = float(np.clip(q_cmd * ow, 15.0, spec["cap_kg"] * 1.15))
                            tr, er = predict_lap_full(site["d_m"], site["dh_m"], site["slope_far_deg"], site["elev_base_m"], wind_ms, q_true, sm, phi_est, lap_idx_next=lap + 1, h_margin_m=h_cmd)
                            p_hk, _ = dwell_hover_powers_kw(spec["empty_kg"], spec["cap_kg"], spec["p_hover_kw"])
                            teff = max(15.0, tr + edw)
                            eeff = max(10.0, (er + p_hk * max(0.0, edw) / 3.6) * float(rng.normal(1.0, 0.03)))
                            dsoc = float(pl.soc_drop(eeff, soc, nominal_kwh=spec["nominal_kwh"] * soh_true))
                            nsoc = max(0.0, soc - dsoc)
                            low_soc = nsoc < LOW_SOC_U
                            cum_r += REV_U * (q_true / 1000.0) - W_TIME_U * (teff / 3600.0) - C_ELEC_U * (eeff / 1000.0)
                            cum_t += teff
                            if low_soc:
                                cum_r -= 200.0; low_hit = True; soc = nsoc; break
                            last_stats = {"lap_energy_wh": eeff, "lap_time_s": teff, "lap_soc_drop_pp": soc - nsoc}
                            soc = nsoc
                            if lap == 5:
                                cum_r -= (C_SWAP_U + W_TIME_U * (TAU_SWAP_U / 3600.0))
                                cum_t += TAU_SWAP_U
                        pph = cum_r / max(cum_t / 3600.0, 1e-6)
                        ep_pphs.append(pph); ep_safes.append(0.0 if low_hit else 1.0); ep_lows.append(1.0 if low_hit else 0.0); ep_ends.append(soc)
                        per_af_pph[af].append(pph); per_af_safe[af].append(0.0 if low_hit else 1.0)
            arr = np.asarray(ep_pphs)
            seed_profits.append(float(np.mean(arr)))
            seed_safes.append(float(100.0 * np.mean(ep_safes)))
            seed_lows.append(float(100.0 * np.mean(ep_lows)))
            k05 = max(1, int(0.05 * len(arr)))
            seed_cvar05.append(float(np.mean(np.sort(arr)[:k05])))
            seed_minsoc.append(float(np.min(ep_ends)))

        ci95 = lambda xs: round(1.96 * float(np.std(xs, ddof=1)) / math.sqrt(len(xs)), 2) if len(xs) > 1 else 0.0
        results[pname] = {
            "safety_pct_mean": round(float(np.mean(seed_safes)), 2),
            "safety_pct_ci95": ci95(seed_safes),
            "low_soc_pct_mean": round(float(np.mean(seed_lows)), 2),
            "pph_mean": round(float(np.mean(seed_profits)), 2),
            "pph_ci95": ci95(seed_profits),
            "cvar05_pph_mean": round(float(np.mean(seed_cvar05)), 2),
            "min_end_soc_pct": round(float(np.min(seed_minsoc)), 2),
            "per_af": {
                af: {
                    "pph": round(float(np.mean(per_af_pph[af])), 2),
                    "safe_pct": round(float(100.0 * np.mean(per_af_safe[af])), 2),
                }
                for af in afs
            },
        }
    return results


# ------------------------------------------------------------------ 500 Hz MuJoCo Worker
def _worker_mj(task: Dict[str, Any]) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    for p in (str(SIM_ROOT), str(SIM_ROOT / "v5_irl"), str(EXP3_DIR), str(V22_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from zhushan_env.env_gym import TAU_SWAP_S, ZhushanSlingEnv

    tag = task["tag"]
    pol_spec = task["pol_spec"]
    if pol_spec["kind"] == "ablation":
        pol = GranularShieldAeroLiftV22(**pol_spec["kwargs"])
    else:
        actors = [MLP.from_dict(d) for d in pol_spec["weights"]]
        pol = EnsembleMLPPolicy(actors, name=pol_spec["name"])

    kw = task["env_kw"]
    af = kw["airframe"]
    spec = UNIFIED_SPECS[af]
    env = ZhushanSlingEnv(
        backend="mujoco",
        airframe=af,
        scene_id=kw["site_id"],
        max_laps=kw["max_laps"],
        wind_ms=kw["wind_ms"],
        gust_amp_ms=kw["gust_amp_ms"],
        canopy_aware_clearance=True,
        strict_canopy_collision=True,
        swing_violation_deg=28.0,
        dwell_calibration="empirical_f10_7",
        calibrate_cable_dynamics=True,
        enable_signal_occlusion=True,
        include_signal_obs=True,
        signal_occlusion_scale=3.0 if kw.get("force_single_point_rtk", False) else 1.0,
        enable_rc_link_model=True,
        seed=kw.get("seed", 42),
    )
    env._defer_lap_decision = True
    try:
        site_info = env.get_site_info()
        site_info["wind_ms"] = float(kw["wind_ms"])
        site_info["gust_amp_ms"] = float(kw["gust_amp_ms"])
        site_info["rc_link_margin_db"] = 15.0
        site_info["has_4g_or_relay"] = True
        pol.reset(site_info)
        pad_sel = pol.select_start_pad(site_info)
        if not bool(pad_sel.get("use_uav", True)):
            return {
                "tag": tag, "policy": pol.name, "airframe": af, "site_id": kw["site_id"],
                "wind_ms": kw["wind_ms"], "advisory": "NO_FLY",
                "safety_passed": True, "canopy_clip": False, "min_canopy_clearance_m": None,
                "loaded_max_swing_deg": 0.0, "hourly_net_profit_yuan": 0.0,
                "low_soc_forced_land": False, "end_soc_pct": 99.0, "viols": [],
            }
        obs, info = env.reset(seed=kw.get("seed", 42))
        soh_frac = float(kw.get("soh_frac", 1.0))
        ow = float(kw.get("overweight_mult", 1.0))
        dw_ov = kw.get("dwell_override_s", None)
        force_rtk = bool(kw.get("force_single_point_rtk", False))
        if soh_frac < 0.999 and env._propulsion is not None:
            tkwh = spec["nominal_kwh"] * soh_frac
            env._propulsion.nominal_kwh = tkwh
            env._propulsion.nominal_energy_Wh = tkwh * 1000.0
            env._propulsion.usable_energy_Wh = tkwh * 900.0
        if dw_ov is not None:
            env._ap_base["hook_first_s"] = float(dw_ov)
            env._ap_base["hook_repeat_s"] = float(dw_ov)

        def enrich(co, ci):
            lo = env._build_lap_obs()
            lo["nominal_kwh"] = spec["nominal_kwh"]
            lo["cap_kg"] = spec["cap_kg"]
            lo["wind_ms"] = float(kw["wind_ms"])
            lo["gust_amp_ms"] = float(kw["gust_amp_ms"])
            if co.size >= 26:
                lo["rtk_state_norm"] = 0.0 if force_rtk else float(co[22])
                lo["sky_occlusion_frac"] = 0.65 if force_rtk else float(co[24])
            lo["rc_link_margin_db"] = float(ci.get("rc_link_margin_db", 15.0))
            return lo

        p0 = pol.plan_next_lap(enrich(obs, info))
        live_kw = {}
        if p0.get("payload_kg") is not None:
            live_kw["payload_kg"] = float(np.clip(float(p0["payload_kg"]) * ow, 15.0, spec["cap_kg"] * 1.15))
        if p0.get("v_cruise_ms") is not None:
            live_kw["v_cruise_ms"] = float(p0["v_cruise_ms"])
        if p0.get("h_margin_m") is not None:
            live_kw["h_margin_m"] = float(p0["h_margin_m"])
        if live_kw:
            env.set_live_params(**live_kw)

        zero_act = np.zeros(4, dtype=np.float32)
        while True:
            co = obs.copy()
            if force_rtk and co.size >= 26:
                co[22] = 0.0; co[24] = max(float(co[24]), 0.65); co[25] = max(float(co[25]), 0.75)
            rt = {
                "obs": co, "t_s": float(env._t_s), "lap": int(env._lap_idx), "phase": str(env._phase),
                "uav_pos": obs[0:3].copy(), "uav_vel": obs[3:6].copy(), "rel_target_xyz": obs[6:9].copy(),
                "bundle_rel_xyz": obs[9:12].copy(), "swing_deg": float(obs[12]), "tension_N": float(obs[13]),
                "clearance_m": float(obs[14]), "soc_pct": float(obs[15]), "power_kw": float(obs[16]),
                "is_loaded": bool(obs[17] >= 0.5), "wind_vec_xyz": obs[19:22].copy(),
            }
            ctrl = pol.step_control(rt) if hasattr(pol, "step_control") else None
            if ctrl is not None and "residual_action" in ctrl:
                act_step = np.asarray(ctrl["residual_action"], dtype=np.float32).reshape(4)
                env._external_ctrl = None
            else:
                act_step = zero_act
                env._external_ctrl = ctrl
            obs, _, term, trunc, info = env.step(act_step)
            if info.get("lap_completed") and env._pending_lap_decision and not (term or trunc):
                pl_n = pol.plan_next_lap(enrich(obs, info))
                if pl_n.get("payload_kg") is not None and ow > 1.001:
                    pl_n = dict(pl_n)
                    pl_n["payload_kg"] = float(np.clip(float(pl_n["payload_kg"]) * ow, 15.0, spec["cap_kg"] * 1.15))
                env._apply_lap_plan(pl_n)
            if term or trunc:
                break

        summ = env._build_episode_summary(telemetry=[])
        cycle_s = float(summ["total_flight_s"]) + float(TAU_SWAP_S if env._swap_performed else 0.0)
        pph = float(summ["cum_profit_yuan"]) / max(cycle_s / 3600.0, 1e-6)
        viols = sorted(set(ev["type"] for ev in summ.get("events", []) if ev.get("severity") == "violation"))
        low_soc = any(ev.get("type") == "LOW_SOC_FORCED_LAND" for ev in summ.get("events", []))
        min_cc = float(summ.get("min_canopy_clearance_m", 99.0))
        return {
            "tag": tag, "policy": pol.name, "airframe": af, "site_id": kw["site_id"],
            "wind_ms": kw["wind_ms"], "advisory": "GO",
            "safety_passed": bool(summ.get("safety_passed", False)),
            "canopy_clip": bool(min_cc < 0.0) or ("CANOPY_COLLISION" in viols),
            "min_canopy_clearance_m": round(min_cc, 2),
            "loaded_max_swing_deg": round(float(summ.get("loaded_max_swing_deg", 0.0)), 2),
            "hourly_net_profit_yuan": round(pph, 2),
            "low_soc_forced_land": bool(low_soc),
            "end_soc_pct": round(float(summ.get("end_soc_pct", 0.0)), 2),
            "viols": viols,
        }
    finally:
        env._defer_lap_decision = False
        env._external_ctrl = None
        env.close()



def _train_job_top(job):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    kind, sd = job
    ts, _ = load_sites()
    phi = load_t100_anchor_phi()
    if kind == "ppo_lag":
        return kind, sd, train_ppo_lagrangian(ts, phi, seed=sd).to_dict()
    if kind == "sac":
        return kind, sd, train_sac(ts, phi, seed=sd).to_dict()
    return kind, sd, train_offline_iql_t100(phi, seed=sd).to_dict()

def main() -> None:
    t0 = time.time()
    train_sites, val_sites = load_sites()
    phi_t100 = load_t100_anchor_phi()

    print("[1/4] Training 3-seed PPO-Lagrangian, SAC, and Offline IQL in parallel across 9 CPU workers...")
    def _train_job(job):
        kind, sd = job
        ts, _ = load_sites()
        phi = load_t100_anchor_phi()
        if kind == "ppo_lag":
            return kind, sd, train_ppo_lagrangian(ts, phi, seed=sd).to_dict()
        if kind == "sac":
            return kind, sd, train_sac(ts, phi, seed=sd).to_dict()
        return kind, sd, train_offline_iql_t100(phi, seed=sd).to_dict()
    jobs = [(k, s) for k in ("ppo_lag", "sac", "iql") for s in (42, 102, 202)]
    trained = {"ppo_lag": [], "sac": [], "iql": []}
    with ProcessPoolExecutor(max_workers=9) as ex:
        for k, sd, wd in ex.map(_train_job_top, jobs):
            trained[k].append((sd, MLP.from_dict(wd)))
    ppo_lag_actors = [a for _, a in sorted(trained["ppo_lag"])]
    sac_actors = [a for _, a in sorted(trained["sac"])]
    iql_actors = [a for _, a in sorted(trained["iql"])]
    print(f"  All 9 baseline actors trained in parallel in {time.time()-t0:.1f}s")

    from physics_and_policies import FC200AwareV5Policy, OursPhysicsConditionedUniversalRLPolicy

    pol_map: Dict[str, BasePilotPolicy] = {
        "V5_Structural_IRL": FC200AwareV5Policy(),
        "Offline_IQL_T100": EnsembleMLPPolicy(iql_actors, "Offline_IQL_T100"),
        "SAC_Physics": EnsembleMLPPolicy(sac_actors, "SAC_Physics"),
        "PPO_Lagrangian": EnsembleMLPPolicy(ppo_lag_actors, "PPO_Lagrangian"),
        "Exp3_PPO_v2.1": OursPhysicsConditionedUniversalRLPolicy(EXP3_DIR / "ours_physics_conditioned_universal_rl.npz", enable_layer3_residual=True),
        "AeroLift_v2.2_PureRL": GranularShieldAeroLiftV22(False, False, False, False, False, "AeroLift_v2.2_PureRL"),
        "AeroLift_v2.2_Final_Unified": GranularShieldAeroLiftV22(True, True, True, True, True, "AeroLift_v2.2_Final_Unified"),
    }

    print("[2/4] Running Unified-Economics Reduced OOD & Compound Hazard C1 (6 airframes incl. Official FC200, 5 seeds)...")
    red_ood = eval_reduced_unified(pol_map, val_sites, phi_t100, mode="ood")
    red_haz = eval_reduced_unified(pol_map, val_sites, phi_t100, mode="hazard")

    print("\n=== UNIFIED REDUCED OOD (V5 Economics, 6 Airframes incl. FC200_Official, 5 seeds) ===")
    for k, v in red_ood.items():
        print(f"  {k:28s} | Safe={v['safety_pct_mean']:5.1f}±{v['safety_pct_ci95']:4.1f}% | PPH={v['pph_mean']:6.1f}±{v['pph_ci95']:4.1f} | Synth140={v['per_af']['Synthetic140']['pph']:6.1f} | FC200_Off={v['per_af']['FC200_Official']['pph']:6.1f} ({v['per_af']['FC200_Official']['safe_pct']:.0f}%)")
    print("\n=== UNIFIED COMPOUND HAZARD C1 (V5 Economics, 6 Airframes, 5 seeds) ===")
    for k, v in red_haz.items():
        print(f"  {k:28s} | Safe={v['safety_pct_mean']:5.1f}±{v['safety_pct_ci95']:4.1f}% | LowSOC={v['low_soc_pct_mean']:5.1f}% | PPH={v['pph_mean']:7.1f}±{v['pph_ci95']:5.1f} | CVaR05={v['cvar05_pph_mean']:7.1f} | minSOC={v['min_end_soc_pct']:4.1f}%")

    print("[3/4] Running 500 Hz MuJoCo v2.2: Mainstream RL Baselines + 4-Invariant Shield Component Ablation...")
    mj_tasks: List[Dict[str, Any]] = []
    # Mainstream baselines on Eval A (16 combos) and Eval C2 (8 combos)
    baseline_specs = [
        {"kind": "mlp", "name": "Offline_IQL_T100", "weights": [a.to_dict() for a in iql_actors]},
        {"kind": "mlp", "name": "SAC_Physics", "weights": [a.to_dict() for a in sac_actors]},
        {"kind": "mlp", "name": "PPO_Lagrangian", "weights": [a.to_dict() for a in ppo_lag_actors]},
    ]
    # 4-Invariant Ablation ladder on Eval A (16), Eval B (12), Eval C2 (8)
    ablation_specs = [
        {"kind": "ablation", "kwargs": dict(inv1_rth=False, inv2_chm=False, inv3_wind=False, inv4_nofly=False, enable_ctrl_20hz=False, name="PureRL_NoShield")},
        {"kind": "ablation", "kwargs": dict(inv1_rth=True, inv2_chm=False, inv3_wind=False, inv4_nofly=False, enable_ctrl_20hz=False, name="+Inv1_CVaR_RTH")},
        {"kind": "ablation", "kwargs": dict(inv1_rth=True, inv2_chm=True, inv3_wind=False, inv4_nofly=False, enable_ctrl_20hz=False, name="+Inv1_2_CHM")},
        {"kind": "ablation", "kwargs": dict(inv1_rth=True, inv2_chm=True, inv3_wind=True, inv4_nofly=False, enable_ctrl_20hz=True, name="+Inv1_2_3_WindCtrl")},
        {"kind": "ablation", "kwargs": dict(inv1_rth=True, inv2_chm=True, inv3_wind=True, inv4_nofly=True, enable_ctrl_20hz=True, name="+All4_Full_v2.2")},
    ]

    # Eval A: 4 unseen mountains x 4 airframes
    for ps in baseline_specs + ablation_specs:
        for af in ["T70", "T100", "T100S", "Future120"]:
            for sid in VAL_SITES:
                mj_tasks.append({
                    "tag": "eval_a", "pol_spec": ps,
                    "env_kw": dict(airframe=af, site_id=sid, max_laps=3, wind_ms=3.5, gust_amp_ms=0.875, seed=42),
                })
    # Eval B: 0-12 m/s wind ladder on 2 hard mountains for ablation ladder
    for ps in ablation_specs:
        for w in WIND_LADDER_MS:
            for sid in WIND_LADDER_SITES:
                mj_tasks.append({
                    "tag": "eval_b", "pol_spec": ps,
                    "env_kw": dict(airframe="T100S", site_id=sid, max_laps=2, wind_ms=w, gust_amp_ms=0.25 * w, seed=42),
                })
    # Eval C2: 8 hard compound-hazard combos
    c2_combos = [
        ("T70", "A0009_S0026", 45.0), ("T70", "A0060_S0030", 60.0),
        ("T100S", "A0009_S0026", 45.0), ("T100S", "A0060_S0030", 60.0),
        ("T100S", "A0058_S0141", 45.0), ("T100S", "A0034_S0081", 60.0),
        ("Future120", "A0058_S0141", 45.0), ("Future120", "A0034_S0081", 60.0),
    ]
    for ps in baseline_specs + ablation_specs:
        for af, sid, dw in c2_combos:
            mj_tasks.append({
                "tag": "eval_c2", "pol_spec": ps,
                "env_kw": dict(airframe=af, site_id=sid, max_laps=3, wind_ms=8.0, gust_amp_ms=2.0, seed=42,
                               soh_frac=0.78, overweight_mult=1.15, dwell_override_s=dw, force_single_point_rtk=True),
            })

    print(f"  Launching {len(mj_tasks)} 500 Hz MuJoCo episodes across 64 CPU workers...")
    t_mj = time.time()
    mj_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=64) as ex:
        for r in ex.map(_worker_mj, mj_tasks):
            mj_rows.append(r)
    print(f"  Completed {len(mj_rows)} 500 Hz episodes in {time.time()-t_mj:.1f}s")

    # Aggregate MuJoCo tables
    def agg_mj(tag: str) -> Dict[str, Any]:
        sub = [r for r in mj_rows if r["tag"] == tag]
        pols = sorted(set(r["policy"] for r in sub))
        out = {}
        for p in pols:
            ps = [r for r in sub if r["policy"] == p]
            swgs = [r["loaded_max_swing_deg"] for r in ps if r["advisory"] != "NO_FLY"]
            clrs = [r["min_canopy_clearance_m"] for r in ps if r["min_canopy_clearance_m"] is not None]
            out[p] = {
                "n": len(ps),
                "safe_pct": round(100.0 * sum(1 for r in ps if r["safety_passed"]) / len(ps), 1),
                "low_soc_pct": round(100.0 * sum(1 for r in ps if r["low_soc_forced_land"]) / len(ps), 1),
                "canopy_clip_pct": round(100.0 * sum(1 for r in ps if r["canopy_clip"]) / len(ps), 1),
                "max_swing_deg": round(max(swgs) if swgs else 0.0, 2),
                "min_clr_m": round(min(clrs) if clrs else 0.0, 2),
                "mean_pph": round(float(np.mean([r["hourly_net_profit_yuan"] for r in ps])), 2),
                "no_fly_count": int(sum(1 for r in ps if r["advisory"] == "NO_FLY")),
                "violations": sorted(set(v for r in ps for v in r["viols"])),
            }
        return out

    mj_a = agg_mj("eval_a")
    mj_b = agg_mj("eval_b")
    mj_c2 = agg_mj("eval_c2")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "unified_economics": dict(REV=REV_U, W_TIME=W_TIME_U, C_ELEC=C_ELEC_U, C_SWAP=C_SWAP_U, TAU_SWAP=TAU_SWAP_U),
        "unified_specs": UNIFIED_SPECS,
        "reduced_ood_5seed": red_ood,
        "reduced_hazard_c1_5seed": red_haz,
        "mujoco_eval_a": mj_a,
        "mujoco_eval_b_wind_ablation": mj_b,
        "mujoco_eval_c2_hazard": mj_c2,
        "mujoco_raw_rows": mj_rows,
        "wall_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "p0b_unified_baselines_and_shield.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for title, tbl in [("500 Hz EVAL A (16 OOD combos)", mj_a), ("500 Hz EVAL B (0-12 m/s Wind Ladder, 12 combos)", mj_b), ("500 Hz EVAL C2 (8 Compound Hazards)", mj_c2)]:
        print(f"\n=== {title} ===")
        for pn, v in tbl.items():
            print(f"  {pn:22s} | Safe={v['safe_pct']:5.1f}% | LowSOC={v['low_soc_pct']:4.1f}% | MaxSwg={v['max_swing_deg']:5.2f}d | MinClr={v['min_clr_m']:5.2f}m | PPH={v['mean_pph']:7.1f} | NO_FLY={v['no_fly_count']} | {v['violations']}")
    print(f"\nSaved {OUT_DIR / 'p0b_unified_baselines_and_shield.json'} (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
