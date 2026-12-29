#!/usr/bin/env python3
"""PyTorch GPU-Vectorized Return-Capping CVaR-95 PPO Trainer for AeroLift v2.3.

Runs inside corex:4.3.0 on a single dedicated Iluvatar BI-V150 (32 GB) GPU:
  - n_envs = 4096 parallel vectorized environments on GPU (16x larger than v2.2 CPU!)
  - 5 seeds [42, 102, 202, 302, 402] x 600 updates = ~196M environment transitions
  - Strict Zero-Leakage: trains ONLY on 16 training mountains (VAL_INDICES=[2, 7, 12, 17]
    strictly excluded!) + T100 physics anchor + wide airframe/wind/gust/SoH/dwell/q_std DR.
  - Supports configurable DJI altitude-limit regimes:
      * t100s_120m_soft60  (GPU 1: T100S 120 m hard cap + >60 m wind-coupled radar soft penalty)
      * t100_asym60_cap120 (GPU 14: T100 asymmetric 60 m climb wall + 120 m valley cap)
  - Exports standalone pure-NumPy 5-seed ensemble (.npz < 250 KB) + PyTorch .pt + JSON curve.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn

SIM_ROOT = Path("/data/bamboo_mujoco_sim")
MANIFEST_PATH = SIM_ROOT / "zhushan_env" / "scenes_20" / "manifest_20sites.json"
V5_RESULTS_PATH = SIM_ROOT / "v5_irl" / "v5_results.json"

VAL_INDICES = [2, 7, 12, 17]
TRAIN_INDICES = [i for i in range(20) if i not in VAL_INDICES]

REV_YUAN_PER_TON = 280.0
W_TIME_YUAN_H = 200.0
C_ELEC_YUAN_KWH = 1.0
C_SWAP_YUAN = 18.66
TAU_SWAP_S = 150.0
LOW_SOC_THRESHOLD_PCT = 10.0
LOW_SOC_PENALTY_YUAN = 1800.0
ALT_VIOL_PENALTY_YUAN = 450.0
MAX_LAPS_TRAIN = 10
OBS_DIM = 22
ACT_DIM = 4
HIDDEN_DIM = 128
SEEDS = [42, 102, 202]

DEFAULT_EMP_DWELL = {"hook_first_s": 12.1, "hook_repeat_s": 13.2, "release_s": 3.85}
T100_V5_DWELL = {"hook_first_s": 11.4, "hook_repeat_s": 11.7, "release_s": 4.2}

REGIME_CONFIGS: Dict[str, Dict[str, float]] = {
    "t100s_120m_soft60": {
        "alt_hard_cap_m": 120.0,
        "climb_cap_m": 120.0,
        "radar_soft_start_m": 60.0,
        "radar_soft_pen_yuan_per_m_s": 0.015,
        "asym_climb_detour_factor": 0.0,
    },
    "t100_asym60_cap120": {
        "alt_hard_cap_m": 120.0,
        "climb_cap_m": 60.0,
        "radar_soft_start_m": 60.0,
        "radar_soft_pen_yuan_per_m_s": 0.015,
        "asym_climb_detour_factor": 1.0,
    },
    "none": {
        "alt_hard_cap_m": 250.0,
        "climb_cap_m": 250.0,
        "radar_soft_start_m": 250.0,
        "radar_soft_pen_yuan_per_m_s": 0.0,
        "asym_climb_detour_factor": 0.0,
    },
}


def load_train_sites_only() -> List[Dict[str, Any]]:
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    sites = raw if isinstance(raw, list) else raw.get("sites", raw.get("scenes", []))
    tr = [sites[i] for i in TRAIN_INDICES]
    val_ids = {sites[i].get("site_id", sites[i].get("scene_id")) for i in VAL_INDICES}
    for s in tr:
        assert s.get("site_id", s.get("scene_id")) not in val_ids, "LEAKAGE DETECTED!"
    return tr


def load_t100_phi() -> Dict[str, float]:
    data = json.loads(V5_RESULTS_PATH.read_text(encoding="utf-8"))
    return {k: float(v) for k, v in data["phi_models"]["T100"].items() if isinstance(v, (int, float))}


class ActorCriticV23(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM, hidden: int = HIDDEN_DIM) -> None:
        super().__init__()
        self.a_fc1 = nn.Linear(obs_dim, hidden)
        self.a_fc2 = nn.Linear(hidden, hidden)
        self.a_fc3 = nn.Linear(hidden, act_dim)

        self.c_fc1 = nn.Linear(obs_dim, hidden)
        self.c_fc2 = nn.Linear(hidden, hidden)
        self.c_fc3 = nn.Linear(hidden, 1)

        self.log_std = nn.Parameter(torch.full((act_dim,), -0.35))
        self._init_weights()

    def _init_weights(self) -> None:
        for m, scale in [
            (self.a_fc1, math.sqrt(2.0)),
            (self.a_fc2, math.sqrt(2.0)),
            (self.a_fc3, 0.04),
            (self.c_fc1, math.sqrt(2.0)),
            (self.c_fc2, math.sqrt(2.0)),
            (self.c_fc3, 0.10),
        ]:
            nn.init.orthogonal_(m.weight, gain=scale)
            nn.init.zeros_(m.bias)

    def forward_actor(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.a_fc1(x))
        h = torch.tanh(self.a_fc2(h))
        return self.a_fc3(h)

    def forward_critic(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.c_fc1(x))
        h = torch.tanh(self.c_fc2(h))
        return self.c_fc3(h).squeeze(-1)

    def export_numpy_actor_f32(self) -> Dict[str, np.ndarray]:
        with torch.no_grad():
            return {
                "W1": self.a_fc1.weight.detach().cpu().numpy().T.astype(np.float32),
                "b1": self.a_fc1.bias.detach().cpu().numpy().astype(np.float32),
                "W2": self.a_fc2.weight.detach().cpu().numpy().T.astype(np.float32),
                "b2": self.a_fc2.bias.detach().cpu().numpy().astype(np.float32),
                "W3": self.a_fc3.weight.detach().cpu().numpy().T.astype(np.float32),
                "b3": self.a_fc3.bias.detach().cpu().numpy().astype(np.float32),
            }


def vec_soc_drop_t(wh: torch.Tensor, soc_start: torch.Tensor, nominal_kwh: torch.Tensor) -> torch.Tensor:
    wh_f = torch.clamp(wh, min=0.0)
    scale = nominal_kwh / 2.1525
    wh_hi = 20.4 * scale
    wh_lo = 18.0 * scale
    knee = 55.0
    above = soc_start > knee
    max_hi_wh = torch.where(above, (soc_start - knee) * wh_hi, torch.zeros_like(wh_f))
    hi_only = above & (wh_f <= max_hi_wh)
    drop_hi = wh_f / torch.clamp(wh_hi, min=1e-6)
    drop_cross = (soc_start - knee) + (wh_f - max_hi_wh) / torch.clamp(wh_lo, min=1e-6)
    drop_lo = wh_f / torch.clamp(wh_lo, min=1e-6)
    return torch.where(above, torch.where(hi_only, drop_hi, drop_cross), drop_lo)


def vec_predict_lap_t(
    d_m: torch.Tensor,
    dh_m: torch.Tensor,
    slope_deg: torch.Tensor,
    elev_m: torch.Tensor,
    wind_ms: torch.Tensor,
    q_kg: torch.Tensor,
    sm: torch.Tensor,
    h_margin_m: torch.Tensor,
    empty_kg: torch.Tensor,
    cap_kg: torch.Tensor,
    v_cruise: torch.Tensor,
    p_hover: torch.Tensor,
    phi: Dict[str, float],
    lap_next: torch.Tensor,
    hk1: torch.Tensor,
    hkr: torch.Tensor,
    rel: torch.Tensor,
    bas_hk1: float,
    bas_hkr: float,
    bas_rel: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    t100_v = phi["v_cruise"]
    c_d = phi["c_d"] * (t100_v / torch.clamp(v_cruise, min=2.0))
    d3d = torch.hypot(d_m, dh_m)
    ex_dhp = torch.clamp(dh_m - 0.25 * d_m, min=0.0)
    ex_dhn = torch.clamp(-dh_m - 0.25 * d_m, min=0.0)

    tau_base = torch.clamp(
        phi["tau_0"]
        + c_d * (d3d / 300.0)
        + phi["c_dhp"] * (ex_dhp / 100.0)
        + phi["c_dhn"] * (ex_dhn / 100.0)
        + phi["c_wind"] * (wind_ms / 2.0)
        + phi["c_q"] * ((q_kg - 70.0) / 30.0)
        + phi["c_slope"] * (slope_deg / 30.0)
        + phi["c_elev"] * ((elev_m - 600.0) / 500.0),
        min=20.0,
    )

    q_typ = 0.78 * cap_kg
    m15_within = ((empty_kg + q_kg) / torch.clamp(empty_kg + q_typ, min=1.0)) ** 1.5
    m15_global = ((empty_kg + q_kg) / 124.9) ** 1.5
    p_ph = (p_hover / 10.6) * m15_within
    power_ratio = (p_ph ** 0.85) * (m15_global ** 0.15)

    dhp_g = torch.clamp(dh_m, min=0.0)
    dhn_g = torch.clamp(-dh_m, min=0.0)
    e_route = (
        phi["e_0"]
        + phi["e_d"] * (d3d / 300.0)
        + phi["e_dhp"] * (dhp_g / 100.0)
        + phi["e_dhn"] * (dhn_g / 100.0)
        + phi["e_wind"] * (wind_ms / 2.0)
        + phi["e_slope"] * (slope_deg / 30.0)
        + phi["e_elev"] * ((elev_m - 600.0) / 500.0)
    )
    e_base = torch.clamp(phi["e_scale_mult"] * power_ratio * e_route, min=20.0)

    sm_c = torch.clamp(sm, min=0.35)
    f_raw = (2.0 * d_m / torch.clamp(v_cruise, min=1.0)) / torch.clamp(tau_base, min=20.0)
    f_ct = torch.clamp(0.7732 * f_raw, 0.05, 0.85)
    f_ce = torch.clamp(1.0945 * f_raw, 0.05, 0.85)
    tau_m = torch.clamp((1.0656 + 0.3817 * (f_raw - 0.50)) * ((1.0 - f_ct) + f_ct / sm_c), min=0.5)

    w_empty = 0.6518
    r_mass_ref = (1.0 - w_empty) + w_empty * (empty_kg / torch.clamp(empty_kg + q_typ, min=1.0)) ** 1.5
    r_mass = ((1.0 - w_empty) + w_empty * (empty_kg / torch.clamp(empty_kg + q_kg, min=1.0)) ** 1.5) / torch.clamp(r_mass_ref, min=1e-6)
    k_drag = 0.065
    ce_fac = (1.0 - k_drag) / sm_c + k_drag * (sm_c ** 2)
    e_m = torch.clamp((1.0699 + 0.3103 * (f_raw - 0.50)) * r_mass * ((1.0 - f_ce) + f_ce * ce_fac), min=0.5)

    tau_s = tau_base * tau_m
    e_wh = e_base * e_m

    act_hk = torch.where(lap_next <= 1.0, hk1, hkr)
    bas_hk = torch.where(lap_next <= 1.0, torch.full_like(hk1, bas_hk1), torch.full_like(hk1, bas_hkr))
    d_hk = act_hk - bas_hk
    d_rl = rel - bas_rel
    rm_dw = ((empty_kg / 54.9) / torch.clamp((empty_kg + q_typ) / (54.9 + 72.85), min=1e-3)) ** 1.5
    p_hk = torch.clamp(6.00 * (p_hover / 10.6) * rm_dw, min=2.5)
    p_rl = 1.20 * p_hk
    tau_s = torch.clamp(tau_s + d_hk + d_rl, min=20.0)
    e_wh = torch.clamp(e_wh + (p_hk * d_hk + p_rl * d_rl) * (1000.0 / 3600.0), min=20.0)

    dh_extra = torch.clamp(h_margin_m - 14.5, min=0.0)
    dt_climb = 2.0 * dh_extra / 4.0
    tau_s = tau_s + dt_climb
    e_wh = e_wh + (p_hover * 1.05 * dt_climb) * (1000.0 / 3600.0)
    return tau_s, e_wh


def train_seed_gpu(
    seed: int,
    regime_name: str,
    n_updates: int,
    n_envs: int,
    device: torch.device,
    tr_sites: List[Dict[str, Any]],
    phi: Dict[str, float],
) -> Dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rcfg = REGIME_CONFIGS[regime_name]
    alt_cap = rcfg["alt_hard_cap_m"]
    climb_cap = rcfg["climb_cap_m"]
    soft_start = rcfg["radar_soft_start_m"]
    soft_pen = rcfg["radar_soft_pen_yuan_per_m_s"]
    asym_detour = rcfg["asym_climb_detour_factor"]

    sd = torch.tensor([float(s["d_m"]) for s in tr_sites], device=device, dtype=torch.float32)
    sdh = torch.tensor([float(s["dh_m"]) for s in tr_sites], device=device, dtype=torch.float32)
    ssl = torch.tensor([float(s["slope_far_deg"]) for s in tr_sites], device=device, dtype=torch.float32)
    sel = torch.tensor([float(s["elev_base_m"]) for s in tr_sites], device=device, dtype=torch.float32)
    n_sites = len(tr_sites)

    bas_hk1 = T100_V5_DWELL["hook_first_s"]
    bas_hkr = T100_V5_DWELL["hook_repeat_s"]
    bas_rel = T100_V5_DWELL["release_s"]
    t100_v = phi["v_cruise"]
    t100_mref = 64.9 + 0.78 * 83.4
    soc_rth_floor = 15.0
    swap_cost = C_SWAP_YUAN + W_TIME_YUAN_H * (TAU_SWAP_S / 3600.0)

    model = ActorCriticV23(OBS_DIM, ACT_DIM, HIDDEN_DIM).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=4.0e-4)

    rsteps = 16
    s_idx = torch.zeros(n_envs, device=device, dtype=torch.long)
    wind = torch.zeros(n_envs, device=device)
    gust = torch.zeros(n_envs, device=device)
    soc = torch.zeros(n_envs, device=device)
    lap = torch.zeros(n_envs, device=device)
    c_prof = torch.zeros(n_envs, device=device)
    c_ts = torch.zeros(n_envs, device=device)

    empty_kg = torch.zeros(n_envs, device=device)
    cap_kg = torch.zeros(n_envs, device=device)
    nom_kwh = torch.zeros(n_envs, device=device)
    soh_true = torch.ones(n_envs, device=device)
    v_cruise = torch.zeros(n_envs, device=device)
    p_hover = torch.zeros(n_envs, device=device)
    e_bias_true = torch.ones(n_envs, device=device)
    mass_err_true = torch.ones(n_envs, device=device)
    q_std_env_mult = torch.ones(n_envs, device=device)  # bamboo vs tea sling-whip DR!
    valley_extra_drop = torch.zeros(n_envs, device=device)  # deep canyon terrain DR!

    hk1 = torch.zeros(n_envs, device=device)
    hkr = torch.zeros(n_envs, device=device)
    rel = torch.zeros(n_envs, device=device)
    occ = torch.zeros(n_envs, device=device)
    rc_db = torch.zeros(n_envs, device=device)

    alpha_ema = torch.ones(n_envs, device=device)
    inv_soh_ema = torch.ones(n_envs, device=device)
    dwell_ema = torch.zeros(n_envs, device=device)
    q_std_ema = torch.zeros(n_envs, device=device)
    last_radar_m = torch.full((n_envs,), 25.0, device=device)
    last_radar_locked = torch.ones(n_envs, device=device)

    def _u(lo: float, hi: float, m: int) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(m, device=device)

    def _reset_mask(mask: torch.Tensor) -> None:
        di = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        m = int(di.numel())
        if m == 0:
            return
        s_idx[di] = torch.randint(0, n_sites, (m,), device=device)
        high_w = torch.rand(m, device=device) < 0.55
        wind[di] = torch.where(high_w, _u(4.5, 10.0, m), _u(0.0, 4.5, m))
        gust[di] = torch.minimum(_u(0.0, 3.0, m), 0.35 * wind[di] + 0.5)
        soc[di] = _u(93.0, 99.5, m)
        lap[di] = 0.0
        c_prof[di] = 0.0
        c_ts[di] = 0.0

        s_cap = torch.exp(_u(math.log(0.45), math.log(2.30), m))
        cap_kg[di] = 83.4 * s_cap
        empty_kg[di] = cap_kg[di] * _u(0.52, 0.86, m)
        nom_kwh[di] = 2.1525 * s_cap * _u(0.75, 1.35, m)
        soh_true[di] = _u(0.75, 1.00, m)
        v_cruise[di] = t100_v * (s_cap ** 0.12) * _u(0.82, 1.15, m)
        m_tot = empty_kg[di] + 0.78 * cap_kg[di]
        p_hover[di] = 12.4 * ((m_tot / t100_mref) ** 1.5) * _u(0.85, 1.15, m)

        e_bias_true[di] = _u(0.94, 1.10, m)
        mass_err_true[di] = _u(0.85, 1.15, m)
        # Bamboo sling-whip resonance DR (0.65x tea/compact cargo .. 2.10x long bamboo whip)
        q_std_env_mult[di] = _u(0.65, 2.10, m)
        # Valley topography DR (extra 0..38 m mid-span gully depth -> triggers >60m radar unlock & tests 120m cap!)
        valley_extra_drop[di] = torch.where(torch.rand(m, device=device) < 0.45, _u(12.0, 38.0, m), _u(0.0, 12.0, m))

        slow_crew = torch.rand(m, device=device) < 0.45
        dw_h = torch.where(slow_crew, _u(22.0, 60.0, m), _u(10.0, 22.0, m))
        hk1[di] = dw_h * _u(0.90, 1.05, m)
        hkr[di] = dw_h
        rel[di] = _u(3.0, 5.5, m)

        occ[di] = _u(0.05, 0.70, m)
        rc_db[di] = _u(-5.0, 30.0, m)

        alpha_ema[di] = 1.0
        inv_soh_ema[di] = 1.0
        dwell_ema[di] = 0.0
        q_std_ema[di] = 0.0
        est_init_agl = 16.0 + 0.25 * torch.abs(sdh[s_idx[di]]) + valley_extra_drop[di]
        last_radar_m[di] = torch.clamp(est_init_agl, 0.0, 220.0)
        last_radar_locked[di] = (est_init_agl <= 58.8).float()

    _reset_mask(torch.ones(n_envs, device=device, dtype=torch.bool))

    def _pack_obs22() -> torch.Tensor:
        d_s = sd[s_idx]
        dh_s = sdh[s_idx]
        sl_s = ssl[s_idx]
        el_s = sel[s_idx]
        sm_ref = torch.clamp(1.18 - 0.065 * torch.clamp(wind - 4.0, min=0.0), min=0.58)
        hm_ref = torch.clamp(14.5 + 1.15 * torch.clamp(wind - 4.0, min=0.0), 14.5, 28.0)
        hk1_d = torch.full_like(wind, DEFAULT_EMP_DWELL["hook_first_s"])
        hkr_d = torch.full_like(wind, DEFAULT_EMP_DWELL["hook_repeat_s"])
        rel_d = torch.full_like(wind, DEFAULT_EMP_DWELL["release_s"])

        _, e_full = vec_predict_lap_t(
            d_s, dh_s, sl_s, el_s, wind, 0.98 * cap_kg, sm_ref, hm_ref,
            empty_kg, cap_kg, v_cruise, p_hover, phi, lap + 1.0,
            hk1_d, hkr_d, rel_d, bas_hk1, bas_hkr, bas_rel,
        )
        _, e_shed = vec_predict_lap_t(
            d_s, dh_s, sl_s, el_s, wind, 0.50 * cap_kg, sm_ref, hm_ref,
            empty_kg, cap_kg, v_cruise, p_hover, phi, lap + 1.0,
            hk1_d, hkr_d, rel_d, bas_hk1, bas_hkr, bas_rel,
        )
        q_typ = 0.78 * cap_kg
        rm_dw = ((empty_kg / 54.9) / torch.clamp((empty_kg + q_typ) / (54.9 + 72.85), min=1e-3)) ** 1.5
        p_hk = torch.clamp(6.00 * (p_hover / 10.6) * rm_dw, min=2.5)
        e_dw = p_hk * torch.clamp(dwell_ema, min=0.0) * (1000.0 / 3600.0)

        eff_kwh = nom_kwh / torch.clamp(inv_soh_ema, min=0.85)
        e_full_ad = e_full * alpha_ema + e_dw
        e_shed_ad = e_shed * alpha_ema + e_dw
        dsoc_full = vec_soc_drop_t(e_full_ad, soc, eff_kwh)
        dsoc_shed = vec_soc_drop_t(e_shed_ad, soc, eff_kwh)

        tail_dw_s = torch.where(lap < 0.5, torch.full_like(wind, 14.0), torch.full_like(wind, 9.0))
        e_dw_tail = p_hk * tail_dw_s * (1000.0 / 3600.0)
        cvar_mult = torch.where(lap < 0.5, 1.12 + 0.014 * wind + 0.025 * gust, 1.055 + 0.010 * wind + 0.020 * gust)
        dsoc_cvar99 = vec_soc_drop_t(e_full_ad * cvar_mult + e_dw_tail, soc, eff_kwh)

        q_std_prior = 0.75 + 0.11 * torch.clamp(sl_s - 6.0, min=0.0) + 0.28 * wind + 0.35 * gust
        q_std_obs = torch.where(q_std_ema > 0.05, q_std_ema, q_std_prior)
        est_peak = 16.0 + 0.25 * torch.abs(dh_s) + 0.35 * torch.clamp(sl_s - 10.0, min=0.0) + valley_extra_drop
        est_up = 16.0 + 0.12 * torch.clamp(dh_s, min=0.0) + 0.20 * torch.clamp(sl_s - 10.0, min=0.0) + 0.5 * valley_extra_drop
        eff_headroom = torch.minimum(alt_cap - est_peak, climb_cap - est_up)

        return torch.stack(
            [
                torch.clamp(soc / 100.0, 0.0, 1.0),
                torch.clamp((soc - soc_rth_floor) / (100.0 - soc_rth_floor), -0.5, 1.0),
                torch.clamp(dsoc_full / torch.clamp(soc, min=1.0), 0.0, 2.5),
                torch.clamp(dsoc_shed / torch.clamp(soc, min=1.0), 0.0, 2.5),
                torch.clamp((soc - soc_rth_floor) / torch.clamp(dsoc_full, min=1.0), -1.0, 8.0) / 8.0,
                torch.clamp((MAX_LAPS_TRAIN - lap) / float(MAX_LAPS_TRAIN), 0.0, 1.0),
                cap_kg / torch.clamp(empty_kg + cap_kg, min=1.0),
                torch.clamp(d_s / 600.0, 0.0, 2.0),
                torch.clamp(dh_s / 200.0, -1.5, 1.5),
                torch.clamp(sl_s / 45.0, 0.0, 1.5),
                torch.clamp(wind / 10.0, 0.0, 1.5),
                torch.clamp(occ, 0.0, 1.0),
                torch.clamp((rc_db + 10.0) / 40.0, 0.0, 1.0),
                torch.clamp(wind / torch.clamp(v_cruise, min=2.0), 0.0, 1.8),
                torch.clamp(gust / torch.clamp(wind, min=2.0), 0.0, 1.5),
                torch.clamp(alpha_ema * inv_soh_ema, 0.70, 1.85),
                torch.clamp(dwell_ema / 45.0, -0.5, 2.0),
                torch.clamp((soc - dsoc_cvar99 - soc_rth_floor) / 40.0, -1.5, 2.0),
                # 4D v2.4 radar / sling-jitter / altitude headroom
                torch.clamp(last_radar_m / 120.0, 0.0, 2.0),
                last_radar_locked,
                torch.clamp(q_std_obs / 15.0, 0.0, 2.0),
                torch.clamp(eff_headroom / 60.0, -1.0, 1.5),
            ],
            dim=1,
        )

    obs = _pack_obs22()
    total_eps = 0
    best_score = -1e9
    best_actor_f32 = model.export_numpy_actor_f32()
    curve: List[Dict[str, Any]] = []
    ep_returns_buf: List[float] = []
    LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)

    for upd in range(1, n_updates + 1):
        lr = 4.0e-4 * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * upd / n_updates)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        ent_coef = 0.015 * (1.0 - 0.82 * upd / n_updates)

        obs_b = torch.zeros((rsteps, n_envs, OBS_DIM), device=device)
        z_b = torch.zeros((rsteps, n_envs, ACT_DIM), device=device)
        lp_b = torch.zeros((rsteps, n_envs), device=device)
        r_b = torch.zeros((rsteps, n_envs), device=device)
        d_b = torch.zeros((rsteps, n_envs), device=device)
        v_b = torch.zeros((rsteps, n_envs), device=device)

        with torch.no_grad():
            for t in range(rsteps):
                mean = model.forward_actor(obs)
                ls = torch.clamp(model.log_std, -2.5, 0.4)
                std = torch.exp(ls)
                val = model.forward_critic(obs)

                eps = torch.randn_like(mean)
                z = mean + std.unsqueeze(0) * eps
                lp = torch.sum(-0.5 * (eps * eps) - ls.unsqueeze(0) - LOG_SQRT_2PI, dim=-1)

                obs_b[t] = obs
                z_b[t] = z
                lp_b[t] = lp
                v_b[t] = val

                cont = (torch.tanh(z[:, 0]) >= 0.0) | (lap < 0.5)
                pay_r = 0.45 + 0.55 * torch.sigmoid(z[:, 1])
                sm = 0.55 + 0.70 * torch.sigmoid(z[:, 2])
                h_margin = 14.5 + 13.5 * torch.sigmoid(z[:, 3])
                q_cmd = pay_r * cap_kg

                d_s = sd[s_idx]
                dh_s = sdh[s_idx]
                sl_s = ssl[s_idx]
                el_s = sel[s_idx]

                q_actual = q_cmd * mass_err_true
                tau_s, e_wh_raw = vec_predict_lap_t(
                    d_s, dh_s, sl_s, el_s, wind, q_actual, sm, h_margin,
                    empty_kg, cap_kg, v_cruise, p_hover, phi, lap + 1.0,
                    hk1, hkr, rel, bas_hk1, bas_hkr, bas_rel,
                )
                e_wh = e_wh_raw * e_bias_true

                # Altitude & downward radar model matching zhushan_env v2.4
                peak_valley_agl = h_margin + 0.25 * torch.abs(dh_s) + 0.35 * torch.clamp(sl_s - 10.0, min=0.0) + valley_extra_drop
                uphill_agl = h_margin + 0.12 * torch.clamp(dh_s, min=0.0) + 0.20 * torch.clamp(sl_s - 10.0, min=0.0) + 0.5 * valley_extra_drop

                # Asymmetric 60m climb-only wall (T100): if uphill exceeds 60m, forced terrain-contouring climb overhead
                if asym_detour > 0.5:
                    ex_up = torch.clamp(uphill_agl - climb_cap, min=0.0)
                    dt_contour = 0.85 * ex_up
                    tau_s = tau_s + dt_contour
                    e_wh = e_wh + (p_hover * 1.08 * dt_contour) * (1000.0 / 3600.0)
                    eff_uphill_agl = torch.clamp(uphill_agl, max=climb_cap)
                else:
                    eff_uphill_agl = uphill_agl

                # Real DJI load-cell sling-jitter q_std & coupled pendulum swing physics
                base_q_std = (0.75 + 0.11 * torch.clamp(sl_s - 6.0, min=0.0) + 0.28 * wind + 0.35 * gust)
                lap_q_std = torch.clamp(base_q_std * q_std_env_mult * (q_actual / torch.clamp(cap_kg, min=1.0)) * (sm ** 1.18), 0.2, 18.0)

                v_eff = wind + 0.65 * gust + 0.45 * sm * v_cruise
                inertia_fac = (0.85 * cap_kg / torch.clamp(q_actual, min=10.0)) ** 0.45
                swing_peak = (
                    2.0
                    + 18.0 * ((v_eff / 13.5) ** 2) * inertia_fac
                    + 3.5 * torch.clamp(sm - 0.85, min=0.0) * (wind / 6.0)
                    + 0.08 * sl_s
                    + 1.15 * torch.clamp(lap_q_std - 2.8, min=0.0)
                )
                # Canopy clearance requirement (matches v2.2 + q_std jitter cushion)
                req_h = (
                    14.5
                    + 1.15 * torch.clamp(wind - 4.0, min=0.0)
                    + 0.35 * torch.clamp(lap_q_std - 3.0, min=0.0)
                    + torch.where((sl_s > 28.0) | (occ > 0.30), torch.full_like(wind, 1.5), torch.zeros_like(wind))
                )
                clr_deficit = torch.clamp(req_h - h_margin, min=0.0)
                clr_excess = torch.clamp(h_margin - (req_h + 1.5), min=0.0)
                swing_pen = 3.0 * torch.clamp(swing_peak - 20.5, min=0.0) + torch.where(swing_peak > 28.0, torch.full_like(wind, 220.0), torch.zeros_like(wind))
                canopy_pen = 10.0 * clr_deficit + torch.where(clr_deficit > 2.0, torch.full_like(wind, 180.0), torch.zeros_like(wind)) + 1.4 * clr_excess

                # Radar unlock (>58.8 m) soft penalty (peak valley exposure ~6% of lap, matching 500Hz env_gym.py!) + 120 m hard cap
                radar_excess = torch.clamp(peak_valley_agl - soft_start, min=0.0)
                radar_soft_pen_rmb = soft_pen * radar_excess * (1.0 + 0.15 * wind) * (0.06 * tau_s)
                unlocked = peak_valley_agl > 58.8
                unlock_fast_pen = torch.where(unlocked, 3.5 * torch.clamp(sm - 0.95, min=0.0) * torch.clamp(wind - 4.5, min=0.0), torch.zeros_like(wind))
                alt_viol = torch.clamp(peak_valley_agl - alt_cap, min=0.0)
                alt_viol_pen = torch.where(alt_viol > 0.0, ALT_VIOL_PENALTY_YUAN + 25.0 * alt_viol, torch.zeros_like(wind))

                dsoc = vec_soc_drop_t(e_wh, soc, nom_kwh * soh_true)
                soc_next = torch.clamp(soc - dsoc, min=0.0)
                rev = REV_YUAN_PER_TON * (q_actual / 1000.0)
                cost_t = W_TIME_YUAN_H * (tau_s / 3600.0)
                cost_e = C_ELEC_YUAN_KWH * (e_wh / 1000.0)
                lap_prof = rev - cost_t - cost_e

                sn = torch.clamp(cap_kg / 83.4, min=0.4)
                soft_soc_pen = torch.where(
                    (soc_next < soc_rth_floor) & (soc_next >= LOW_SOC_THRESHOLD_PCT),
                    3.5 * (soc_rth_floor - soc_next),
                    torch.zeros_like(wind),
                )
                safety_pen = (
                    soft_soc_pen
                    + swing_pen
                    + canopy_pen
                    + (radar_soft_pen_rmb / sn)
                    + unlock_fast_pen
                    + alt_viol_pen
                )

                low_soc = cont & (soc_next < LOW_SOC_THRESHOLD_PCT)
                hit_max = cont & (~low_soc) & ((lap + 1.0) >= MAX_LAPS_TRAIN)
                stop_now = ~cont
                done = stop_now | low_soc | hit_max

                # Exact v2.2 airframe-normalized reward + terminal hourly-profit (PPH) bonus!
                c_prof_after_stop = c_prof - swap_cost
                c_ts_after_stop = c_ts + TAU_SWAP_S
                pph_stop = c_prof_after_stop / torch.clamp(c_ts_after_stop / 3600.0, min=0.025)
                rew_stop = (-swap_cost / sn) + 0.14 * (pph_stop / sn)

                c_prof_after_fly = c_prof + lap_prof - torch.where(low_soc, torch.full_like(lap_prof, LOW_SOC_PENALTY_YUAN), torch.zeros_like(lap_prof)) - torch.where(hit_max, torch.full_like(lap_prof, swap_cost), torch.zeros_like(lap_prof))
                c_ts_after_fly = c_ts + tau_s + torch.where(hit_max, torch.full_like(tau_s, TAU_SWAP_S), torch.zeros_like(tau_s))
                pph_hit_max = c_prof_after_fly / torch.clamp(c_ts_after_fly / 3600.0, min=0.025)
                rew_fly = (
                    (lap_prof / sn)
                    - safety_pen
                    - torch.where(low_soc, torch.full_like(lap_prof, LOW_SOC_PENALTY_YUAN), torch.zeros_like(lap_prof))
                    + torch.where(hit_max, (-swap_cost / sn) + 0.14 * (pph_hit_max / sn), torch.zeros_like(lap_prof))
                )
                rew = torch.where(stop_now, rew_stop, rew_fly)

                # Update online RAPTOR 3-channel EMAs on continuing laps (1-shot snap on Lap 1!)
                cont_alive = cont & (~done)
                if torch.any(cont_alive):
                    hk1_d = torch.full_like(wind, DEFAULT_EMP_DWELL["hook_first_s"])
                    hkr_d = torch.full_like(wind, DEFAULT_EMP_DWELL["hook_repeat_s"])
                    rel_d = torch.full_like(wind, DEFAULT_EMP_DWELL["release_s"])
                    t_nom_p, e_nom_p = vec_predict_lap_t(
                        d_s, dh_s, sl_s, el_s, wind, q_cmd, sm, h_margin,
                        empty_kg, cap_kg, v_cruise, p_hover, phi, lap + 1.0,
                        hk1_d, hkr_d, rel_d, bas_hk1, bas_hkr, bas_rel,
                    )
                    dsoc_nom_at_act_e = torch.clamp(vec_soc_drop_t(e_wh, soc, nom_kwh), min=0.5)
                    ratio_e = torch.clamp(e_wh / torch.clamp(e_nom_p, min=20.0), 0.72, 1.75)
                    ratio_soh = torch.clamp(dsoc / dsoc_nom_at_act_e, 0.85, 1.60)
                    ddw = torch.clamp(tau_s - t_nom_p, -20.0, 95.0)
                    first_lp = lap < 0.5
                    alpha_ema = torch.where(cont_alive, torch.where(first_lp, ratio_e, 0.50 * alpha_ema + 0.50 * ratio_e), alpha_ema)
                    inv_soh_ema = torch.where(cont_alive, torch.where(first_lp, ratio_soh, 0.50 * inv_soh_ema + 0.50 * ratio_soh), inv_soh_ema)
                    dwell_ema = torch.where(cont_alive, torch.where(first_lp, ddw, 0.50 * dwell_ema + 0.50 * ddw), dwell_ema)
                    q_std_ema = torch.where(
                        cont_alive,
                        torch.where(first_lp, lap_q_std, 0.45 * q_std_ema + 0.55 * lap_q_std),
                        q_std_ema,
                    )
                    last_radar_m = torch.where(cont_alive, torch.clamp(peak_valley_agl, 0.0, 220.0), last_radar_m)
                    last_radar_locked = torch.where(cont_alive, (peak_valley_agl <= 58.8).float(), last_radar_locked)

                # Advance state
                soc = torch.where(cont, soc_next, soc)
                lap = torch.where(cont, lap + 1.0, lap)
                c_prof = torch.where(stop_now, c_prof_after_stop, c_prof_after_fly)
                c_ts = torch.where(stop_now, c_ts_after_stop, c_ts_after_fly)

                r_b[t] = rew / 50.0
                d_b[t] = done.float()

                n_done = int(done.sum().item())
                if n_done > 0:
                    total_eps += n_done
                    ep_ret = c_prof[done]
                    if len(ep_returns_buf) < 16384:
                        ep_returns_buf.extend(ep_ret[: min(256, n_done)].cpu().tolist())
                    _reset_mask(done)

                obs = _pack_obs22()

            next_val = model.forward_critic(obs)

            # GAE(0.99, 0.95) + Mead et al. (ICML 2025) Return-Capping CVaR-95 PG
            adv_b = torch.zeros_like(r_b)
            last_gae = torch.zeros(n_envs, device=device)
            gamma, lam = 0.99, 0.95
            for t in reversed(range(rsteps)):
                non_term = 1.0 - d_b[t]
                nv = next_val if t == rsteps - 1 else v_b[t + 1]
                delta = r_b[t] + gamma * nv * non_term - v_b[t]
                last_gae = delta + gamma * lam * non_term * last_gae
                adv_b[t] = last_gae
            ret_b = adv_b + v_b

            # Return-Capping CVaR-95 (eta at 75th percentile of raw return -> protects tail!)
            flat_ret = ret_b.reshape(-1)
            eta_75 = float(torch.quantile(flat_ret, 0.75).item())
            ret_cap = torch.minimum(flat_ret, torch.full_like(flat_ret, eta_75))
            tail_mask = (flat_ret <= torch.quantile(flat_ret, 0.25)).float()
            sample_w = 1.0 + 0.85 * tail_mask

            flat_obs = obs_b.reshape(-1, OBS_DIM)
            flat_z = z_b.reshape(-1, ACT_DIM)
            flat_lp = lp_b.reshape(-1)
            flat_adv = adv_b.reshape(-1)
            flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

        # 4 PPO epochs on BI-V150 GPU
        N = flat_obs.shape[0]
        batch_size = 4096
        for _ in range(4):
            perm = torch.randperm(N, device=device)
            for start in range(0, N, batch_size):
                idx = perm[start : start + batch_size]
                bo = flat_obs[idx]
                bz = flat_z[idx]
                blp = flat_lp[idx]
                badv = flat_adv[idx]
                bret = ret_cap[idx]
                bw = sample_w[idx]

                mean = model.forward_actor(bo)
                ls = torch.clamp(model.log_std, -2.5, 0.4)
                std = torch.exp(ls)
                val = model.forward_critic(bo)

                eps_n = (bz - mean) / std.unsqueeze(0)
                new_lp = torch.sum(-0.5 * (eps_n * eps_n) - ls.unsqueeze(0) - LOG_SQRT_2PI, dim=-1)
                ratio = torch.exp(torch.clamp(new_lp - blp, -10.0, 10.0))
                surr1 = ratio * badv
                surr2 = torch.clamp(ratio, 0.80, 1.20) * badv
                pol_loss = -(bw * torch.minimum(surr1, surr2)).mean()
                val_loss = 0.5 * (bw * ((val - bret) ** 2)).mean()
                ent = (ls + 0.5 + LOG_SQRT_2PI).sum()
                loss = pol_loss + 0.5 * val_loss - ent_coef * ent

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
                with torch.no_grad():
                    model.log_std.clamp_(-2.5, 0.4)

        # Periodic deterministic in-distribution evaluation across all 16 training mountains
        if upd % 100 == 0 or upd == n_updates:
            with torch.no_grad():
                eval_metrics = evaluate_deterministic_train_grid(model, tr_sites, phi, rcfg, device)
            score = (
                0.65 * eval_metrics["train_norm_pph"]
                + 0.35 * eval_metrics["train_cvar05_pph"]
                - 8.0 * max(0.0, 100.0 - eval_metrics["train_soc_safe_pct"])
                - 5.0 * max(0.0, 100.0 - eval_metrics["train_swing_safe_pct"])
                - 6.0 * max(0.0, 100.0 - eval_metrics["train_alt_safe_pct"])
            )
            if score > best_score:
                best_score = score
                best_actor_f32 = model.export_numpy_actor_f32()
            entry = {
                "upd": upd,
                "eps": total_eps,
                "score": round(score, 2),
                "eta_75": round(eta_75, 2),
                **eval_metrics,
            }
            curve.append(entry)
            print(
                f"[{regime_name} seed={seed} upd={upd:3d}/{n_updates} eps={total_eps:8d} {time.time()-t0:5.1f}s] "
                f"PPH={eval_metrics['train_norm_pph']:6.1f} CVaR05={eval_metrics['train_cvar05_pph']:6.1f} "
                f"SOC={eval_metrics['train_soc_safe_pct']:5.1f}% SWG={eval_metrics['train_swing_safe_pct']:5.1f}% "
                f"ALT={eval_metrics['train_alt_safe_pct']:5.1f}% h8.5={eval_metrics['high_wind_h_margin_m']:4.1f}m "
                f"sm_highQ={eval_metrics['high_qstd_sm']:.2f}",
                flush=True,
            )

    return {
        "seed": seed,
        "regime": regime_name,
        "total_episodes": total_eps,
        "wall_s": round(time.time() - t0, 2),
        "best_score": round(best_score, 2),
        "curve": curve,
        "actor_f32": best_actor_f32,
    }


@torch.no_grad()
def evaluate_deterministic_train_grid(
    model: ActorCriticV23,
    tr_sites: List[Dict[str, Any]],
    phi: Dict[str, float],
    rcfg: Dict[str, float],
    device: torch.device,
) -> Dict[str, float]:
    """Fast vectorized deterministic grid evaluation on the 16 training mountains."""
    alt_cap = rcfg["alt_hard_cap_m"]
    climb_cap = rcfg["climb_cap_m"]
    soft_start = rcfg["radar_soft_start_m"]
    soft_pen = rcfg["radar_soft_pen_yuan_per_m_s"]
    asym_detour = rcfg["asym_climb_detour_factor"]
    bas_hk1, bas_hkr, bas_rel = T100_V5_DWELL["hook_first_s"], T100_V5_DWELL["hook_repeat_s"], T100_V5_DWELL["release_s"]
    swap_cost = C_SWAP_YUAN + W_TIME_YUAN_H * (TAU_SWAP_S / 3600.0)
    t100_v = phi["v_cruise"]

    # Build grid: 16 train sites x 3 winds [2.0, 5.5, 8.5] x 2 bamboo-jitter regimes [1.0 (tea), 1.85 (bamboo)] x 2 scales [0.75, 1.15] = 192 scenarios
    rows = []
    for si, s in enumerate(tr_sites):
        for w in (2.0, 5.5, 8.5):
            for qm in (1.0, 1.85):
                for sc in (0.75, 1.15):
                    rows.append((float(s["d_m"]), float(s["dh_m"]), float(s["slope_far_deg"]), float(s["elev_base_m"]), w, 0.25 * w, qm, sc))
    M = len(rows)
    arr = torch.tensor(rows, device=device, dtype=torch.float32)
    d_s, dh_s, sl_s, el_s, wind, gust, q_mult, s_cap = [arr[:, i] for i in range(8)]
    cap_kg = 83.4 * s_cap
    empty_kg = 64.9 * s_cap
    nom_kwh = 2.1525 * s_cap
    v_cruise = t100_v * (s_cap ** 0.12)
    p_hover = 12.4 * (s_cap ** 1.5)
    valley_extra = torch.where(torch.abs(dh_s) > 100.0, torch.full_like(d_s, 18.0), torch.full_like(d_s, 6.0))

    soc = torch.full((M,), 98.0, device=device)
    lap = torch.zeros(M, device=device)
    c_prof = torch.zeros(M, device=device)
    c_ts = torch.zeros(M, device=device)
    alive = torch.ones(M, device=device, dtype=torch.bool)
    ok_soc = torch.ones(M, device=device, dtype=torch.bool)
    ok_swg = torch.ones(M, device=device, dtype=torch.bool)
    ok_alt = torch.ones(M, device=device, dtype=torch.bool)

    q_std_ema = torch.zeros(M, device=device)
    last_radar_m = 16.0 + 0.25 * torch.abs(dh_s) + valley_extra
    last_radar_locked = (last_radar_m <= 58.8).float()
    h_high_list: List[float] = []
    sm_high_q_list: List[float] = []

    hk1_d = torch.full((M,), DEFAULT_EMP_DWELL["hook_first_s"], device=device)
    hkr_d = torch.full((M,), DEFAULT_EMP_DWELL["hook_repeat_s"], device=device)
    rel_d = torch.full((M,), DEFAULT_EMP_DWELL["release_s"], device=device)

    for _ in range(MAX_LAPS_TRAIN):
        if not torch.any(alive):
            break
        sm_ref = torch.clamp(1.18 - 0.065 * torch.clamp(wind - 4.0, min=0.0), min=0.58)
        hm_ref = torch.clamp(14.5 + 1.15 * torch.clamp(wind - 4.0, min=0.0), 14.5, 28.0)
        _, e_full = vec_predict_lap_t(d_s, dh_s, sl_s, el_s, wind, 0.98 * cap_kg, sm_ref, hm_ref, empty_kg, cap_kg, v_cruise, p_hover, phi, lap + 1.0, hk1_d, hkr_d, rel_d, bas_hk1, bas_hkr, bas_rel)
        _, e_shed = vec_predict_lap_t(d_s, dh_s, sl_s, el_s, wind, 0.50 * cap_kg, sm_ref, hm_ref, empty_kg, cap_kg, v_cruise, p_hover, phi, lap + 1.0, hk1_d, hkr_d, rel_d, bas_hk1, bas_hkr, bas_rel)
        dsoc_full = vec_soc_drop_t(e_full, soc, nom_kwh)
        dsoc_shed = vec_soc_drop_t(e_shed, soc, nom_kwh)
        cvar_mult = torch.where(lap < 0.5, 1.12 + 0.014 * wind + 0.025 * gust, 1.055 + 0.010 * wind + 0.020 * gust)
        dsoc_cvar99 = vec_soc_drop_t(e_full * cvar_mult, soc, nom_kwh)

        q_std_prior = 0.75 + 0.11 * torch.clamp(sl_s - 6.0, min=0.0) + 0.28 * wind + 0.35 * gust
        q_std_obs = torch.where(q_std_ema > 0.05, q_std_ema, q_std_prior)
        est_peak = 16.0 + 0.25 * torch.abs(dh_s) + 0.35 * torch.clamp(sl_s - 10.0, min=0.0) + valley_extra
        est_up = 16.0 + 0.12 * torch.clamp(dh_s, min=0.0) + 0.20 * torch.clamp(sl_s - 10.0, min=0.0) + 0.5 * valley_extra
        eff_headroom = torch.minimum(alt_cap - est_peak, climb_cap - est_up)

        obs22 = torch.stack(
            [
                torch.clamp(soc / 100.0, 0.0, 1.0),
                torch.clamp((soc - 15.0) / 85.0, -0.5, 1.0),
                torch.clamp(dsoc_full / torch.clamp(soc, min=1.0), 0.0, 2.5),
                torch.clamp(dsoc_shed / torch.clamp(soc, min=1.0), 0.0, 2.5),
                torch.clamp((soc - 15.0) / torch.clamp(dsoc_full, min=1.0), -1.0, 8.0) / 8.0,
                torch.clamp((MAX_LAPS_TRAIN - lap) / float(MAX_LAPS_TRAIN), 0.0, 1.0),
                cap_kg / (empty_kg + cap_kg),
                torch.clamp(d_s / 600.0, 0.0, 2.0),
                torch.clamp(dh_s / 200.0, -1.5, 1.5),
                torch.clamp(sl_s / 45.0, 0.0, 1.5),
                torch.clamp(wind / 10.0, 0.0, 1.5),
                torch.full((M,), 0.20, device=device),
                torch.full((M,), 0.75, device=device),
                torch.clamp(wind / v_cruise, 0.0, 1.8),
                torch.clamp(gust / torch.clamp(wind, min=2.0), 0.0, 1.5),
                torch.ones(M, device=device),
                torch.zeros(M, device=device),
                torch.clamp((soc - dsoc_cvar99 - 15.0) / 40.0, -1.5, 2.0),
                torch.clamp(last_radar_m / 120.0, 0.0, 2.0),
                last_radar_locked,
                torch.clamp(q_std_obs / 15.0, 0.0, 2.0),
                torch.clamp(eff_headroom / 60.0, -1.0, 1.5),
            ],
            dim=1,
        )
        z = model.forward_actor(obs22)
        cont = (torch.tanh(z[:, 0]) >= 0.0) | (lap < 0.5)
        q_kg = (0.45 + 0.55 * torch.sigmoid(z[:, 1])) * cap_kg
        sm = 0.55 + 0.70 * torch.sigmoid(z[:, 2])
        h_margin = 14.5 + 13.5 * torch.sigmoid(z[:, 3])

        hw_mask = alive & cont & (wind >= 8.0)
        if torch.any(hw_mask):
            h_high_list.append(float(h_margin[hw_mask].mean().item()))
        hq_mask = alive & cont & (q_std_ema >= 4.0)
        if torch.any(hq_mask):
            sm_high_q_list.append(float(sm[hq_mask].mean().item()))

        tau_s, e_wh = vec_predict_lap_t(d_s, dh_s, sl_s, el_s, wind, q_kg, sm, h_margin, empty_kg, cap_kg, v_cruise, p_hover, phi, lap + 1.0, hk1_d, hkr_d, rel_d, bas_hk1, bas_hkr, bas_rel)
        peak_agl = h_margin + 0.25 * torch.abs(dh_s) + 0.35 * torch.clamp(sl_s - 10.0, min=0.0) + valley_extra
        uphill_agl = h_margin + 0.12 * torch.clamp(dh_s, min=0.0) + 0.20 * torch.clamp(sl_s - 10.0, min=0.0) + 0.5 * valley_extra
        if asym_detour > 0.5:
            dt_c = 0.85 * torch.clamp(uphill_agl - climb_cap, min=0.0)
            tau_s = tau_s + dt_c
            e_wh = e_wh + (p_hover * 1.08 * dt_c) * (1000.0 / 3600.0)

        lap_q_std = torch.clamp((0.75 + 0.11 * torch.clamp(sl_s - 6.0, min=0.0) + 0.28 * wind + 0.35 * gust) * q_mult * (q_kg / cap_kg) * (sm ** 1.18), 0.2, 18.0)
        v_eff = wind + 0.65 * gust + 0.45 * sm * v_cruise
        swg = 2.0 + 18.0 * ((v_eff / 13.5) ** 2) * ((0.85 * cap_kg / torch.clamp(q_kg, min=10.0)) ** 0.45) + 3.5 * torch.clamp(sm - 0.85, min=0.0) * (wind / 6.0) + 0.08 * sl_s + 1.15 * torch.clamp(lap_q_std - 2.8, min=0.0)
        soft_rmb = soft_pen * torch.clamp(peak_agl - soft_start, min=0.0) * (1.0 + 0.15 * wind) * (0.06 * tau_s)

        dsoc = vec_soc_drop_t(e_wh, soc, nom_kwh)
        soc_next = torch.clamp(soc - dsoc, min=0.0)
        lap_prof = REV_YUAN_PER_TON * (q_kg / 1000.0) - W_TIME_YUAN_H * (tau_s / 3600.0) - C_ELEC_YUAN_KWH * (e_wh / 1000.0) - soft_rmb

        do_stop = alive & (~cont)
        do_fly = alive & cont
        c_prof = c_prof + torch.where(do_stop, torch.full_like(c_prof, -swap_cost), torch.where(do_fly, lap_prof, torch.zeros_like(c_prof)))
        c_ts = c_ts + torch.where(do_stop, torch.full_like(c_ts, TAU_SWAP_S), torch.where(do_fly, tau_s, torch.zeros_like(c_ts)))

        ok_swg = ok_swg & (~(do_fly & (swg > 28.0)))
        ok_alt = ok_alt & (~(do_fly & (peak_agl > alt_cap)))
        low_hit = do_fly & (soc_next < LOW_SOC_THRESHOLD_PCT)
        ok_soc = ok_soc & (~low_hit)
        c_prof = c_prof - torch.where(low_hit, torch.full_like(c_prof, LOW_SOC_PENALTY_YUAN), torch.zeros_like(c_prof))

        soc = torch.where(do_fly, soc_next, soc)
        lap = torch.where(do_fly, lap + 1.0, lap)
        q_std_ema = torch.where(do_fly, torch.where(q_std_ema <= 0.05, lap_q_std, 0.45 * q_std_ema + 0.55 * lap_q_std), q_std_ema)
        last_radar_m = torch.where(do_fly, torch.clamp(peak_agl, 0.0, 220.0), last_radar_m)
        last_radar_locked = torch.where(do_fly, (peak_agl <= 58.8).float(), last_radar_locked)

        hit_cap = do_fly & (~low_hit) & (lap >= MAX_LAPS_TRAIN)
        c_prof = c_prof - torch.where(hit_cap, torch.full_like(c_prof, swap_cost), torch.zeros_like(c_prof))
        c_ts = c_ts + torch.where(hit_cap, torch.full_like(c_ts, TAU_SWAP_S), torch.zeros_like(c_ts))
        alive = alive & (~do_stop) & (~low_hit) & (~hit_cap)

    pphs = (c_prof / torch.clamp(c_ts / 3600.0, min=0.025)) / s_cap
    pph_sorted, _ = torch.sort(pphs)
    k05 = max(1, int(0.05 * M))
    return {
        "train_norm_pph": round(float(pphs.mean().item()), 2),
        "train_cvar05_pph": round(float(pph_sorted[:k05].mean().item()), 2),
        "train_soc_safe_pct": round(float(ok_soc.float().mean().item() * 100.0), 1),
        "train_swing_safe_pct": round(float(ok_swg.float().mean().item() * 100.0), 1),
        "train_alt_safe_pct": round(float(ok_alt.float().mean().item() * 100.0), 1),
        "high_wind_h_margin_m": round(float(np.mean(h_high_list)) if h_high_list else 14.5, 2),
        "high_qstd_sm": round(float(np.mean(sm_high_q_list)) if sm_high_q_list else 0.90, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", type=str, required=True, choices=list(REGIME_CONFIGS.keys()))
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--n-updates", type=int, default=600)
    ap.add_argument("--n-envs", type=int, default=4096)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== AeroLift v2.3 GPU Trainer | regime={args.regime} | device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}) | n_envs={args.n_envs} | n_updates={args.n_updates} ===", flush=True)

    tr_sites = load_train_sites_only()
    phi = load_t100_phi()
    t0 = time.time()
    results = []
    for seed in SEEDS:
        r = train_seed_gpu(seed, args.regime, args.n_updates, args.n_envs, device, tr_sites, phi)
        results.append(r)

    npz_payload: Dict[str, Any] = {
        "n_members": np.int32(len(results)),
        "seeds": np.array([r["seed"] for r in results], dtype=np.int32),
        "obs_dim": np.int32(OBS_DIM),
        "act_dim": np.int32(ACT_DIM),
        "hidden_dim": np.int32(HIDDEN_DIM),
        "activation": np.array("tanh"),
        "regime": np.array(args.regime),
    }
    seed_logs = []
    for k, r in enumerate(results):
        for pname, arr in r["actor_f32"].items():
            npz_payload[f"m{k}_{pname}"] = arr.astype(np.float32)
        seed_logs.append({
            "seed": r["seed"],
            "total_episodes": r["total_episodes"],
            "wall_s": r["wall_s"],
            "best_score": r["best_score"],
            "final_metrics": r["curve"][-1] if r["curve"] else {},
            "curve": r["curve"],
        })

    ckpt_npz = out_dir / f"aerolift_v23_{args.regime}_ensemble.npz"
    np.savez_compressed(ckpt_npz, **npz_payload)
    size_kb = ckpt_npz.stat().st_size / 1024.0

    log_json = {
        "model": f"AeroLift-Foundation-RL v2.3 ({args.regime})",
        "algorithm": "GPU-Vectorized Mead et al. (ICML 2025) Return-Capping CVaR-95 PPO",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "regime": args.regime,
        "regime_config": REGIME_CONFIGS[args.regime],
        "seeds": SEEDS,
        "n_envs": args.n_envs,
        "n_updates": args.n_updates,
        "obs_dim": OBS_DIM,
        "act_dim": ACT_DIM,
        "hidden_dim": HIDDEN_DIM,
        "train_indices": TRAIN_INDICES,
        "val_indices_excluded": VAL_INDICES,
        "checkpoint_npz": str(ckpt_npz),
        "checkpoint_size_kb": round(size_kb, 2),
        "total_wall_s": round(time.time() - t0, 2),
        "seed_results": seed_logs,
    }
    (out_dir / f"training_log_{args.regime}.json").write_text(json.dumps(log_json, indent=2) + "\n", encoding="utf-8")
    print(f"AEROLIFT_V23_GPU_DONE regime={args.regime} ckpt={ckpt_npz} size={size_kb:.1f}KB wall={log_json['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
