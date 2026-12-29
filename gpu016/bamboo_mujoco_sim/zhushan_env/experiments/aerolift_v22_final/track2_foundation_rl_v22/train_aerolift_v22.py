"""Zero-Leakage 3-Seed Trainer for AeroLift-Foundation-RL v2.2.

Implements Mead et al. (ICML 2025) Return-Capping CVaR-95 Policy Gradient in pure NumPy
across 3 parallel CPU workers (seeds [42, 102, 202], OMP_NUM_THREADS=1, ZERO GPU usage).

Strict Zero-Leakage Protocol:
  - Training mountains ONLY: 16 sites (VAL_INDICES = [2, 7, 12, 17] strictly excluded).
  - Airframe physics anchor ONLY: T100 from v5_results.json + synthetic wide envelope DR
    (0.40x - 2.50x) covering airframe scale, wind 0-10 m/s, gusts 0-3 m/s, dwell 10-60 s,
    weighing error +-15%, battery SoH 75%-100%, CHM error +-3 m, and RTK occlusion.
  - Saves 3-seed pure-NumPy ensemble weights (< 300 KB) to aerolift_v22_final_ensemble.npz.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

SIM_ROOT = Path("/data/bamboo_mujoco_sim")
OUT_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/aerolift_v22_final/track2_foundation_rl_v22")
MANIFEST_PATH = SIM_ROOT / "zhushan_env" / "scenes_20" / "manifest_20sites.json"

for _p in (str(SIM_ROOT), str(SIM_ROOT / "v5_irl"), str(OUT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from aerolift_v22_policy import (
    ACT_DIM_V22,
    C_ELEC_YUAN_KWH,
    C_SWAP_YUAN,
    DEFAULT_EMP_DWELL,
    LOW_SOC_THRESHOLD_PCT,
    OBS_DIM_V22,
    REV_YUAN_PER_TON,
    TAU_SWAP_S,
    W_TIME_YUAN_H,
    load_t100_anchor_phi,
    pack_buckingham_pi_obs18,
    predict_lap_full,
    transfer_phi_from_t100_anchor,
)
from v5_irl import physics_layer as pl
from v5_irl.mujoco_v5.airframes_v5 import V5_ACTION_PROFILES

VAL_INDICES = [2, 7, 12, 17]
TRAIN_INDICES = [i for i in range(20) if i not in VAL_INDICES]
LOW_SOC_PENALTY_YUAN = 1800.0
MAX_LAPS_TRAIN = 10
LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
SEEDS = [42, 102, 202]
HIDDEN_DIM = 96


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def load_train_sites_only() -> List[Dict[str, Any]]:
    raw = json.loads(MANIFEST_PATH.read_text())
    sites = raw if isinstance(raw, list) else raw.get("sites", raw.get("scenes", []))
    tr = [sites[i] for i in TRAIN_INDICES]
    val_ids = {sites[i].get("site_id", sites[i].get("scene_id")) for i in VAL_INDICES}
    for s in tr:
        assert s.get("site_id", s.get("scene_id")) not in val_ids, "LEAKAGE DETECTED!"
    return tr


# ---------------------------------------------------------------------------
# Pure-NumPy 2-Hidden-Layer Tanh MLP + Adam Optimizer
# ---------------------------------------------------------------------------
class NumpyMLP:
    def __init__(self, in_dim: int, h1: int, h2: int, out_dim: int, seed: int = 42, out_scale: float = 0.05) -> None:
        rng = np.random.default_rng(seed)
        self.params: Dict[str, np.ndarray] = {
            "W1": (rng.standard_normal((in_dim, h1)) * math.sqrt(2.0 / (in_dim + h1))).astype(np.float64),
            "b1": np.zeros(h1, dtype=np.float64),
            "W2": (rng.standard_normal((h1, h2)) * math.sqrt(2.0 / (h1 + h2))).astype(np.float64),
            "b2": np.zeros(h2, dtype=np.float64),
            "W3": (rng.standard_normal((h2, out_dim)) * out_scale).astype(np.float64),
            "b3": np.zeros(out_dim, dtype=np.float64),
        }

    def forward(self, x: np.ndarray, return_cache: bool = False) -> Any:
        x64 = np.asarray(x, dtype=np.float64)
        z1 = x64 @ self.params["W1"] + self.params["b1"]
        a1 = np.tanh(z1)
        z2 = a1 @ self.params["W2"] + self.params["b2"]
        a2 = np.tanh(z2)
        out = a2 @ self.params["W3"] + self.params["b3"]
        if return_cache:
            return out, (x64, a1, a2)
        return out

    def backward(self, dout: np.ndarray, cache: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> Dict[str, np.ndarray]:
        x64, a1, a2 = cache
        dW3 = a2.T @ dout
        db3 = np.sum(dout, axis=0)
        da2 = dout @ self.params["W3"].T
        dz2 = da2 * (1.0 - a2 * a2)
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        da1 = dz2 @ self.params["W2"].T
        dz1 = da1 * (1.0 - a1 * a1)
        dW1 = x64.T @ dz1
        db1 = np.sum(dz1, axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}

    def load_state_dict(self, sd: Dict[str, np.ndarray]) -> None:
        for k in self.params:
            self.params[k] = np.asarray(sd[k], dtype=np.float64).copy()


class NumpyAdam:
    def __init__(self, params: Dict[str, np.ndarray], lr: float = 4e-4, weight_decay: float = 0.0) -> None:
        self.params = params
        self.lr = float(lr)
        self.wd = float(weight_decay)
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads: Dict[str, np.ndarray], max_norm: float = 0.5) -> None:
        self.t += 1
        sq = sum(float(np.sum(g * g)) for g in grads.values())
        norm = math.sqrt(max(sq, 1e-18))
        scale = min(1.0, max_norm / norm) if max_norm > 0 else 1.0
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** self.t
        bc2 = 1.0 - b2 ** self.t
        for k, g_raw in grads.items():
            g = g_raw * scale
            if self.wd > 0.0 and k.endswith(("W1", "W2", "W3")):
                g = g + self.wd * self.params[k]
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            self.params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)


class NumpyPPOAgentV22:
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 96, seed: int = 42) -> None:
        self.actor = NumpyMLP(obs_dim, hidden, hidden, act_dim, seed=seed, out_scale=0.04)
        self.critic = NumpyMLP(obs_dim, hidden, hidden, 1, seed=seed + 1000, out_scale=0.10)
        self.log_std = np.full(act_dim, -0.35, dtype=np.float64)

    def all_params(self) -> Dict[str, np.ndarray]:
        out = {f"a_{k}": v for k, v in self.actor.params.items()}
        out.update({f"c_{k}": v for k, v in self.critic.params.items()})
        out["log_std"] = self.log_std
        return out

    def predict(self, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mean = self.actor.forward(obs)
        std = np.exp(np.clip(self.log_std, -2.5, 0.4))
        val = self.critic.forward(obs).squeeze(-1)
        return mean, std, val

    def actor_state_dict_f32(self) -> Dict[str, np.ndarray]:
        return {k: v.astype(np.float32).copy() for k, v in self.actor.params.items()}


# ---------------------------------------------------------------------------
# Vectorized Buckingham-Pi Physics & Nonlinear LiPo SOC Model
# ---------------------------------------------------------------------------
def vec_soc_drop(wh: np.ndarray, soc_start: np.ndarray, nominal_kwh: np.ndarray) -> np.ndarray:
    wh_f = np.maximum(0.0, wh)
    scale = nominal_kwh / 2.1525
    wh_hi = 20.4 * scale
    wh_lo = 18.0 * scale
    knee = 55.0
    above = soc_start > knee
    max_hi_wh = np.where(above, (soc_start - knee) * wh_hi, 0.0)
    hi_only = above & (wh_f <= max_hi_wh)
    drop_hi = wh_f / np.maximum(wh_hi, 1e-6)
    drop_cross = (soc_start - knee) + (wh_f - max_hi_wh) / np.maximum(wh_lo, 1e-6)
    drop_lo = wh_f / np.maximum(wh_lo, 1e-6)
    return np.where(above, np.where(hi_only, drop_hi, drop_cross), drop_lo)


def vec_predict_lap_v22(
    d_m: np.ndarray,
    dh_m: np.ndarray,
    slope_deg: np.ndarray,
    elev_m: np.ndarray,
    wind_ms: np.ndarray,
    q_kg: np.ndarray,
    sm: np.ndarray,
    h_margin_m: np.ndarray,
    empty_kg: np.ndarray,
    cap_kg: np.ndarray,
    v_cruise: np.ndarray,
    p_hover: np.ndarray,
    phi_t100: Dict[str, Any],
    lap_next: np.ndarray,
    hk1: np.ndarray,
    hkr: np.ndarray,
    rel: np.ndarray,
    bas_hk1: float,
    bas_hkr: float,
    bas_rel: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized lap duration (s) and energy (Wh) matching pl.predict_lap_physics identically."""
    t100_v = float(phi_t100["v_cruise"])
    c_d = float(phi_t100["c_d"]) * (t100_v / np.maximum(v_cruise, 2.0))
    d3d = np.hypot(d_m, dh_m)
    ex_dhp = np.maximum(dh_m - 0.25 * d_m, 0.0)
    ex_dhn = np.maximum(-dh_m - 0.25 * d_m, 0.0)

    tau_base = np.maximum(
        float(phi_t100["tau_0"])
        + c_d * (d3d / 300.0)
        + float(phi_t100["c_dhp"]) * (ex_dhp / 100.0)
        + float(phi_t100["c_dhn"]) * (ex_dhn / 100.0)
        + float(phi_t100["c_wind"]) * (wind_ms / 2.0)
        + float(phi_t100["c_q"]) * ((q_kg - 70.0) / 30.0)
        + float(phi_t100["c_slope"]) * (slope_deg / 30.0)
        + float(phi_t100["c_elev"]) * ((elev_m - 600.0) / 500.0),
        20.0,
    )

    q_typ = 0.78 * cap_kg
    m15_within = ((empty_kg + q_kg) / np.maximum(empty_kg + q_typ, 1.0)) ** 1.5
    m15_global = ((empty_kg + q_kg) / 124.9) ** 1.5
    p_ph = (p_hover / 10.6) * m15_within
    power_ratio = (p_ph ** 0.85) * (m15_global ** 0.15)

    dhp_g = np.maximum(dh_m, 0.0)
    dhn_g = np.maximum(-dh_m, 0.0)
    e_route = (
        float(phi_t100["e_0"])
        + float(phi_t100["e_d"]) * (d3d / 300.0)
        + float(phi_t100["e_dhp"]) * (dhp_g / 100.0)
        + float(phi_t100["e_dhn"]) * (dhn_g / 100.0)
        + float(phi_t100["e_wind"]) * (wind_ms / 2.0)
        + float(phi_t100["e_slope"]) * (slope_deg / 30.0)
        + float(phi_t100["e_elev"]) * ((elev_m - 600.0) / 500.0)
    )
    e_base = np.maximum(float(phi_t100["e_scale_mult"]) * power_ratio * e_route, 20.0)

    # Speed multipliers
    sm_c = np.maximum(sm, 0.35)
    f_raw = (2.0 * d_m / np.maximum(v_cruise, 1.0)) / np.maximum(tau_base, 20.0)
    f_ct = np.clip(0.7732 * f_raw, 0.05, 0.85)
    f_ce = np.clip(1.0945 * f_raw, 0.05, 0.85)
    tau_m = np.maximum((1.0656 + 0.3817 * (f_raw - 0.50)) * ((1.0 - f_ct) + f_ct / sm_c), 0.5)

    w_empty = 0.6518
    r_mass_ref = (1.0 - w_empty) + w_empty * (empty_kg / np.maximum(empty_kg + q_typ, 1.0)) ** 1.5
    r_mass = ((1.0 - w_empty) + w_empty * (empty_kg / np.maximum(empty_kg + q_kg, 1.0)) ** 1.5) / np.maximum(r_mass_ref, 1e-6)
    k_drag = 0.065
    ce_fac = (1.0 - k_drag) / sm_c + k_drag * (sm_c ** 2)
    e_m = np.maximum((1.0699 + 0.3103 * (f_raw - 0.50)) * r_mass * ((1.0 - f_ce) + f_ce * ce_fac), 0.5)

    tau_s = tau_base * tau_m
    e_wh = e_base * e_m

    # Dwell shift
    act_hk = np.where(lap_next <= 1.0, hk1, hkr)
    bas_hk = np.where(lap_next <= 1.0, bas_hk1, bas_hkr)
    d_hk = act_hk - bas_hk
    d_rl = rel - bas_rel
    rm_dw = ((empty_kg / 54.9) / np.maximum((empty_kg + q_typ) / (54.9 + 72.85), 1e-3)) ** 1.5
    p_hk = np.maximum(2.5, 6.00 * (p_hover / 10.6) * rm_dw)
    p_rl = 1.20 * p_hk
    tau_s = np.maximum(20.0, tau_s + d_hk + d_rl)
    e_wh = np.maximum(20.0, e_wh + (p_hk * d_hk + p_rl * d_rl) * (1000.0 / 3600.0))

    # Extra clearance altitude overhead
    dh_extra = np.maximum(0.0, h_margin_m - 14.5)
    dt_climb = 2.0 * dh_extra / 4.0
    tau_s = tau_s + dt_climb
    e_wh = e_wh + (p_hover * 1.05 * dt_climb) * (1000.0 / 3600.0)
    return tau_s, e_wh


def ppo_cvar_update(
    agent: NumpyPPOAgentV22,
    opt: NumpyAdam,
    bo: np.ndarray,
    bz: np.ndarray,
    blp: np.ndarray,
    badv: np.ndarray,
    bret_cap: np.ndarray,
    bweight: np.ndarray,
    ent_coef: float,
    rng: np.random.Generator,
    epochs: int = 4,
    batch_size: int = 512,
    clip_eps: float = 0.20,
) -> None:
    """PPO update with Mead et al. (ICML 2025) Return-Capped Critic Target & Tail-Weighted Surrogate."""
    n = len(bo)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i0 in range(0, n, batch_size):
            mb = perm[i0:i0 + batch_size]
            x = bo[mb]
            z = bz[mb]
            old_lp = blp[mb]
            adv = badv[mb]
            ret = bret_cap[mb]
            w = bweight[mb]
            B = float(len(mb))

            mean, a_cache = agent.actor.forward(x, return_cache=True)
            val_raw, c_cache = agent.critic.forward(x, return_cache=True)
            val = val_raw.squeeze(-1)

            ls = np.clip(agent.log_std, -2.5, 0.4)
            std = np.exp(ls)
            var = std * std
            diff = z - mean

            new_lp = np.sum(-0.5 * (diff * diff) / var - ls - LOG_SQRT_2PI, axis=-1)
            ratio = np.exp(np.clip(new_lp - old_lp, -10.0, 10.0))

            s1 = ratio * adv
            s2 = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            use_unclipped = (s1 <= s2) | ((ratio >= 1.0 - clip_eps) & (ratio <= 1.0 + clip_eps))
            dloss_dnlp = np.where(use_unclipped, -(w * ratio * adv) / B, 0.0)

            dloss_dmean = (dloss_dnlp[:, None]) * (diff / var[None, :])
            dloss_dls = np.sum((dloss_dnlp[:, None]) * ((diff * diff) / var[None, :] - 1.0), axis=0) - ent_coef

            dloss_dval = (w * (val - ret) / B)[:, None]

            ga = agent.actor.backward(dloss_dmean, a_cache)
            gc = agent.critic.backward(dloss_dval, c_cache)
            grads = {f"a_{k}": v for k, v in ga.items()}
            grads.update({f"c_{k}": v for k, v in gc.items()})
            grads["log_std"] = dloss_dls

            opt.step(grads, max_norm=0.5)
            agent.log_std[:] = np.clip(agent.log_std, -2.5, 0.4)


def train_single_seed(args: Tuple[int, int]) -> Dict[str, Any]:
    """Train one seed of AeroLift-Foundation-RL v2.2 with Return-Capping CVaR-95 PG."""
    seed, n_updates = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    t0 = time.time()
    rng = np.random.default_rng(seed)

    tr_sites = load_train_sites_only()
    phi_t100 = load_t100_anchor_phi()
    v5_t100_ap = V5_ACTION_PROFILES["T100"]
    bas_hk1 = float(v5_t100_ap["hook_first_s"])
    bas_hkr = float(v5_t100_ap["hook_repeat_s"])
    bas_rel = float(v5_t100_ap["release_s"])

    sd = np.array([float(s["d_m"]) for s in tr_sites], dtype=np.float64)
    sdh = np.array([float(s["dh_m"]) for s in tr_sites], dtype=np.float64)
    ssl = np.array([float(s["slope_far_deg"]) for s in tr_sites], dtype=np.float64)
    sel = np.array([float(s["elev_base_m"]) for s in tr_sites], dtype=np.float64)

    n_envs = 256
    rsteps = 16
    agent = NumpyPPOAgentV22(OBS_DIM_V22, ACT_DIM_V22, hidden=HIDDEN_DIM, seed=seed)
    opt = NumpyAdam(agent.all_params(), lr=4.0e-4)

    # Vectorized DR state
    s_idx = np.zeros(n_envs, dtype=np.int64)
    wind = np.zeros(n_envs, dtype=np.float64)
    gust = np.zeros(n_envs, dtype=np.float64)
    soc = np.zeros(n_envs, dtype=np.float64)
    lap = np.zeros(n_envs, dtype=np.float64)
    c_prof = np.zeros(n_envs, dtype=np.float64)
    c_ts = np.zeros(n_envs, dtype=np.float64)

    empty_kg = np.zeros(n_envs, dtype=np.float64)
    cap_kg = np.zeros(n_envs, dtype=np.float64)
    nom_kwh = np.zeros(n_envs, dtype=np.float64)
    soh_true = np.ones(n_envs, dtype=np.float64)
    v_cruise = np.zeros(n_envs, dtype=np.float64)
    p_hover = np.zeros(n_envs, dtype=np.float64)
    e_bias_true = np.ones(n_envs, dtype=np.float64)
    mass_err_true = np.ones(n_envs, dtype=np.float64)
    chm_err = np.zeros(n_envs, dtype=np.float64)

    hk1 = np.zeros(n_envs, dtype=np.float64)
    hkr = np.zeros(n_envs, dtype=np.float64)
    rel = np.zeros(n_envs, dtype=np.float64)
    occ = np.zeros(n_envs, dtype=np.float64)
    rc_db = np.zeros(n_envs, dtype=np.float64)
    rtk_norm = np.ones(n_envs, dtype=np.float64)

    # Online RAPTOR/Neural-Fly EMA estimates per env
    alpha_ema = np.ones(n_envs, dtype=np.float64)
    inv_soh_ema = np.ones(n_envs, dtype=np.float64)
    dwell_ema = np.zeros(n_envs, dtype=np.float64)

    t100_v = float(phi_t100["v_cruise"])
    t100_mref = 64.9 + 0.78 * 83.4
    soc_rth_floor = 15.0

    def _reset_envs(di: np.ndarray) -> None:
        m = len(di)
        s_idx[di] = rng.integers(0, len(tr_sites), size=m)

        # Wind 0-10 m/s (balanced calm + high-wind stress coverage)
        high_w = rng.random(m) < 0.55
        wind[di] = np.where(high_w, rng.uniform(4.5, 10.0, size=m), rng.uniform(0.0, 4.5, size=m))
        gust[di] = np.minimum(rng.uniform(0.0, 3.0, size=m), 0.35 * wind[di] + 0.5)

        soc[di] = rng.uniform(93.0, 99.5, size=m)
        lap[di] = 0.0
        c_prof[di] = 0.0
        c_ts[di] = 0.0

        # Wide synthetic airframe envelope DR: 0.40x - 2.50x around T100 anchor
        s_cap = np.exp(rng.uniform(math.log(0.40), math.log(2.50), size=m))
        cap_kg[di] = 83.4 * s_cap
        empty_kg[di] = cap_kg[di] * rng.uniform(0.50, 0.88, size=m)
        nom_kwh[di] = 2.1525 * s_cap * rng.uniform(0.70, 1.40, size=m)
        soh_true[di] = rng.uniform(0.75, 1.00, size=m)
        v_cruise[di] = t100_v * (s_cap ** 0.12) * rng.uniform(0.80, 1.16, size=m)
        m_tot = empty_kg[di] + 0.78 * cap_kg[di]
        p_hover[di] = 12.4 * ((m_tot / t100_mref) ** 1.5) * rng.uniform(0.84, 1.16, size=m)

        e_bias_true[di] = rng.uniform(0.94, 1.10, size=m)
        mass_err_true[di] = rng.uniform(0.85, 1.15, size=m)
        chm_err[di] = rng.uniform(-3.0, 3.0, size=m)

        # Ground-crew dwell 10-60 s
        slow_crew = rng.random(m) < 0.45
        dw_h = np.where(slow_crew, rng.uniform(22.0, 60.0, size=m), rng.uniform(10.0, 22.0, size=m))
        hk1[di] = dw_h * rng.uniform(0.90, 1.05, size=m)
        hkr[di] = dw_h
        rel[di] = rng.uniform(3.0, 5.5, size=m)

        occ[di] = rng.uniform(0.05, 0.70, size=m)
        rc_db[di] = rng.uniform(-5.0, 30.0, size=m)
        r_u = rng.random(m)
        rtk_norm[di] = np.where(r_u < 0.55, 1.0, np.where(r_u < 0.80, 0.5, 0.0))

        alpha_ema[di] = 1.0
        inv_soh_ema[di] = 1.0
        dwell_ema[di] = 0.0

    _reset_envs(np.arange(n_envs))

    def _pack_obs18() -> np.ndarray:
        si = s_idx
        sm_ref = np.maximum(0.58, 1.18 - 0.065 * np.maximum(0.0, wind - 4.0))
        hm_ref = np.clip(14.5 + 1.15 * np.maximum(0.0, wind - 4.0), 14.5, 28.0)
        ones = np.ones(n_envs, dtype=np.float64)
        _, e_full = vec_predict_lap_v22(
            sd[si], sdh[si], ssl[si], sel[si], wind, 0.98 * cap_kg, sm_ref, hm_ref,
            empty_kg, cap_kg, v_cruise, p_hover, phi_t100, lap + 1.0,
            ones * DEFAULT_EMP_DWELL["hook_first_s"],
            ones * DEFAULT_EMP_DWELL["hook_repeat_s"],
            ones * DEFAULT_EMP_DWELL["release_s"],
            bas_hk1, bas_hkr, bas_rel,
        )
        _, e_shed = vec_predict_lap_v22(
            sd[si], sdh[si], ssl[si], sel[si], wind, 0.50 * cap_kg, sm_ref, hm_ref,
            empty_kg, cap_kg, v_cruise, p_hover, phi_t100, lap + 1.0,
            ones * DEFAULT_EMP_DWELL["hook_first_s"],
            ones * DEFAULT_EMP_DWELL["hook_repeat_s"],
            ones * DEFAULT_EMP_DWELL["release_s"],
            bas_hk1, bas_hkr, bas_rel,
        )
        q_typ = 0.78 * cap_kg
        rm_dw = ((empty_kg / 54.9) / ((empty_kg + q_typ) / (54.9 + 72.85))) ** 1.5
        p_hk = np.maximum(2.5, 6.00 * (p_hover / 10.6) * rm_dw)
        e_dw = p_hk * np.maximum(0.0, dwell_ema) * (1000.0 / 3600.0)

        eff_kwh = nom_kwh / np.maximum(inv_soh_ema, 0.85)
        e_full_ad = e_full * alpha_ema + e_dw
        e_shed_ad = e_shed * alpha_ema + e_dw
        dsoc_full = vec_soc_drop(e_full_ad, soc, eff_kwh)
        dsoc_shed = vec_soc_drop(e_shed_ad, soc, eff_kwh)

        tail_dw_s = np.where(lap < 0.5, 14.0, 9.0)
        e_dw_tail = p_hk * tail_dw_s * (1000.0 / 3600.0)
        cvar_mult = np.where(
            lap < 0.5,
            1.12 + 0.014 * wind + 0.025 * gust,
            1.055 + 0.010 * wind + 0.020 * gust,
        )
        dsoc_cvar99 = vec_soc_drop(e_full_ad * cvar_mult + e_dw_tail, soc, eff_kwh)

        return np.stack([
            np.clip(soc / 100.0, 0.0, 1.0),
            np.clip((soc - soc_rth_floor) / (100.0 - soc_rth_floor), -0.5, 1.0),
            np.clip(dsoc_full / np.maximum(soc, 1.0), 0.0, 2.5),
            np.clip(dsoc_shed / np.maximum(soc, 1.0), 0.0, 2.5),
            np.clip((soc - soc_rth_floor) / np.maximum(dsoc_full, 1.0), -1.0, 8.0) / 8.0,
            np.clip((MAX_LAPS_TRAIN - lap) / float(MAX_LAPS_TRAIN), 0.0, 1.0),
            cap_kg / np.maximum(empty_kg + cap_kg, 1.0),
            np.clip(sd[si] / 600.0, 0.0, 2.0),
            np.clip(sdh[si] / 200.0, -1.5, 1.5),
            np.clip(ssl[si] / 45.0, 0.0, 1.5),
            np.clip(wind / 10.0, 0.0, 1.5),
            np.clip(occ, 0.0, 1.0),
            np.clip((rc_db + 10.0) / 40.0, 0.0, 1.0),
            # 5 v2.2 real-flight features
            np.clip(wind / np.maximum(v_cruise, 2.0), 0.0, 1.8),
            np.clip(gust / np.maximum(wind, 2.0), 0.0, 1.5),
            np.clip(alpha_ema * inv_soh_ema, 0.70, 1.85),
            np.clip(dwell_ema / 45.0, -0.5, 2.0),
            np.clip((soc - dsoc_cvar99 - soc_rth_floor) / 40.0, -1.5, 2.0),
        ], axis=1).astype(np.float64)

    obs = _pack_obs18()
    swap_cost = C_SWAP_YUAN + W_TIME_YUAN_H * (TAU_SWAP_S / 3600.0)
    total_eps = 0
    best_score = -1e9
    best_actor_f32: Dict[str, np.ndarray] = agent.actor_state_dict_f32()
    curve: List[Dict[str, Any]] = []

    for upd in range(1, n_updates + 1):
        opt.lr = 4.0e-4 * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * upd / n_updates)))
        ent_coef = 0.016 * (1.0 - 0.82 * upd / n_updates)

        obs_b = np.zeros((rsteps, n_envs, OBS_DIM_V22), dtype=np.float64)
        z_b = np.zeros((rsteps, n_envs, ACT_DIM_V22), dtype=np.float64)
        lp_b = np.zeros((rsteps, n_envs), dtype=np.float64)
        r_b = np.zeros((rsteps, n_envs), dtype=np.float64)
        d_b = np.zeros((rsteps, n_envs), dtype=np.float64)
        v_b = np.zeros((rsteps, n_envs), dtype=np.float64)

        for t in range(rsteps):
            mean, std, val = agent.predict(obs)
            eps = rng.standard_normal(mean.shape)
            z = mean + std[None, :] * eps
            ls = np.clip(agent.log_std, -2.5, 0.4)
            lp = np.sum(-0.5 * (eps * eps) - ls[None, :] - LOG_SQRT_2PI, axis=-1)

            obs_b[t] = obs
            z_b[t] = z
            lp_b[t] = lp
            v_b[t] = val

            cont = (np.tanh(z[:, 0]) >= 0.0) | (lap < 0.5)
            pay_r = 0.45 + 0.55 * _sigmoid(z[:, 1])
            sm = 0.55 + 0.70 * _sigmoid(z[:, 2])
            h_margin = 14.5 + 13.5 * _sigmoid(z[:, 3])
            q_cmd = pay_r * cap_kg

            rew = np.zeros(n_envs, dtype=np.float64)
            done = np.zeros(n_envs, dtype=bool)

            sw = ~cont
            if sw.any():
                sn = np.maximum(cap_kg[sw] / 83.4, 0.4)
                rew[sw] = -swap_cost / sn
                c_prof[sw] -= swap_cost
                c_ts[sw] += TAU_SWAP_S
                done[sw] = True
                pph = c_prof[sw] / np.maximum(c_ts[sw] / 3600.0, 0.025)
                rew[sw] += 0.14 * (pph / sn)

            go = ~sw
            if go.any():
                ii = np.where(go)[0]
                si = s_idx[ii]
                ones_g = np.ones(len(ii), dtype=np.float64)

                # Raw nominal prediction (what the policy expects before seeing actual lap)
                t_pred_raw, e_pred_raw = vec_predict_lap_v22(
                    sd[si], sdh[si], ssl[si], sel[si], wind[ii], q_cmd[ii], sm[ii], h_margin[ii],
                    empty_kg[ii], cap_kg[ii], v_cruise[ii], p_hover[ii], phi_t100, lap[ii] + 1.0,
                    ones_g * DEFAULT_EMP_DWELL["hook_first_s"],
                    ones_g * DEFAULT_EMP_DWELL["hook_repeat_s"],
                    ones_g * DEFAULT_EMP_DWELL["release_s"],
                    bas_hk1, bas_hkr, bas_rel,
                )

                # True physical lap under +-15% weighing error, slow crew, wind/gust, SoH
                q_true = np.clip(q_cmd[ii] * mass_err_true[ii], 10.0, 1.15 * cap_kg[ii])
                t_true, e_true_base = vec_predict_lap_v22(
                    sd[si], sdh[si], ssl[si], sel[si], wind[ii] + 0.35 * gust[ii], q_true, sm[ii], h_margin[ii],
                    empty_kg[ii], cap_kg[ii], v_cruise[ii], p_hover[ii], phi_t100, lap[ii] + 1.0,
                    hk1[ii], hkr[ii], rel[ii], bas_hk1, bas_hkr, bas_rel,
                )
                e_true = e_true_base * e_bias_true[ii]
                dsoc_true = vec_soc_drop(e_true, soc[ii], nom_kwh[ii] * soh_true[ii])

                # Update online RAPTOR/Neural-Fly dual-channel estimates after completing lap
                ratio_e = np.clip(e_true / np.maximum(e_pred_raw, 20.0), 0.72, 1.75)
                pred_dsoc_np = vec_soc_drop(e_true, soc[ii], nom_kwh[ii])
                inv_soh_obs = np.clip(dsoc_true / np.maximum(pred_dsoc_np, 0.5), 0.85, 1.60)
                dt_obs = np.clip(t_true - t_pred_raw, -20.0, 95.0)
                first_lp = lap[ii] < 0.5
                alpha_ema[ii] = np.where(first_lp, ratio_e, 0.50 * alpha_ema[ii] + 0.50 * ratio_e)
                inv_soh_ema[ii] = np.where(first_lp, inv_soh_obs, 0.50 * inv_soh_ema[ii] + 0.50 * inv_soh_obs)
                dwell_ema[ii] = np.where(first_lp, dt_obs, 0.50 * dwell_ema[ii] + 0.50 * dt_obs)

                soc[ii] = np.maximum(0.0, soc[ii] - dsoc_true)
                lap[ii] += 1.0
                c_ts[ii] += t_true

                lprof = (
                    REV_YUAN_PER_TON * (q_true / 1000.0)
                    - W_TIME_YUAN_H * (t_true / 3600.0)
                    - C_ELEC_YUAN_KWH * (e_true / 1000.0)
                )
                sn = np.maximum(cap_kg[ii] / 83.4, 0.4)
                rew[ii] = lprof / sn
                c_prof[ii] += lprof

                # Tail Risk 1: Low-SOC RTH & forced-land penalty
                soft_soc_pen = np.where(
                    (soc[ii] < soc_rth_floor) & (soc[ii] >= LOW_SOC_THRESHOLD_PCT),
                    3.5 * (soc_rth_floor - soc[ii]),
                    0.0,
                )
                rew[ii] -= soft_soc_pen

                viol_soc = soc[ii] < LOW_SOC_THRESHOLD_PCT
                if viol_soc.any():
                    vi = ii[viol_soc]
                    rew[vi] -= LOW_SOC_PENALTY_YUAN
                    c_prof[vi] -= LOW_SOC_PENALTY_YUAN
                    done[vi] = True

                # Tail Risk 2: Physics-calibrated swing risk (calibrated to 500 Hz MuJoCo v2.2)
                v_eff = wind[ii] + 0.65 * gust[ii] + 0.45 * sm[ii] * v_cruise[ii]
                inertia_fac = (0.85 * cap_kg[ii] / np.maximum(q_true, 10.0)) ** 0.45
                theta_pred = (
                    2.0
                    + 18.0 * ((v_eff / 13.5) ** 2) * inertia_fac
                    + 3.5 * np.maximum(0.0, sm[ii] - 0.85) * (wind[ii] / 6.0)
                    + 0.08 * ssl[si]
                    + 2.5 * (1.0 - rtk_norm[ii]) * np.maximum(0.0, sm[ii] - 0.85)
                )
                swing_pen = 3.0 * np.maximum(0.0, theta_pred - 20.5) + np.where(theta_pred > 28.0, 220.0, 0.0)
                rew[ii] -= swing_pen

                # Tail Risk 3: CHM canopy clearance risk (with +-3 m CHM error & RTK uncertainty)
                # Penalize insufficient clearance heavily, and gently discourage wasteful excess altitude in calm wind
                h_req = (
                    14.5
                    + 1.15 * np.maximum(0.0, wind[ii] - 4.0)
                    + 2.5 * (1.0 - rtk_norm[ii])
                    + np.maximum(0.0, chm_err[ii])
                    + np.where((ssl[si] > 28.0) | (occ[ii] > 0.30), 1.5, 0.0)
                )
                h_def = np.maximum(0.0, h_req - h_margin[ii])
                h_excess = np.maximum(0.0, h_margin[ii] - (h_req + 1.5))
                canopy_pen = 10.0 * h_def + np.where(h_def > 2.0, 180.0, 0.0) + 1.4 * h_excess
                rew[ii] -= canopy_pen

                cap_hit = (~viol_soc) & (lap[ii] >= MAX_LAPS_TRAIN)
                if cap_hit.any():
                    ci = ii[cap_hit]
                    sn_c = np.maximum(cap_kg[ci] / 83.4, 0.4)
                    rew[ci] -= swap_cost / sn_c
                    c_prof[ci] -= swap_cost
                    c_ts[ci] += TAU_SWAP_S
                    done[ci] = True
                    rew[ci] += 0.14 * ((c_prof[ci] / np.maximum(c_ts[ci] / 3600.0, 0.025)) / sn_c)

            r_b[t] = rew
            d_b[t] = done.astype(np.float64)

            di = np.where(done)[0]
            if len(di):
                total_eps += len(di)
                _reset_envs(di)
            obs = _pack_obs18()

        # GAE returns
        _, _, lv_np = agent.predict(obs)
        adv_b = np.zeros_like(r_b)
        lg = np.zeros(n_envs, dtype=np.float64)
        for t in reversed(range(rsteps)):
            nt = 1.0 - d_b[t]
            nv = lv_np if t == rsteps - 1 else v_b[t + 1]
            delta = r_b[t] + 0.99 * nv * nt - v_b[t]
            lg = delta + 0.99 * 0.95 * nt * lg
            adv_b[t] = lg
        ret_b = adv_b + v_b

        bo = obs_b.reshape(-1, OBS_DIM_V22)
        bz = z_b.reshape(-1, ACT_DIM_V22)
        blp = lp_b.reshape(-1)
        bret = ret_b.reshape(-1)
        badv_raw = adv_b.reshape(-1)
        bv = v_b.reshape(-1)

        # Mead et al. (ICML 2025) Return-Capping CVaR-95 Policy Gradient:
        # Cap positive returns at adaptive 75th-percentile threshold without discarding rollouts
        pos_ret = bret[bret > 0.0]
        eta_75 = float(np.percentile(pos_ret, 75.0)) if len(pos_ret) > 16 else float(np.percentile(bret, 75.0))
        bret_cap = np.minimum(bret, eta_75)

        pos_adv = badv_raw[badv_raw > 0.0]
        adv_cap_th = float(np.percentile(pos_adv, 75.0)) if len(pos_adv) > 16 else float(np.percentile(badv_raw, 75.0))
        badv_cvar = 0.65 * (bret_cap - bv) + 0.35 * np.minimum(badv_raw, adv_cap_th)
        badv_norm = (badv_cvar - badv_cvar.mean()) / (badv_cvar.std() + 1e-8)

        # Emphasize bottom 5% CVaR-95 tail while retaining 100% of rollout samples
        q05 = float(np.percentile(bret, 5.0))
        bweight = np.where(bret <= q05, 1.50, 1.00)

        ppo_cvar_update(
            agent, opt, bo, bz, blp, badv_norm, bret_cap, bweight,
            ent_coef, rng, epochs=4, batch_size=512,
        )

        # Periodic in-distribution synthetic validation (strictly on 16 train sites, ZERO val leakage)
        if upd in (1, 120, 250, 380, n_updates):
            pphs, safes, swg_safes, h_highs = [], [], [], []
            for sc_s in (0.60, 1.00, 1.80):
                c_s = 83.4 * sc_s
                e_s = 64.9 * sc_s
                k_s = 2.1525 * sc_s
                v_s = t100_v * (sc_s ** 0.12)
                p_s = 12.4 * (sc_s ** 1.5)
                sp = {
                    "empty_kg": e_s, "cap_kg": c_s, "nominal_kwh": k_s,
                    "v_cruise": v_s, "v_up": 4.0, "v_dn": 4.0, "p_hover_kw": p_s,
                }
                phi_s = transfer_phi_from_t100_anchor(phi_t100, sp, "SYNTH")
                for w_eval in (3.5, 8.5):
                    g_eval = 0.25 * w_eval
                    for si_i in range(len(tr_sites)):
                        sc_v = 99.0
                        lp_v = 0
                        cp = 0.0
                        ct = 0.0
                        ok_soc = True
                        ok_swg = True
                        while lp_v < MAX_LAPS_TRAIN:
                            o18, _ = pack_buckingham_pi_obs18(
                                sc_v, lp_v, MAX_LAPS_TRAIN, sd[si_i], sdh[si_i], ssl[si_i], sel[si_i],
                                w_eval, g_eval, sp, phi_s, soc_rth_floor_pct=soc_rth_floor,
                            )
                            m, _, _ = agent.predict(o18[None, :])
                            zn = m[0]
                            go_f = (math.tanh(float(zn[0])) >= 0.0) or (lp_v == 0)
                            if not go_f:
                                cp -= swap_cost
                                ct += TAU_SWAP_S
                                break
                            pr = 0.45 + 0.55 * float(_sigmoid(zn[1]))
                            sm_v = 0.55 + 0.70 * float(_sigmoid(zn[2]))
                            hm_v = 14.5 + 13.5 * float(_sigmoid(zn[3]))
                            if w_eval > 7.0:
                                h_highs.append(hm_v)
                            q = pr * c_s
                            ts_v, ew_v = predict_lap_full(
                                sd[si_i], sdh[si_i], ssl[si_i], sel[si_i], w_eval, q, sm_v,
                                phi_s, lp_v + 1, h_margin_m=hm_v,
                            )
                            ds = float(pl.soc_drop(ew_v, sc_v, nominal_kwh=k_s))
                            sc_v = max(0.0, sc_v - ds)
                            lp_v += 1
                            ct += ts_v
                            cp += (
                                REV_YUAN_PER_TON * (q / 1000.0)
                                - W_TIME_YUAN_H * (ts_v / 3600.0)
                                - C_ELEC_YUAN_KWH * (ew_v / 1000.0)
                            )
                            v_eff = w_eval + 0.65 * g_eval + 0.45 * sm_v * v_s
                            th_p = 2.0 + 18.0 * ((v_eff / 13.5) ** 2) * ((0.85 * c_s / max(q, 10.0)) ** 0.45) + 0.08 * ssl[si_i]
                            if th_p > 28.0:
                                ok_swg = False
                            if sc_v < LOW_SOC_THRESHOLD_PCT:
                                cp -= LOW_SOC_PENALTY_YUAN
                                ok_soc = False
                                break
                            if lp_v >= MAX_LAPS_TRAIN:
                                cp -= swap_cost
                                ct += TAU_SWAP_S
                        pphs.append((cp / max(ct / 3600.0, 0.025)) / sc_s)
                        safes.append(100.0 if ok_soc else 0.0)
                        swg_safes.append(100.0 if ok_swg else 0.0)
            mp = float(np.mean(pphs))
            ms = float(np.mean(safes))
            msw = float(np.mean(swg_safes))
            mh = float(np.mean(h_highs)) if h_highs else 14.5
            cvar05_pph = float(np.mean(np.sort(pphs)[: max(1, int(0.05 * len(pphs)))]))
            score = 0.65 * mp + 0.35 * cvar05_pph - 8.0 * max(0.0, 100.0 - ms) - 5.0 * max(0.0, 100.0 - msw)
            if score > best_score:
                best_score = score
                best_actor_f32 = agent.actor_state_dict_f32()
            curve.append({
                "upd": upd,
                "eps": total_eps,
                "train_norm_pph": round(mp, 2),
                "train_cvar05_pph": round(cvar05_pph, 2),
                "train_soc_safe_pct": round(ms, 1),
                "train_swing_safe_pct": round(msw, 1),
                "high_wind_h_margin_m": round(mh, 2),
                "eta_75": round(eta_75, 2),
            })
            print(
                f"[Seed {seed} upd={upd:3d} eps={total_eps:7d} {time.time()-t0:4.1f}s] "
                f"normPPH={mp:6.1f} CVaR05={cvar05_pph:6.1f} SOCSafe={ms:5.1f}% SwgSafe={msw:5.1f}% h8.5={mh:4.1f}m",
                flush=True,
            )

    return {
        "seed": seed,
        "total_episodes": total_eps,
        "wall_s": round(time.time() - t0, 2),
        "best_score": round(best_score, 2),
        "curve": curve,
        "actor_f32": best_actor_f32,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_updates = 500

    with ProcessPoolExecutor(max_workers=len(SEEDS)) as ex:
        results = list(ex.map(train_single_seed, [(sd, n_updates) for sd in SEEDS]))

    # Pack 3-seed pure-NumPy ensemble into single <300 KB .npz
    npz_payload: Dict[str, Any] = {
        "n_members": np.int32(len(results)),
        "seeds": np.array([r["seed"] for r in results], dtype=np.int32),
        "obs_dim": np.int32(OBS_DIM_V22),
        "act_dim": np.int32(ACT_DIM_V22),
        "hidden_dim": np.int32(HIDDEN_DIM),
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

    ckpt_path = OUT_DIR / "aerolift_v22_final_ensemble.npz"
    np.savez_compressed(ckpt_path, **npz_payload)
    size_kb = ckpt_path.stat().st_size / 1024.0

    train_log = {
        "model": "AeroLift-Foundation-RL v2.2",
        "algorithm": "Mead et al. (ICML 2025) Return-Capping CVaR-95 Policy Gradient",
        "seeds": SEEDS,
        "obs_dim": OBS_DIM_V22,
        "act_dim": ACT_DIM_V22,
        "hidden_dim": HIDDEN_DIM,
        "train_indices": TRAIN_INDICES,
        "val_indices_excluded": VAL_INDICES,
        "anchor_airframe": "T100",
        "dr_envelope": {
            "airframe_scale": [0.40, 2.50],
            "wind_ms": [0.0, 10.0],
            "gust_ms": [0.0, 3.0],
            "dwell_s": [10.0, 60.0],
            "weighing_error": [-0.15, 0.15],
            "battery_soh": [0.75, 1.00],
            "chm_error_m": [-3.0, 3.0],
            "rtk_states": ["RTK_FIX", "FLOAT", "SINGLE_POINT"],
        },
        "checkpoint_path": str(ckpt_path),
        "checkpoint_size_kb": round(size_kb, 2),
        "total_wall_s": round(time.time() - t0, 2),
        "seed_results": seed_logs,
    }
    log_path = OUT_DIR / "training_log_v22.json"
    log_path.write_text(json.dumps(train_log, indent=2) + "\n")
    print(
        f"AEROLIFT_V22_TRAIN_DONE ckpt={ckpt_path} size={size_kb:.1f}KB wall={train_log['total_wall_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
