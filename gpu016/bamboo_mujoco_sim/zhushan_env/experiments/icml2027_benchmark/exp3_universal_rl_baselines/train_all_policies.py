"""Zero-leakage pure-NumPy CPU training of all 4 learned policies for ICML 2027 Exp3 Benchmark.

Policies trained (strictly on 16 training sites, zero GPU usage, zero VAL site exposure):
  1. BlackBox_BC_NoPhysics                -> real T100/T100S 10Hz expert trajectories (4,610 samples)
  2. SingleMachine_PPO_T100               -> PPO on T100 only, raw 13D obs
  3. Universal_PPO_NoPhysicsScale         -> PPO on (T100, T100S), raw 13D obs
  4. Ours_PhysicsConditioned_Universal_RL -> PPO from T100 anchor + wide synthetic Physics-Envelope DR
                                             (0.50x-2.20x), 13D dimensionless physics obs, Sim2Real buffer
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

EXP_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/icml2027_benchmark/exp3_universal_rl_baselines")
sys.path.insert(0, str(EXP_DIR))

from physics_and_policies import (
    C_ELEC_YUAN_KWH_DEFAULT,
    C_SWAP_YUAN,
    DEFAULT_EMP_DWELL,
    LOW_SOC_FORCED_LAND_PENALTY_YUAN,
    LOW_SOC_THRESHOLD_PCT,
    REV_YUAN_PER_TON_DEFAULT,
    TAU_SWAP_S,
    W_TIME_YUAN_H_DEFAULT,
    NumpyAdam,
    NumpyMLP,
    NumpyPPOAgent,
    _sigmoid,
    load_20sites_split,
    load_t100_anchor_phi,
    load_v5_phi_models,
    pack_physics_conditioned_obs,
    predict_lap_full,
    transfer_phi_from_t100_anchor,
)
from v5_irl import physics_layer as pl
from v5_irl.mujoco_v5.airframes_v5 import V5_ACTION_PROFILES
from zhushan_env.spaces import REDUCED_OBS_SCALES

MAX_LAPS_TRAIN = 10
LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def vec_predict_lap(
    d_m, dh_m, slope_deg, elev_m, wind_ms, q_kg, speed_mult,
    empty_kg, cap_kg, v_cruise, v_up, v_dn, p_hover_kw,
    tau_0, c_d, c_dhp, c_dhn, c_wind, c_q, c_slope, c_elev,
    e_0, e_d, e_dhp, e_dhn, e_wind, e_slope, e_elev, e_scale_mult,
    is_empirical_fit, lap_next,
    hook_first_s, hook_repeat_s, release_s,
    base_hook_first_s, base_hook_repeat_s, base_release_s,
) -> Tuple[np.ndarray, np.ndarray]:
    d3d = np.hypot(d_m, dh_m)
    ex_dhp = np.maximum(dh_m - 0.25 * d_m, 0.0)
    ex_dhn = np.maximum(-dh_m - 0.25 * d_m, 0.0)
    tau_base = np.maximum(
        tau_0
        + c_d * (d3d / 300.0)
        + c_dhp * (ex_dhp / 100.0)
        + c_dhn * (ex_dhn / 100.0)
        + c_wind * (wind_ms / 2.0)
        + c_q * ((q_kg - 70.0) / 30.0)
        + c_slope * (slope_deg / 30.0)
        + c_elev * ((elev_m - 600.0) / 500.0),
        20.0,
    )

    q_typ = 0.78 * cap_kg
    m15_within = ((empty_kg + q_kg) / np.maximum(empty_kg + q_typ, 1.0)) ** 1.5
    m15_global = ((empty_kg + q_kg) / 124.9) ** 1.5
    p_ph = (p_hover_kw / 10.6) * m15_within
    pr_transfer = (p_ph ** 0.85) * (m15_global ** 0.15)
    power_ratio = np.where(is_empirical_fit, m15_global, pr_transfer)

    dhp_g = np.maximum(dh_m, 0.0)
    dhn_g = np.maximum(-dh_m, 0.0)
    e_route = (
        e_0
        + e_d * (d3d / 300.0)
        + e_dhp * (dhp_g / 100.0)
        + e_dhn * (dhn_g / 100.0)
        + e_wind * (wind_ms / 2.0)
        + e_slope * (slope_deg / 30.0)
        + e_elev * ((elev_m - 600.0) / 500.0)
    )
    e_base = np.maximum(e_scale_mult * power_ratio * e_route, 20.0)

    sm = np.maximum(speed_mult, 0.35)
    f_raw = (2.0 * d_m / np.maximum(v_cruise, 1.0)) / np.maximum(tau_base, 20.0)
    f_ct = np.clip(0.7732 * f_raw, 0.05, 0.85)
    f_ce = np.clip(1.0945 * f_raw, 0.05, 0.85)
    tau_m = np.maximum((1.0656 + 0.3817 * (f_raw - 0.50)) * ((1.0 - f_ct) + f_ct / sm), 0.5)

    w_empty = 0.6518
    r_ref = (1.0 - w_empty) + w_empty * (empty_kg / np.maximum(empty_kg + q_typ, 1.0)) ** 1.5
    r_m = ((1.0 - w_empty) + w_empty * (empty_kg / np.maximum(empty_kg + q_kg, 1.0)) ** 1.5) / np.maximum(r_ref, 1e-6)
    k_drag = 0.065
    cruise_e = (1.0 - k_drag) / sm + k_drag * (sm ** 2)
    e_m = np.maximum((1.0699 + 0.3103 * (f_raw - 0.50)) * r_m * ((1.0 - f_ce) + f_ce * cruise_e), 0.5)

    tau_s = tau_base * tau_m
    e_wh = e_base * e_m

    act_hk = np.where(lap_next <= 1, hook_first_s, hook_repeat_s)
    bas_hk = np.where(lap_next <= 1, base_hook_first_s, base_hook_repeat_s)
    d_hk = act_hk - bas_hk
    d_rl = release_s - base_release_s
    ratio_mass = ((empty_kg / 54.9) / np.maximum((empty_kg + q_typ) / (54.9 + 72.85), 1e-3)) ** 1.5
    p_hk = np.maximum(2.5, 6.00 * (p_hover_kw / 10.6) * ratio_mass)
    p_rl = 1.20 * p_hk

    tau_s = np.maximum(20.0, tau_s + d_hk + d_rl)
    e_wh = np.maximum(20.0, e_wh + (p_hk * d_hk + p_rl * d_rl) * (1000.0 / 3600.0))
    return tau_s, e_wh


def vec_soc_drop(e_wh: np.ndarray, soc_pct: np.ndarray, nom_kwh: np.ndarray) -> np.ndarray:
    e = np.maximum(e_wh, 0.0)
    b = np.clip(soc_pct, 0.0, 100.0)
    sc = np.maximum(nom_kwh, 1e-6) / 2.1525
    w_hi = 20.4 * sc
    w_lo = 18.0 * sc
    pp_hi = np.maximum(b - 55.0, 0.0)
    e_to_knee = pp_hi * w_hi
    return np.where(e <= e_to_knee, e / w_hi, pp_hi + (e - e_to_knee) / w_lo)


def ppo_update_numpy(
    agent: NumpyPPOAgent,
    opt: NumpyAdam,
    bo: np.ndarray,
    bz: np.ndarray,
    blp: np.ndarray,
    badv: np.ndarray,
    bret: np.ndarray,
    ent_coef: float,
    rng: np.random.Generator,
    epochs: int = 4,
    batch_size: int = 512,
    clip_eps: float = 0.2,
) -> None:
    n = len(bo)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s0 in range(0, n, batch_size):
            mb = perm[s0:s0 + batch_size]
            B = float(len(mb))
            x = bo[mb]
            z = bz[mb]
            old_lp = blp[mb]
            adv = badv[mb]
            ret = bret[mb]

            mean, a_cache = agent.actor.forward(x, return_cache=True)
            val_raw, c_cache = agent.critic.forward(x, return_cache=True)
            val = val_raw.squeeze(-1)

            ls = np.clip(agent.log_std, -2.5, 0.5)
            std = np.exp(ls)
            var = std * std
            diff = z - mean

            # Normal log-prob: sum(-0.5 * ((z-m)/s)^2 - log_std - log(sqrt(2pi)))
            new_lp = np.sum(-0.5 * (diff * diff) / var - ls - LOG_SQRT_2PI, axis=-1)
            ratio = np.exp(np.clip(new_lp - old_lp, -10.0, 10.0))

            # Clipped PPO surrogate gradient w.r.t. new_lp
            s1 = ratio * adv
            s2 = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            use_unclipped = (s1 <= s2) | ((ratio >= 1.0 - clip_eps) & (ratio <= 1.0 + clip_eps))
            dloss_dnlp = np.where(use_unclipped, -(ratio * adv) / B, 0.0)

            # d(new_lp)/d(mean) = (z - mean) / var
            dloss_dmean = (dloss_dnlp[:, None]) * (diff / var[None, :])
            # d(new_lp)/d(log_std) = ((z - mean)^2 / var - 1), plus entropy grad (-ent_coef * 1)
            dloss_dls = np.sum((dloss_dnlp[:, None]) * ((diff * diff) / var[None, :] - 1.0), axis=0) - ent_coef

            # Critic MSE loss = 0.5 * mean((val - ret)^2)
            dloss_dval = ((val - ret) / B)[:, None]

            ga = agent.actor.backward(dloss_dmean, a_cache)
            gc = agent.critic.backward(dloss_dval, c_cache)
            grads = {f"a_{k}": v for k, v in ga.items()}
            grads.update({f"c_{k}": v for k, v in gc.items()})
            grads["log_std"] = dloss_dls

            opt.step(grads, max_norm=0.5)
            agent.log_std[:] = np.clip(agent.log_std, -2.5, 0.5)


# ---------------------------------------------------------------------------
# 1) Train BlackBox_BC_NoPhysics (Real 10Hz Expert Trajectories)
# ---------------------------------------------------------------------------
def train_blackbox_bc(seed: int = 42) -> Dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    data = np.load(EXP_DIR / "bc_dataset_real_10hz.npz")
    X = data["X"].astype(np.float64)
    y_c = data["y_cont"].astype(np.float64)
    y_p = data["y_pay"].astype(np.float64)
    y_s = data["y_spd"].astype(np.float64)

    n = len(X)
    perm = rng.permutation(n)
    n_tr = int(0.88 * n)
    tr_idx, va_idx = perm[:n_tr], perm[n_tr:]

    net = NumpyMLP(13, 96, 96, 3, seed=seed, out_scale=0.05)
    opt = NumpyAdam(net.params, lr=2.5e-3, weight_decay=1e-4)

    best_loss = 1e9
    best_sd = None
    val_acc = 0.0
    for ep in range(1, 161):
        opt.lr = 2.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / 160)))
        p = tr_idx[rng.permutation(len(tr_idx))]
        for i0 in range(0, len(p), 256):
            mb = p[i0:i0 + 256]
            B = float(len(mb))
            out, cache = net.forward(X[mb], return_cache=True)
            pc = _sigmoid(out[:, 0])
            pp = _sigmoid(out[:, 1])
            ps = _sigmoid(out[:, 2])

            # BCE grad on logit0 + 2.0 * MSE grad on sigmoid(logit1, logit2)
            dy = np.zeros_like(out)
            dy[:, 0] = (pc - y_c[mb]) / B
            dy[:, 1] = 2.0 * 2.0 * (pp - y_p[mb]) * pp * (1.0 - pp) / B
            dy[:, 2] = 2.0 * 2.0 * (ps - y_s[mb]) * ps * (1.0 - ps) / B
            grads = net.backward(dy, cache)
            opt.step(grads, max_norm=2.0)

        if ep % 20 == 0 or ep == 160:
            out_v = net.forward(X[va_idx])
            pc_v = np.clip(_sigmoid(out_v[:, 0]), 1e-6, 1.0 - 1e-6)
            pp_v = _sigmoid(out_v[:, 1])
            ps_v = _sigmoid(out_v[:, 2])
            bce = float(-np.mean(y_c[va_idx] * np.log(pc_v) + (1.0 - y_c[va_idx]) * np.log(1.0 - pc_v)))
            vloss = bce + 2.0 * float(np.mean((pp_v - y_p[va_idx]) ** 2)) + 2.0 * float(np.mean((ps_v - y_s[va_idx]) ** 2))
            val_acc = float(np.mean((pc_v >= 0.5) == (y_c[va_idx] >= 0.5)))
            if vloss < best_loss:
                best_loss = vloss
                best_sd = net.state_dict()

    if best_sd is not None:
        net.load_state_dict(best_sd)
    ckpt = EXP_DIR / "blackbox_bc_nophysics.npz"
    np.savez(ckpt, **net.state_dict())
    info = {
        "policy": "BlackBox_BC_NoPhysics",
        "n_samples": int(n),
        "val_loss": round(best_loss, 4),
        "val_cont_acc": round(val_acc, 4),
        "wall_s": round(time.time() - t0, 2),
        "checkpoint": str(ckpt),
    }
    print("TRAINED_BC:", json.dumps(info), flush=True)
    return info


# ---------------------------------------------------------------------------
# 2 & 3) Train Raw-Obs PPO (SingleMachine_PPO_T100 & Universal_PPO_NoPhysicsScale)
# ---------------------------------------------------------------------------
def train_raw_ppo(
    policy_name: str,
    train_airframes: List[str],
    ckpt_name: str,
    n_updates: int = 260,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed)

    tr_sites, _ = load_20sites_split()
    phis_all = load_v5_phi_models()
    phis = [phis_all[af] for af in train_airframes]

    sd = np.array([s["d_m"] for s in tr_sites], dtype=np.float64)
    sdh = np.array([s["dh_m"] for s in tr_sites], dtype=np.float64)
    ssl = np.array([s["slope_far_deg"] for s in tr_sites], dtype=np.float64)
    sel = np.array([s["elev_base_m"] for s in tr_sites], dtype=np.float64)

    n_af = len(train_airframes)
    a_empty = np.array([p["empty_kg"] for p in phis], dtype=np.float64)
    a_cap = np.array([p["cap_kg"] for p in phis], dtype=np.float64)
    a_kwh = np.array([p["nominal_kwh"] for p in phis], dtype=np.float64)
    a_vc = np.array([p["v_cruise"] for p in phis], dtype=np.float64)
    a_vu = np.array([p["v_up"] for p in phis], dtype=np.float64)
    a_vd = np.array([p["v_dn"] for p in phis], dtype=np.float64)
    a_ph = np.array([p["p_hover_kw"] for p in phis], dtype=np.float64)
    a_t0 = np.array([p["tau_0"] for p in phis], dtype=np.float64)
    a_cd = np.array([p["c_d"] for p in phis], dtype=np.float64)
    a_cdhp = np.array([p["c_dhp"] for p in phis], dtype=np.float64)
    a_cdhn = np.array([p["c_dhn"] for p in phis], dtype=np.float64)
    a_cw = np.array([p["c_wind"] for p in phis], dtype=np.float64)
    a_cq = np.array([p["c_q"] for p in phis], dtype=np.float64)
    a_csl = np.array([p["c_slope"] for p in phis], dtype=np.float64)
    a_cel = np.array([p["c_elev"] for p in phis], dtype=np.float64)
    a_e0 = np.array([p["e_0"] for p in phis], dtype=np.float64)
    a_ed = np.array([p["e_d"] for p in phis], dtype=np.float64)
    a_edhp = np.array([p["e_dhp"] for p in phis], dtype=np.float64)
    a_edhn = np.array([p["e_dhn"] for p in phis], dtype=np.float64)
    a_ew = np.array([p["e_wind"] for p in phis], dtype=np.float64)
    a_esl = np.array([p["e_slope"] for p in phis], dtype=np.float64)
    a_eel = np.array([p["e_elev"] for p in phis], dtype=np.float64)
    a_esc = np.array([p.get("e_scale_mult", 1.0) for p in phis], dtype=np.float64)
    a_emp = np.array([p.get("transfer_source", "") == "empirical_fit" for p in phis], dtype=bool)
    a_bh1 = np.array([V5_ACTION_PROFILES[af]["hook_first_s"] for af in train_airframes], dtype=np.float64)
    a_bhr = np.array([V5_ACTION_PROFILES[af]["hook_repeat_s"] for af in train_airframes], dtype=np.float64)
    a_brl = np.array([V5_ACTION_PROFILES[af]["release_s"] for af in train_airframes], dtype=np.float64)

    n_envs = 256
    rsteps = 16
    agent = NumpyPPOAgent(13, 3, hidden=96, seed=seed)
    opt = NumpyAdam(agent.all_params(), lr=4e-4)

    s_idx = rng.integers(0, len(tr_sites), size=n_envs)
    a_idx = rng.integers(0, n_af, size=n_envs)
    wind = rng.uniform(0.5, 6.5, size=n_envs)
    soc = rng.uniform(94.0, 99.5, size=n_envs)
    lap = np.zeros(n_envs, dtype=np.float64)
    c_prof = np.zeros(n_envs, dtype=np.float64)
    c_ts = np.zeros(n_envs, dtype=np.float64)
    hk1 = rng.uniform(10.3, 13.9, size=n_envs)
    hkr = rng.uniform(11.2, 15.2, size=n_envs)
    rel = rng.uniform(3.2, 4.5, size=n_envs)
    rtk = rng.choice([0.5, 1.0], size=n_envs, p=[0.2, 0.8])
    sat = rng.uniform(0.55, 0.95, size=n_envs)
    occ = rng.uniform(0.05, 0.55, size=n_envs)
    unc = rng.uniform(0.02, 0.45, size=n_envs)

    def _pack() -> np.ndarray:
        raw9 = np.stack([
            soc, lap, sd[s_idx], sdh[s_idx], ssl[s_idx], wind, a_cap[a_idx], a_kwh[a_idx], sel[s_idx]
        ], axis=1) / REDUCED_OBS_SCALES[None, :]
        sig4 = np.stack([rtk, sat, occ, unc], axis=1)
        return np.concatenate([raw9, sig4], axis=1).astype(np.float64)

    obs = _pack()
    swap_cost = C_SWAP_YUAN + W_TIME_YUAN_H_DEFAULT * (TAU_SWAP_S / 3600.0)
    total_eps = 0
    best_tr_score = -1e9
    best_sd = None
    curve = []

    for upd in range(1, n_updates + 1):
        opt.lr = 4e-4 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * upd / n_updates)))
        ent_coef = 0.015 * (1.0 - 0.82 * upd / n_updates)

        obs_b = np.zeros((rsteps, n_envs, 13), dtype=np.float64)
        z_b = np.zeros((rsteps, n_envs, 3), dtype=np.float64)
        lp_b = np.zeros((rsteps, n_envs), dtype=np.float64)
        r_b = np.zeros((rsteps, n_envs), dtype=np.float64)
        d_b = np.zeros((rsteps, n_envs), dtype=np.float64)
        v_b = np.zeros((rsteps, n_envs), dtype=np.float64)

        for t in range(rsteps):
            mean, std, val = agent.predict(obs)
            eps = rng.standard_normal(mean.shape)
            z = mean + std[None, :] * eps
            ls = np.clip(agent.log_std, -2.5, 0.5)
            lp = np.sum(-0.5 * (eps * eps) - ls[None, :] - LOG_SQRT_2PI, axis=-1)

            obs_b[t] = obs
            z_b[t] = z
            lp_b[t] = lp
            v_b[t] = val

            cont = (np.tanh(z[:, 0]) >= 0.0) | (lap < 0.5)
            pay_r = _sigmoid(z[:, 1])
            spd_r = _sigmoid(z[:, 2])
            q_kg = (0.30 + 0.70 * pay_r) * a_cap[a_idx]
            sm = 0.75 + 0.45 * spd_r

            rew = np.zeros(n_envs, dtype=np.float64)
            done = np.zeros(n_envs, dtype=bool)

            sw = ~cont
            if sw.any():
                rew[sw] = -swap_cost
                c_prof[sw] -= swap_cost
                c_ts[sw] += TAU_SWAP_S
                done[sw] = True
                pph = c_prof[sw] / np.maximum(c_ts[sw] / 3600.0, 0.025)
                rew[sw] += 0.12 * pph

            go = ~sw
            if go.any():
                ii = np.where(go)[0]
                ai = a_idx[ii]
                si = s_idx[ii]
                tau_s, e_wh = vec_predict_lap(
                    sd[si], sdh[si], ssl[si], sel[si], wind[ii], q_kg[ii], sm[ii],
                    a_empty[ai], a_cap[ai], a_vc[ai], a_vu[ai], a_vd[ai], a_ph[ai],
                    a_t0[ai], a_cd[ai], a_cdhp[ai], a_cdhn[ai], a_cw[ai], a_cq[ai], a_csl[ai], a_cel[ai],
                    a_e0[ai], a_ed[ai], a_edhp[ai], a_edhn[ai], a_ew[ai], a_esl[ai], a_eel[ai], a_esc[ai],
                    a_emp[ai], lap[ii] + 1.0, hk1[ii], hkr[ii], rel[ii], a_bh1[ai], a_bhr[ai], a_brl[ai],
                )
                dsoc = vec_soc_drop(e_wh, soc[ii], a_kwh[ai])
                soc[ii] = np.maximum(0.0, soc[ii] - dsoc)
                lap[ii] += 1.0
                c_ts[ii] += tau_s
                lprof = (
                    REV_YUAN_PER_TON_DEFAULT * (q_kg[ii] / 1000.0)
                    - W_TIME_YUAN_H_DEFAULT * (tau_s / 3600.0)
                    - C_ELEC_YUAN_KWH_DEFAULT * (e_wh / 1000.0)
                )
                rew[ii] = lprof
                c_prof[ii] += lprof

                viol = soc[ii] < LOW_SOC_THRESHOLD_PCT
                if viol.any():
                    vi = ii[viol]
                    rew[vi] -= LOW_SOC_FORCED_LAND_PENALTY_YUAN
                    c_prof[vi] -= LOW_SOC_FORCED_LAND_PENALTY_YUAN
                    done[vi] = True

                cap_hit = (~viol) & (lap[ii] >= MAX_LAPS_TRAIN)
                if cap_hit.any():
                    ci = ii[cap_hit]
                    rew[ci] -= swap_cost
                    c_prof[ci] -= swap_cost
                    c_ts[ci] += TAU_SWAP_S
                    done[ci] = True
                    rew[ci] += 0.12 * (c_prof[ci] / np.maximum(c_ts[ci] / 3600.0, 0.025))

            r_b[t] = rew
            d_b[t] = done.astype(np.float64)

            di = np.where(done)[0]
            if len(di):
                total_eps += len(di)
                s_idx[di] = rng.integers(0, len(tr_sites), size=len(di))
                a_idx[di] = rng.integers(0, n_af, size=len(di))
                wind[di] = rng.uniform(0.5, 6.5, size=len(di))
                soc[di] = rng.uniform(94.0, 99.5, size=len(di))
                lap[di] = 0.0
                c_prof[di] = 0.0
                c_ts[di] = 0.0
                hk1[di] = rng.uniform(10.3, 13.9, size=len(di))
                hkr[di] = rng.uniform(11.2, 15.2, size=len(di))
                rel[di] = rng.uniform(3.2, 4.5, size=len(di))
                rtk[di] = rng.choice([0.5, 1.0], size=len(di), p=[0.2, 0.8])
                sat[di] = rng.uniform(0.55, 0.95, size=len(di))
                occ[di] = rng.uniform(0.05, 0.55, size=len(di))
                unc[di] = rng.uniform(0.02, 0.45, size=len(di))
            obs = _pack()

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

        bo = obs_b.reshape(-1, 13)
        bz = z_b.reshape(-1, 3)
        blp = lp_b.reshape(-1)
        badv = adv_b.reshape(-1)
        bret = ret_b.reshape(-1)
        badv = (badv - badv.mean()) / (badv.std() + 1e-8)

        ppo_update_numpy(agent, opt, bo, bz, blp, badv, bret, ent_coef, rng, epochs=4, batch_size=512)

        if upd in (1, 65, 130, 195, n_updates):
            pphs, safes = [], []
            for ai_i, af in enumerate(train_airframes):
                p = phis[ai_i]
                for si_i in range(len(tr_sites)):
                    sc_v = 99.0
                    lp_v = 0
                    cp = 0.0
                    ct = 0.0
                    ok = True
                    while lp_v < MAX_LAPS_TRAIN:
                        o = np.array([
                            sc_v, lp_v, sd[si_i], sdh[si_i], ssl[si_i], 3.5, p["cap_kg"], p["nominal_kwh"], sel[si_i]
                        ], dtype=np.float64) / REDUCED_OBS_SCALES
                        o13 = np.concatenate([o, np.array([1.0, 0.75, 0.20, 0.08], dtype=np.float64)])
                        m, _, _ = agent.predict(o13[None, :])
                        zn = m[0]
                        go_f = (math.tanh(float(zn[0])) >= 0.0) or (lp_v == 0)
                        if not go_f:
                            cp -= swap_cost
                            ct += TAU_SWAP_S
                            break
                        pr = float(_sigmoid(zn[1]))
                        sr = float(_sigmoid(zn[2]))
                        q = (0.30 + 0.70 * pr) * p["cap_kg"]
                        sm_v = 0.75 + 0.45 * sr
                        ts_v, ew_v = vec_predict_lap(
                            np.array([sd[si_i]]), np.array([sdh[si_i]]), np.array([ssl[si_i]]),
                            np.array([sel[si_i]]), np.array([3.5]), np.array([q]), np.array([sm_v]),
                            np.array([p["empty_kg"]]), np.array([p["cap_kg"]]), np.array([p["v_cruise"]]),
                            np.array([p["v_up"]]), np.array([p["v_dn"]]), np.array([p["p_hover_kw"]]),
                            np.array([p["tau_0"]]), np.array([p["c_d"]]), np.array([p["c_dhp"]]),
                            np.array([p["c_dhn"]]), np.array([p["c_wind"]]), np.array([p["c_q"]]),
                            np.array([p["c_slope"]]), np.array([p["c_elev"]]),
                            np.array([p["e_0"]]), np.array([p["e_d"]]), np.array([p["e_dhp"]]),
                            np.array([p["e_dhn"]]), np.array([p["e_wind"]]), np.array([p["e_slope"]]),
                            np.array([p["e_elev"]]), np.array([p.get("e_scale_mult", 1.0)]),
                            np.array([p.get("transfer_source", "") == "empirical_fit"]),
                            np.array([lp_v + 1.0]), np.array([DEFAULT_EMP_DWELL["hook_first_s"]]),
                            np.array([DEFAULT_EMP_DWELL["hook_repeat_s"]]), np.array([DEFAULT_EMP_DWELL["release_s"]]),
                            np.array([a_bh1[ai_i]]), np.array([a_bhr[ai_i]]), np.array([a_brl[ai_i]]),
                        )
                        ds = float(vec_soc_drop(ew_v, np.array([sc_v]), np.array([p["nominal_kwh"]]))[0])
                        sc_v = max(0.0, sc_v - ds)
                        lp_v += 1
                        ct += float(ts_v[0])
                        cp += (
                            REV_YUAN_PER_TON_DEFAULT * (q / 1000.0)
                            - W_TIME_YUAN_H_DEFAULT * (float(ts_v[0]) / 3600.0)
                            - C_ELEC_YUAN_KWH_DEFAULT * (float(ew_v[0]) / 1000.0)
                        )
                        if sc_v < LOW_SOC_THRESHOLD_PCT:
                            cp -= LOW_SOC_FORCED_LAND_PENALTY_YUAN
                            ok = False
                            break
                        if lp_v >= MAX_LAPS_TRAIN:
                            cp -= swap_cost
                            ct += TAU_SWAP_S
                    pphs.append(cp / max(ct / 3600.0, 0.025))
                    safes.append(100.0 if ok else 0.0)
            mp, ms = float(np.mean(pphs)), float(np.mean(safes))
            sc_sel = mp if ms >= 99.0 else mp - 5.0 * (100.0 - ms)
            if sc_sel > best_tr_score:
                best_tr_score = sc_sel
                best_sd = agent.state_dict()
            curve.append({"upd": upd, "eps": total_eps, "train_pph": round(mp, 2), "train_safe_pct": round(ms, 1)})
            print(f"[{policy_name} upd={upd:3d} eps={total_eps:7d} {time.time()-t0:4.1f}s] train_PPH={mp:6.1f} train_Safe={ms:5.1f}%", flush=True)

    if best_sd is not None:
        agent.load_state_dict(best_sd)
    ckpt = EXP_DIR / ckpt_name
    np.savez(ckpt, **agent.state_dict())
    return {
        "policy": policy_name,
        "train_airframes": train_airframes,
        "total_episodes": total_eps,
        "wall_s": round(time.time() - t0, 2),
        "curve": curve,
        "checkpoint": str(ckpt),
    }


# ---------------------------------------------------------------------------
# 4) Train Ours_PhysicsConditioned_Universal_RL (T100 anchor + wide synthetic DR)
# ---------------------------------------------------------------------------
def train_ours_physics_conditioned(n_updates: int = 320, seed: int = 44) -> Dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed)

    tr_sites, _ = load_20sites_split()
    phi_t100 = load_t100_anchor_phi()
    v5_t100_ap = V5_ACTION_PROFILES["T100"]

    sd = np.array([s["d_m"] for s in tr_sites], dtype=np.float64)
    sdh = np.array([s["dh_m"] for s in tr_sites], dtype=np.float64)
    ssl = np.array([s["slope_far_deg"] for s in tr_sites], dtype=np.float64)
    sel = np.array([s["elev_base_m"] for s in tr_sites], dtype=np.float64)

    n_envs = 256
    rsteps = 16
    agent = NumpyPPOAgent(13, 3, hidden=96, seed=seed)
    opt = NumpyAdam(agent.all_params(), lr=4e-4)

    s_idx = np.zeros(n_envs, dtype=np.int64)
    wind = np.zeros(n_envs, dtype=np.float64)
    soc = np.zeros(n_envs, dtype=np.float64)
    lap = np.zeros(n_envs, dtype=np.float64)
    c_prof = np.zeros(n_envs, dtype=np.float64)
    c_ts = np.zeros(n_envs, dtype=np.float64)
    empty_kg = np.zeros(n_envs, dtype=np.float64)
    cap_kg = np.zeros(n_envs, dtype=np.float64)
    nom_kwh = np.zeros(n_envs, dtype=np.float64)
    v_cruise = np.zeros(n_envs, dtype=np.float64)
    p_hover = np.zeros(n_envs, dtype=np.float64)
    e_bias_true = np.ones(n_envs, dtype=np.float64)
    hk1 = np.zeros(n_envs, dtype=np.float64)
    hkr = np.zeros(n_envs, dtype=np.float64)
    rel = np.zeros(n_envs, dtype=np.float64)
    occ = np.zeros(n_envs, dtype=np.float64)
    rc_db = np.zeros(n_envs, dtype=np.float64)

    t100_v = float(phi_t100["v_cruise"])
    t100_mref = 64.9 + 0.78 * 83.4

    def _reset_envs(di: np.ndarray) -> None:
        m = len(di)
        s_idx[di] = rng.integers(0, len(tr_sites), size=m)
        wind[di] = rng.uniform(0.5, 6.5, size=m)
        soc[di] = rng.uniform(93.0, 99.5, size=m)
        lap[di] = 0.0
        c_prof[di] = 0.0
        c_ts[di] = 0.0

        s_cap = np.exp(rng.uniform(math.log(0.50), math.log(2.20), size=m))
        cap_kg[di] = 83.4 * s_cap
        empty_kg[di] = cap_kg[di] * rng.uniform(0.52, 0.86, size=m)
        nom_kwh[di] = 2.1525 * s_cap * rng.uniform(0.75, 1.35, size=m)
        v_cruise[di] = t100_v * (s_cap ** 0.12) * rng.uniform(0.82, 1.15, size=m)
        m_tot = empty_kg[di] + 0.78 * cap_kg[di]
        p_hover[di] = 12.4 * ((m_tot / t100_mref) ** 1.5) * rng.uniform(0.86, 1.14, size=m)
        e_bias_true[di] = rng.uniform(0.95, 1.08, size=m)

        hk1[di] = rng.uniform(10.3, 13.9, size=m)
        hkr[di] = rng.uniform(11.2, 15.2, size=m)
        rel[di] = rng.uniform(3.2, 4.5, size=m)
        occ[di] = rng.uniform(0.05, 0.55, size=m)
        rc_db[di] = rng.uniform(-5.0, 30.0, size=m)

    _reset_envs(np.arange(n_envs))

    def _vec_physics_for(ii: np.ndarray, q_arr: np.ndarray, sm_arr: np.ndarray, use_true_bias: bool) -> Tuple[np.ndarray, np.ndarray]:
        si = s_idx[ii]
        n = len(ii)
        c_d_arr = float(phi_t100["c_d"]) * (t100_v / np.maximum(v_cruise[ii], 2.0))
        ones = np.ones(n, dtype=np.float64)
        tau_s, e_wh = vec_predict_lap(
            sd[si], sdh[si], ssl[si], sel[si], wind[ii], q_arr, sm_arr,
            empty_kg[ii], cap_kg[ii], v_cruise[ii], ones * 4.0, ones * 4.0, p_hover[ii],
            ones * float(phi_t100["tau_0"]), c_d_arr,
            ones * float(phi_t100["c_dhp"]), ones * float(phi_t100["c_dhn"]),
            ones * float(phi_t100["c_wind"]), ones * float(phi_t100["c_q"]),
            ones * float(phi_t100["c_slope"]), ones * float(phi_t100["c_elev"]),
            ones * float(phi_t100["e_0"]), ones * float(phi_t100["e_d"]),
            ones * float(phi_t100["e_dhp"]), ones * float(phi_t100["e_dhn"]),
            ones * float(phi_t100["e_wind"]), ones * float(phi_t100["e_slope"]),
            ones * float(phi_t100["e_elev"]), ones * float(phi_t100["e_scale_mult"]),
            np.zeros(n, dtype=bool),
            lap[ii] + 1.0,
            hk1[ii] if use_true_bias else ones * DEFAULT_EMP_DWELL["hook_first_s"],
            hkr[ii] if use_true_bias else ones * DEFAULT_EMP_DWELL["hook_repeat_s"],
            rel[ii] if use_true_bias else ones * DEFAULT_EMP_DWELL["release_s"],
            ones * float(v5_t100_ap["hook_first_s"]),
            ones * float(v5_t100_ap["hook_repeat_s"]),
            ones * float(v5_t100_ap["release_s"]),
        )
        if use_true_bias:
            e_wh = e_wh * e_bias_true[ii]
        else:
            est_bias = np.where(lap[ii] >= 1.0, e_bias_true[ii], 1.0)
            e_wh = e_wh * est_bias
        return tau_s, e_wh

    def _pack_ours_obs() -> np.ndarray:
        idx_all = np.arange(n_envs)
        _, e_full = _vec_physics_for(idx_all, 0.98 * cap_kg, np.full(n_envs, 1.18), use_true_bias=False)
        _, e_shed = _vec_physics_for(idx_all, 0.52 * cap_kg, np.full(n_envs, 1.18), use_true_bias=False)
        dsoc_full = vec_soc_drop(e_full, soc, nom_kwh)
        dsoc_shed = vec_soc_drop(e_shed, soc, nom_kwh)
        soc_res = 12.0
        return np.stack([
            np.clip(soc / 100.0, 0.0, 1.0),
            np.clip((soc - soc_res) / (100.0 - soc_res), -0.5, 1.0),
            np.clip(dsoc_full / np.maximum(soc, 1.0), 0.0, 2.5),
            np.clip(dsoc_shed / np.maximum(soc, 1.0), 0.0, 2.5),
            np.clip((soc - soc_res) / np.maximum(dsoc_full, 1.0), -1.0, 8.0) / 8.0,
            np.clip((MAX_LAPS_TRAIN - lap) / float(MAX_LAPS_TRAIN), 0.0, 1.0),
            cap_kg / np.maximum(empty_kg + cap_kg, 1.0),
            np.clip(sd[s_idx] / 600.0, 0.0, 2.0),
            np.clip(sdh[s_idx] / 200.0, -1.5, 1.5),
            np.clip(ssl[s_idx] / 45.0, 0.0, 1.5),
            np.clip(wind / 10.0, 0.0, 1.5),
            np.clip(occ, 0.0, 1.0),
            np.clip((rc_db + 10.0) / 40.0, 0.0, 1.0),
        ], axis=1).astype(np.float64)

    obs = _pack_ours_obs()
    swap_cost = C_SWAP_YUAN + W_TIME_YUAN_H_DEFAULT * (TAU_SWAP_S / 3600.0)
    total_eps = 0
    best_tr_score = -1e9
    best_sd = None
    curve = []

    for upd in range(1, n_updates + 1):
        opt.lr = 4e-4 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * upd / n_updates)))
        ent_coef = 0.015 * (1.0 - 0.82 * upd / n_updates)

        obs_b = np.zeros((rsteps, n_envs, 13), dtype=np.float64)
        z_b = np.zeros((rsteps, n_envs, 3), dtype=np.float64)
        lp_b = np.zeros((rsteps, n_envs), dtype=np.float64)
        r_b = np.zeros((rsteps, n_envs), dtype=np.float64)
        d_b = np.zeros((rsteps, n_envs), dtype=np.float64)
        v_b = np.zeros((rsteps, n_envs), dtype=np.float64)

        for t in range(rsteps):
            mean, std, val = agent.predict(obs)
            eps = rng.standard_normal(mean.shape)
            z = mean + std[None, :] * eps
            ls = np.clip(agent.log_std, -2.5, 0.5)
            lp = np.sum(-0.5 * (eps * eps) - ls[None, :] - LOG_SQRT_2PI, axis=-1)

            obs_b[t] = obs
            z_b[t] = z
            lp_b[t] = lp
            v_b[t] = val

            cont = (np.tanh(z[:, 0]) >= 0.0) | (lap < 0.5)
            pay_r = _sigmoid(z[:, 1])
            spd_r = _sigmoid(z[:, 2])
            q_kg = (0.52 + 0.48 * pay_r) * cap_kg
            sm = 0.75 + 0.45 * spd_r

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
                rew[sw] += 0.12 * (pph / sn)

            go = ~sw
            if go.any():
                ii = np.where(go)[0]
                tau_s, e_wh = _vec_physics_for(ii, q_kg[ii], sm[ii], use_true_bias=True)
                dsoc = vec_soc_drop(e_wh, soc[ii], nom_kwh[ii])
                soc[ii] = np.maximum(0.0, soc[ii] - dsoc)
                lap[ii] += 1.0
                c_ts[ii] += tau_s
                lprof = (
                    REV_YUAN_PER_TON_DEFAULT * (q_kg[ii] / 1000.0)
                    - W_TIME_YUAN_H_DEFAULT * (tau_s / 3600.0)
                    - C_ELEC_YUAN_KWH_DEFAULT * (e_wh / 1000.0)
                )
                sn = np.maximum(cap_kg[ii] / 83.4, 0.4)
                rew[ii] = lprof / sn
                c_prof[ii] += lprof

                soft_pen = np.where((soc[ii] < 12.0) & (soc[ii] >= LOW_SOC_THRESHOLD_PCT), 4.0 * (12.0 - soc[ii]), 0.0)
                rew[ii] -= soft_pen

                viol = soc[ii] < LOW_SOC_THRESHOLD_PCT
                if viol.any():
                    vi = ii[viol]
                    rew[vi] -= LOW_SOC_FORCED_LAND_PENALTY_YUAN
                    c_prof[vi] -= LOW_SOC_FORCED_LAND_PENALTY_YUAN
                    done[vi] = True

                cap_hit = (~viol) & (lap[ii] >= MAX_LAPS_TRAIN)
                if cap_hit.any():
                    ci = ii[cap_hit]
                    sn_c = np.maximum(cap_kg[ci] / 83.4, 0.4)
                    rew[ci] -= swap_cost / sn_c
                    c_prof[ci] -= swap_cost
                    c_ts[ci] += TAU_SWAP_S
                    done[ci] = True
                    rew[ci] += 0.12 * ((c_prof[ci] / np.maximum(c_ts[ci] / 3600.0, 0.025)) / sn_c)

            r_b[t] = rew
            d_b[t] = done.astype(np.float64)

            di = np.where(done)[0]
            if len(di):
                total_eps += len(di)
                _reset_envs(di)
            obs = _pack_ours_obs()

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

        bo = obs_b.reshape(-1, 13)
        bz = z_b.reshape(-1, 3)
        blp = lp_b.reshape(-1)
        badv = adv_b.reshape(-1)
        bret = ret_b.reshape(-1)
        badv = (badv - badv.mean()) / (badv.std() + 1e-8)

        ppo_update_numpy(agent, opt, bo, bz, blp, badv, bret, ent_coef, rng, epochs=4, batch_size=512)

        if upd in (1, 80, 160, 240, n_updates):
            pphs, safes, sheds = [], [], []
            for sc_s in (0.60, 1.00, 1.80):
                c_s = 83.4 * sc_s
                e_s = 64.9 * sc_s
                k_s = 2.1525 * sc_s
                v_s = t100_v * (sc_s ** 0.12)
                p_s = 12.4 * (sc_s ** 1.5)
                sp = {"empty_kg": e_s, "cap_kg": c_s, "nominal_kwh": k_s, "v_cruise": v_s, "v_up": 4.0, "v_dn": 4.0, "p_hover_kw": p_s}
                phi_s = transfer_phi_from_t100_anchor(phi_t100, sp, "SYNTH")
                for si_i in range(len(tr_sites)):
                    sc_v = 99.0
                    lp_v = 0
                    cp = 0.0
                    ct = 0.0
                    ok = True
                    qs = []
                    while lp_v < MAX_LAPS_TRAIN:
                        o13, _ = pack_physics_conditioned_obs(
                            sc_v, lp_v, MAX_LAPS_TRAIN, sd[si_i], sdh[si_i], ssl[si_i], sel[si_i], 3.5, sp, phi_s
                        )
                        m, _, _ = agent.predict(o13[None, :])
                        zn = m[0]
                        go_f = (math.tanh(float(zn[0])) >= 0.0) or (lp_v == 0)
                        if not go_f:
                            cp -= swap_cost
                            ct += TAU_SWAP_S
                            break
                        pr = float(_sigmoid(zn[1]))
                        sr = float(_sigmoid(zn[2]))
                        q = (0.52 + 0.48 * pr) * c_s
                        sm_v = 0.75 + 0.45 * sr
                        ts_v, ew_v = predict_lap_full(sd[si_i], sdh[si_i], ssl[si_i], sel[si_i], 3.5, q, sm_v, phi_s, lp_v + 1)
                        ds = float(pl.soc_drop(ew_v, sc_v, nominal_kwh=k_s))
                        sc_v = max(0.0, sc_v - ds)
                        lp_v += 1
                        qs.append(q)
                        ct += ts_v
                        cp += (
                            REV_YUAN_PER_TON_DEFAULT * (q / 1000.0)
                            - W_TIME_YUAN_H_DEFAULT * (ts_v / 3600.0)
                            - C_ELEC_YUAN_KWH_DEFAULT * (ew_v / 1000.0)
                        )
                        if sc_v < LOW_SOC_THRESHOLD_PCT:
                            cp -= LOW_SOC_FORCED_LAND_PENALTY_YUAN
                            ok = False
                            break
                        if lp_v >= MAX_LAPS_TRAIN:
                            cp -= swap_cost
                            ct += TAU_SWAP_S
                    pphs.append((cp / max(ct / 3600.0, 0.025)) / sc_s)
                    safes.append(100.0 if ok else 0.0)
                    sheds.append(100.0 if (len(qs) >= 2 and qs[-1] < 0.90 * float(np.mean(qs[:-1]))) else 0.0)
            mp, ms, msh = float(np.mean(pphs)), float(np.mean(safes)), float(np.mean(sheds))
            sc_sel = mp if ms >= 99.5 else mp - 6.0 * (100.0 - ms)
            if sc_sel > best_tr_score:
                best_tr_score = sc_sel
                best_sd = agent.state_dict()
            curve.append({"upd": upd, "eps": total_eps, "train_norm_pph": round(mp, 2), "train_safe_pct": round(ms, 1), "train_shed_pct": round(msh, 1)})
            print(f"[Ours_PhysCond upd={upd:3d} eps={total_eps:7d} {time.time()-t0:4.1f}s] normPPH={mp:6.1f} Safe={ms:5.1f}% Shed={msh:4.1f}%", flush=True)

    if best_sd is not None:
        agent.load_state_dict(best_sd)
    ckpt = EXP_DIR / "ours_physics_conditioned_universal_rl.npz"
    np.savez(ckpt, **agent.state_dict())
    return {
        "policy": "Ours_PhysicsConditioned_Universal_RL",
        "anchor_airframe": "T100",
        "synthetic_scale_range": [0.50, 2.20],
        "total_episodes": total_eps,
        "wall_s": round(time.time() - t0, 2),
        "curve": curve,
        "checkpoint": str(ckpt),
    }


def main() -> None:
    t0 = time.time()
    logs = {}
    logs["BlackBox_BC_NoPhysics"] = train_blackbox_bc(seed=42)
    logs["SingleMachine_PPO_T100"] = train_raw_ppo(
        "SingleMachine_PPO_T100", ["T100"], "single_machine_ppo_t100.npz", n_updates=260, seed=42
    )
    logs["Universal_PPO_NoPhysicsScale"] = train_raw_ppo(
        "Universal_PPO_NoPhysicsScale", ["T100", "T100S"], "universal_ppo_nophysics.npz", n_updates=260, seed=43
    )
    logs["Ours_PhysicsConditioned_Universal_RL"] = train_ours_physics_conditioned(n_updates=380, seed=44)
    logs["total_train_wall_s"] = round(time.time() - t0, 2)
    (EXP_DIR / "training_logs.json").write_text(json.dumps(logs, indent=2) + "\n")
    print("ALL_4_POLICIES_TRAINED_OK", f"wall={logs['total_train_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
