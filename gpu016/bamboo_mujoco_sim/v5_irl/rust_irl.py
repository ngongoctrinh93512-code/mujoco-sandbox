"""Layer 2: Exact 51-state Rust (1987) NFXP / MaxEnt-IRL Bellman solver & MLE.

Anchors utility scale directly in RMB (Yuan) via the physical battery swap
numeraire (c_bat = 10.66 RMB/cycle + c_fuel = 8.0 RMB = 18.66 RMB/cycle;
sensitivity c_swap = 10.66 RMB/cycle). Supports all three pay regimes
(piece_ton, per_lap, daily_wage), exact Newton-Kantorovich fixed-point
contraction (< 1e-7), Gauss-Hermite forward Markov rollout with exogenous
partial-pile completion hazard h_pile, multi-start L-BFGS-B MLE, and live
MuJoCo closed-loop policy callbacks.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

import physics_layer as pl

SOC_GRID: np.ndarray = np.linspace(0.0, 100.0, 51, dtype=np.float64)
N_STATES: int = len(SOC_GRID)
MAX_LAPS: int = 12
B_START_DEFAULT: float = 98.0
C_BAT_YUAN: float = 10.66
C_FUEL_YUAN: float = 8.00
C_SWAP_DEFAULT: float = C_BAT_YUAN + C_FUEL_YUAN  # 18.66 RMB / cycle
TAU_SWAP_S: float = 90.0
SIGMA_E_DEFAULT: float = 0.11
SIGMA_OBS_SOC: float = 4.5

# 5-point Gauss-Hermite quadrature nodes & weights for N(0, 1)
_GH_X = np.array([-2.02018287, -0.95857246, 0.0, 0.95857246, 2.02018287], dtype=np.float64)
_GH_W = np.array([0.01995324, 0.39361932, 0.94530872, 0.39361932, 0.01995324], dtype=np.float64)
_GH_W = _GH_W / _GH_W.sum()


def _extract_z_arrays(
    z_batch: Union[pd.DataFrame, Dict[str, Any]],
    phi: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract (tau_s, e_wh, payload_kg, b_start) arrays from DataFrame or dict."""
    if isinstance(z_batch, pd.DataFrame):
        def _col(names: Sequence[str], default: Optional[float] = None) -> Optional[np.ndarray]:
            for nm in names:
                if nm in z_batch.columns:
                    return z_batch[nm].to_numpy(dtype=np.float64)
            if default is not None:
                return np.full(len(z_batch), default, dtype=np.float64)
            return None

        tau = _col(["tau_s"])
        e_wh = _col(["e_wh"])
        q = _col(["payload_per_lap_kg", "payload_kg"], default=min(72.7, float(phi.get("cap_kg", 93.4))))
        b_start = _col(["b_start", "battery_start_pct"], default=B_START_DEFAULT)

        if tau is None or e_wh is None:
            d_m = _col(["d_m", "range_m"], default=250.0)
            dh_m = _col(["dh_m"], default=0.0)
            sl = _col(["slope_far_deg", "slope_far"], default=25.0)
            el = _col(["elev_base_m", "elev_base"], default=580.0)
            w = _col(["wind_ms"], default=1.13)
            w = np.where(np.isfinite(w), w, 1.13)
            q = np.where(np.isfinite(q), q, 70.0)
            tau_p, e_p = pl.predict_lap_physics(d_m, dh_m, sl, el, w, q, phi)
            if tau is None:
                tau = tau_p
            if e_wh is None:
                e_wh = e_p
    elif isinstance(z_batch, dict):
        tau_raw = z_batch.get("tau_s")
        e_raw = z_batch.get("e_wh")
        q_raw = z_batch.get("payload_per_lap_kg", z_batch.get("payload_kg"))
        b_raw = z_batch.get("b_start", z_batch.get("battery_start_pct", B_START_DEFAULT))

        if tau_raw is None or e_raw is None:
            d_m = np.atleast_1d(np.asarray(z_batch.get("d_m", z_batch.get("range_m", 250.0)), dtype=np.float64))
            dh_m = np.atleast_1d(np.asarray(z_batch.get("dh_m", 0.0), dtype=np.float64))
            sl = np.atleast_1d(np.asarray(z_batch.get("slope_far_deg", z_batch.get("slope_far", 25.0)), dtype=np.float64))
            el = np.atleast_1d(np.asarray(z_batch.get("elev_base_m", z_batch.get("elev_base", 580.0)), dtype=np.float64))
            w = np.atleast_1d(np.asarray(z_batch.get("wind_ms", 1.13), dtype=np.float64))
            q_arr = np.atleast_1d(np.asarray(q_raw if q_raw is not None else min(72.7, float(phi.get("cap_kg", 93.4))), dtype=np.float64))
            d_m, dh_m, sl, el, w, q_arr = np.broadcast_arrays(d_m, dh_m, sl, el, w, q_arr)
            tau_p, e_p = pl.predict_lap_physics(d_m, dh_m, sl, el, w, q_arr, phi)
            tau = np.asarray(tau_p, dtype=np.float64) if tau_raw is None else np.atleast_1d(np.asarray(tau_raw, dtype=np.float64))
            e_wh = np.asarray(e_p, dtype=np.float64) if e_raw is None else np.atleast_1d(np.asarray(e_raw, dtype=np.float64))
            q = q_arr
        else:
            tau = np.atleast_1d(np.asarray(tau_raw, dtype=np.float64))
            e_wh = np.atleast_1d(np.asarray(e_raw, dtype=np.float64))
            q = np.atleast_1d(np.asarray(q_raw if q_raw is not None else 70.0, dtype=np.float64))

        b_start = np.atleast_1d(np.asarray(b_raw, dtype=np.float64))
        tau, e_wh, q, b_start = np.broadcast_arrays(tau, e_wh, q, b_start)
    else:
        raise TypeError(f"Unsupported z_batch type: {type(z_batch)}")

    tau = np.maximum(np.asarray(tau, dtype=np.float64), 10.0)
    e_wh = np.maximum(np.asarray(e_wh, dtype=np.float64), 10.0)
    q = np.clip(np.asarray(q, dtype=np.float64), 5.0, 200.0)
    b_start = np.clip(np.asarray(b_start, dtype=np.float64), 10.0, 100.0)
    return tau, e_wh, q, b_start


def _build_transition_cache(
    e_wh: np.ndarray,
    b_start: np.ndarray,
    nominal_kwh: float,
    sigma_e: float = SIGMA_E_DEFAULT,
    build_T_det: bool = True,
) -> Dict[str, np.ndarray]:
    """Precompute interpolated SOC transitions & Gauss-Hermite rollout kernels."""
    B = len(e_wh)
    db = pl.soc_drop(e_wh[:, None], SOC_GRID[None, :], nominal_kwh=nominal_kwh)
    rem = SOC_GRID[None, :] - db
    bn = np.clip(rem, 0.0, 100.0)
    pos = bn / 2.0
    ilo = np.clip(np.floor(pos).astype(np.int32), 0, N_STATES - 2)
    fr = np.clip(pos - ilo, 0.0, 1.0)

    pos0 = np.clip(b_start / 2.0, 0.0, N_STATES - 1.0)
    i0 = np.clip(np.floor(pos0).astype(np.int32), 0, N_STATES - 2)
    f0 = np.clip(pos0 - i0, 0.0, 1.0)
    e0 = np.zeros((B, N_STATES), dtype=np.float64)
    e0[np.arange(B), i0] += 1.0 - f0
    e0[np.arange(B), i0 + 1] += f0

    ar = np.arange(B)[:, None]
    sr = np.arange(N_STATES)[None, :]

    T_det = None
    if build_T_det:
        T_det = np.zeros((B, N_STATES, N_STATES), dtype=np.float64)
        T_det[ar, sr, ilo] += 1.0 - fr
        T_det[ar, sr, ilo + 1] += fr

    P_roll = np.zeros((B, N_STATES, N_STATES), dtype=np.float64)
    if sigma_e > 1e-6:
        for x_n, w_n in zip(_GH_X, _GH_W):
            dbs = pl.soc_drop((e_wh * math.exp(sigma_e * float(x_n)))[:, None], SOC_GRID[None, :], nominal_kwh=nominal_kwh)
            ps = np.clip(SOC_GRID[None, :] - dbs, 0.0, 100.0) / 2.0
            il = np.clip(np.floor(ps).astype(np.int32), 0, N_STATES - 2)
            f = np.clip(ps - il, 0.0, 1.0)
            P_roll[ar, il, sr] += float(w_n) * (1.0 - f)
            P_roll[ar, il + 1, sr] += float(w_n) * f
    else:
        P_roll[ar, ilo, sr] += 1.0 - fr
        P_roll[ar, ilo + 1, sr] += fr

    out = {
        "rem": rem,
        "b_next": bn,
        "idx_lo": ilo,
        "frac": fr,
        "e0": e0,
        "P_roll": P_roll,
    }
    if T_det is not None:
        out["T_det"] = T_det
    return out


def _solve_bellman_core(
    tau_s: np.ndarray,
    e_wh: np.ndarray,
    q_kg: np.ndarray,
    cache: Dict[str, np.ndarray],
    theta: Dict[str, Any],
    regime: str,
    c_swap: float,
    tol: float = 1e-7,
    V_init: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Solve 51-state Rust Bellman fixed point & forward Markov rollout on a batch."""
    B = len(tau_s)
    rev_param = float(theta["rev_param"])
    w_time = float(theta["w_time"])
    c_elec = float(theta["c_elec"])
    lam_risk = float(theta["lambda_risk"])
    b_safe = float(theta["b_safe"])
    s_risk = max(float(theta["s_risk"]), 0.5)
    sigma_eps = max(float(theta["sigma_eps"]), 0.2)
    h_pile = float(np.clip(theta.get("h_pile", theta.get("p_site_end", 0.02)), 0.0, 0.5))
    beta = float(np.clip(theta.get("beta", 0.95), 0.5, 0.995))
    tau_swap = float(theta.get("tau_swap_s", TAU_SWAP_S))

    rem = cache["rem"]
    idx_lo = cache["idx_lo"]
    frac = cache["frac"]
    e0 = cache["e0"]
    P_roll = cache["P_roll"]
    T_det = cache.get("T_det")

    if regime == "piece_ton":
        rev = rev_param * (q_kg / 1000.0)
        u0_flow = np.full((B, N_STATES), -c_swap - w_time * (tau_swap / 3600.0), dtype=np.float64)
    elif regime == "per_lap":
        rev = np.full(B, rev_param, dtype=np.float64)
        u0_flow = np.full((B, N_STATES), -c_swap - w_time * (tau_swap / 3600.0), dtype=np.float64)
    elif regime == "daily_wage":
        # Zero marginal ton/lap revenue; flat sortie task bonus on completion (independent of q, L, SOC)
        rev = np.zeros(B, dtype=np.float64)
        u0_flow = np.full((B, N_STATES), -c_swap - w_time * (tau_swap / 3600.0) + rev_param, dtype=np.float64)
    else:
        raise ValueError(f"Unknown pay regime {regime!r}")

    z_risk = np.clip((b_safe - rem) / s_risk, -25.0, 35.0)
    sp_risk = np.logaddexp(0.0, z_risk)
    u1 = (
        rev[:, None]
        - w_time * (tau_s[:, None] / 3600.0)
        - c_elec * (e_wh[:, None] / 1000.0)
        - lam_risk * (sp_risk ** 2)
    )

    arangeB = np.arange(B)
    rows = arangeB[:, None]
    if V_init is not None:
        V = V_init.copy()
        vi_steps = 4
    else:
        V = np.zeros((B, N_STATES), dtype=np.float64)
        vi_steps = 25

    # Warm-up Value Iteration steps
    for _ in range(vi_steps):
        EV_next = (1.0 - frac) * V[rows, idx_lo] + frac * V[rows, idx_lo + 1]
        V_b0 = np.einsum("bs,bs->b", e0, V)
        v1 = u1 + beta * EV_next
        v0 = u0_flow + beta * V_b0[:, None]
        m = np.maximum(v1, v0)
        V = m + sigma_eps * np.log(np.exp((v1 - m) / sigma_eps) + np.exp((v0 - m) / sigma_eps))

    # Exact Newton-Kantorovich (NFXP) steps to < 1e-8
    max_resid = float("inf")
    if T_det is not None:
        eye_S = np.eye(N_STATES, dtype=np.float64)[None, :, :]
        for _ in range(8):
            EV_next = (1.0 - frac) * V[rows, idx_lo] + frac * V[rows, idx_lo + 1]
            V_b0 = np.einsum("bs,bs->b", e0, V)
            v1 = u1 + beta * EV_next
            v0 = u0_flow + beta * V_b0[:, None]
            m = np.maximum(v1, v0)
            T_V = m + sigma_eps * np.log(np.exp((v1 - m) / sigma_eps) + np.exp((v0 - m) / sigma_eps))
            diff = T_V - V
            max_resid = float(np.max(np.abs(diff)))
            if max_resid < tol:
                V = T_V
                break
            p_c = expit(np.clip((v1 - v0) / sigma_eps, -40.0, 40.0))
            J = beta * (p_c[:, :, None] * T_det + (1.0 - p_c)[:, :, None] * e0[:, None, :])
            delta = np.linalg.solve(eye_S - J, diff[..., None])[..., 0]
            V = V + delta

    # Fallback contraction iterations if needed
    if max_resid >= tol:
        for _ in range(400):
            EV_next = (1.0 - frac) * V[rows, idx_lo] + frac * V[rows, idx_lo + 1]
            V_b0 = np.einsum("bs,bs->b", e0, V)
            v1 = u1 + beta * EV_next
            v0 = u0_flow + beta * V_b0[:, None]
            m = np.maximum(v1, v0)
            V_new = m + sigma_eps * np.log(np.exp((v1 - m) / sigma_eps) + np.exp((v0 - m) / sigma_eps))
            max_resid = float(np.max(np.abs(V_new - V)))
            V = V_new
            if max_resid < tol:
                break

    EV_next = (1.0 - frac) * V[rows, idx_lo] + frac * V[rows, idx_lo + 1]
    V_b0 = np.einsum("bs,bs->b", e0, V)
    v1 = u1 + beta * EV_next
    v0 = u0_flow + beta * V_b0[:, None]
    max_resid = float(
        np.max(
            np.abs(
                np.maximum(v1, v0)
                + sigma_eps * np.log(np.exp((v1 - np.maximum(v1, v0)) / sigma_eps) + np.exp((v0 - np.maximum(v1, v0)) / sigma_eps))
                - V
            )
        )
    )

    p_cont = np.where(rem <= 0.0, 0.0, expit(np.clip((v1 - v0) / sigma_eps, -40.0, 40.0)))

    # Forward Markov rollout from b_start across k = 1..MAX_LAPS
    pi = e0.copy()
    lap_pmf = np.zeros((B, MAX_LAPS), dtype=np.float64)
    stop_dists = np.zeros((B, MAX_LAPS, N_STATES), dtype=np.float64)
    for k in range(MAX_LAPS):
        pi_next = np.matmul(P_roll, pi[..., None])[..., 0]
        p_surv = np.zeros_like(p_cont) if k == MAX_LAPS - 1 else (1.0 - h_pile) * p_cont
        stop_mass = pi_next * (1.0 - p_surv)
        lap_pmf[:, k] = stop_mass.sum(axis=1)
        stop_dists[:, k, :] = stop_mass
        pi = pi_next * p_surv

    row_sums = np.maximum(lap_pmf.sum(axis=1, keepdims=True), 1e-12)
    lap_pmf = lap_pmf / row_sums
    stop_dists = stop_dists / row_sums[:, :, None]

    laps_k = np.arange(1, MAX_LAPS + 1, dtype=np.float64)[None, :]
    expected_laps = (lap_pmf * laps_k).sum(axis=1)
    soc_end_dist = stop_dists.sum(axis=1)
    expected_soc_end = (soc_end_dist * SOC_GRID[None, :]).sum(axis=1)
    expected_energy_wh = expected_laps * e_wh

    sortie_fin_cost = (
        c_swap
        + w_time * ((expected_laps * tau_s + tau_swap) / 3600.0)
        + c_elec * (expected_energy_wh / 1000.0)
    )
    if regime == "daily_wage":
        expected_gross_rev = np.full(B, rev_param, dtype=np.float64)
    else:
        expected_gross_rev = expected_laps * rev

    expected_net_profit = expected_gross_rev - sortie_fin_cost
    expected_tons = np.maximum(expected_laps * q_kg / 1000.0, 1e-5)
    c_uav_endogenous = sortie_fin_cost / expected_tons

    return {
        "V": V,
        "v1": v1,
        "v0": v0,
        "p_cont": p_cont,
        "p_continue": p_cont,
        "lap_pmf": lap_pmf,
        "stop_dists": stop_dists,
        "stop_soc_dist": soc_end_dist,
        "expected_laps": expected_laps,
        "expected_soc_end": expected_soc_end,
        "expected_energy_wh": expected_energy_wh,
        "expected_net_profit_yuan": expected_net_profit,
        "expected_gross_rev_yuan": expected_gross_rev,
        "c_uav_endogenous_yuan_t": c_uav_endogenous,
        "bellman_residual": np.full(B, max_resid, dtype=np.float64),
    }


def solve_bellman(
    z_batch: Union[pd.DataFrame, Dict[str, Any]],
    phi: Dict[str, Any],
    theta: Dict[str, Any],
    regime: Optional[str] = None,
    c_swap: Optional[float] = None,
    nominal_kwh: Optional[float] = None,
    sigma_e: float = SIGMA_E_DEFAULT,
    chunk_size: int = 2048,
    tol: float = 1e-7,
) -> Dict[str, np.ndarray]:
    """Solve 51-state Rust (1987) Bellman & Markov rollout in chunks."""
    tau_s, e_wh, q_kg, b_start = _extract_z_arrays(z_batch, phi)
    reg = str(regime if regime is not None else theta.get("regime", "piece_ton"))
    cs = float(c_swap if c_swap is not None else theta.get("c_swap", C_SWAP_DEFAULT))
    nom_kwh = float(nominal_kwh if nominal_kwh is not None else phi.get("nominal_kwh", 2.1525))

    n = len(tau_s)
    if n == 0:
        raise ValueError("Empty z_batch passed to solve_bellman")

    chunks: List[Dict[str, np.ndarray]] = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        cache = _build_transition_cache(e_wh[start:end], b_start[start:end], nom_kwh, sigma_e=sigma_e, build_T_det=True)
        out_c = _solve_bellman_core(tau_s[start:end], e_wh[start:end], q_kg[start:end], cache, theta, reg, cs, tol=tol)
        chunks.append(out_c)

    if len(chunks) == 1:
        res = chunks[0]
    else:
        res = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0].keys()}
    res["bellman_max_residual"] = float(np.max(res["bellman_residual"]))
    return res


def _unpack_theta(x: np.ndarray, regime: str, c_swap: float, beta: float) -> Dict[str, Any]:
    return {
        "regime": regime,
        "c_swap": float(c_swap),
        "c_bat_yuan": C_BAT_YUAN,
        "beta": float(beta),
        "rev_param": float(x[0]),
        "w_time": float(x[1]),
        "c_elec": float(x[2]),
        "lambda_risk": float(x[3]),
        "b_safe": float(x[4]),
        "s_risk": float(x[5]),
        "sigma_eps": float(x[6]),
        "h_pile": float(x[7]),
        "p_site_end": float(x[7]),
        "tau_swap_s": TAU_SWAP_S,
    }


def _regime_bounds_and_starts(regime: str, c_swap: float) -> Tuple[List[Tuple[float, float]], List[List[float]]]:
    # [rev_param, w_time, c_elec, lambda_risk, b_safe, s_risk, sigma_eps, h_pile]
    if regime == "piece_ton":
        bnds = [(60.0, 480.0), (15.0, 125.0), (0.30, 4.00), (0.20, 25.0), (14.0, 38.0), (2.0, 9.0), (0.8, 10.0), (0.002, 0.12)]
        starts = [
            [220.0, 55.0, 0.85, 1.5, 22.0, 6.0, 4.0, 0.015],
            [150.0, 45.0, 1.20, 3.0, 25.0, 5.0, 3.0, 0.025],
            [300.0, 65.0, 0.65, 2.0, 20.0, 6.5, 4.5, 0.010],
        ]
    elif regime == "per_lap":
        bnds = [(4.0, 36.0), (15.0, 125.0), (0.30, 4.00), (0.20, 25.0), (14.0, 38.0), (2.0, 9.0), (0.8, 10.0), (0.002, 0.12)]
        starts = [
            [18.0, 55.0, 0.85, 1.5, 22.0, 6.0, 4.0, 0.015],
            [12.0, 45.0, 1.20, 3.0, 25.0, 5.0, 3.0, 0.025],
            [25.0, 65.0, 0.65, 2.0, 20.0, 6.5, 4.5, 0.010],
        ]
    elif regime == "daily_wage":
        bnds = [(0.0, 25.0), (15.0, 125.0), (0.30, 4.00), (0.20, 25.0), (14.0, 38.0), (2.0, 9.0), (0.8, 10.0), (0.002, 0.12)]
        starts = [
            [8.0, 55.0, 0.85, 1.5, 22.0, 6.0, 4.0, 0.015],
            [2.0, 45.0, 1.20, 3.0, 25.0, 5.0, 3.0, 0.025],
            [15.0, 65.0, 0.65, 2.0, 20.0, 6.5, 4.5, 0.010],
        ]
    else:
        raise ValueError(f"Unknown pay regime {regime!r}")
    return bnds, starts


def fit_rust_irl(
    df_train: pd.DataFrame,
    phi: Dict[str, Any],
    regime: str = "piece_ton",
    c_swap: float = C_SWAP_DEFAULT,
    beta: float = 0.95,
    max_sample: int = 12000,
    seed: int = 42,
    sigma_e: float = SIGMA_E_DEFAULT,
    sigma_obs_soc: float = SIGMA_OBS_SOC,
) -> Dict[str, Any]:
    """Estimate structural RMB parameters via multi-start Rust (1987) NFXP MLE."""
    work = df_train.copy()
    if "model" in work.columns and "model" in phi:
        work = work[work["model"] == phi["model"]]
    work = work[
        work["platform_laps"].notna()
        & work["platform_laps"].between(1, MAX_LAPS)
        & work["battery_has_measurement"].fillna(False)
        & (work["battery_start_pct"] > work["battery_end_pct"])
        & work["battery_start_pct"].between(10.0, 100.0)
        & work["battery_end_pct"].between(0.0, 99.0)
    ].copy()
    q_col = "payload_per_lap_kg" if "payload_per_lap_kg" in work.columns else "payload_kg"
    if q_col in work.columns:
        work = work[work[q_col].notna() & work[q_col].between(15.0, 135.0)]

    if len(work) < 50:
        raise ValueError(f"Insufficient valid battery+lap sorties ({len(work)}) for fit_rust_irl")
    if len(work) > max_sample:
        work = work.sample(n=max_sample, random_state=seed)

    tau_s, e_wh, q_kg, b_start = _extract_z_arrays(work, phi)
    L_obs = np.clip(work["platform_laps"].to_numpy(dtype=np.int32), 1, MAX_LAPS)
    b_end = work["battery_end_pct"].to_numpy(dtype=np.float64)
    nom_kwh = float(phi.get("nominal_kwh", 2.1525))
    n_obs = len(L_obs)

    # Chunk transition caches to keep RAM light and BLAS L3-hot
    chunk_sz = 1500
    caches: List[Tuple[int, int, Dict[str, np.ndarray]]] = []
    v_warms: List[Optional[np.ndarray]] = []
    for st in range(0, n_obs, chunk_sz):
        en = min(st + chunk_sz, n_obs)
        caches.append((st, en, _build_transition_cache(e_wh[st:en], b_start[st:en], nom_kwh, sigma_e=sigma_e, build_T_det=True)))
        v_warms.append(None)

    G_obs = np.exp(-0.5 * ((b_end[:, None] - SOC_GRID[None, :]) / sigma_obs_soc) ** 2) / (
        math.sqrt(2.0 * math.pi) * sigma_obs_soc
    )
    # Normalize over grid so discrete density sums neatly
    G_obs = G_obs * 2.0

    def _eval_nll(x: np.ndarray, return_details: bool = False) -> Union[float, Tuple[float, float, np.ndarray, np.ndarray]]:
        th = _unpack_theta(x, regime, c_swap, beta)
        ll_joint = 0.0
        ll_laps = 0.0
        exp_laps_all = np.empty(n_obs, dtype=np.float64) if return_details else None
        exp_soc_all = np.empty(n_obs, dtype=np.float64) if return_details else None

        v_b0_sum = 0.0
        for idx_c, (st, en, c_blk) in enumerate(caches):
            out = _solve_bellman_core(tau_s[st:en], e_wh[st:en], q_kg[st:en], c_blk, th, regime, c_swap, V_init=v_warms[idx_c])
            v_warms[idx_c] = out["V"]
            v_b0_sum += float(np.sum(np.einsum("bs,bs->b", c_blk["e0"], out["V"])))
            L_blk = L_obs[st:en] - 1
            ar = np.arange(en - st)
            stop_L = out["stop_dists"][ar, L_blk, :]
            p_joint = np.clip(np.sum(stop_L * G_obs[st:en], axis=1), 1e-12, 1.0)
            ll_joint += float(np.sum(np.log(p_joint)))
            if return_details:
                p_l = np.clip(out["lap_pmf"][ar, L_blk], 1e-12, 1.0)
                ll_laps += float(np.sum(np.log(p_l)))
                exp_laps_all[st:en] = out["expected_laps"]
                exp_soc_all[st:en] = out["expected_soc_end"]

        if not np.isfinite(ll_joint):
            return 1e12
        if return_details:
            return -ll_joint, ll_laps, exp_laps_all, exp_soc_all  # type: ignore[return-value]
        return -ll_joint

    bnds, starts = _regime_bounds_and_starts(regime, c_swap)
    best_init = None
    total_fev = 0
    for idx_s, x0 in enumerate(starts):
        res0 = minimize(
            lambda x: _eval_nll(x, False),
            x0=np.asarray(x0, dtype=np.float64),
            method="L-BFGS-B",
            bounds=bnds,
            options={"maxiter": 12 if idx_s > 0 else 20, "ftol": 1e-6},
        )
        total_fev += int(res0.nfev)
        if best_init is None or float(res0.fun) < float(best_init.fun):
            best_init = res0
    best_res = minimize(
        lambda x: _eval_nll(x, False),
        x0=best_init.x.copy(),
        method="L-BFGS-B",
        bounds=bnds,
        options={"maxiter": 40, "ftol": 1e-7},
    )
    best_res.nfev = int(best_res.nfev) + total_fev

    assert best_res is not None
    x_hat = best_res.x.copy()
    nll_joint, ll_laps, exp_laps_tr, exp_soc_tr = _eval_nll(x_hat, return_details=True)  # type: ignore[misc]
    ll_joint = -float(nll_joint)
    k_params = len(x_hat)
    bic = -2.0 * ll_joint + k_params * math.log(n_obs)

    # Diagonal finite-difference Hessian SEs (with curvature floor guard)
    se_arr = np.full(k_params, np.nan, dtype=np.float64)
    for j in range(k_params):
        step = max(1e-3, 1e-3 * abs(x_hat[j]))
        xp = x_hat.copy(); xp[j] = min(bnds[j][1], x_hat[j] + step)
        xm = x_hat.copy(); xm[j] = max(bnds[j][0], x_hat[j] - step)
        h_p = xp[j] - x_hat[j]
        h_m = x_hat[j] - xm[j]
        if h_p > 1e-6 and h_m > 1e-6:
            fp = float(_eval_nll(xp, False))
            fm = float(_eval_nll(xm, False))
            d2 = (fp - 2.0 * nll_joint + fm) / (h_p * h_m)
            if d2 > 1e-6:
                se_arr[j] = 1.0 / math.sqrt(d2)

    theta_hat = _unpack_theta(x_hat, regime, c_swap, beta)
    param_names = ["rev_param", "w_time", "c_elec", "lambda_risk", "b_safe", "s_risk", "sigma_eps", "h_pile"]
    se_dict = {nm: (float(se_arr[i]) if np.isfinite(se_arr[i]) else None) for i, nm in enumerate(param_names)}

    # Compute mean V(b_start) & net profit at MLE for participation / IR audit
    sol_diag = solve_bellman(work, phi, theta_hat, regime=regime, c_swap=c_swap, sigma_e=sigma_e)
    pos0_d = np.clip(b_start / 2.0, 0.0, N_STATES - 1.0)
    i0_d = np.clip(np.floor(pos0_d).astype(np.int32), 0, N_STATES - 2)
    f0_d = np.clip(pos0_d - i0_d, 0.0, 1.0)
    ar_d = np.arange(n_obs)
    v_bstart = (1.0 - f0_d) * sol_diag["V"][ar_d, i0_d] + f0_d * sol_diag["V"][ar_d, i0_d + 1]
    mean_v_bstart = float(np.mean(v_bstart))
    mean_net_profit = float(np.mean(sol_diag["expected_net_profit_yuan"]))

    if regime == "piece_ton":
        rev_interp = f"计件按吨 {theta_hat['rev_param']:.1f} 元/吨 (72kg 约 {theta_hat['rev_param']*0.072:.1f} 元/趟)"
    elif regime == "per_lap":
        rev_interp = f"按趟计酬 {theta_hat['rev_param']:.1f} 元/趟 (对载重 q 边际收益无响应)"
    else:
        rev_interp = f"固定日薪制 (边际 0 元/趟, 完单奖励 {theta_hat['rev_param']:.1f} 元/架次)"

    return {
        "regime": regime,
        "c_swap_yuan": float(c_swap),
        "n_train": int(n_obs),
        "ll_joint": float(ll_joint),
        "ll_laps": float(ll_laps),
        "bic": float(bic),
        "laps_mae_train": float(np.mean(np.abs(exp_laps_tr - L_obs))),
        "soc_mae_train": float(np.mean(np.abs(exp_soc_tr - b_end))),
        "mean_V_bstart_yuan": mean_v_bstart,
        "mean_net_profit_yuan": mean_net_profit,
        "ir_satisfied": bool(mean_v_bstart >= 0.0 and mean_net_profit >= 0.0),
        "converged": bool(best_res.success),
        "n_fev": int(best_res.nfev),
        "theta": theta_hat,
        "se": se_dict,
        "economic_interp": {
            "pay_regime_desc": rev_interp,
            "w_time_yuan_h": float(theta_hat["w_time"]),
            "c_elec_yuan_kwh": float(theta_hat["c_elec"]),
            "b_safe_pct": float(theta_hat["b_safe"]),
            "sigma_eps_yuan": float(theta_hat["sigma_eps"]),
            "h_pile_per_lap": float(theta_hat["h_pile"]),
        },
    }


def evaluate_log_likelihood(
    df_eval: pd.DataFrame,
    phi: Dict[str, Any],
    theta: Dict[str, Any],
    sigma_e: float = SIGMA_E_DEFAULT,
    sigma_obs_soc: float = SIGMA_OBS_SOC,
) -> Dict[str, Any]:
    """Evaluate out-of-sample LL_joint, LL_laps, laps_mae, soc_mae without refitting."""
    work = df_eval[
        df_eval["platform_laps"].notna()
        & df_eval["platform_laps"].between(1, MAX_LAPS)
        & df_eval["battery_has_measurement"].fillna(False)
        & (df_eval["battery_start_pct"] > df_eval["battery_end_pct"])
        & df_eval["battery_start_pct"].between(10.0, 100.0)
        & df_eval["battery_end_pct"].between(0.0, 99.0)
    ].copy()
    q_col = "payload_per_lap_kg" if "payload_per_lap_kg" in work.columns else "payload_kg"
    if q_col in work.columns:
        work = work[work[q_col].notna() & work[q_col].between(15.0, 135.0)]

    out = solve_bellman(work, phi, theta, sigma_e=sigma_e)
    L_obs = np.clip(work["platform_laps"].to_numpy(dtype=np.int32), 1, MAX_LAPS) - 1
    b_end = work["battery_end_pct"].to_numpy(dtype=np.float64)
    ar = np.arange(len(work))

    G_obs = np.exp(-0.5 * ((b_end[:, None] - SOC_GRID[None, :]) / sigma_obs_soc) ** 2) / (
        math.sqrt(2.0 * math.pi) * sigma_obs_soc
    ) * 2.0
    stop_L = out["stop_dists"][ar, L_obs, :]
    p_joint = np.clip(np.sum(stop_L * G_obs, axis=1), 1e-12, 1.0)
    p_laps = np.clip(out["lap_pmf"][ar, L_obs], 1e-12, 1.0)

    return {
        "n_eval": int(len(work)),
        "ll_joint": float(np.sum(np.log(p_joint))),
        "ll_laps": float(np.sum(np.log(p_laps))),
        "laps_mae": float(np.mean(np.abs(out["expected_laps"] - (L_obs + 1)))),
        "soc_mae": float(np.mean(np.abs(out["expected_soc_end"] - b_end))),
    }


def make_mujoco_policy_fn(
    route_dict: Dict[str, Any],
    phi: Dict[str, Any],
    theta: Dict[str, Any],
    regime: Optional[str] = None,
    c_swap: Optional[float] = None,
) -> Callable[[float, int, Optional[Dict[str, Any]]], Dict[str, Any]]:
    """Build live MuJoCo post-lap decision callback querying exact fitted Bellman values."""
    z_df = pd.DataFrame([{
        "d_m": float(route_dict.get("d_m", route_dict.get("range_m", 255.0))),
        "dh_m": float(route_dict.get("dh_m", -50.4)),
        "slope_far_deg": float(route_dict.get("slope_far_deg", route_dict.get("slope_far", 24.5))),
        "elev_base_m": float(route_dict.get("elev_base_m", route_dict.get("elev_base", 580.0))),
        "wind_ms": float(route_dict.get("wind_ms", 4.0)),
        "payload_kg": float(route_dict.get("payload_kg", route_dict.get("payload_per_lap_kg", 70.4))),
        "b_start": float(route_dict.get("b_start", B_START_DEFAULT)),
    }])
    sol = solve_bellman(z_df, phi, theta, regime=regime, c_swap=c_swap)
    v1_curve = sol["v1"][0]
    v0_curve = sol["v0"][0]
    p_cont_curve = sol["p_cont"][0]
    nom_kwh = float(phi.get("nominal_kwh", 2.1525))
    _, e_wh_nom = pl.predict_lap_physics(
        float(z_df["d_m"].iloc[0]),
        float(z_df["dh_m"].iloc[0]),
        float(z_df["slope_far_deg"].iloc[0]),
        float(z_df["elev_base_m"].iloc[0]),
        float(z_df["wind_ms"].iloc[0]),
        float(z_df["payload_kg"].iloc[0]),
        phi,
    )

    def _policy_fn(
        soc_pct: float,
        lap_idx: int = 1,
        lap_stats: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        soc_val = float(np.clip(soc_pct, 0.0, 100.0))
        v_c = float(np.interp(soc_val, SOC_GRID, v1_curve))
        v_s = float(np.interp(soc_val, SOC_GRID, v0_curve))
        p_c = float(np.interp(soc_val, SOC_GRID, p_cont_curve))
        e_est = float(lap_stats.get("lap_energy_wh", e_wh_nom)) if lap_stats else float(e_wh_nom)
        drop_next = float(pl.soc_drop(e_est, soc_val, nominal_kwh=nom_kwh))
        rem_soc = soc_val - drop_next
        feasible = rem_soc >= 2.0
        action = "continue" if (feasible and p_c >= 0.5 and v_c >= v_s) else "swap"
        return {
            "action": action,
            "v_cont": v_c,
            "v_swap": v_s,
            "p_cont": p_c if feasible else 0.0,
            "soc_pct": soc_val,
            "lap_idx": int(lap_idx),
            "delta_soc_next": drop_next,
            "projected_soc_next": rem_soc,
        }

    return _policy_fn
