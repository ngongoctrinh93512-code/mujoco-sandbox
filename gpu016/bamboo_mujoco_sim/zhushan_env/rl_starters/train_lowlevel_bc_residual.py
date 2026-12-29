"""Low-Level 10 Hz Expert Behavioral Cloning (BC) + 20 Hz MuJoCo Residual Controller.

Demonstrates the complete imitation-learning -> 3D physics residual-control pipeline:
  1. Streams real 10 Hz Zhushan pilot trajectories from
     expert_10hz/expert_trajectories_10hz.parquet (2,749 flights / 12.59M rows),
     splitting strictly by record_id (zero flight leakage) into train & val flights.
  2. Extracts (local_x_m, local_y_m, relative_height_m, vxy_ms, vup_ms, soc_raw,
     load_proxy_kg, is_loaded), constructs rotation-invariant target-heading state
     features and 0.5 s lookahead expert velocity commands (v_along, v_perp, v_up).
  3. Trains a lightweight pure-NumPy BC prior (--model ridge closed-form nonlinear
     basis regression in <1 s, or --model mlp 2-layer Tanh MLP + Adam) and saves
     weights to .npz.
  4. Wraps the BC prior into ResidualControlPolicy(ze.BasePilotPolicy) outputting
     bounded 4D residual actions [-1, 1]^4 = [dvx, dvy, dvz, anti_swing_gain_scale]
     with amplitude clipping, clearance floor, and swing-angle safety tapering.
  5. Executes a full 500 Hz MuJoCo 3D closed-loop sortie stepped at 20 Hz on a real
     FABDEM mountain site, reporting max swing angle, min clearance, flight duration,
     energy consumption, SOC drop, and safety pass status alongside a zero-residual
     reference run.

Example:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /data/bamboo_mujoco_sim/.venv/bin/python \
    /data/bamboo_mujoco_sim/zhushan_env/rl_starters/train_lowlevel_bc_residual.py \
    --max-flights 50 --model ridge
"""

from __future__ import annotations

import os

# Enforce single-threaded BLAS/OMP before importing numpy
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pyarrow.parquet as pq

SIM_ROOT = Path(__file__).resolve().parents[2]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

import zhushan_env as ze
from zhushan_env.spaces import (
    RESIDUAL_VEL_XY_MAX,
    RESIDUAL_VEL_Z_MAX,
)

EXPERT_COLUMNS: Tuple[str, ...] = (
    "record_id",
    "t_s",
    "local_x_m",
    "local_y_m",
    "relative_height_m",
    "vxy_ms",
    "vup_ms",
    "soc_raw",
    "load_proxy_kg",
    "is_loaded",
)

BC_FEATURE_NAMES: Tuple[str, ...] = (
    "dist_xy_norm",
    "dz_norm",
    "v_along_norm",
    "v_perp_norm",
    "vxy_norm",
    "vup_norm",
    "rel_height_norm",
    "soc_norm",
    "load_kg_norm",
    "is_loaded",
)
BC_FEAT_DIM: int = len(BC_FEATURE_NAMES)
BC_TARGET_NAMES: Tuple[str, ...] = ("cmd_v_along_ms", "cmd_v_perp_ms", "cmd_v_up_ms")

TRANSIT_PHASES: Tuple[str, ...] = ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A")


def resolve_expert_parquet_path(user_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve expert 10 Hz parquet path, handling both filename aliases gracefully."""
    candidates: List[Path] = []
    if user_path is not None:
        p = Path(user_path)
        candidates.append(p)
        if p.name == "expert_10hz_trajectories.parquet":
            candidates.append(p.with_name("expert_trajectories_10hz.parquet"))
        elif p.name == "expert_trajectories_10hz.parquet":
            candidates.append(p.with_name("expert_10hz_trajectories.parquet"))
    base = SIM_ROOT / "zhushan_env" / "expert_10hz"
    candidates.extend(
        [
            base / "expert_trajectories_10hz.parquet",
            base / "expert_10hz_trajectories.parquet",
        ]
    )
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Could not locate expert 10 Hz parquet; checked: {[str(c) for c in candidates]}")


def _clean_soc_series(soc_raw: np.ndarray) -> np.ndarray:
    """Forward/backward fill sparse SOC; if entirely missing, use smooth 95->25% progress proxy."""
    n = len(soc_raw)
    soc = soc_raw.astype(np.float64).copy()
    valid = np.isfinite(soc) & (soc >= 0.0) & (soc <= 100.0)
    if not np.any(valid):
        return np.linspace(95.0, 25.0, n, dtype=np.float64)
    idx = np.arange(n, dtype=np.float64)
    return np.interp(idx, idx[valid], soc[valid])


def build_feature_matrix_from_flight(
    t_s: np.ndarray,
    local_x: np.ndarray,
    local_y: np.ndarray,
    rel_h: np.ndarray,
    vxy: np.ndarray,
    vup: np.ndarray,
    soc_raw: np.ndarray,
    load_kg: np.ndarray,
    is_loaded: np.ndarray,
    lookahead_steps: int = 20,
    cmd_horizon_steps: int = 5,
    stride: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct heading-aligned (X, Y) supervision pairs for one 10 Hz expert flight."""
    order = np.argsort(t_s, kind="mergesort")
    t = t_s[order].astype(np.float64)
    x = local_x[order].astype(np.float64)
    y = local_y[order].astype(np.float64)
    z = rel_h[order].astype(np.float64)
    vxy_arr = np.nan_to_num(vxy[order].astype(np.float64), nan=0.0)
    vup_arr = np.clip(np.nan_to_num(vup[order].astype(np.float64), nan=0.0), -6.0, 6.0)
    soc = _clean_soc_series(soc_raw[order])
    load = np.clip(np.nan_to_num(load_kg[order].astype(np.float64), nan=0.0), 0.0, 120.0)
    loaded = is_loaded[order].astype(np.float64)

    n = len(t)
    if n <= lookahead_steps + 2:
        return np.empty((0, BC_FEAT_DIM), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    # Central/backward finite-difference horizontal velocity (m/s)
    dt = np.diff(t)
    dt_safe = np.where(dt > 1e-3, dt, 0.1)
    vx = np.zeros(n, dtype=np.float64)
    vy = np.zeros(n, dtype=np.float64)
    vx[1:] = np.clip(np.diff(x) / dt_safe, -16.0, 16.0)
    vy[1:] = np.clip(np.diff(y) / dt_safe, -16.0, 16.0)
    vx[0] = vx[1]
    vy[0] = vy[1]

    # Sample indices with valid lookahead window
    idx = np.arange(1, n - lookahead_steps, max(1, int(stride)))
    idx_la = idx + int(lookahead_steps)
    idx_cmd = idx + int(cmd_horizon_steps)

    # Reject large timestamp gaps inside the lookahead window
    dt_win = t[idx_la] - t[idx]
    good_time = (dt_win >= 0.5) & (dt_win <= 4.0)

    dx = x[idx_la] - x[idx]
    dy = y[idx_la] - y[idx]
    dz = z[idx_la] - z[idx]
    dist_xy = np.hypot(dx, dy)

    # Keep airborne / active flight samples (skip prolonged ground idle)
    active = good_time & ((vxy_arr[idx] >= 0.35) | (np.abs(vup_arr[idx]) >= 0.25) | (dist_xy >= 0.8))
    if not np.any(active):
        return np.empty((0, BC_FEAT_DIM), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    idx = idx[active]
    idx_cmd = idx_cmd[active]
    dx = dx[active]
    dy = dy[active]
    dz = dz[active]
    dist_xy = dist_xy[active]

    # Heading unit vector toward local lookahead waypoint (fallback to current velocity heading)
    ux = np.where(dist_xy > 1e-2, dx / np.maximum(dist_xy, 1e-2), 1.0)
    uy = np.where(dist_xy > 1e-2, dy / np.maximum(dist_xy, 1e-2), 0.0)

    v_along = vx[idx] * ux + vy[idx] * uy
    v_perp = -vx[idx] * uy + vy[idx] * ux

    # Target: expert short-horizon velocity command in the same heading-aligned frame
    y_along = vx[idx_cmd] * ux + vy[idx_cmd] * uy
    y_perp = -vx[idx_cmd] * uy + vy[idx_cmd] * ux
    y_up = vup_arr[idx_cmd]

    X = np.column_stack(
        [
            np.clip(dist_xy, 0.0, 30.0) / 30.0,
            np.clip(dz, -15.0, 15.0) / 15.0,
            np.clip(v_along, -15.0, 15.0) / 15.0,
            np.clip(v_perp, -10.0, 10.0) / 10.0,
            np.clip(vxy_arr[idx], 0.0, 15.0) / 15.0,
            np.clip(vup_arr[idx], -6.0, 6.0) / 6.0,
            np.clip(z[idx], 0.0, 150.0) / 100.0,
            np.clip(soc[idx], 0.0, 100.0) / 100.0,
            np.clip(load[idx], 0.0, 120.0) / 100.0,
            loaded[idx],
        ]
    ).astype(np.float64)
    Y = np.column_stack([y_along, y_perp, y_up]).astype(np.float64)
    return X, Y


def load_expert_bc_dataset(
    parquet_path: Path,
    max_flights: int = 50,
    val_ratio: float = 0.2,
    stride: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stream up to max_flights from 10 Hz parquet and split strictly by record_id."""
    t0 = time.perf_counter()
    pf = pq.ParquetFile(str(parquet_path))
    n_rg = pf.num_row_groups
    target_flights = int(max_flights) if int(max_flights) > 0 else 10**9

    flight_xy: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    rows_scanned = 0
    rgs_read = 0

    for rg_idx in range(n_rg):
        if len(flight_xy) >= target_flights:
            break
        tbl = pf.read_row_group(rg_idx, columns=list(EXPERT_COLUMNS))
        rgs_read += 1
        rows_scanned += tbl.num_rows
        df = tbl.to_pandas()
        for rid, grp in df.groupby("record_id", sort=False):
            rid_str = str(rid)
            if rid_str in flight_xy:
                continue
            if len(flight_xy) >= target_flights:
                break
            X_f, Y_f = build_feature_matrix_from_flight(
                t_s=grp["t_s"].to_numpy(),
                local_x=grp["local_x_m"].to_numpy(),
                local_y=grp["local_y_m"].to_numpy(),
                rel_h=grp["relative_height_m"].to_numpy(),
                vxy=grp["vxy_ms"].to_numpy(),
                vup=grp["vup_ms"].to_numpy(),
                soc_raw=grp["soc_raw"].to_numpy(),
                load_kg=grp["load_proxy_kg"].to_numpy(),
                is_loaded=grp["is_loaded"].to_numpy(),
                stride=stride,
            )
            if len(X_f) > 0:
                flight_xy[rid_str] = (X_f, Y_f)

    record_ids = sorted(flight_xy.keys())
    if len(record_ids) < 2:
        raise RuntimeError(f"Need at least 2 flights to split train/val, got {len(record_ids)}")

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(record_ids))
    n_val = max(1, int(round(len(record_ids) * float(val_ratio))))
    n_val = min(n_val, len(record_ids) - 1)
    val_ids = [record_ids[i] for i in perm[:n_val]]
    train_ids = [record_ids[i] for i in perm[n_val:]]

    X_train = np.vstack([flight_xy[r][0] for r in train_ids])
    Y_train = np.vstack([flight_xy[r][1] for r in train_ids])
    X_val = np.vstack([flight_xy[r][0] for r in val_ids])
    Y_val = np.vstack([flight_xy[r][1] for r in val_ids])

    return {
        "X_train": X_train,
        "Y_train": Y_train,
        "X_val": X_val,
        "Y_val": Y_val,
        "train_record_ids": train_ids,
        "val_record_ids": val_ids,
        "n_flights_loaded": len(record_ids),
        "rows_scanned": int(rows_scanned),
        "row_groups_read": int(rgs_read),
        "load_wall_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Pure-NumPy BC Models: Nonlinear Ridge Regression & 2-Layer MLP
# ---------------------------------------------------------------------------
def _expand_ridge_basis(x_norm: np.ndarray) -> np.ndarray:
    """Build nonlinear feature basis [x, x^2, tanh(x), 1] for expressive closed-form Ridge BC."""
    x2 = np.asarray(x_norm, dtype=np.float64)
    if x2.ndim == 1:
        x2 = x2[None, :]
    ones = np.ones((x2.shape[0], 1), dtype=np.float64)
    return np.hstack([x2, x2 * x2, np.tanh(x2), ones])


def fit_ridge_bc(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    alpha: float = 10.0,
) -> Dict[str, np.ndarray]:
    x_mean = np.mean(X_train, axis=0)
    x_std = np.where(np.std(X_train, axis=0) > 1e-6, np.std(X_train, axis=0), 1.0)
    Xn = (X_train - x_mean) / x_std
    Phi = _expand_ridge_basis(Xn)
    d = Phi.shape[1]
    reg = float(alpha) * np.eye(d, dtype=np.float64)
    reg[-1, -1] = 0.0  # Do not regularize bias term
    W = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ Y_train)
    return {
        "model_type": np.array("ridge"),
        "x_mean": x_mean,
        "x_std": x_std,
        "ridge_W": W,
    }


def fit_mlp_bc(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    hidden_dim: int = 48,
    epochs: int = 12,
    batch_size: int = 512,
    lr: float = 3e-3,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    x_mean = np.mean(X_train, axis=0)
    x_std = np.where(np.std(X_train, axis=0) > 1e-6, np.std(X_train, axis=0), 1.0)
    Xn = (X_train - x_mean) / x_std

    d_in = Xn.shape[1]
    d_out = Y_train.shape[1]
    W1 = rng.normal(0.0, math.sqrt(2.0 / (d_in + hidden_dim)), size=(d_in, hidden_dim))
    b1 = np.zeros(hidden_dim, dtype=np.float64)
    W2 = rng.normal(0.0, math.sqrt(2.0 / (hidden_dim + hidden_dim)), size=(hidden_dim, hidden_dim))
    b2 = np.zeros(hidden_dim, dtype=np.float64)
    W3 = rng.normal(0.0, 0.05, size=(hidden_dim, d_out))
    b3 = np.mean(Y_train, axis=0)

    params = {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3}
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    step = 0
    n = Xn.shape[0]

    for _ in range(int(epochs)):
        perm = rng.permutation(n)
        for start in range(0, n, int(batch_size)):
            mb = perm[start : start + int(batch_size)]
            xb = Xn[mb]
            yb = Y_train[mb]
            bsz = float(len(mb))

            h1 = np.tanh(xb @ W1 + b1)
            h2 = np.tanh(h1 @ W2 + b2)
            pred = h2 @ W3 + b3
            d_out_g = (pred - yb) * (2.0 / bsz)

            grads = {
                "W3": h2.T @ d_out_g,
                "b3": np.sum(d_out_g, axis=0),
            }
            dz2 = (d_out_g @ W3.T) * (1.0 - h2 * h2)
            grads["W2"] = h1.T @ dz2
            grads["b2"] = np.sum(dz2, axis=0)
            dz1 = (dz2 @ W2.T) * (1.0 - h1 * h1)
            grads["W1"] = xb.T @ dz1
            grads["b1"] = np.sum(dz1, axis=0)

            step += 1
            bc1 = 1.0 - 0.9 ** step
            bc2 = 1.0 - 0.999 ** step
            for k, p in params.items():
                g = grads[k]
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * (g * g)
                p -= lr * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + 1e-8)

    return {
        "model_type": np.array("mlp"),
        "x_mean": x_mean,
        "x_std": x_std,
        "mlp_W1": W1,
        "mlp_b1": b1,
        "mlp_W2": W2,
        "mlp_b2": b2,
        "mlp_W3": W3,
        "mlp_b3": b3,
    }


def predict_bc_velocity(weights: Dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(X, dtype=np.float64)
    single = x_arr.ndim == 1
    if single:
        x_arr = x_arr[None, :]
    xn = (x_arr - weights["x_mean"]) / weights["x_std"]
    mtype = str(weights["model_type"].item()) if hasattr(weights["model_type"], "item") else str(weights["model_type"])
    if mtype == "ridge":
        out = _expand_ridge_basis(xn) @ weights["ridge_W"]
    elif mtype == "mlp":
        h1 = np.tanh(xn @ weights["mlp_W1"] + weights["mlp_b1"])
        h2 = np.tanh(h1 @ weights["mlp_W2"] + weights["mlp_b2"])
        out = h2 @ weights["mlp_W3"] + weights["mlp_b3"]
    else:
        raise ValueError(f"Unknown BC model_type: {mtype!r}")
    return out[0] if single else out


def evaluate_bc_fit(weights: Dict[str, np.ndarray], X_val: np.ndarray, Y_val: np.ndarray) -> Dict[str, float]:
    pred = predict_bc_velocity(weights, X_val)
    err = pred - Y_val
    mae = np.mean(np.abs(err), axis=0)
    rmse = np.sqrt(np.mean(err * err, axis=0))

    def _r2(y_true: np.ndarray, y_hat: np.ndarray) -> float:
        ss_res = float(np.sum((y_true - y_hat) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-12)

    vxy_true = np.hypot(Y_val[:, 0], Y_val[:, 1])
    vxy_pred = np.hypot(pred[:, 0], pred[:, 1])
    vxy_mae = float(np.mean(np.abs(vxy_pred - vxy_true)))
    vxy_rmse = float(np.sqrt(np.mean((vxy_pred - vxy_true) ** 2)))

    return {
        "val_samples": int(len(X_val)),
        "val_mae_v_along_ms": round(float(mae[0]), 4),
        "val_mae_v_perp_ms": round(float(mae[1]), 4),
        "val_mae_v_up_ms": round(float(mae[2]), 4),
        "val_mae_vxy_ms": round(vxy_mae, 4),
        "val_rmse_vxy_ms": round(vxy_rmse, 4),
        "val_rmse_v_up_ms": round(float(rmse[2]), 4),
        "val_r2_v_along": round(_r2(Y_val[:, 0], pred[:, 0]), 4),
        "val_r2_v_up": round(_r2(Y_val[:, 2], pred[:, 2]), 4),
    }


# ---------------------------------------------------------------------------
# 20 Hz MuJoCo Residual Policy Wrapper (BasePilotPolicy)
# ---------------------------------------------------------------------------
class ResidualControlPolicy(ze.BasePilotPolicy):
    """BasePilotPolicy wrapping BC velocity prior into bounded 20 Hz MuJoCo 4D residual control.

    Outputs normalized 4D residual actions in [-1, 1]^4:
      [dvx_norm, dvy_norm, dvz_norm, anti_swing_gain_scale]
    with:
      - Strict amplitude clipping (default <= 0.25 XY, <= 0.20 Z) so residual guidance
        smoothly refines transit velocity without destabilizing the SE(3)+ZVD anti-swing loop.
      - Precision-phase gating (zero velocity residual during hooking, lift-off, settle, landing).
      - Low-clearance floor (no downward dvz when clearance < 8.0 m).
      - Swing-angle safety taper (reduces velocity residual & boosts anti-swing damping as swing grows).
    """

    name: str = "BCResidualControlPolicy"

    def __init__(
        self,
        bc_weights: Dict[str, np.ndarray],
        alpha_xy: float = 0.22,
        alpha_z: float = 0.18,
        max_residual_xy: float = 0.25,
        max_residual_z: float = 0.20,
        swing_taper_start_deg: float = 10.0,
        swing_taper_zero_deg: float = 22.0,
        nominal_payload_kg: float = 72.0,
        soc_stop_pct: float = 22.0,
        name: str = "BCResidualControlPolicy",
    ) -> None:
        self.name = str(name)
        self.bc_weights = {k: np.asarray(v).copy() for k, v in bc_weights.items()}
        self.alpha_xy = float(alpha_xy)
        self.alpha_z = float(alpha_z)
        self.max_residual_xy = float(np.clip(max_residual_xy, 0.0, 1.0))
        self.max_residual_z = float(np.clip(max_residual_z, 0.0, 1.0))
        self.swing_taper_start_deg = float(swing_taper_start_deg)
        self.swing_taper_zero_deg = float(swing_taper_zero_deg)
        self.nominal_payload_kg = float(nominal_payload_kg)
        self.soc_stop_pct = float(soc_stop_pct)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Union[str, Path],
        **kwargs: Any,
    ) -> "ResidualControlPolicy":
        data = np.load(str(ckpt_path), allow_pickle=False)
        weights = {k: data[k] for k in data.files if k != "meta_json"}
        return cls(bc_weights=weights, **kwargs)

    def plan_next_lap(self, lap_obs: Dict[str, Any]) -> Dict[str, Any]:
        soc = float(lap_obs.get("soc_pct", 0.0))
        lap_idx = int(lap_obs.get("lap_idx", 1))
        max_laps = int(lap_obs.get("max_laps", 6))
        payload_kg = float(lap_obs.get("payload_kg", self.nominal_payload_kg))
        cont = (soc > self.soc_stop_pct) and (lap_idx < max_laps)
        return {
            "action": "continue" if cont else "swap_battery",
            "payload_kg": payload_kg,
            "v_cruise_ms": None,
            "h_margin_m": None,
            "waypoints_xyz": None,
        }

    def compute_residual_action(self, rt_obs: Dict[str, Any]) -> np.ndarray:
        """Compute safe bounded 4D residual action [-1, 1]^4 from 20 Hz MuJoCo rt_obs."""
        phase = str(rt_obs.get("phase", "ARMING"))
        swing_deg = float(rt_obs.get("swing_deg", 0.0))
        clearance_m = float(rt_obs.get("clearance_m", 15.0))
        is_loaded = bool(rt_obs.get("is_loaded", False))

        # Adaptive anti-swing gain boost (0.0 -> +0.45 => 1.0x -> 1.225x active damping)
        if is_loaded:
            gain_norm = float(np.clip(0.10 + 0.35 * (swing_deg / 20.0), 0.0, 0.45))
        else:
            gain_norm = 0.0

        # Only apply velocity residuals during airborne transit phases
        if phase not in TRANSIT_PHASES:
            return np.array([0.0, 0.0, 0.0, gain_norm], dtype=np.float32)

        uav_vel = np.asarray(rt_obs.get("uav_vel", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(3)
        rel_tgt = np.asarray(rt_obs.get("rel_target_xyz", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(3)
        soc_pct = float(rt_obs.get("soc_pct", 80.0))

        dist_xy = float(math.hypot(rel_tgt[0], rel_tgt[1]))
        if dist_xy < 6.0:
            # Close to pad transition: hand back cleanly to nominal precision tracker
            return np.array([0.0, 0.0, 0.0, gain_norm], dtype=np.float32)

        ux = rel_tgt[0] / dist_xy
        uy = rel_tgt[1] / dist_xy
        v_along = float(uav_vel[0] * ux + uav_vel[1] * uy)
        v_perp = float(-uav_vel[0] * uy + uav_vel[1] * ux)
        vxy_mag = float(math.hypot(uav_vel[0], uav_vel[1]))
        vup = float(uav_vel[2])
        load_kg = self.nominal_payload_kg if is_loaded else 0.0

        feat = np.array(
            [
                min(dist_xy, 30.0) / 30.0,
                float(np.clip(rel_tgt[2], -15.0, 15.0)) / 15.0,
                float(np.clip(v_along, -15.0, 15.0)) / 15.0,
                float(np.clip(v_perp, -10.0, 10.0)) / 10.0,
                min(vxy_mag, 15.0) / 15.0,
                float(np.clip(vup, -6.0, 6.0)) / 6.0,
                float(np.clip(clearance_m, 0.0, 150.0)) / 100.0,
                float(np.clip(soc_pct, 0.0, 100.0)) / 100.0,
                min(load_kg, 120.0) / 100.0,
                1.0 if is_loaded else 0.0,
            ],
            dtype=np.float64,
        )
        cmd_local = predict_bc_velocity(self.bc_weights, feat)
        v_along_bc = float(np.clip(cmd_local[0], 0.0, 13.0))
        v_perp_bc = float(np.clip(cmd_local[1], -2.5, 2.5))
        v_up_bc = float(np.clip(cmd_local[2], -3.0, 3.5))

        vx_bc = v_along_bc * ux - v_perp_bc * uy
        vy_bc = v_along_bc * uy + v_perp_bc * ux

        # Swing-angle safety taper: attenuate velocity residual smoothly as swing rises
        if swing_deg <= self.swing_taper_start_deg:
            taper = 1.0
        elif swing_deg >= self.swing_taper_zero_deg:
            taper = 0.0
        else:
            taper = (self.swing_taper_zero_deg - swing_deg) / max(
                self.swing_taper_zero_deg - self.swing_taper_start_deg, 1e-3
            )

        dvx_norm = float(
            np.clip(
                taper * self.alpha_xy * (vx_bc - uav_vel[0]) / RESIDUAL_VEL_XY_MAX,
                -self.max_residual_xy,
                self.max_residual_xy,
            )
        )
        dvy_norm = float(
            np.clip(
                taper * self.alpha_xy * (vy_bc - uav_vel[1]) / RESIDUAL_VEL_XY_MAX,
                -self.max_residual_xy,
                self.max_residual_xy,
            )
        )
        dvz_norm = float(
            np.clip(
                taper * self.alpha_z * (v_up_bc - uav_vel[2]) / RESIDUAL_VEL_Z_MAX,
                -self.max_residual_z,
                self.max_residual_z,
            )
        )
        # Safety clearance floor: never command downward residual near canopy/terrain
        if clearance_m < 8.0 and dvz_norm < 0.0:
            dvz_norm = 0.0

        return np.array([dvx_norm, dvy_norm, dvz_norm, gain_norm], dtype=np.float32)

    def step_control(self, rt_obs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        act = self.compute_residual_action(rt_obs)
        return {"residual_action": act.tolist()}


def run_mujoco_residual_flight(
    policy: Optional[ResidualControlPolicy],
    site_spec: Dict[str, Any],
    airframe: str = "T100S",
    max_laps: int = 1,
    wind_ms: float = 4.0,
    gust_amp_ms: float = 1.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run a complete 500 Hz MuJoCo 3D sortie stepped at 20 Hz with active 4D residual control."""
    t0 = time.perf_counter()
    env = ze.ZhushanSlingEnv(
        backend="mujoco",
        airframe=airframe,
        site_spec=site_spec,
        max_laps=max_laps,
        wind_ms=wind_ms,
        gust_amp_ms=gust_amp_ms,
        control_hz=20.0,
    )
    try:
        if policy is not None:
            policy.reset(env.get_site_info())
        obs, _ = env.reset(seed=seed)

        n_steps = 0
        n_active_vel_steps = 0
        res_xy_norms: List[float] = []
        res_z_abs: List[float] = []
        gain_vals: List[float] = []

        while True:
            if policy is not None:
                rt_obs = {
                    "obs": obs,
                    "t_s": float(env._t_s),
                    "lap": int(env._lap_idx),
                    "phase": str(env._phase),
                    "uav_pos": obs[0:3].copy(),
                    "uav_vel": obs[3:6].copy(),
                    "rel_target_xyz": obs[6:9].copy(),
                    "bundle_rel_xyz": obs[9:12].copy(),
                    "swing_deg": float(obs[12]),
                    "tension_N": float(obs[13]),
                    "clearance_m": float(obs[14]),
                    "soc_pct": float(obs[15]),
                    "power_kw": float(obs[16]),
                    "is_loaded": bool(obs[17] >= 0.5),
                    "wind_vec_xyz": obs[19:22].copy(),
                }
                ctrl = policy.step_control(rt_obs) or {}
                action = np.asarray(ctrl.get("residual_action", [0.0, 0.0, 0.0, 0.0]), dtype=np.float32)
            else:
                action = np.zeros(4, dtype=np.float32)

            if float(np.any(np.abs(action[:3]) > 1e-6)):
                n_active_vel_steps += 1
                res_xy_norms.append(float(math.hypot(float(action[0]), float(action[1]))))
                res_z_abs.append(abs(float(action[2])))
            gain_vals.append(float(action[3]))

            obs, _, terminated, truncated, _ = env.step(action)
            n_steps += 1
            if terminated or truncated:
                break

        summary = env._build_episode_summary(telemetry=[])
        wall_s = time.perf_counter() - t0
        return {
            "site_id": str(site_spec.get("site_id", "unknown")),
            "slope_bin": str(site_spec.get("slope_bin", "")),
            "controller": policy.name if policy is not None else "ZeroResidualNominal",
            "success": bool(summary["success"]),
            "safety_passed": bool(summary["safety_passed"]),
            "n_laps_completed": int(summary["n_laps_completed"]),
            "total_payload_kg": round(float(summary["total_payload_kg"]), 1),
            "total_flight_s": round(float(summary["total_flight_s"]), 2),
            "total_energy_Wh": round(float(summary["total_energy_Wh"]), 2),
            "start_soc_pct": round(float(summary["start_soc_pct"]), 2),
            "end_soc_pct": round(float(summary["end_soc_pct"]), 2),
            "soc_drop_pp": round(float(summary["start_soc_pct"] - summary["end_soc_pct"]), 2),
            "max_swing_deg": round(float(summary["max_swing_deg"]), 2),
            "min_clearance_m": round(float(summary["min_clearance_m"]), 2),
            "cum_profit_yuan": round(float(summary["cum_profit_yuan"]), 2),
            "n_control_steps_20hz": int(n_steps),
            "active_residual_step_frac": round(float(n_active_vel_steps / max(n_steps, 1)), 4),
            "mean_active_res_xy_norm": round(float(np.mean(res_xy_norms)) if res_xy_norms else 0.0, 4),
            "max_active_res_xy_norm": round(float(np.max(res_xy_norms)) if res_xy_norms else 0.0, 4),
            "mean_active_res_z_norm": round(float(np.mean(res_z_abs)) if res_z_abs else 0.0, 4),
            "mean_gain_scale_norm": round(float(np.mean(gain_vals)) if gain_vals else 0.0, 4),
            "wall_s": round(wall_s, 2),
        }
    finally:
        env.close()


def train_and_verify(
    parquet_path: Optional[Union[str, Path]] = None,
    max_flights: int = 50,
    model_type: str = "ridge",
    ridge_alpha: float = 10.0,
    stride: int = 2,
    val_ratio: float = 0.2,
    seed: int = 42,
    airframe: str = "T100S",
    site_idx: int = 0,
    max_laps: int = 1,
    wind_ms: float = 4.0,
    gust_amp_ms: float = 1.0,
    run_baseline_comparison: bool = True,
    skip_mujoco: bool = False,
    out_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    t_total = time.perf_counter()
    if out_dir is None:
        out_dir = Path(__file__).resolve().parent / "artifacts"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pq_path = resolve_expert_parquet_path(parquet_path)
    print(f"[BC] Streaming up to {max_flights} real 10 Hz flights from {pq_path}...")
    ds = load_expert_bc_dataset(
        parquet_path=pq_path,
        max_flights=max_flights,
        val_ratio=val_ratio,
        stride=stride,
        seed=seed,
    )
    print(
        f"[BC] Loaded {ds['n_flights_loaded']} flights ({len(ds['train_record_ids'])} train / "
        f"{len(ds['val_record_ids'])} val record_ids) | train_samples={len(ds['X_train'])}, "
        f"val_samples={len(ds['X_val'])} in {ds['load_wall_s']:.2f}s"
    )

    t_fit = time.perf_counter()
    if model_type == "ridge":
        weights = fit_ridge_bc(ds["X_train"], ds["Y_train"], alpha=ridge_alpha)
    elif model_type == "mlp":
        weights = fit_mlp_bc(ds["X_train"], ds["Y_train"], seed=seed)
    else:
        raise ValueError(f"Unsupported --model {model_type!r}; expected 'ridge' or 'mlp'.")
    fit_wall_s = time.perf_counter() - t_fit

    val_metrics = evaluate_bc_fit(weights, ds["X_val"], ds["Y_val"])
    print(
        f"[BC] Trained {model_type} prior in {fit_wall_s:.2f}s | "
        f"val MAE: v_along={val_metrics['val_mae_v_along_ms']:.3f} m/s, "
        f"v_perp={val_metrics['val_mae_v_perp_ms']:.3f} m/s, "
        f"v_up={val_metrics['val_mae_v_up_ms']:.3f} m/s | "
        f"RMSE(vxy)={val_metrics['val_rmse_vxy_ms']:.3f} m/s | "
        f"R2(v_along)={val_metrics['val_r2_v_along']:.3f}, R2(v_up)={val_metrics['val_r2_v_up']:.3f}"
    )

    ckpt_path = out_dir / f"lowlevel_bc_{model_type}.npz"
    meta = {
        "model_type": model_type,
        "parquet_path": str(pq_path),
        "n_flights_loaded": ds["n_flights_loaded"],
        "n_train_flights": len(ds["train_record_ids"]),
        "n_val_flights": len(ds["val_record_ids"]),
        "feature_names": list(BC_FEATURE_NAMES),
        "target_names": list(BC_TARGET_NAMES),
        "val_metrics": val_metrics,
    }
    np.savez(str(ckpt_path), **weights, meta_json=np.array(json.dumps(meta, ensure_ascii=False)))

    mujoco_bc_res: Optional[Dict[str, Any]] = None
    mujoco_zero_res: Optional[Dict[str, Any]] = None
    if not skip_mujoco:
        sites = ze.load_site_manifest()
        site = sites[int(site_idx) % len(sites)]
        residual_policy = ResidualControlPolicy.from_checkpoint(ckpt_path)
        assert isinstance(residual_policy, ze.BasePilotPolicy)

        print(
            f"[BC] Running 500 Hz MuJoCo 3D closed-loop flight (20 Hz residual) on "
            f"{site['site_id']} ({site.get('slope_bin')}, d={site.get('d_m'):.1f}m, dh={site.get('dh_m'):.1f}m)..."
        )
        mujoco_bc_res = run_mujoco_residual_flight(
            policy=residual_policy,
            site_spec=site,
            airframe=airframe,
            max_laps=max_laps,
            wind_ms=wind_ms,
            gust_amp_ms=gust_amp_ms,
            seed=seed,
        )
        print(
            f"[BC] MuJoCo 3D BC-Residual: safe={mujoco_bc_res['safety_passed']} | "
            f"success={mujoco_bc_res['success']} | max_swing={mujoco_bc_res['max_swing_deg']:.2f} deg | "
            f"min_clr={mujoco_bc_res['min_clearance_m']:.2f} m | t={mujoco_bc_res['total_flight_s']:.1f} s | "
            f"E={mujoco_bc_res['total_energy_Wh']:.1f} Wh (dSOC={mujoco_bc_res['soc_drop_pp']:.2f}pp) | "
            f"active_res={mujoco_bc_res['active_residual_step_frac']*100:.1f}% | wall={mujoco_bc_res['wall_s']:.1f}s"
        )
        if run_baseline_comparison:
            mujoco_zero_res = run_mujoco_residual_flight(
                policy=None,
                site_spec=site,
                airframe=airframe,
                max_laps=max_laps,
                wind_ms=wind_ms,
                gust_amp_ms=gust_amp_ms,
                seed=seed,
            )
            print(
                f"[BC] MuJoCo 3D Zero-Res Ref: safe={mujoco_zero_res['safety_passed']} | "
                f"max_swing={mujoco_zero_res['max_swing_deg']:.2f} deg | "
                f"min_clr={mujoco_zero_res['min_clearance_m']:.2f} m | t={mujoco_zero_res['total_flight_s']:.1f} s | "
                f"E={mujoco_zero_res['total_energy_Wh']:.1f} Wh | wall={mujoco_zero_res['wall_s']:.1f}s"
            )

    result = {
        "script": "train_lowlevel_bc_residual.py",
        "parquet_path": str(pq_path),
        "model_type": model_type,
        "checkpoint_path": str(ckpt_path),
        "dataset": {
            "n_flights_loaded": ds["n_flights_loaded"],
            "n_train_flights": len(ds["train_record_ids"]),
            "n_val_flights": len(ds["val_record_ids"]),
            "n_train_samples": int(len(ds["X_train"])),
            "n_val_samples": int(len(ds["X_val"])),
            "rows_scanned": ds["rows_scanned"],
            "row_groups_read": ds["row_groups_read"],
            "load_wall_s": ds["load_wall_s"],
        },
        "fit_wall_s": round(fit_wall_s, 3),
        "bc_val_metrics": val_metrics,
        "mujoco_3d_residual_flight": mujoco_bc_res,
        "mujoco_3d_zero_residual_ref": mujoco_zero_res,
        "total_wall_s": round(time.perf_counter() - t_total, 2),
    }
    report_path = out_dir / "lowlevel_bc_residual_report.json"
    report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train 10 Hz expert BC prior + run 20 Hz MuJoCo residual control.")
    p.add_argument("--parquet", type=str, default=None, help="Path to expert_trajectories_10hz.parquet.")
    p.add_argument("--max-flights", type=int, default=50, help="Max flights to load (0 = all 2,749 flights).")
    p.add_argument("--model", choices=["ridge", "mlp"], default="ridge", help="BC regressor type.")
    p.add_argument("--ridge-alpha", type=float, default=10.0)
    p.add_argument("--stride", type=int, default=2, help="10 Hz subsampling stride (2 -> 5 Hz pairs).")
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--airframe", type=str, default="T100S", choices=["T100S", "T100", "T70", "Future120"])
    p.add_argument("--site-idx", type=int, default=0, help="Site index in 20-site manifest for MuJoCo rollout.")
    p.add_argument("--max-laps", type=int, default=1)
    p.add_argument("--wind-ms", type=float, default=4.0)
    p.add_argument("--gust-amp-ms", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-baseline-ref", action="store_true", help="Skip zero-residual reference flight.")
    p.add_argument("--skip-mujoco", action="store_true", help="Skip MuJoCo 3D closed-loop rollout.")
    p.add_argument("--out-dir", type=str, default=None)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    train_and_verify(
        parquet_path=args.parquet,
        max_flights=args.max_flights,
        model_type=args.model,
        ridge_alpha=args.ridge_alpha,
        stride=args.stride,
        val_ratio=args.val_ratio,
        seed=args.seed,
        airframe=args.airframe,
        site_idx=args.site_idx,
        max_laps=args.max_laps,
        wind_ms=args.wind_ms,
        gust_amp_ms=args.gust_amp_ms,
        run_baseline_comparison=not args.no_baseline_ref,
        skip_mujoco=args.skip_mujoco,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
