#!/usr/bin/env python3
"""
ICML 2027 Benchmark — Experiment 1:
  - Test 2: True Ex-Ante Zero-Shot Cross-Machine Transfer (Train ONLY on T100 -> 4 Unseen Airframes)
  - Test 5: Flight-Level Historical Tech-Upgrade Backtest (T100 -> T100S & T100 -> FC200)
  - Test 6a: Multi-Airframe Residual & Diagnostic Analysis + FC200 Spec Sensitivity

STRICT ZERO LEAKAGE:
  Models 1a (Ridge), 1b (MLP), 2 (HistGBDT), 3 (Naive Linear Scaling), and
  4 (Ours: Momentum-Theory Physics-Grounded Scaling) are fitted EXCLUSIVELY on T100 laps.
  Zero target-airframe flight labels are touched in fitting or hyperparameter choice.
  All target airframe parameters come strictly from published DJI specifications.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

OUT_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/icml2027_benchmark/exp1_cross_machine_exante")
LAPS_PQ = OUT_DIR / "clean_laps_all_airframes.parquet"

G_ACCEL = 9.80665
REF_AIRFRAME = "T100"
UNSEEN_AIRFRAMES = ["T100S", "DJI FlyCart 200", "T70", "T70P"]
ALL_AIRFRAMES = [REF_AIRFRAME] + UNSEEN_AIRFRAMES

# ==============================================================================
# Official Published DJI Airframe Specifications (Ex-Ante Spec Sheet ONLY)
# ==============================================================================
PUBLISHED_SPECS: Dict[str, Dict[str, float]] = {
    "T100": {
        "empty_kg": 64.9,
        "cap_kg": 85.0,
        "nominal_kwh": 2.1525,
        "v_cruise": 11.5,
        "v_vert": 4.0,
        "rotor_disc_scale": 1.000,
    },
    "T100S": {
        "empty_kg": 54.9,
        "cap_kg": 95.0,
        "nominal_kwh": 2.1525,
        "v_cruise": 12.5,
        "v_vert": 4.0,
        "rotor_disc_scale": 1.000,
    },
    "T70": {
        "empty_kg": 48.0,
        "cap_kg": 65.0,
        "nominal_kwh": 1.5400,
        "v_cruise": 10.0,
        "v_vert": 3.8,
        "rotor_disc_scale": 0.820,
    },
    "T70P": {
        "empty_kg": 49.5,
        "cap_kg": 65.0,
        "nominal_kwh": 2.1525,
        "v_cruise": 10.0,
        "v_vert": 3.8,
        "rotor_disc_scale": 0.820,
    },
    "DJI FlyCart 200": {
        "empty_kg": 135.3,      # Published 103.3 kg lifting frame + 2x 16.0 kg DB2400 batteries
        "cap_kg": 200.0,        # Published max single-unit sling payload 200 kg
        "nominal_kwh": 4.8040,  # Published 2x DB2400 (46 Ah x 52.22 V x 2)
        "v_cruise": 13.5,       # Published heavy cargo cruise (12-15 m/s operational, max 20 m/s)
        "v_vert": 5.0,          # Published max climb/descent 5.0 m/s
        "rotor_disc_scale": 1.8044,  # Published 6-arm coaxial-12 x 68" vs T100 4-arm coaxial-8 x 62"
    },
}

FC200_SENSITIVITY_SPECS: Dict[str, Dict[str, float]] = {
    "FC200_DualBat_Primary (2xDB2400, 4.80kWh, 135.3kg, A=1.804)": dict(PUBLISHED_SPECS["DJI FlyCart 200"]),
    "FC200_DualBat_HeavyFrame (2xDB2400, 4.80kWh, 155.0kg, A=1.804)": {
        **PUBLISHED_SPECS["DJI FlyCart 200"],
        "empty_kg": 155.0,
    },
    "FC200_QuadBat_4xDB2400 (4xDB2400, 9.61kWh, 167.3kg, A=1.804)": {
        **PUBLISHED_SPECS["DJI FlyCart 200"],
        "empty_kg": 167.3,
        "nominal_kwh": 9.6080,
    },
    "FC200_DualBat_4ArmAblation (2xDB2400, 4.80kWh, 135.3kg, A=1.203)": {
        **PUBLISHED_SPECS["DJI FlyCart 200"],
        "rotor_disc_scale": (68.0 / 62.0) ** 2,
    },
    "FC200_DualBat_v12 (2xDB2400, 4.80kWh, 135.3kg, v=12.0)": {
        **PUBLISHED_SPECS["DJI FlyCart 200"],
        "v_cruise": 12.0,
    },
}


# ==============================================================================
# Self-Contained Exact NumPy ML Baselines: Ridge, 2-Layer MLP, HistGBDT
# ==============================================================================
class NumpyRidge:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.mu_: Optional[np.ndarray] = None
        self.sd_: Optional[np.ndarray] = None
        self.w_: Optional[np.ndarray] = None
        self.b_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyRidge":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mu_ = X.mean(axis=0)
        self.sd_ = np.maximum(X.std(axis=0), 1e-8)
        Xs = (X - self.mu_) / self.sd_
        self.b_ = float(y.mean())
        yc = y - self.b_
        A = Xs.T @ Xs + self.alpha * np.eye(Xs.shape[1])
        self.w_ = np.linalg.solve(A, Xs.T @ yc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float64) - self.mu_) / self.sd_
        return Xs @ self.w_ + self.b_


class NumpyMLP:
    """2-layer ReLU MLP (64, 32) trained with Adam + early stopping on standardized inputs/targets."""

    def __init__(self, hidden: Tuple[int, int] = (64, 32), lr: float = 3e-3, l2: float = 1e-4, epochs: int = 120, batch_size: int = 256, seed: int = 42):
        self.hidden = hidden
        self.lr = lr
        self.l2 = l2
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyMLP":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mu_ = X.mean(axis=0)
        self.sd_ = np.maximum(X.std(axis=0), 1e-8)
        self.ymu_ = float(y.mean())
        self.ysd_ = max(float(y.std()), 1e-6)
        Xs = (X - self.mu_) / self.sd_
        ys = (y - self.ymu_) / self.ysd_

        rng = np.random.default_rng(self.seed)
        n = len(Xs)
        perm = rng.permutation(n)
        n_val = max(1, min(int(0.15 * n), 3000))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        Xtr, ytr = Xs[tr_idx], ys[tr_idx]
        Xva, yva = Xs[val_idx], ys[val_idx]

        d_in, h1, h2 = Xs.shape[1], self.hidden[0], self.hidden[1]
        params = [
            rng.normal(0.0, math.sqrt(2.0 / d_in), (d_in, h1)),
            np.zeros(h1),
            rng.normal(0.0, math.sqrt(2.0 / h1), (h1, h2)),
            np.zeros(h2),
            rng.normal(0.0, math.sqrt(2.0 / h2), (h2, 1)),
            np.zeros(1),
        ]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step = 0
        best_loss = float("inf")
        best_params = [p.copy() for p in params]
        bad_epochs = 0
        bs = min(self.batch_size, max(16, len(Xtr)))

        for ep in range(self.epochs):
            order = rng.permutation(len(Xtr))
            for s in range(0, len(Xtr), bs):
                idx = order[s:s + bs]
                xb = Xtr[idx]
                yb = ytr[idx][:, None]
                W1, b1, W2, b2, W3, b3 = params
                z1 = xb @ W1 + b1
                a1 = np.maximum(z1, 0.0)
                z2 = a1 @ W2 + b2
                a2 = np.maximum(z2, 0.0)
                out = a2 @ W3 + b3
                diff = (out - yb) * (2.0 / len(xb))

                gW3 = a2.T @ diff + self.l2 * W3
                gb3 = diff.sum(axis=0)
                da2 = diff @ W3.T
                dz2 = da2 * (z2 > 0.0)
                gW2 = a1.T @ dz2 + self.l2 * W2
                gb2 = dz2.sum(axis=0)
                da1 = dz2 @ W2.T
                dz1 = da1 * (z1 > 0.0)
                gW1 = xb.T @ dz1 + self.l2 * W1
                gb1 = dz1.sum(axis=0)
                grads = [gW1, gb1, gW2, gb2, gW3, gb3]

                step += 1
                bc1 = 1.0 - 0.9 ** step
                bc2 = 1.0 - 0.999 ** step
                for k in range(6):
                    m[k] = 0.9 * m[k] + 0.1 * grads[k]
                    v[k] = 0.999 * v[k] + 0.001 * (grads[k] ** 2)
                    params[k] -= self.lr * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + 1e-8)

            # Validation MSE
            W1, b1, W2, b2, W3, b3 = params
            vp = np.maximum(np.maximum(Xva @ W1 + b1, 0.0) @ W2 + b2, 0.0) @ W3 + b3
            vloss = float(np.mean((vp[:, 0] - yva) ** 2))
            if vloss < best_loss - 1e-5:
                best_loss = vloss
                best_params = [p.copy() for p in params]
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= 12:
                    break

        self.params_ = best_params
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float64) - self.mu_) / self.sd_
        W1, b1, W2, b2, W3, b3 = self.params_
        out = np.maximum(np.maximum(Xs @ W1 + b1, 0.0) @ W2 + b2, 0.0) @ W3 + b3
        return out[:, 0] * self.ysd_ + self.ymu_


class NumpyHistGBDT:
    """Fast vectorized Histogram Gradient-Boosted Decision Trees (exact LightGBM/HistGBDT algorithm)."""

    def __init__(self, n_estimators: int = 120, max_depth: int = 5, learning_rate: float = 0.07, max_bins: int = 64, min_samples_leaf: int = 15, l2_reg: float = 1.0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.max_bins = max_bins
        self.min_samples_leaf = min_samples_leaf
        self.l2_reg = l2_reg
        self.edges_: List[np.ndarray] = []
        self.trees_: List[Dict[str, Any]] = []
        self.init_pred_: float = 0.0

    def _bin_features(self, X: np.ndarray, fit: bool) -> np.ndarray:
        n, d = X.shape
        Xb = np.empty((n, d), dtype=np.int32)
        if fit:
            self.edges_ = []
            qs = np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1]
            for j in range(d):
                ed = np.unique(np.quantile(X[:, j], qs))
                self.edges_.append(ed)
                Xb[:, j] = np.searchsorted(ed, X[:, j], side="right")
        else:
            for j in range(d):
                Xb[:, j] = np.searchsorted(self.edges_[j], X[:, j], side="right")
        return Xb

    def _build_node(self, Xb: np.ndarray, grad: np.ndarray, idx: np.ndarray, depth: int) -> Dict[str, Any]:
        n_node = len(idx)
        G_tot = float(grad[idx].sum())
        leaf_val = -G_tot / (n_node + self.l2_reg)
        if depth >= self.max_depth or n_node < 2 * self.min_samples_leaf:
            return {"leaf": True, "val": leaf_val}

        parent_score = (G_tot * G_tot) / (n_node + self.l2_reg)
        best_gain = 1e-7
        best_feat = -1
        best_bin = -1

        n_feats = Xb.shape[1]
        g_sub = grad[idx]
        for j in range(n_feats):
            nb = len(self.edges_[j]) + 1
            bins_j = Xb[idx, j]
            c_hist = np.bincount(bins_j, minlength=nb)
            g_hist = np.bincount(bins_j, weights=g_sub, minlength=nb)
            c_L = np.cumsum(c_hist[:-1])
            g_L = np.cumsum(g_hist[:-1])
            c_R = n_node - c_L
            g_R = G_tot - g_L
            valid = (c_L >= self.min_samples_leaf) & (c_R >= self.min_samples_leaf)
            if not np.any(valid):
                continue
            gains = (g_L * g_L) / (c_L + self.l2_reg) + (g_R * g_R) / (c_R + self.l2_reg) - parent_score
            gains = np.where(valid, gains, -1.0)
            b_idx = int(np.argmax(gains))
            if gains[b_idx] > best_gain:
                best_gain = float(gains[b_idx])
                best_feat = j
                best_bin = b_idx

        if best_feat < 0:
            return {"leaf": True, "val": leaf_val}

        left_mask = Xb[idx, best_feat] <= best_bin
        left_idx = idx[left_mask]
        right_idx = idx[~left_mask]
        return {
            "leaf": False,
            "feat": best_feat,
            "bin": best_bin,
            "left": self._build_node(Xb, grad, left_idx, depth + 1),
            "right": self._build_node(Xb, grad, right_idx, depth + 1),
        }

    def _predict_tree(self, node: Dict[str, Any], Xb: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
        if len(idx) == 0:
            return
        if node["leaf"]:
            out[idx] = node["val"]
            return
        mask = Xb[idx, node["feat"]] <= node["bin"]
        self._predict_tree(node["left"], Xb, idx[mask], out)
        self._predict_tree(node["right"], Xb, idx[~mask], out)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyHistGBDT":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        Xb = self._bin_features(X, fit=True)
        n = len(y)
        self.init_pred_ = float(y.mean())
        pred = np.full(n, self.init_pred_, dtype=np.float64)
        all_idx = np.arange(n, dtype=np.int32)
        self.trees_ = []
        min_leaf = min(self.min_samples_leaf, max(5, n // 20))
        old_ml = self.min_samples_leaf
        self.min_samples_leaf = min_leaf
        for _ in range(self.n_estimators):
            grad = pred - y  # MSE gradient (hessian = 1)
            tree = self._build_node(Xb, grad, all_idx, 0)
            step_pred = np.empty(n, dtype=np.float64)
            self._predict_tree(tree, Xb, all_idx, step_pred)
            pred += self.learning_rate * step_pred
            self.trees_.append(tree)
        self.min_samples_leaf = old_ml
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        Xb = self._bin_features(X, fit=False)
        n = len(X)
        pred = np.full(n, self.init_pred_, dtype=np.float64)
        all_idx = np.arange(n, dtype=np.int32)
        buf = np.empty(n, dtype=np.float64)
        for tree in self.trees_:
            self._predict_tree(tree, Xb, all_idx, buf)
            pred += self.learning_rate * buf
        return pred


# ==============================================================================
# Nonlinear LiPo Voltage-Sag Functions (Piecewise Knee at 55% SOC)
# ==============================================================================
def soc_drop_lipo(
    e_wh: np.ndarray,
    soc_start: np.ndarray,
    nominal_kwh: float,
    w_hi_ref: float,
    w_lo_ref: float,
    ref_kwh: float = 2.1525,
    soc_knee: float = 55.0,
) -> np.ndarray:
    e = np.maximum(np.asarray(e_wh, dtype=np.float64), 0.0)
    b = np.clip(np.asarray(soc_start, dtype=np.float64), 0.0, 100.0)
    scale = float(nominal_kwh) / float(ref_kwh)
    w_hi = w_hi_ref * scale
    w_lo = w_lo_ref * scale
    pp_above = np.maximum(b - soc_knee, 0.0)
    e_to_knee = pp_above * w_hi
    return np.where(e <= e_to_knee, e / w_hi, pp_above + (e - e_to_knee) / w_lo)


def soc_drop_to_wh_lipo(
    soc_start: np.ndarray,
    soc_end: np.ndarray,
    nominal_kwh: float,
    w_hi_ref: float,
    w_lo_ref: float,
    ref_kwh: float = 2.1525,
    soc_knee: float = 55.0,
) -> np.ndarray:
    b0 = np.clip(np.asarray(soc_start, dtype=np.float64), 0.0, 100.0)
    b1 = np.clip(np.asarray(soc_end, dtype=np.float64), 0.0, b0)
    scale = float(nominal_kwh) / float(ref_kwh)
    w_hi = w_hi_ref * scale
    w_lo = w_lo_ref * scale
    pp_hi = np.maximum(b0 - np.maximum(b1, soc_knee), 0.0)
    pp_lo = np.maximum(np.minimum(b0, soc_knee) - b1, 0.0)
    return pp_hi * w_hi + pp_lo * w_lo


def huber_loss(resid: np.ndarray, delta: float) -> float:
    a = np.abs(resid)
    return float(np.mean(np.where(a <= delta, 0.5 * resid * resid, delta * (a - 0.5 * delta))))


# ==============================================================================
# Evaluation Metrics & Flight-Grouped Split
# ==============================================================================
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = yp - yt
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err * err)))
    mape = float(np.mean(abs_err / np.maximum(np.abs(yt), 1e-6)) * 100.0)
    mdape = float(np.median(abs_err / np.maximum(np.abs(yt), 1e-6)) * 100.0)
    med_bias_pct = float(np.median(err / np.maximum(np.abs(yt), 1e-6)) * 100.0)
    mean_bias_pct = float((np.mean(yp) - np.mean(yt)) / np.maximum(np.mean(yt), 1e-6) * 100.0)
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape_pct": round(mape, 2),
        "mdape_pct": round(mdape, 2),
        "r2": round(r2, 4),
        "median_bias_pct": round(med_bias_pct, 2),
        "mean_bias_pct": round(mean_bias_pct, 2),
    }


def flight_grouped_split(df: pd.DataFrame, test_frac: float = 0.20, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rids = np.array(sorted(df["rid"].unique()))
    rng.shuffle(rids)
    n_test = max(1, int(round(len(rids) * test_frac)))
    test_rids = set(rids[:n_test])
    mask = df["rid"].isin(test_rids)
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)


# ==============================================================================
# Model 4: Momentum-Theory Physics-Grounded Scaling (Fit ONLY on Source Airframe)
# ==============================================================================
class MomentumPhysicsModel:
    """First-principles lifting cycle time + actuator-disc momentum energy + LiPo sag."""

    def __init__(self, source_spec: Dict[str, float]):
        self.source_spec = dict(source_spec)
        self.params_: Dict[str, float] = {}

    def fit(self, df: pd.DataFrame) -> "MomentumPhysicsModel":
        spec = self.source_spec
        d = df["d_m"].to_numpy(dtype=np.float64)
        dh = df["dh_m"].to_numpy(dtype=np.float64)
        d3d = np.hypot(d, dh)
        ex_dhp = np.maximum(dh - 0.25 * d, 0.0)
        ex_dhn = np.maximum(-dh - 0.25 * d, 0.0)
        q = df["loaded_kg"].to_numpy(dtype=np.float64)
        lf = q / float(spec["cap_kg"]) - 0.78
        tau_obs = df["lap_time_s"].to_numpy(dtype=np.float64)
        soc0 = df["soc_start_lap"].to_numpy(dtype=np.float64)
        dsoc_obs = df["soc_drop_pp"].to_numpy(dtype=np.float64)

        X_t = np.column_stack([np.ones_like(d), d3d / 300.0, ex_dhp / 100.0, ex_dhn / 100.0, lf])

        def loss_tau(b: np.ndarray) -> float:
            return huber_loss(X_t @ b - tau_obs, delta=25.0)

        res_t = minimize(
            loss_tau,
            x0=np.array([48.0, 58.0, 18.0, 15.0, 10.0]),
            method="L-BFGS-B",
            bounds=[(15.0, 120.0), (20.0, 140.0), (0.0, 60.0), (0.0, 60.0), (-20.0, 60.0)],
        )
        tau_0, c_d, c_dhp, c_dhn, c_lf = [float(v) for v in res_t.x]

        tau_hov_tr = np.maximum(tau_0 + c_lf * lf, 10.0)
        tau_trn_tr = np.maximum(c_d * (d3d / 300.0) + c_dhp * (ex_dhp / 100.0) + c_dhn * (ex_dhn / 100.0), 1.0)

        m_e = float(spec["empty_kg"])
        A_sc = float(spec["rotor_disc_scale"])
        e_nom = float(spec["nominal_kwh"])
        abs_dh = np.abs(dh)
        m_climb = np.where(dh >= 0.0, m_e + q, m_e)
        m_desc = np.where(dh >= 0.0, m_e, m_e + q)
        w_climb_wh = m_climb * G_ACCEL * abs_dh / 3600.0
        w_desc_wh = m_desc * G_ACCEL * abs_dh / 3600.0
        m_loaded_15 = (m_e + q) ** 1.5
        m_empty_15 = m_e ** 1.5
        inv_sqrt_A = 1.0 / math.sqrt(A_sc)
        w_hi_ref = 20.4

        def predict_dsoc_train(p: np.ndarray) -> np.ndarray:
            k_hov, k_trn, f_L, c_climb, c_desc, r_sag = p
            phi = (f_L * m_loaded_15 + (1.0 - f_L) * m_empty_15) * inv_sqrt_A
            e_wh = (k_hov * tau_hov_tr + k_trn * tau_trn_tr) * phi / 3600.0 + c_climb * w_climb_wh + c_desc * w_desc_wh
            e_wh = np.maximum(e_wh, 10.0)
            return soc_drop_lipo(e_wh, soc0, e_nom, w_hi_ref, w_hi_ref * r_sag, ref_kwh=2.1525, soc_knee=55.0)

        def loss_energy(p: np.ndarray) -> float:
            return huber_loss(predict_dsoc_train(p) - dsoc_obs, delta=4.0)

        res_e = minimize(
            loss_energy,
            x0=np.array([7.5, 9.5, 0.55, 1.8, 0.0, 0.88]),
            method="L-BFGS-B",
            bounds=[
                (3.0, 18.0),
                (3.0, 22.0),
                (0.40, 0.80),
                (0.8, 3.5),
                (-0.8, 1.2),
                (0.75, 1.00),
            ],
        )
        k_hov, k_trn, f_L, c_climb, c_desc, r_sag = [float(v) for v in res_e.x]

        self.params_ = {
            "tau_0": tau_0,
            "c_d": c_d,
            "c_dhp": c_dhp,
            "c_dhn": c_dhn,
            "c_lf": c_lf,
            "k_hov_w_per_kg15": k_hov,
            "k_trn_w_per_kg15": k_trn,
            "f_loaded_frac": f_L,
            "c_climb_inv_eta": c_climb,
            "c_desc": c_desc,
            "w_hi_ref_wh_per_pp": w_hi_ref,
            "w_lo_ref_wh_per_pp": w_hi_ref * r_sag,
            "r_sag": r_sag,
        }
        return self

    def predict(self, df: pd.DataFrame, target_spec: Dict[str, float]) -> Dict[str, np.ndarray]:
        p = self.params_
        src = self.source_spec
        tgt = target_spec

        d = df["d_m"].to_numpy(dtype=np.float64)
        dh = df["dh_m"].to_numpy(dtype=np.float64)
        d3d = np.hypot(d, dh)
        ex_dhp = np.maximum(dh - 0.25 * d, 0.0)
        ex_dhn = np.maximum(-dh - 0.25 * d, 0.0)
        q = df["loaded_kg"].to_numpy(dtype=np.float64)
        soc0 = df["soc_start_lap"].to_numpy(dtype=np.float64)

        r_v_cruise = float(src["v_cruise"]) / float(tgt["v_cruise"])
        r_v_vert = float(src["v_vert"]) / float(tgt["v_vert"])

        lf_tgt = q / float(tgt["cap_kg"]) - 0.78
        tau_hov = np.maximum(p["tau_0"] + p["c_lf"] * lf_tgt, 10.0)
        tau_trn = np.maximum(
            p["c_d"] * r_v_cruise * (d3d / 300.0)
            + p["c_dhp"] * r_v_vert * (ex_dhp / 100.0)
            + p["c_dhn"] * r_v_vert * (ex_dhn / 100.0),
            1.0,
        )
        tau_pred = np.maximum(tau_hov + tau_trn, 20.0)

        m_e = float(tgt["empty_kg"])
        A_sc = float(tgt["rotor_disc_scale"])
        e_nom = float(tgt["nominal_kwh"])
        phi = (p["f_loaded_frac"] * (m_e + q) ** 1.5 + (1.0 - p["f_loaded_frac"]) * (m_e ** 1.5)) / math.sqrt(A_sc)

        abs_dh = np.abs(dh)
        m_climb = np.where(dh >= 0.0, m_e + q, m_e)
        m_desc = np.where(dh >= 0.0, m_e, m_e + q)
        w_climb_wh = m_climb * G_ACCEL * abs_dh / 3600.0
        w_desc_wh = m_desc * G_ACCEL * abs_dh / 3600.0

        e_wh = (
            (p["k_hov_w_per_kg15"] * tau_hov + p["k_trn_w_per_kg15"] * tau_trn) * phi / 3600.0
            + p["c_climb_inv_eta"] * w_climb_wh
            + p["c_desc"] * w_desc_wh
        )
        e_wh = np.maximum(e_wh, 10.0)
        dsoc_pred = soc_drop_lipo(
            e_wh, soc0, e_nom, p["w_hi_ref_wh_per_pp"], p["w_lo_ref_wh_per_pp"], ref_kwh=2.1525, soc_knee=55.0
        )
        prod_pred = (q / 1000.0) * (3600.0 / tau_pred)

        return {
            "lap_time_s": tau_pred,
            "soc_drop_pp": dsoc_pred,
            "prod_t_h": prod_pred,
            "e_wh": e_wh,
            "tau_hov": tau_hov,
            "tau_trn": tau_trn,
        }


# ==============================================================================
# Helper: Train Black-Box & Naive Models on T100 Only
# ==============================================================================
FEAT_COLS = ["d_m", "dh_m", "loaded_kg", "soc_start_lap"]
TARGETS = ["lap_time_s", "soc_drop_pp", "prod_t_h"]


def fit_blackbox_models(df_train: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    X = df_train[FEAT_COLS].to_numpy(dtype=np.float64)
    models: Dict[str, Dict[str, Any]] = {"M1a_Ridge": {}, "M1b_MLP": {}, "M2_HistGBDT": {}}

    for tgt in TARGETS:
        y = df_train[tgt].to_numpy(dtype=np.float64)
        models["M1a_Ridge"][tgt] = NumpyRidge(alpha=1.0).fit(X, y)
        models["M1b_MLP"][tgt] = NumpyMLP(hidden=(64, 32), epochs=100, seed=42).fit(X, y)
        models["M2_HistGBDT"][tgt] = NumpyHistGBDT(n_estimators=120, max_depth=5, learning_rate=0.07).fit(X, y)

    return models


def predict_blackbox(models_dict: Dict[str, Any], df: pd.DataFrame) -> Dict[str, np.ndarray]:
    X = df[FEAT_COLS].to_numpy(dtype=np.float64)
    return {
        "lap_time_s": np.maximum(models_dict["lap_time_s"].predict(X), 10.0),
        "soc_drop_pp": np.maximum(models_dict["soc_drop_pp"].predict(X), 0.1),
        "prod_t_h": np.maximum(models_dict["prod_t_h"].predict(X), 0.05),
    }


def predict_naive_linear_scaling(
    t100_gbdt: Dict[str, Any],
    df: pd.DataFrame,
    src_spec: Dict[str, float],
    tgt_spec: Dict[str, float],
) -> Dict[str, np.ndarray]:
    """Model 3: Naive Linear Payload/Battery Scaling."""
    X = df[FEAT_COLS].to_numpy(dtype=np.float64).copy()
    q_orig = X[:, 2].copy()
    cap_ratio = float(tgt_spec["cap_kg"]) / float(src_spec["cap_kg"])
    e_ratio = float(src_spec["nominal_kwh"]) / float(tgt_spec["nominal_kwh"])

    X[:, 2] = np.clip(q_orig / cap_ratio, 15.0, float(src_spec["cap_kg"]) * 1.15)
    tau_pred = np.maximum(t100_gbdt["lap_time_s"].predict(X), 10.0)
    dsoc_base = np.maximum(t100_gbdt["soc_drop_pp"].predict(X), 0.1)
    dsoc_pred = dsoc_base * cap_ratio * e_ratio
    prod_pred = (q_orig / 1000.0) * (3600.0 / tau_pred)

    return {
        "lap_time_s": tau_pred,
        "soc_drop_pp": dsoc_pred,
        "prod_t_h": prod_pred,
    }


# ==============================================================================
# Flight-Level Historical Tech-Upgrade Backtest (Test 5)
# ==============================================================================
def run_flight_level_backtest(
    df_laps: pd.DataFrame,
    phys_model: MomentumPhysicsModel,
    airframe: str,
    spec: Dict[str, float],
) -> Dict[str, Any]:
    sub = df_laps[df_laps["drone_type"] == airframe].copy()
    preds = phys_model.predict(sub, spec)
    sub["pred_tau_s"] = preds["lap_time_s"]
    sub["pred_dsoc_pp"] = preds["soc_drop_pp"]
    sub["pred_prod_t_h"] = preds["prod_t_h"]
    sub["pred_e_wh"] = preds["e_wh"]

    p = phys_model.params_
    sub["obs_e_wh"] = soc_drop_to_wh_lipo(
        sub["soc_start_lap"].to_numpy(),
        sub["soc_end_lap"].to_numpy(),
        nominal_kwh=float(spec["nominal_kwh"]),
        w_hi_ref=p["w_hi_ref_wh_per_pp"],
        w_lo_ref=p["w_lo_ref_wh_per_pp"],
    )
    ton_km = (sub["loaded_kg"] / 1000.0) * (sub["d_m"] / 1000.0)
    sub["obs_kwh_per_tkm"] = (sub["obs_e_wh"] / 1000.0) / np.maximum(ton_km, 1e-6)
    sub["pred_kwh_per_tkm"] = (sub["pred_e_wh"] / 1000.0) / np.maximum(ton_km, 1e-6)

    fl = sub.groupby("rid", sort=False).agg(
        n_obs_laps=("lap_idx", "count"),
        flight_n_laps=("flight_n_laps", "first"),
        d_m=("d_m", "median"),
        dh_m=("dh_m", "median"),
        loaded_kg=("loaded_kg", "median"),
        soc0=("flight_soc_start", "first"),
        soc1=("flight_soc_end", "first"),
        obs_tau_s=("lap_time_s", "mean"),
        pred_tau_s=("pred_tau_s", "mean"),
        obs_dsoc_pp=("soc_drop_pp", "mean"),
        pred_dsoc_pp=("pred_dsoc_pp", "mean"),
        obs_prod_t_h=("prod_t_h", "mean"),
        pred_prod_t_h=("pred_prod_t_h", "mean"),
        obs_kwh_per_tkm=("obs_kwh_per_tkm", "mean"),
        pred_kwh_per_tkm=("pred_kwh_per_tkm", "mean"),
        pred_e_wh_mean=("pred_e_wh", "mean"),
    ).reset_index()

    fl_bat = fl[(fl["soc0"].notna()) & (fl["soc1"].notna()) & ((fl["soc0"] - fl["soc1"]) >= 20.0)].copy()
    obs_laps_per_bat = (fl_bat["soc0"] - fl_bat["soc1"]) / np.maximum(fl_bat["obs_dsoc_pp"], 0.5)

    pred_laps_list = []
    for s0, s1, e_lap in zip(fl_bat["soc0"].to_numpy(), fl_bat["soc1"].to_numpy(), fl_bat["pred_e_wh_mean"].to_numpy()):
        soc_cur = float(s0)
        laps_acc = 0.0
        for _ in range(30):
            drop = float(
                soc_drop_lipo(
                    np.array([e_lap]),
                    np.array([soc_cur]),
                    nominal_kwh=float(spec["nominal_kwh"]),
                    w_hi_ref=p["w_hi_ref_wh_per_pp"],
                    w_lo_ref=p["w_lo_ref_wh_per_pp"],
                )[0]
            )
            if drop <= 0.05:
                break
            if soc_cur - drop >= float(s1):
                soc_cur -= drop
                laps_acc += 1.0
            else:
                laps_acc += max(0.0, (soc_cur - float(s1)) / drop)
                break
        pred_laps_list.append(laps_acc)
    fl_bat["obs_laps_per_bat"] = obs_laps_per_bat.to_numpy()
    fl_bat["pred_laps_per_bat"] = np.array(pred_laps_list, dtype=np.float64)

    def dist_pair(obs: np.ndarray, pred: np.ndarray) -> Dict[str, Any]:
        obs = obs[np.isfinite(obs)]
        pred = pred[np.isfinite(pred)]
        return {
            "actual": {
                "mean": round(float(np.mean(obs)), 3),
                "p10": round(float(np.percentile(obs, 10)), 3),
                "p25": round(float(np.percentile(obs, 25)), 3),
                "median": round(float(np.median(obs)), 3),
                "p75": round(float(np.percentile(obs, 75)), 3),
                "p90": round(float(np.percentile(obs, 90)), 3),
            },
            "exante_pred": {
                "mean": round(float(np.mean(pred)), 3),
                "p10": round(float(np.percentile(pred, 10)), 3),
                "p25": round(float(np.percentile(pred, 25)), 3),
                "median": round(float(np.median(pred)), 3),
                "p75": round(float(np.percentile(pred, 75)), 3),
                "p90": round(float(np.percentile(pred, 90)), 3),
            },
            "median_err_pct": round(float((np.median(pred) - np.median(obs)) / max(np.median(obs), 1e-6) * 100.0), 2),
            "mean_err_pct": round(float((np.mean(pred) - np.mean(obs)) / max(np.mean(obs), 1e-6) * 100.0), 2),
            "metrics": compute_metrics(obs, pred),
        }

    return {
        "n_flights_total": int(len(fl)),
        "n_flights_bat_budget_ge20pp": int(len(fl_bat)),
        "lap_time_s": dist_pair(fl["obs_tau_s"].to_numpy(), fl["pred_tau_s"].to_numpy()),
        "soc_drop_pp": dist_pair(fl["obs_dsoc_pp"].to_numpy(), fl["pred_dsoc_pp"].to_numpy()),
        "laps_per_battery": dist_pair(fl_bat["obs_laps_per_bat"].to_numpy(), fl_bat["pred_laps_per_bat"].to_numpy()),
        "prod_t_h": dist_pair(fl["obs_prod_t_h"].to_numpy(), fl["pred_prod_t_h"].to_numpy()),
        "energy_kwh_per_ton_km": dist_pair(fl["obs_kwh_per_tkm"].to_numpy(), fl["pred_kwh_per_tkm"].to_numpy()),
    }


# ==============================================================================
# Residual & Diagnostic Analysis (Test 6a)
# ==============================================================================
def run_residual_diagnostics(
    df_laps: pd.DataFrame,
    phys_model: MomentumPhysicsModel,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    t100 = df_laps[df_laps["drone_type"] == "T100"]
    t100_dwell_med = float((t100["hook_dwell_s"].fillna(0) + t100["drop_dwell_s"].fillna(0)).median())
    t100_vL = float(t100["vxy_cruise_loaded"].median())
    t100_vE = float(t100["vxy_cruise_empty"].median())

    for af in ALL_AIRFRAMES:
        sub = df_laps[df_laps["drone_type"] == af].copy()
        spec = PUBLISHED_SPECS[af]
        pred = phys_model.predict(sub, spec)
        sub["err_tau"] = pred["lap_time_s"] - sub["lap_time_s"]
        sub["err_dsoc"] = pred["soc_drop_pp"] - sub["soc_drop_pp"]
        sub["rel_err_tau_pct"] = 100.0 * sub["err_tau"] / sub["lap_time_s"]
        sub["rel_err_dsoc_pct"] = 100.0 * sub["err_dsoc"] / sub["soc_drop_pp"]
        sub["tot_dwell_s"] = sub["hook_dwell_s"] + sub["drop_dwell_s"]

        subgroups: Dict[str, Any] = {}
        for name, mask in [
            ("uphill_dh_gt_10m", sub["dh_m"] > 10.0),
            ("flat_abs_dh_le_10m", sub["abs_dh_m"] <= 10.0),
            ("downhill_dh_lt_-10m", sub["dh_m"] < -10.0),
            ("interior_laps", sub["is_interior_lap"] == True),
            ("boundary_laps", sub["is_interior_lap"] == False),
            ("high_soc_gt_55", sub["soc_start_lap"] > 55.0),
            ("low_soc_le_55", sub["soc_start_lap"] <= 55.0),
            ("short_d_lt_150m", sub["d_m"] < 150.0),
            ("mid_d_150_350m", (sub["d_m"] >= 150.0) & (sub["d_m"] <= 350.0)),
            ("long_d_gt_350m", sub["d_m"] > 350.0),
        ]:
            g = sub[mask]
            if len(g) >= 10:
                subgroups[name] = {
                    "n": int(len(g)),
                    "tau_mae_s": round(float(np.mean(np.abs(g["err_tau"]))), 2),
                    "tau_med_bias_pct": round(float(np.median(g["rel_err_tau_pct"])), 2),
                    "dsoc_mae_pp": round(float(np.mean(np.abs(g["err_dsoc"]))), 2),
                    "dsoc_med_bias_pct": round(float(np.median(g["rel_err_dsoc_pct"])), 2),
                }

        valid_op = sub[["err_tau", "err_dsoc", "hook_dwell_s", "drop_dwell_s", "vxy_cruise_loaded", "vxy_cruise_empty", "d_m", "dh_m", "loaded_kg"]].dropna()
        corrs = {}
        if len(valid_op) >= 20:
            for col in ["hook_dwell_s", "drop_dwell_s", "vxy_cruise_loaded", "vxy_cruise_empty", "d_m", "dh_m", "loaded_kg"]:
                c_t = float(valid_op["err_tau"].corr(valid_op[col]))
                c_s = float(valid_op["err_dsoc"].corr(valid_op[col]))
                corrs[col] = {"corr_with_tau_resid": round(c_t, 3), "corr_with_dsoc_resid": round(c_s, 3)}

        dwell_med = float(sub["tot_dwell_s"].median())
        vL_med = float(sub["vxy_cruise_loaded"].median())
        vE_med = float(sub["vxy_cruise_empty"].median())
        v_obs_eff = 0.5 * (vL_med + vE_med)
        v_t100_eff = 0.5 * (t100_vL + t100_vE)

        out[af] = {
            "n_laps": int(len(sub)),
            "n_owners": int(sub["owner"].nunique()),
            "operational_shift_vs_T100": {
                "hook_dwell_med_s": round(float(sub["hook_dwell_s"].median()), 2),
                "drop_dwell_med_s": round(float(sub["drop_dwell_s"].median()), 2),
                "total_dwell_med_s": round(dwell_med, 2),
                "delta_dwell_vs_T100_s": round(dwell_med - t100_dwell_med, 2),
                "obs_vxy_loaded_med_ms": round(vL_med, 2),
                "obs_vxy_empty_med_ms": round(vE_med, 2),
                "obs_v_eff_ratio_to_T100": round(v_obs_eff / v_t100_eff, 3),
                "spec_v_cruise_ratio_to_T100": round(spec["v_cruise"] / PUBLISHED_SPECS["T100"]["v_cruise"], 3),
                "obs_to_spec_speed_utilization": round(v_obs_eff / spec["v_cruise"], 3),
            },
            "residual_correlations": corrs,
            "subgroups": subgroups,
        }
    return out


# ==============================================================================
# Main Experiment Orchestrator
# ==============================================================================
def main() -> None:
    t0 = time.time()
    print(f"Loading {LAPS_PQ} ...")
    df = pd.read_parquet(LAPS_PQ)
    print(f"Loaded {len(df):,} clean laps across {df['drone_type'].nunique()} airframes.")

    df_t100 = df[df["drone_type"] == REF_AIRFRAME].reset_index(drop=True)
    t100_tr, t100_te = flight_grouped_split(df_t100, test_frac=0.20, seed=42)

    print(f"\n[1/5] Fitting ALL Ex-Ante Models STRICTLY on T100 (n_laps={len(df_t100):,}, n_flights={df_t100['rid'].nunique():,})...")
    bb_t100_full = fit_blackbox_models(df_t100)
    phys_t100_full = MomentumPhysicsModel(PUBLISHED_SPECS[REF_AIRFRAME]).fit(df_t100)
    print("  T100 Fitted Physics Parameters (ZERO target airframe labels):")
    for k, v in phys_t100_full.params_.items():
        print(f"    {k:24s} = {v:.4f}")

    bb_t100_80 = fit_blackbox_models(t100_tr)
    phys_t100_80 = MomentumPhysicsModel(PUBLISHED_SPECS[REF_AIRFRAME]).fit(t100_tr)

    # Test 2: Cross-Machine Zero-Shot Transfer + Oracle Per-Airframe Fit
    print("\n[2/5] Evaluating Test 2 (True Ex-Ante Zero-Shot Cross-Machine Transfer + Oracle 80/20)...")
    test2_results: Dict[str, Any] = {}
    oracle_physics_params: Dict[str, Dict[str, float]] = {}

    for af in ALL_AIRFRAMES:
        sub = df[df["drone_type"] == af].reset_index(drop=True)
        sub_tr, sub_te = flight_grouped_split(sub, test_frac=0.20, seed=42)
        spec = PUBLISHED_SPECS[af]

        eval_df = t100_te if af == REF_AIRFRAME else sub
        bb_src = bb_t100_80 if af == REF_AIRFRAME else bb_t100_full
        phys_src = phys_t100_80 if af == REF_AIRFRAME else phys_t100_full

        oracle_phys = MomentumPhysicsModel(spec).fit(sub_tr)
        oracle_physics_params[af] = oracle_phys.params_
        oracle_bb = fit_blackbox_models(sub_tr)

        def eval_all_models_on(target_df: pd.DataFrame, include_oracle: bool) -> Dict[str, Any]:
            preds_map = {
                "M1a_Ridge_T100": predict_blackbox(bb_src["M1a_Ridge"], target_df),
                "M1b_MLP_T100": predict_blackbox(bb_src["M1b_MLP"], target_df),
                "M2_HistGBDT_T100": predict_blackbox(bb_src["M2_HistGBDT"], target_df),
                "M3_NaiveLinear_T100": predict_naive_linear_scaling(bb_src["M2_HistGBDT"], target_df, PUBLISHED_SPECS[REF_AIRFRAME], spec),
                "M4_Ours_MomentumPhysics_ExAnte": phys_src.predict(target_df, spec),
            }
            if include_oracle:
                preds_map["M5a_Oracle_Physics_80_20"] = oracle_phys.predict(target_df, spec)
                preds_map["M5b_Oracle_HistGBDT_80_20"] = predict_blackbox(oracle_bb["M2_HistGBDT"], target_df)

            res = {}
            for mname, pdict in preds_map.items():
                res[mname] = {
                    tgt: compute_metrics(target_df[tgt].to_numpy(dtype=np.float64), pdict[tgt])
                    for tgt in TARGETS
                }
            return res

        full_eval = eval_all_models_on(eval_df, include_oracle=(af == REF_AIRFRAME))
        te_eval = eval_all_models_on(sub_te, include_oracle=True)

        gap = {}
        for tgt in TARGETS:
            ex_mae = te_eval["M4_Ours_MomentumPhysics_ExAnte"][tgt]["mae"]
            ex_mape = te_eval["M4_Ours_MomentumPhysics_ExAnte"][tgt]["mape_pct"]
            op_mae = te_eval["M5a_Oracle_Physics_80_20"][tgt]["mae"]
            op_mape = te_eval["M5a_Oracle_Physics_80_20"][tgt]["mape_pct"]
            og_mae = te_eval["M5b_Oracle_HistGBDT_80_20"][tgt]["mae"]
            og_mape = te_eval["M5b_Oracle_HistGBDT_80_20"][tgt]["mape_pct"]
            gap[tgt] = {
                "exante_minus_oracle_phys_mae": round(ex_mae - op_mae, 4),
                "exante_minus_oracle_phys_mape_pp": round(ex_mape - op_mape, 2),
                "exante_minus_oracle_gbdt_mae": round(ex_mae - og_mae, 4),
                "exante_minus_oracle_gbdt_mape_pp": round(ex_mape - og_mape, 2),
                "oracle_phys_to_exante_ratio": round(op_mae / max(ex_mae, 1e-6), 3),
            }

        test2_results[af] = {
            "n_laps_total": int(len(sub)),
            "n_flights_total": int(sub["rid"].nunique()),
            "n_laps_eval_full": int(len(eval_df)),
            "n_laps_oracle_test_20pct": int(len(sub_te)),
            "n_flights_oracle_test_20pct": int(sub_te["rid"].nunique()),
            "full_unseen_eval": full_eval,
            "matched_20pct_test_eval": te_eval,
            "exante_vs_oracle_gap": gap,
        }

        print(f"\n  === {af} (n_full={len(eval_df):,}, n_test20={len(sub_te):,}) ===")
        for mname, mres in te_eval.items():
            lt = mres["lap_time_s"]
            sc = mres["soc_drop_pp"]
            pr = mres["prod_t_h"]
            print(
                f"    {mname:32s} | "
                f"tau: MAE={lt['mae']:5.1f}s MAPE={lt['mape_pct']:5.1f}% R2={lt['r2']:+.3f} bias={lt['median_bias_pct']:+5.1f}% | "
                f"soc: MAE={sc['mae']:4.2f}pp MAPE={sc['mape_pct']:5.1f}% R2={sc['r2']:+.3f} bias={sc['median_bias_pct']:+5.1f}% | "
                f"prod: MAE={pr['mae']:4.2f} MAPE={pr['mape_pct']:5.1f}% R2={pr['r2']:+.3f}"
            )

    # FC200 Published Spec Sensitivity Check
    print("\n[3/5] Running FC200 Published Spec Sensitivity Check (Dual vs Quad Battery, Disc Area)...")
    fc_df = df[df["drone_type"] == "DJI FlyCart 200"].reset_index(drop=True)
    fc_sensitivity: Dict[str, Any] = {}
    for label, sdict in FC200_SENSITIVITY_SPECS.items():
        pdict = phys_t100_full.predict(fc_df, sdict)
        fc_sensitivity[label] = {
            "spec": sdict,
            "metrics": {tgt: compute_metrics(fc_df[tgt].to_numpy(), pdict[tgt]) for tgt in TARGETS},
        }
        sc = fc_sensitivity[label]["metrics"]["soc_drop_pp"]
        lt = fc_sensitivity[label]["metrics"]["lap_time_s"]
        print(
            f"  {label:64s} | tau MAPE={lt['mape_pct']:5.1f}% (bias {lt['median_bias_pct']:+5.1f}%) | "
            f"soc MAE={sc['mae']:5.2f}pp MAPE={sc['mape_pct']:5.1f}% R2={sc['r2']:+.3f} (bias {sc['median_bias_pct']:+5.1f}%)"
        )

    # Test 5: Flight-Level Historical Tech-Upgrade Backtest
    print("\n[4/5] Running Test 5 (Flight-Level Historical Tech-Upgrade Backtest: T100 -> T100S & T100 -> FC200)...")
    backtest_t100_ref = run_flight_level_backtest(df, phys_t100_full, "T100", PUBLISHED_SPECS["T100"])
    backtest_t100s = run_flight_level_backtest(df, phys_t100_full, "T100S", PUBLISHED_SPECS["T100S"])
    backtest_fc200 = run_flight_level_backtest(df, phys_t100_full, "DJI FlyCart 200", PUBLISHED_SPECS["DJI FlyCart 200"])
    backtest_t70 = run_flight_level_backtest(df, phys_t100_full, "T70", PUBLISHED_SPECS["T70"])
    backtest_t70p = run_flight_level_backtest(df, phys_t100_full, "T70P", PUBLISHED_SPECS["T70P"])

    def upgrade_delta(base_bt: Dict[str, Any], tgt_bt: Dict[str, Any]) -> Dict[str, Any]:
        deltas = {}
        for k in ["lap_time_s", "soc_drop_pp", "laps_per_battery", "prod_t_h", "energy_kwh_per_ton_km"]:
            b_med = base_bt[k]["actual"]["median"]
            t_act = tgt_bt[k]["actual"]["median"]
            t_prd = tgt_bt[k]["exante_pred"]["median"]
            deltas[k] = {
                "t100_actual_median": b_med,
                "target_actual_median": t_act,
                "target_exante_median": t_prd,
                "actual_upgrade_delta_pct": round(100.0 * (t_act - b_med) / max(b_med, 1e-6), 2),
                "exante_predicted_delta_pct": round(100.0 * (t_prd - b_med) / max(b_med, 1e-6), 2),
                "forecast_error_on_target_pct": tgt_bt[k]["median_err_pct"],
            }
        return deltas

    test5_results = {
        "T100_reference": backtest_t100_ref,
        "T100S_exante_backtest": backtest_t100s,
        "FC200_exante_backtest": backtest_fc200,
        "T70_exante_backtest": backtest_t70,
        "T70P_exante_backtest": backtest_t70p,
        "upgrade_deltas": {
            "T100_to_T100S": upgrade_delta(backtest_t100_ref, backtest_t100s),
            "T100_to_FC200": upgrade_delta(backtest_t100_ref, backtest_fc200),
        },
    }

    for up_name, ud in test5_results["upgrade_deltas"].items():
        print(f"\n  === Upgrade Backtest: {up_name} ===")
        for metric, vals in ud.items():
            print(
                f"    {metric:22s}: T100={vals['t100_actual_median']:6.2f} -> "
                f"Actual={vals['target_actual_median']:6.2f} ({vals['actual_upgrade_delta_pct']:+5.1f}%) | "
                f"Ex-Ante={vals['target_exante_median']:6.2f} ({vals['exante_predicted_delta_pct']:+5.1f}%) | "
                f"Err={vals['forecast_error_on_target_pct']:+5.1f}%"
            )

    # Test 6a: Multi-Airframe Residual & Diagnostic Analysis
    print("\n[5/5] Running Test 6a (Multi-Airframe Residual & Diagnostic Analysis)...")
    test6a_results = run_residual_diagnostics(df, phys_t100_full)
    for af, diag in test6a_results.items():
        sh = diag["operational_shift_vs_T100"]
        print(
            f"  {af:16s}: dwell={sh['total_dwell_med_s']:5.1f}s (d={sh['delta_dwell_vs_T100_s']:+5.1f}s vs T100), "
            f"vL={sh['obs_vxy_loaded_med_ms']:4.1f}, vE={sh['obs_vxy_empty_med_ms']:4.1f}, "
            f"obs/spec v_util={sh['obs_to_spec_speed_utilization']:.2f}"
        )

    report = {
        "metadata": {
            "experiment": "ICML 2027 Benchmark — Exp 1: Cross-Machine Ex-Ante Transfer (Test 2), Historical Tech-Upgrade Backtest (Test 5), Multi-Airframe Residual Analysis (Test 6a)",
            "strict_zero_leakage_protocol": "Models 1a/1b/2/3/4 fitted ONLY on T100 clean laps (n=25,213). Zero target-airframe labels used. Target transfer uses ONLY published DJI specifications.",
            "dataset_path": str(LAPS_PQ),
            "total_clean_laps": int(len(df)),
            "total_clean_flights": int(df["rid"].nunique()),
            "elapsed_s": round(time.time() - t0, 2),
        },
        "published_specs": PUBLISHED_SPECS,
        "t100_fitted_physics_params": phys_t100_full.params_,
        "oracle_per_airframe_physics_params": oracle_physics_params,
        "test2_cross_machine_transfer": test2_results,
        "fc200_spec_sensitivity": fc_sensitivity,
        "test5_historical_upgrade_backtest": test5_results,
        "test6a_residual_diagnostics": test6a_results,
    }

    out_json = OUT_DIR / "cross_machine_exante_report.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full JSON report -> {out_json} ({out_json.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()
