"""Pure-NumPy/SciPy ML baselines, Physics-Grounded wrappers, and OOD evaluation metrics.

Zero external sklearn/torch dependency; deterministic, vectorized, strictly zero-leakage.
"""
from __future__ import annotations

import math
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

for _p in ("/data/bamboo_mujoco_sim", "/data/bamboo_mujoco_sim/v5_irl"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import physics_layer as pl
import rust_irl as ri


# Extended airframe specs (strictly official datasheet values; zero target-province labels)
EXTENDED_AIRFRAMES: Dict[str, Dict[str, Any]] = {
    "T100S": {
        "model": "T100S", "empty_kg": 54.9, "cap_kg": 93.4, "nominal_kwh": 2.1525,
        "v_cruise": 12.0, "v_up": 4.0, "v_dn": 4.0, "p_hover_kw": 10.6,
    },
    "T100": {
        "model": "T100", "empty_kg": 64.9, "cap_kg": 83.4, "nominal_kwh": 2.1525,
        "v_cruise": 11.65, "v_up": 4.0, "v_dn": 4.0, "p_hover_kw": 12.4,
    },
    "T70": {
        "model": "T70", "empty_kg": 48.0, "cap_kg": 65.0, "nominal_kwh": 1.5400,
        "v_cruise": 10.0, "v_up": 3.8, "v_dn": 3.8, "p_hover_kw": 9.0,
    },
    "T70P": {
        "model": "T70P", "empty_kg": 50.5, "cap_kg": 65.0, "nominal_kwh": 2.1525,
        "v_cruise": 10.5, "v_up": 3.8, "v_dn": 3.8, "p_hover_kw": 9.5,
    },
    "DJI FlyCart 200": {
        "model": "DJI FlyCart 200", "empty_kg": 65.0, "cap_kg": 100.0, "nominal_kwh": 2.40212,
        "v_cruise": 15.0, "v_up": 4.5, "v_dn": 4.5, "p_hover_kw": 12.5,
    },
    "FC200": {
        "model": "FC200", "empty_kg": 65.0, "cap_kg": 100.0, "nominal_kwh": 2.40212,
        "v_cruise": 15.0, "v_up": 4.5, "v_dn": 4.5, "p_hover_kw": 12.5,
    },
}


# =====================================================================
# Metrics & Balanced GroupKFold
# =====================================================================

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    m = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[m], yp[m]
    if len(yt) == 0:
        return {"n": 0, "mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "mdape_pct": float("nan"), "bias_pct": float("nan")}
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
    denom = np.maximum(np.abs(yt), 1e-6)
    mdape = float(np.median(np.abs(err) / denom) * 100.0)
    mean_true = float(np.mean(yt))
    bias_pct = float((np.mean(err) / mean_true) * 100.0) if abs(mean_true) > 1e-9 else 0.0
    return {
        "n": int(len(yt)),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "mdape_pct": round(mdape, 3),
        "bias_pct": round(bias_pct, 3),
    }


def roc_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    m = np.isfinite(ys)
    yt, ys = yt[m], ys[m]
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Average ranks for ties
    order = np.argsort(ys, kind="mergesort")
    ys_s = ys[order]
    yt_s = yt[order]
    n = len(ys_s)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and ys_s[j] == ys_s[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_r
        i = j
    sum_pos_ranks = float(np.sum(ranks[yt_s == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (float(n_pos) * float(n_neg))
    return float(auc)


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    m = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[m], yp[m]
    if len(yt) == 0:
        return {"n": 0, "auc": float("nan"), "acc": float("nan"), "brier": float("nan"), "logloss": float("nan"), "mcfadden_r2": float("nan")}
    auc = roc_auc_exact(yt, yp)
    acc = float(np.mean((yp >= 0.5) == (yt >= 0.5)))
    brier = float(np.mean((yp - yt) ** 2))
    ll = float(-np.mean(yt * np.log(yp) + (1.0 - yt) * np.log(1.0 - yp)))
    p_bar = float(np.clip(np.mean(yt), 1e-7, 1.0 - 1e-7))
    ll_null = float(-(p_bar * math.log(p_bar) + (1.0 - p_bar) * math.log(1.0 - p_bar)))
    mcf = float(1.0 - ll / ll_null) if ll_null > 1e-12 else 0.0
    return {
        "n": int(len(yt)),
        "pos_rate": round(p_bar, 4),
        "auc": round(auc, 4),
        "acc": round(acc, 4),
        "brier": round(brier, 4),
        "logloss": round(ll, 4),
        "mcfadden_r2": round(mcf, 4),
    }


def make_balanced_group_kfold(groups: np.ndarray, n_splits: int = 5) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Greedy bin-packing GroupKFold with strictly zero group overlap."""
    g = np.asarray(groups)
    uniq, counts = np.unique(g, return_counts=True)
    if len(uniq) < n_splits:
        raise ValueError(f"Only {len(uniq)} unique groups < n_splits={n_splits}")
    order = np.argsort(-counts)
    fold_sizes = np.zeros(n_splits, dtype=np.int64)
    group_to_fold: Dict[Any, int] = {}
    for idx in order:
        f = int(np.argmin(fold_sizes))
        group_to_fold[uniq[idx]] = f
        fold_sizes[f] += counts[idx]
    fold_ids = np.array([group_to_fold[val] for val in g], dtype=np.int32)
    splits = []
    for f in range(n_splits):
        te_idx = np.flatnonzero(fold_ids == f)
        tr_idx = np.flatnonzero(fold_ids != f)
        assert len(set(g[tr_idx]) & set(g[te_idx])) == 0, "LEAKAGE DETECTED in GroupKFold!"
        splits.append((tr_idx, te_idx))
    return splits


# =====================================================================
# Tabular Baselines: Mean, Ridge, Logistic, FastHistGBDT, FastMLP
# =====================================================================

class MeanBaseline:
    def __init__(self) -> None:
        self.val = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MeanBaseline":
        self.val = float(np.mean(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.val, dtype=np.float64)


class RidgeRegressor:
    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = float(alpha)
        self.mu_: Optional[np.ndarray] = None
        self.sd_: Optional[np.ndarray] = None
        self.w_: Optional[np.ndarray] = None
        self.b_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegressor":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mu_ = np.mean(X, axis=0)
        self.sd_ = np.std(X, axis=0)
        self.sd_[self.sd_ < 1e-8] = 1.0
        Xs = (X - self.mu_) / self.sd_
        self.b_ = float(np.mean(y))
        yc = y - self.b_
        d = Xs.shape[1]
        A = Xs.T @ Xs + self.alpha * np.eye(d)
        self.w_ = np.linalg.solve(A, Xs.T @ yc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float64) - self.mu_) / self.sd_
        return self.b_ + Xs @ self.w_


class LogisticClassifier:
    def __init__(self, l2: float = 1.0) -> None:
        self.l2 = float(l2)
        self.mu_: Optional[np.ndarray] = None
        self.sd_: Optional[np.ndarray] = None
        self.w_: Optional[np.ndarray] = None
        self.b_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticClassifier":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mu_ = np.mean(X, axis=0)
        self.sd_ = np.std(X, axis=0)
        self.sd_[self.sd_ < 1e-8] = 1.0
        Xs = (X - self.mu_) / self.sd_
        n, d = Xs.shape
        reg = self.l2 / max(n, 1)

        def loss_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            w = params[:d]
            b = params[d]
            z = np.clip(Xs @ w + b, -30.0, 30.0)
            p = expit(z)
            # Stable log loss
            ll = np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * reg * float(np.dot(w, w))
            diff = (p - y) / n
            gw = Xs.T @ diff + reg * w
            gb = float(np.sum(diff))
            return float(ll), np.concatenate([gw, [gb]])

        x0 = np.zeros(d + 1, dtype=np.float64)
        p_bar = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        x0[d] = math.log(p_bar / (1.0 - p_bar))
        res = minimize(loss_grad, x0, method="L-BFGS-B", jac=True, options={"maxiter": 200})
        self.w_ = res.x[:d]
        self.b_ = float(res.x[d])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float64) - self.mu_) / self.sd_
        return expit(np.clip(Xs @ self.w_ + self.b_, -30.0, 30.0))


class _HistTree:
    """Fast second-order Newton histogram tree (shared by GBDT regressor & classifier)."""

    def __init__(self, max_depth: int = 5, min_samples_leaf: int = 25, l2_reg: float = 5.0, n_bins: int = 64) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_reg = l2_reg
        self.n_bins = n_bins
        self.tree_: Any = None

    def _build(self, Xb: np.ndarray, g: np.ndarray, h: np.ndarray, idx: np.ndarray, depth: int) -> Any:
        G = float(np.sum(g[idx]))
        H = float(np.sum(h[idx]))
        val = -G / (H + self.l2_reg)
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf:
            return val
        n_feat = Xb.shape[1]
        best_gain = 1e-7
        best_f = -1
        best_b = -1
        base_score = (G * G) / (H + self.l2_reg)
        g_sub = g[idx]
        h_sub = h[idx]
        nb = self.n_bins

        for f in range(n_feat):
            bins_f = Xb[idx, f]
            cnt = np.bincount(bins_f, minlength=nb)
            g_bin = np.bincount(bins_f, weights=g_sub, minlength=nb)
            h_bin = np.bincount(bins_f, weights=h_sub, minlength=nb)
            c_cum = np.cumsum(cnt)[:-1]
            g_cum = np.cumsum(g_bin)[:-1]
            h_cum = np.cumsum(h_bin)[:-1]
            c_right = len(idx) - c_cum
            valid = (c_cum >= self.min_samples_leaf) & (c_right >= self.min_samples_leaf)
            if not np.any(valid):
                continue
            g_r = G - g_cum
            h_r = H - h_cum
            gains = (g_cum * g_cum) / (h_cum + self.l2_reg) + (g_r * g_r) / (h_r + self.l2_reg) - base_score
            gains = np.where(valid, gains, -1.0)
            b_idx = int(np.argmax(gains))
            if gains[b_idx] > best_gain:
                best_gain = float(gains[b_idx])
                best_f = f
                best_b = b_idx

        if best_f < 0:
            return val
        mask = Xb[idx, best_f] <= best_b
        left = self._build(Xb, g, h, idx[mask], depth + 1)
        right = self._build(Xb, g, h, idx[~mask], depth + 1)
        return (best_f, best_b, left, right)

    def fit(self, Xb: np.ndarray, g: np.ndarray, h: np.ndarray, idx: np.ndarray) -> "_HistTree":
        self.tree_ = self._build(Xb, g, h, idx, 0)
        return self

    def predict_binned(self, Xb: np.ndarray) -> np.ndarray:
        out = np.empty(len(Xb), dtype=np.float64)
        stack = [(self.tree_, np.arange(len(Xb), dtype=np.int32))]
        while stack:
            node, idx = stack.pop()
            if not isinstance(node, tuple):
                out[idx] = node
            else:
                f, b, left, right = node
                mask = Xb[idx, f] <= b
                if np.any(mask):
                    stack.append((left, idx[mask]))
                if np.any(~mask):
                    stack.append((right, idx[~mask]))
        return out


class FastHistGBDT:
    """Histogram Gradient Boosted Decision Trees for Regression (MSE) or Binary Classification (LogLoss)."""

    def __init__(
        self,
        task: str = "regression",
        n_estimators: int = 120,
        learning_rate: float = 0.08,
        max_depth: int = 5,
        min_samples_leaf: int = 25,
        l2_reg: float = 5.0,
        max_bins: int = 64,
        subsample: float = 0.85,
        seed: int = 42,
    ) -> None:
        self.task = task
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_reg = l2_reg
        self.max_bins = max_bins
        self.subsample = subsample
        self.seed = seed
        self.edges_: List[np.ndarray] = []
        self.trees_: List[_HistTree] = []
        self.init_score_: float = 0.0

    def _fit_bins(self, X: np.ndarray) -> np.ndarray:
        n, d = X.shape
        Xb = np.zeros((n, d), dtype=np.int32)
        self.edges_ = []
        qs = np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1]
        for j in range(d):
            col = X[:, j]
            e = np.unique(np.quantile(col, qs))
            self.edges_.append(e)
            Xb[:, j] = np.searchsorted(e, col, side="right")
        return Xb

    def _transform_bins(self, X: np.ndarray) -> np.ndarray:
        n, d = X.shape
        Xb = np.zeros((n, d), dtype=np.int32)
        for j in range(d):
            Xb[:, j] = np.searchsorted(self.edges_[j], X[:, j], side="right")
        return Xb

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FastHistGBDT":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        Xb = self._fit_bins(X)
        n = len(y)
        rng = np.random.default_rng(self.seed)

        if self.task == "regression":
            self.init_score_ = float(np.mean(y))
            raw = np.full(n, self.init_score_, dtype=np.float64)
        else:
            p0 = float(np.clip(np.mean(y), 1e-5, 1.0 - 1e-5))
            self.init_score_ = math.log(p0 / (1.0 - p0))
            raw = np.full(n, self.init_score_, dtype=np.float64)

        self.trees_ = []
        all_idx = np.arange(n, dtype=np.int32)
        sub_n = max(int(n * self.subsample), min(n, 256))
        for _ in range(self.n_estimators):
            if self.task == "regression":
                g = raw - y
                h = np.ones(n, dtype=np.float64)
            else:
                p = expit(np.clip(raw, -30.0, 30.0))
                g = p - y
                h = np.maximum(p * (1.0 - p), 1e-6)
            idx = rng.choice(all_idx, size=sub_n, replace=False) if sub_n < n else all_idx
            tree = _HistTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                l2_reg=self.l2_reg,
                n_bins=self.max_bins,
            ).fit(Xb, g, h, idx)
            raw += self.learning_rate * tree.predict_binned(Xb)
            self.trees_.append(tree)
        return self

    def _raw_predict(self, X: np.ndarray) -> np.ndarray:
        Xb = self._transform_bins(np.asarray(X, dtype=np.float64))
        raw = np.full(len(Xb), self.init_score_, dtype=np.float64)
        for tree in self.trees_:
            raw += self.learning_rate * tree.predict_binned(Xb)
        return raw

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._raw_predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return expit(np.clip(self._raw_predict(X), -30.0, 30.0))


class FastMLP:
    """2-hidden-layer ReLU MLP trained with Adam + L2 weight decay + internal early stopping."""

    def __init__(
        self,
        task: str = "regression",
        hidden: Tuple[int, int] = (64, 32),
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 512,
        epochs: int = 40,
        seed: int = 42,
    ) -> None:
        self.task = task
        self.hidden = hidden
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.seed = seed
        self.mu_: Optional[np.ndarray] = None
        self.sd_: Optional[np.ndarray] = None
        self.y_mu_: float = 0.0
        self.y_sd_: float = 1.0
        self.params_: List[np.ndarray] = []

    def _forward(self, X: np.ndarray, params: List[np.ndarray]) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        W1, b1, W2, b2, W3, b3 = params
        z1 = X @ W1 + b1
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ W2 + b2
        a2 = np.maximum(z2, 0.0)
        out = (a2 @ W3 + b3).ravel()
        return out, (z1, a1, z2, a2)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FastMLP":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        rng = np.random.default_rng(self.seed)

        # Internal 90/10 train/val split for early stopping
        n = len(X)
        perm = rng.permutation(n)
        n_val = max(int(0.1 * n), min(200, n // 5))
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:]

        self.mu_ = np.mean(X[tr_idx], axis=0)
        self.sd_ = np.std(X[tr_idx], axis=0)
        self.sd_[self.sd_ < 1e-8] = 1.0
        Xtr = (X[tr_idx] - self.mu_) / self.sd_
        Xva = (X[val_idx] - self.mu_) / self.sd_

        if self.task == "regression":
            self.y_mu_ = float(np.mean(y[tr_idx]))
            self.y_sd_ = float(max(np.std(y[tr_idx]), 1e-6))
            ytr = (y[tr_idx] - self.y_mu_) / self.y_sd_
            yva = (y[val_idx] - self.y_mu_) / self.y_sd_
        else:
            ytr = y[tr_idx]
            yva = y[val_idx]

        d_in = Xtr.shape[1]
        h1, h2 = self.hidden
        W1 = rng.normal(0.0, math.sqrt(2.0 / d_in), size=(d_in, h1))
        b1 = np.zeros(h1, dtype=np.float64)
        W2 = rng.normal(0.0, math.sqrt(2.0 / h1), size=(h1, h2))
        b2 = np.zeros(h2, dtype=np.float64)
        W3 = rng.normal(0.0, math.sqrt(1.0 / h2), size=(h2, 1))
        b3 = np.zeros(1, dtype=np.float64)
        if self.task == "classification":
            p0 = float(np.clip(np.mean(ytr), 1e-4, 1.0 - 1e-4))
            b3[0] = math.log(p0 / (1.0 - p0))
        params = [W1, b1, W2, b2, W3, b3]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]
        step = 0
        best_val = float("inf")
        best_params = [p.copy() for p in params]
        patience = 8
        bad = 0

        n_tr = len(Xtr)
        for ep in range(self.epochs):
            lr_t = self.lr * (0.5 * (1.0 + math.cos(math.pi * ep / max(self.epochs, 1))))
            lr_t = max(lr_t, self.lr * 0.05)
            idx_ep = rng.permutation(n_tr)
            for s in range(0, n_tr, self.batch_size):
                bi = idx_ep[s:s + self.batch_size]
                Xb = Xtr[bi]
                yb = ytr[bi]
                bs = len(Xb)
                out, (z1, a1, z2, a2) = self._forward(Xb, params)
                if self.task == "regression":
                    dout = (out - yb) / bs
                else:
                    p = expit(np.clip(out, -30.0, 30.0))
                    dout = (p - yb) / bs

                dout2 = dout[:, None]
                gW3 = a2.T @ dout2 + self.weight_decay * params[4]
                gb3 = np.sum(dout2, axis=0)
                da2 = dout2 @ params[4].T
                dz2 = da2 * (z2 > 0.0)
                gW2 = a1.T @ dz2 + self.weight_decay * params[2]
                gb2 = np.sum(dz2, axis=0)
                da1 = dz2 @ params[2].T
                dz1 = da1 * (z1 > 0.0)
                gW1 = Xb.T @ dz1 + self.weight_decay * params[0]
                gb1 = np.sum(dz1, axis=0)
                grads = [gW1, gb1, gW2, gb2, gW3, gb3]

                step += 1
                bc1 = 1.0 - 0.9 ** step
                bc2 = 1.0 - 0.999 ** step
                for k in range(6):
                    m_adam[k] = 0.9 * m_adam[k] + 0.1 * grads[k]
                    v_adam[k] = 0.999 * v_adam[k] + 0.001 * (grads[k] * grads[k])
                    m_hat = m_adam[k] / bc1
                    v_hat = v_adam[k] / bc2
                    params[k] -= lr_t * m_hat / (np.sqrt(v_hat) + 1e-8)

            # Validation loss
            vout, _ = self._forward(Xva, params)
            if self.task == "regression":
                vloss = float(np.mean((vout - yva) ** 2))
            else:
                z = np.clip(vout, -30.0, 30.0)
                vloss = float(np.mean(np.logaddexp(0.0, z) - yva * z))
            if vloss < best_val - 1e-5:
                best_val = vloss
                best_params = [p.copy() for p in params]
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break

        self.params_ = best_params
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float64) - self.mu_) / self.sd_
        out, _ = self._forward(Xs, self.params_)
        return out * self.y_sd_ + self.y_mu_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float64) - self.mu_) / self.sd_
        out, _ = self._forward(Xs, self.params_)
        return expit(np.clip(out, -30.0, 30.0))


# =====================================================================
# Physics-Grounded 10 Hz Lap-Level Model (Strictly Refit on TRAIN Split)
# =====================================================================

def fit_physics_10hz(
    df_laps_train: pd.DataFrame,
    group_col: Optional[str] = "owner",
) -> Dict[str, Any]:
    """Fit momentum-theory 3D-path lap physics strictly on T100S laps in TRAIN split.

    Zero target-airframe labels used: T100 / T70 / T70P / FC200 are obtained via
    zero-shot rotor-momentum + airframe-spec transfer from T100S!
    """
    ref_spec = EXTENDED_AIRFRAMES["T100S"]
    work = df_laps_train[df_laps_train["drone_type"] == "T100S"].copy()
    if len(work) < 100:
        work = df_laps_train.copy()

    d = np.maximum(work["d_m"].to_numpy(dtype=np.float64), 1.0)
    dh = work["dh_m"].to_numpy(dtype=np.float64)
    d3d = np.hypot(d, dh)
    ex_dhp = np.maximum(dh - 0.25 * d, 0.0)
    ex_dhn = np.maximum(-dh - 0.25 * d, 0.0)
    q = np.clip(work["load_kg"].to_numpy(dtype=np.float64), 15.0, 150.0)
    tau = work["tau_s"].to_numpy(dtype=np.float64)
    soc_b = work["soc_before"].to_numpy(dtype=np.float64)
    soc_a = work["soc_after"].to_numpy(dtype=np.float64)
    e_obs = pl.soc_drop_to_wh(soc_b, soc_a, nominal_kwh=float(ref_spec["nominal_kwh"]))

    # Clip 1%-99% extreme outliers strictly on TRAIN
    lt, ht = np.quantile(tau, [0.01, 0.99])
    le, he = np.quantile(e_obs, [0.01, 0.99])
    keep = (tau >= lt) & (tau <= ht) & (e_obs >= le) & (e_obs <= he) & (e_obs > 15.0)
    d, dh, d3d, ex_dhp, ex_dhn, q, tau, e_obs = (
        d[keep], dh[keep], d3d[keep], ex_dhp[keep], ex_dhn[keep], q[keep], tau[keep], e_obs[keep]
    )

    def _huber(r: np.ndarray, delta: float) -> float:
        a = np.abs(r)
        return float(np.mean(np.where(a <= delta, 0.5 * r * r, delta * (a - 0.5 * delta))))

    # 1) Lap time model: within-group demeaned non-negative slopes
    Xt = np.column_stack([d3d / 300.0, ex_dhp / 100.0, ex_dhn / 100.0, (q - 70.0) / 30.0])
    if group_col and group_col in work.columns and work.loc[keep, group_col].nunique() >= 5:
        g_ser = work.loc[keep, group_col].to_numpy()
        df_tmp = pd.DataFrame(Xt, columns=["x0", "x1", "x2", "x3"])
        df_tmp["y"] = tau
        df_tmp["g"] = g_ser
        gm = df_tmp.groupby("g")[["y", "x0", "x1", "x2", "x3"]].transform("mean")
        yt_dm = (df_tmp["y"] - gm["y"]).to_numpy(dtype=np.float64)
        Xt_dm = (df_tmp[["x0", "x1", "x2", "x3"]] - gm[["x0", "x1", "x2", "x3"]]).to_numpy(dtype=np.float64)
    else:
        yt_dm = tau - np.mean(tau)
        Xt_dm = Xt - np.mean(Xt, axis=0)

    res_t = minimize(
        lambda b: _huber(Xt_dm @ b - yt_dm, 30.0),
        x0=np.array([45.0, 15.0, 15.0, 4.0]),
        method="L-BFGS-B",
        bounds=[(15.0, 150.0), (0.0, 100.0), (0.0, 100.0), (0.0, 25.0)],
    )
    c_d, c_dhp, c_dhn, c_q = [float(v) for v in res_t.x]
    tau_0 = float(np.median(tau - (c_d * Xt[:, 0] + c_dhp * Xt[:, 1] + c_dhn * Xt[:, 2] + c_q * Xt[:, 3])))
    tau_0 = max(tau_0, 15.0)

    # 2) Energy model: divide out exact rotor-momentum (m_empty + q)^1.5 factor
    m_empty = float(ref_spec["empty_kg"])
    q_typ = 0.78 * float(ref_spec["cap_kg"])
    m_ref_tot = m_empty + q_typ
    m15 = ((m_empty + q) / m_ref_tot) ** 1.5
    e_norm = e_obs / m15

    dhp_g = np.maximum(dh, 0.0)
    dhn_g = np.maximum(-dh, 0.0)
    Xe = np.column_stack([d3d / 300.0, dhp_g / 100.0, dhn_g / 100.0])
    if group_col and group_col in work.columns and work.loc[keep, group_col].nunique() >= 5:
        df_e = pd.DataFrame(Xe, columns=["x0", "x1", "x2"])
        df_e["y"] = e_norm
        df_e["g"] = g_ser
        gme = df_e.groupby("g")[["y", "x0", "x1", "x2"]].transform("mean")
        ye_dm = (df_e["y"] - gme["y"]).to_numpy(dtype=np.float64)
        Xe_dm = (df_e[["x0", "x1", "x2"]] - gme[["x0", "x1", "x2"]]).to_numpy(dtype=np.float64)
    else:
        ye_dm = e_norm - np.mean(e_norm)
        Xe_dm = Xe - np.mean(Xe, axis=0)

    res_e = minimize(
        lambda b: _huber(Xe_dm @ b - ye_dm, 60.0),
        x0=np.array([170.0, 20.0, 45.0]),
        method="L-BFGS-B",
        bounds=[(40.0, 500.0), (0.0, 250.0), (0.0, 250.0)],
    )
    e_d, e_dhp, e_dhn = [float(v) for v in res_e.x]
    e_0 = float(np.median(e_norm - (e_d * Xe[:, 0] + e_dhp * Xe[:, 1] + e_dhn * Xe[:, 2])))
    e_0 = max(e_0, 40.0)

    return {
        "model": "T100S",
        "tau_0": tau_0, "c_d": c_d, "c_dhp": c_dhp, "c_dhn": c_dhn, "c_q": c_q,
        "e_0": e_0, "e_d": e_d, "e_dhp": e_dhp, "e_dhn": e_dhn,
        "m_ref_tot": m_ref_tot,
        "p_hover_ref_kw": float(ref_spec["p_hover_kw"]),
        "v_cruise_ref": float(ref_spec["v_cruise"]),
        "v_up_ref": float(ref_spec["v_up"]),
        "v_dn_ref": float(ref_spec["v_dn"]),
        "power_blend_alpha": 0.85,
        "n_train_t100s": int(np.sum(keep)),
    }


def predict_physics_10hz(
    df_laps: pd.DataFrame,
    phi_base: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict (tau_s, e_wh, soc_drop_pp) using momentum-theory physics + nonlinear LiPo sag."""
    d = np.maximum(df_laps["d_m"].to_numpy(dtype=np.float64), 1.0)
    dh = df_laps["dh_m"].to_numpy(dtype=np.float64)
    d3d = np.hypot(d, dh)
    ex_dhp = np.maximum(dh - 0.25 * d, 0.0)
    ex_dhn = np.maximum(-dh - 0.25 * d, 0.0)
    dhp_g = np.maximum(dh, 0.0)
    dhn_g = np.maximum(-dh, 0.0)
    q = np.clip(df_laps["load_kg"].to_numpy(dtype=np.float64), 15.0, 220.0)
    soc_b = np.clip(df_laps["soc_before"].to_numpy(dtype=np.float64), 5.0, 100.0)
    models = df_laps["drone_type"].astype(str).to_numpy()

    n = len(df_laps)
    tau_hat = np.empty(n, dtype=np.float64)
    e_hat = np.empty(n, dtype=np.float64)
    dsoc_hat = np.empty(n, dtype=np.float64)

    for m_name in np.unique(models):
        idx = np.flatnonzero(models == m_name)
        spec = EXTENDED_AIRFRAMES.get(m_name, EXTENDED_AIRFRAMES["T100S"])
        r_cr = float(phi_base["v_cruise_ref"]) / float(spec["v_cruise"])
        r_up = float(phi_base["v_up_ref"]) / float(spec["v_up"])
        r_dn = float(phi_base["v_dn_ref"]) / float(spec["v_dn"])

        tau_0 = float(phi_base["tau_0"])
        e_scale = 1.0
        if m_name == "T100":
            # Same zero-shot dwell offset from V5 physics_layer.py
            tau_ref_nom = tau_0 + float(phi_base["c_d"]) * (250.0 / 300.0)
            tau_0 = max(20.0, tau_0 - 9.375)
            tau_tgt_nom = tau_0 + float(phi_base["c_d"]) * r_cr * (250.0 / 300.0)
            e_scale = tau_tgt_nom / max(tau_ref_nom, 20.0)

        t_i = (
            tau_0
            + float(phi_base["c_d"]) * r_cr * (d3d[idx] / 300.0)
            + float(phi_base["c_dhp"]) * r_up * (ex_dhp[idx] / 100.0)
            + float(phi_base["c_dhn"]) * r_dn * (ex_dhn[idx] / 100.0)
            + float(phi_base["c_q"]) * ((q[idx] - 70.0) / 30.0)
        )
        t_i = np.maximum(t_i, 15.0)

        m_empty = float(spec["empty_kg"])
        q_typ = 0.78 * float(spec["cap_kg"])
        m15_within = ((m_empty + q[idx]) / (m_empty + q_typ)) ** 1.5
        m15_global = ((m_empty + q[idx]) / float(phi_base["m_ref_tot"])) ** 1.5
        if m_name == "T100S":
            p_ratio = m15_global
        else:
            p_ph = (float(spec["p_hover_kw"]) / float(phi_base["p_hover_ref_kw"])) * m15_within
            alpha = float(phi_base["power_blend_alpha"])
            p_ratio = (p_ph ** alpha) * (m15_global ** (1.0 - alpha))

        e_route = (
            float(phi_base["e_0"])
            + float(phi_base["e_d"]) * (d3d[idx] / 300.0)
            + float(phi_base["e_dhp"]) * (dhp_g[idx] / 100.0)
            + float(phi_base["e_dhn"]) * (dhn_g[idx] / 100.0)
        )
        e_i = np.maximum(e_scale * p_ratio * e_route, 20.0)
        ds_i = pl.soc_drop(e_i, soc_b[idx], nominal_kwh=float(spec["nominal_kwh"]))

        tau_hat[idx] = t_i
        e_hat[idx] = e_i
        dsoc_hat[idx] = ds_i

    return tau_hat, e_hat, dsoc_hat


def predict_physics_zhushan(
    df: pd.DataFrame,
    phi_t100s: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predict (tau_s, e_wh, lap_soc_drop_pp, sortie_soc_used_pp) on 02_竹山架次.parquet.

    Uses exact V5 momentum-theory airframe transfer & nonlinear LiPo sag rollout.
    """
    d = np.maximum(df["range_m"].to_numpy(dtype=np.float64), 1.0)
    dh = df["dh_m"].to_numpy(dtype=np.float64)
    sl = np.clip(df["slope_far"].to_numpy(dtype=np.float64), 0.0, 65.0)
    el = df["elev_base"].to_numpy(dtype=np.float64)
    w = np.clip(df["wind_ms"].fillna(1.13).to_numpy(dtype=np.float64), 0.0, 15.0)
    q = np.clip(df["payload_per_lap_kg"].to_numpy(dtype=np.float64), 15.0, 150.0)
    b0 = np.clip(df["battery_start_pct"].to_numpy(dtype=np.float64), 10.0, 100.0)
    laps = np.maximum(df["platform_laps"].to_numpy(dtype=np.float64), 1.0)
    models = df["model"].astype(str).to_numpy()

    n = len(df)
    tau_hat = np.empty(n, dtype=np.float64)
    e_hat = np.empty(n, dtype=np.float64)
    lap_dsoc = np.empty(n, dtype=np.float64)
    sortie_dsoc = np.empty(n, dtype=np.float64)

    phi_cache: Dict[str, Dict[str, Any]] = {"T100S": phi_t100s}
    for m_name in np.unique(models):
        idx = np.flatnonzero(models == m_name)
        if m_name not in phi_cache:
            if m_name in pl.AIRFRAMES:
                phi_cache[m_name] = pl.physics_transfer_from_t100s(phi_t100s, m_name)
            else:
                # Fallback to T70P/other via T70 transfer + nominal_kwh override
                spec = EXTENDED_AIRFRAMES.get(m_name, EXTENDED_AIRFRAMES["T100S"])
                base_m = "T70" if "T70" in m_name else "T100S"
                phi_cache[m_name] = pl.physics_transfer_from_t100s(phi_t100s, base_m, nominal_kwh_override=float(spec["nominal_kwh"]))
        ph = phi_cache[m_name]
        t_i, e_i = pl.predict_lap_physics(d[idx], dh[idx], sl[idx], el[idx], w[idx], q[idx], ph)
        nom_kwh = float(ph["nominal_kwh"])
        tot_drop = np.minimum(pl.soc_drop(laps[idx] * e_i, b0[idx], nominal_kwh=nom_kwh), b0[idx])
        tau_hat[idx] = t_i
        e_hat[idx] = e_i
        sortie_dsoc[idx] = tot_drop
        lap_dsoc[idx] = tot_drop / laps[idx]

    return tau_hat, e_hat, lap_dsoc, sortie_dsoc


def expand_sorties_to_lap_decisions(df: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct lap-boundary (continue=1 vs swap=0) decision rows from sortie battery telemetry."""
    b0 = df["battery_start_pct"].to_numpy(dtype=np.float64)
    b1 = df["battery_end_pct"].to_numpy(dtype=np.float64)
    laps = df["platform_laps"].to_numpy(dtype=np.int32)
    models = df["model"].astype(str).to_numpy()
    nom_kwh = np.array([float(EXTENDED_AIRFRAMES.get(m, EXTENDED_AIRFRAMES["T100S"])["nominal_kwh"]) for m in models])

    tot_wh = pl.soc_drop_to_wh(b0, b1, nominal_kwh=nom_kwh)
    e_per_lap = tot_wh / np.maximum(laps, 1)

    rows_idx: List[int] = []
    lap_k_list: List[int] = []
    soc_after_list: List[float] = []
    cont_list: List[int] = []

    for i in range(len(df)):
        L = int(laps[i])
        if L < 1 or L > 20:
            continue
        b_curr = float(b0[i])
        ei = float(e_per_lap[i])
        kw = float(nom_kwh[i])
        for k in range(1, L + 1):
            db = float(pl.soc_drop(ei, b_curr, nominal_kwh=kw))
            b_curr = max(0.0, b_curr - db)
            rows_idx.append(i)
            lap_k_list.append(k)
            soc_after_list.append(b_curr if k < L else float(b1[i]))
            cont_list.append(1 if k < L else 0)

    out = df.iloc[rows_idx].copy().reset_index(drop=True)
    out["lap_idx"] = np.array(lap_k_list, dtype=np.int32)
    out["soc_after"] = np.array(soc_after_list, dtype=np.float64)
    out["continue_next"] = np.array(cont_list, dtype=np.int32)
    return out


def bellman_continue_probs_at_soc(
    tau_s: np.ndarray,
    e_wh: np.ndarray,
    q_kg: np.ndarray,
    soc_after: np.ndarray,
    models: np.ndarray,
    theta: Dict[str, Any],
    phi_t100s: Dict[str, Any],
) -> np.ndarray:
    """Compute exact Rust-IRL Bellman P(continue | soc_after, route) via linear interpolation on 51-state SOC grid."""
    n = len(tau_s)
    probs = np.empty(n, dtype=np.float64)
    for m_name in np.unique(models):
        idx = np.flatnonzero(models == m_name)
        spec = EXTENDED_AIRFRAMES.get(m_name, EXTENDED_AIRFRAMES["T100S"])
        nom_kwh = float(spec["nominal_kwh"])
        phi_m = dict(phi_t100s)
        phi_m["nominal_kwh"] = nom_kwh
        z_df = pd.DataFrame({
            "tau_s": tau_s[idx],
            "e_wh": e_wh[idx],
            "payload_per_lap_kg": q_kg[idx],
            "battery_start_pct": np.full(len(idx), 98.0),
        })
        sol = ri.solve_bellman(z_df, phi_m, theta, nominal_kwh=nom_kwh)
        p_cont_grid = sol["p_cont"]  # shape (len(idx), 51)
        pos = np.clip(soc_after[idx] / 2.0, 0.0, ri.N_STATES - 1.0001)
        ilo = np.floor(pos).astype(np.int32)
        fr = pos - ilo
        ar = np.arange(len(idx))
        probs[idx] = (1.0 - fr) * p_cont_grid[ar, ilo] + fr * p_cont_grid[ar, ilo + 1]
    return np.clip(probs, 1e-6, 1.0 - 1e-6)
