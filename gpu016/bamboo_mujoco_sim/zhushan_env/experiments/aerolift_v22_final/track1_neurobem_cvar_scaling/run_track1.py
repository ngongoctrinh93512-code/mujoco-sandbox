#!/usr/bin/env python3
"""
AeroLift v2.2 Final — Track 1 Benchmark:
  NeuroBEM-Style Hybrid Physics + Rockafellar-Uryasev Conformal CVaR +
  RAPTOR Online K-Shot Adaptation + Log-Log Data-Scale Learning Curves.

Strict Zero-Leakage Protocol:
  - Exp 1A-i (Cross-Airframe Transfer):
      Fit ONLY on T100 (25,213 laps; 80% flight-grouped train / 20% flight-grouped cal).
      Zero target-airframe labels touched in fitting, residual MLP, sigma_hat, or conformal
      calibration. Evaluated across all 4 unseen airframes (T100S, DJI FlyCart 200, T70, T70P)
      for K in {0, 1, 3, 5} causal first-laps per unseen operator.
  - Exp 1A-ii (Cross-Province Transfer):
      Fit ONLY on Sichuan T100 (15,875 laps; 80/20 flight-grouped).
      Zero Fujian/Jiangxi/Yunnan labels AND zero T100S/T70/T70P labels in training.
      Evaluated across unseen provinces Fujian, Jiangxi, and Yunnan for K in {0, 1, 3, 5}.
  - Exp 1B (Log-Log Data-Scale Learning Curve):
      Fixed chronological + spatial held-out test set (26,739 laps: ALL 7,740 laps from
      Fujian/Jiangxi/Yunnan + latest 18,999 chronological laps after 2026-12-05).
      Subsample training pool (139,902 laps) at N in {200, 300, 1000, 5000, 20000, 50000, 130000}
      across 5 seeds each (flight-grouped), evaluating:
        (a) Mean SOC MAE & Pinball Loss
        (b) CVaR-99 Tail Violation Rate (TVR@99) & Expected Shortfall Calibration Error (ESCE@99)
        (c) Rare Mountain High-Energy Tail Recall (top-2% energy laps).

CPU-only execution. Pure-NumPy inference.
"""
from __future__ import annotations

import json
import math
import shutil
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ZHUSHAN_ENV_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env")
EXP1_DIR = ZHUSHAN_ENV_DIR / "experiments" / "icml2027_benchmark" / "exp1_cross_machine_exante"
OUT_DIR = ZHUSHAN_ENV_DIR / "experiments" / "aerolift_v22_final" / "track1_neurobem_cvar_scaling"
DEPLOY_DIR = ZHUSHAN_ENV_DIR / "deploy_real_flight"
LAPS_PQ = EXP1_DIR / "clean_laps_all_airframes.parquet"
DB_PATH = Path("/data/zh_dji_pool/progress_pool.db")

for _p in (str(ZHUSHAN_ENV_DIR), str(EXP1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hybrid_aero as ha
from run_cross_machine_benchmark import (
    NumpyHistGBDT,
    NumpyMLP,
)

UNSEEN_AIRFRAMES = ["T100S", "DJI FlyCart 200", "T70", "T70P"]
UNSEEN_PROVINCES = [
    ("福建", "Fujian"),
    ("江西", "Jiangxi"),
    ("云南", "Yunnan"),
]
K_SHOTS = [0, 1, 3, 5]
SCALE_NS = [200, 300, 1000, 5000, 20000, 50000, 130000]
SCALE_SEEDS = [11, 22, 33, 44, 55]

# Normal quantile constants for Gaussian / CMU MC baselines
Z_90 = 1.2815515655446004
Z_95 = 1.6448536269514722
Z_99 = 2.3263478740408408
# Normal CVaR multipliers: phi(z_a) / (1 - a)
CVAR_NORM_95 = 2.0627128078996725
CVAR_NORM_99 = 2.665214220345806


def load_laps_with_provinces() -> pd.DataFrame:
    df = pd.read_parquet(LAPS_PQ)
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    pilots = pd.read_sql("SELECT owner, prov FROM pilots_pool", con)
    con.close()
    df = df.merge(pilots, on="owner", how="left")
    df["prov"] = df["prov"].fillna("未标注")
    df["lap_is_first"] = (df["lap_idx"].to_numpy(dtype=np.int64) == 0).astype(np.float64)
    # Deterministic chronological sort for causal online adaptation
    df = df.sort_values(["owner", "start_ts_ms", "rid", "lap_idx"]).reset_index(drop=True)
    return df


# ==============================================================================
# Baseline Models for Exp 1A (Strictly Fitted on Source Split Only)
# ==============================================================================
class PureMomentumGaussianBaseline:
    """First-principles Momentum Theory backbone + homoscedastic Gaussian tail model."""

    def __init__(self, source_spec: Dict[str, float]):
        self.source_spec = dict(source_spec)
        self.mom_ = ha.MomentumPhysicsModel(source_spec)
        self.sigma_const_: float = 4.0

    def fit(self, df_tr: pd.DataFrame) -> "PureMomentumGaussianBaseline":
        self.mom_.fit(df_tr)
        pred_tr = self.mom_.predict(df_tr, self.source_spec)
        resid = df_tr["soc_drop_pp"].to_numpy(dtype=np.float64) - pred_tr["soc_drop_pp"]
        self.sigma_const_ = max(float(np.std(resid, ddof=1)), 0.5)
        return self

    def predict(self, df: pd.DataFrame, target_spec: Dict[str, float]) -> Dict[str, np.ndarray]:
        out = self.mom_.predict(df, target_spec)
        yh = out["soc_drop_pp"]
        s = self.sigma_const_
        out["var_95"] = np.maximum(yh + Z_95 * s, 0.0)
        out["cvar_95"] = np.maximum(yh + CVAR_NORM_95 * s, 0.0)
        out["var_99"] = np.maximum(yh + Z_99 * s, 0.0)
        out["cvar_99"] = np.maximum(yh + CVAR_NORM_99 * s, 0.0)
        return out

    def predict_multi_airframe(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        afs = df["drone_type"].astype(str).to_numpy()
        n = len(df)
        out: Optional[Dict[str, np.ndarray]] = None
        for af in np.unique(afs):
            mask = afs == af
            sub = self.predict(df.iloc[np.where(mask)[0]], ha.get_airframe_spec(str(af)))
            if out is None:
                out = {k: np.empty(n, dtype=np.float64) for k in sub}
            for k, v in sub.items():
                out[k][mask] = v
        assert out is not None
        return out


class BlackBoxHistGBDTBaseline:
    """Pure black-box HistGBDT (no physics scaling) + empirical residual quantiles on source."""

    FEAT_COLS = ["d_m", "dh_m", "loaded_kg", "soc_start_lap", "lap_is_first"]

    def __init__(self, n_estimators: int = 120, max_depth: int = 5, learning_rate: float = 0.07):
        self.gbdt_soc_ = NumpyHistGBDT(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate)
        self.gbdt_tau_ = NumpyHistGBDT(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate)
        self.q95_: float = 5.0
        self.c95_: float = 7.0
        self.q99_: float = 10.0
        self.c99_: float = 12.0

    def fit(self, df_tr: pd.DataFrame, df_cal: Optional[pd.DataFrame] = None) -> "BlackBoxHistGBDTBaseline":
        X_tr = df_tr[self.FEAT_COLS].to_numpy(dtype=np.float64)
        self.gbdt_soc_.fit(X_tr, df_tr["soc_drop_pp"].to_numpy(dtype=np.float64))
        self.gbdt_tau_.fit(X_tr, df_tr["lap_time_s"].to_numpy(dtype=np.float64))

        ref_df = df_tr if df_cal is None else df_cal
        X_ref = ref_df[self.FEAT_COLS].to_numpy(dtype=np.float64)
        resid = ref_df["soc_drop_pp"].to_numpy(dtype=np.float64) - np.maximum(self.gbdt_soc_.predict(X_ref), 0.1)
        r_sorted = np.sort(resid)
        n = len(r_sorted)
        k95 = min(n, max(1, int(math.ceil((n + 1) * 0.95))))
        k99 = min(n, max(1, int(math.ceil((n + 1) * 0.99))))
        self.q95_ = float(r_sorted[k95 - 1])
        self.q99_ = float(r_sorted[k99 - 1])
        self.c95_ = float(self.q95_ + float(np.mean(np.maximum(r_sorted - self.q95_, 0.0))) / 0.05)
        self.c99_ = float(self.q99_ + float(np.mean(np.maximum(r_sorted - self.q99_, 0.0))) / 0.01)
        return self

    def predict(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        X = df[self.FEAT_COLS].to_numpy(dtype=np.float64)
        dsoc = np.maximum(self.gbdt_soc_.predict(X), 0.1)
        tau = np.maximum(self.gbdt_tau_.predict(X), 15.0)
        return {
            "soc_drop_pp": dsoc,
            "lap_time_s": tau,
            "var_95": np.maximum(dsoc + self.q95_, 0.0),
            "cvar_95": np.maximum(dsoc + self.c95_, 0.0),
            "var_99": np.maximum(dsoc + self.q99_, 0.0),
            "cvar_99": np.maximum(dsoc + self.c99_, 0.0),
        }


class CMUStyleResidualMLPBaseline:
    """
    Faithful CMU ICRA 2021-style baseline:
      - Neural residual MLP on raw dimensional kinematic/payload features (no Buckingham-Pi
        airframe scaling), predicting residual above a simple linear-in-distance/mass baseline.
      - Ad-hoc exponential/Gaussian energy uncertainty G(e, b) evaluated via open-loop Monte
        Carlo sampling (500 draws per lap), calibrated on T100 train residuals.
    """

    def __init__(self, seed: int = 42, n_mc: int = 500):
        self.seed = int(seed)
        self.n_mc = int(n_mc)
        self.lin_w_soc_: Optional[np.ndarray] = None
        self.lin_w_tau_: Optional[np.ndarray] = None
        self.mlp_soc_ = NumpyMLP(hidden=(64, 32), l2=1e-3, epochs=90, seed=seed)
        self.mlp_tau_ = NumpyMLP(hidden=(64, 32), l2=1e-3, epochs=90, seed=seed + 1)
        # Ad-hoc G(e, b) uncertainty params: sigma = a_g * exp(b_g * (1 - soc/100)) * sqrt(max(e_hat, 1)/17)
        self.sigma_base_: float = 3.5
        self.b_soc_exp_: float = 0.25

    @staticmethod
    def _features(df: pd.DataFrame) -> np.ndarray:
        d = df["d_m"].to_numpy(dtype=np.float64)
        dh = df["dh_m"].to_numpy(dtype=np.float64)
        d3d = np.hypot(d, dh)
        q = df["loaded_kg"].to_numpy(dtype=np.float64)
        soc0 = df["soc_start_lap"].to_numpy(dtype=np.float64)
        slope = dh / np.maximum(d3d, 1.0)
        is_first = df["lap_is_first"].to_numpy(dtype=np.float64)
        return np.column_stack([d, dh, d3d, q, soc0, slope, is_first])

    @staticmethod
    def _linear_design(df: pd.DataFrame) -> np.ndarray:
        d = df["d_m"].to_numpy(dtype=np.float64)
        dh = df["dh_m"].to_numpy(dtype=np.float64)
        q = df["loaded_kg"].to_numpy(dtype=np.float64)
        return np.column_stack([np.ones_like(d), d / 300.0, np.abs(dh) / 100.0, dh / 100.0, q / 70.0])

    def fit(self, df_tr: pd.DataFrame) -> "CMUStyleResidualMLPBaseline":
        A = self._linear_design(df_tr)
        y_soc = df_tr["soc_drop_pp"].to_numpy(dtype=np.float64)
        y_tau = df_tr["lap_time_s"].to_numpy(dtype=np.float64)
        reg = 1e-2 * np.eye(A.shape[1])
        self.lin_w_soc_ = np.linalg.solve(A.T @ A + reg, A.T @ y_soc)
        self.lin_w_tau_ = np.linalg.solve(A.T @ A + reg, A.T @ y_tau)

        base_soc = A @ self.lin_w_soc_
        base_tau = A @ self.lin_w_tau_
        X = self._features(df_tr)
        self.mlp_soc_.fit(X, y_soc - base_soc)
        self.mlp_tau_.fit(X, y_tau - base_tau)

        yh = np.maximum(base_soc + self.mlp_soc_.predict(X), 0.5)
        soc0 = df_tr["soc_start_lap"].to_numpy(dtype=np.float64)
        resid = y_soc - yh
        # Fit ad-hoc exponential G(e, b) scale parameter on T100 train residuals
        low_soc = resid[soc0 < 55.0]
        hi_soc = resid[soc0 >= 55.0]
        s_lo = float(np.std(low_soc)) if len(low_soc) > 20 else float(np.std(resid))
        s_hi = float(np.std(hi_soc)) if len(hi_soc) > 20 else float(np.std(resid))
        ratio = float(np.clip(s_lo / max(s_hi, 0.5), 1.0, 2.0))
        self.b_soc_exp_ = math.log(ratio) / 0.45
        scale_raw = np.exp(self.b_soc_exp_ * np.clip((100.0 - soc0) / 100.0, 0.0, 1.0)) * np.sqrt(np.maximum(yh, 1.0) / 17.0)
        self.sigma_base_ = max(float(np.std(resid / np.maximum(scale_raw, 0.25))), 0.5)
        return self

    def predict(self, df: pd.DataFrame, seed: int = 12345) -> Dict[str, np.ndarray]:
        assert self.lin_w_soc_ is not None and self.lin_w_tau_ is not None
        A = self._linear_design(df)
        X = self._features(df)
        yh = np.maximum(A @ self.lin_w_soc_ + self.mlp_soc_.predict(X), 0.5)
        tau = np.maximum(A @ self.lin_w_tau_ + self.mlp_tau_.predict(X), 15.0)
        soc0 = df["soc_start_lap"].to_numpy(dtype=np.float64)

        # Open-loop Monte Carlo uncertainty rollout (chunked to keep memory low)
        sigma = self.sigma_base_ * np.exp(self.b_soc_exp_ * np.clip((100.0 - soc0) / 100.0, 0.0, 1.0)) * np.sqrt(np.maximum(yh, 1.0) / 17.0)
        rng = np.random.default_rng(seed)
        n = len(yh)
        v95 = np.empty(n, dtype=np.float64)
        c95 = np.empty(n, dtype=np.float64)
        v99 = np.empty(n, dtype=np.float64)
        c99 = np.empty(n, dtype=np.float64)
        chunk = 4096
        k95 = int(math.ceil(0.95 * self.n_mc)) - 1
        k99 = int(math.ceil(0.99 * self.n_mc)) - 1
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            draws = yh[s:e, None] + sigma[s:e, None] * rng.standard_normal((e - s, self.n_mc))
            draws = np.maximum(draws, 0.0)
            draws.sort(axis=1)
            v95[s:e] = draws[:, k95]
            c95[s:e] = draws[:, k95:].mean(axis=1)
            v99[s:e] = draws[:, k99]
            c99[s:e] = draws[:, k99:].mean(axis=1)
        return {
            "soc_drop_pp": yh,
            "lap_time_s": tau,
            "var_95": v95,
            "cvar_95": c95,
            "var_99": v99,
            "cvar_99": c99,
        }


# ==============================================================================
# Causal K-Shot Online Evaluation Helper (Zero Future Leakage)
# ==============================================================================
def split_prefix_and_eval_by_owner(
    df_sub: pd.DataFrame,
    k_max: int = 5,
    group_cols: Tuple[str, ...] = ("owner",),
) -> Tuple[Dict[Tuple[Any, ...], pd.DataFrame], pd.DataFrame]:
    """
    For each operator group (sorted chronologically), hold the first `k_max` laps
    as the online adaptation prefix and evaluate ALL methods (K=0, 1, 3, 5 and
    all baselines) on the EXACT same post-prefix laps (`rank >= k_max`).
    Groups with <= k_max laps are skipped from the K-shot test set so K=0..5
    are strictly apples-to-apples.
    """
    prefixes: Dict[Tuple[Any, ...], pd.DataFrame] = {}
    eval_parts: List[pd.DataFrame] = []
    for key, g in df_sub.groupby(list(group_cols), sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        g_sorted = g.sort_values(["start_ts_ms", "rid", "lap_idx"]).reset_index(drop=True)
        if len(g_sorted) <= k_max:
            continue
        prefixes[key] = g_sorted.iloc[:k_max].copy()
        eval_parts.append(g_sorted.iloc[k_max:].copy())
    df_eval = pd.concat(eval_parts, ignore_index=True) if eval_parts else df_sub.iloc[:0].copy()
    return prefixes, df_eval


def eval_neurobem_kshot(
    model: ha.NeuroBEMConformalAeroModel,
    prefixes: Dict[Tuple[Any, ...], pd.DataFrame],
    df_eval: pd.DataFrame,
    k_shots: int,
    group_cols: Tuple[str, ...] = ("owner",),
    adapt_sigma: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Fit one `OnlineAeroDwellAdapter` per group on ONLY its first `k_shots` laps,
    then evaluate zero-gradient on all remaining laps in `df_eval`.
    """
    n = len(df_eval)
    out: Optional[Dict[str, np.ndarray]] = None
    adapter_states: List[Dict[str, float]] = []

    # Map group -> fitted adapter
    adapters: Dict[Tuple[Any, ...], ha.OnlineAeroDwellAdapter] = {}
    for key, g_pre in prefixes.items():
        adp = ha.OnlineAeroDwellAdapter(adapt_sigma=adapt_sigma)
        if k_shots > 0:
            sub_k = g_pre.iloc[:k_shots]
            for row_i in range(len(sub_k)):
                r = sub_k.iloc[row_i]
                af_name = str(r["drone_type"])
                sp = ha.get_airframe_spec(af_name)
                base_single = model.predict_single(
                    d_m=float(r["d_m"]),
                    dh_m=float(r["dh_m"]),
                    loaded_kg=float(r["loaded_kg"]),
                    soc_start_lap=float(r["soc_start_lap"]),
                    target_spec=sp,
                    lap_is_first=bool(int(r["lap_idx"]) == 0),
                    adapter=None,
                )
                pre_single = model.predict_single(
                    d_m=float(r["d_m"]),
                    dh_m=float(r["dh_m"]),
                    loaded_kg=float(r["loaded_kg"]),
                    soc_start_lap=float(r["soc_start_lap"]),
                    target_spec=sp,
                    lap_is_first=bool(int(r["lap_idx"]) == 0),
                    adapter=adp,
                )
                adp.update(
                    obs_soc_drop_pp=float(r["soc_drop_pp"]),
                    obs_lap_time_s=float(r["lap_time_s"]),
                    base_e_wh=base_single["e_wh"],
                    base_lap_time_s=base_single["lap_time_s"],
                    p_hov_w=base_single["p_hov_w"],
                    soc_start_lap=float(r["soc_start_lap"]),
                    target_spec=sp,
                    physics_params=model.physics_params_,
                    pre_dsoc_pred=pre_single["soc_drop_pp"],
                    pre_sigma_hat=pre_single["sigma_hat"],
                )
        adapters[key] = adp
        adapter_states.append(adp.state_dict())

    # Predict per (group, airframe) in vectorized pure NumPy
    idx_col = np.arange(n)
    df_tmp = df_eval.copy()
    df_tmp["_eval_pos"] = idx_col
    for key, g in df_tmp.groupby(list(group_cols), sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        adp = adapters[key]
        for af, gaf in g.groupby("drone_type", sort=False):
            pos = gaf["_eval_pos"].to_numpy(dtype=np.int64)
            pred = model.predict(gaf, target_spec=str(af), adapter=adp)
            if out is None:
                out = {k: np.empty(n, dtype=np.float64) for k in pred}
            for k, v in pred.items():
                out[k][pos] = v
    assert out is not None
    summary_state = {
        "n_groups": len(adapter_states),
        "mean_alpha_power": round(float(np.mean([s["alpha_power_ema"] for s in adapter_states])), 4),
        "mean_delta_dwell_s": round(float(np.mean([s["delta_dwell_s_ema"] for s in adapter_states])), 3),
        "mean_sigma_scale": round(float(np.mean([s["sigma_scale_ema"] for s in adapter_states])), 4),
    }
    return out, summary_state


# ==============================================================================
# Exp 1A: Cross-Airframe & Cross-Province Benchmark
# ==============================================================================
def run_exp1a_cross_airframe(df: pd.DataFrame) -> Tuple[Dict[str, Any], ha.NeuroBEMConformalAeroModel]:
    t0 = time.time()
    df_t100 = df[df["drone_type"] == "T100"].reset_index(drop=True)
    tr_mask, cal_mask = ha.flight_grouped_train_cal_split(df_t100, cal_frac=0.20, seed=42)
    df_t100_tr = df_t100.iloc[np.where(tr_mask)[0]].reset_index(drop=True)
    df_t100_cal = df_t100.iloc[np.where(cal_mask)[0]].reset_index(drop=True)

    print(f"[Exp 1A-i] T100 strict split: total={len(df_t100)}, train={len(df_t100_tr)}, cal={len(df_t100_cal)}", flush=True)

    # 1. Fit all models STRICTLY on T100
    t100_spec = ha.get_airframe_spec("T100")
    m_pure = PureMomentumGaussianBaseline(t100_spec).fit(df_t100_tr)
    m_gbdt = BlackBoxHistGBDTBaseline(n_estimators=120, max_depth=5, learning_rate=0.07).fit(df_t100_tr, df_t100_cal)
    m_cmu = CMUStyleResidualMLPBaseline(seed=42, n_mc=500).fit(df_t100_tr)
    m_neuro = ha.NeuroBEMConformalAeroModel(source_spec=t100_spec, seed=42).fit(df_t100, cal_frac=0.20, seed=42)

    # Save canonical `.npz` and copy to deploy_real_flight + verify round-trip
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = OUT_DIR / "neurobem_conformal_cvar_params.npz"
    deploy_npz_path = DEPLOY_DIR / "neurobem_conformal_cvar_params.npz"
    m_neuro.save_npz(npz_path)
    shutil.copy2(npz_path, deploy_npz_path)

    # Verify exact round-trip load_npz() & benchmark inference latency vs CMU MC
    m_loaded = ha.NeuroBEMConformalAeroModel.load_npz(npz_path)
    df_bench = df_t100_cal.iloc[:1000].reset_index(drop=True)
    p_orig = m_neuro.predict(df_bench, "T100")
    p_load = m_loaded.predict(df_bench, "T100")
    max_diff = float(np.max(np.abs(p_orig["cvar_99"] - p_load["cvar_99"])))
    assert max_diff < 1e-12, f"NPZ round-trip mismatch: {max_diff}"

    ts0 = time.perf_counter()
    for _ in range(5):
        m_loaded.predict(df_bench, "T100")
    neuro_ms_per_1k = (time.perf_counter() - ts0) / 5.0 * 1000.0

    ts1 = time.perf_counter()
    m_cmu.predict(df_bench, seed=7)
    cmu_mc_ms_per_1k = (time.perf_counter() - ts1) * 1000.0

    ts2 = time.perf_counter()
    for _ in range(100):
        m_loaded.predict_single(250.0, 45.0, 70.0, 82.0, "T100S", lap_is_first=False)
    neuro_us_per_single = (time.perf_counter() - ts2) / 100.0 * 1e6

    # Evaluate on T100 held-out cal split (in-domain conformal verification)
    cal_pred = m_neuro.predict(df_t100_cal, "T100")
    t100_cal_metrics = ha.compute_tail_risk_metrics(
        df_t100_cal["soc_drop_pp"].to_numpy(),
        cal_pred["soc_drop_pp"],
        cal_pred["var_95"],
        cal_pred["cvar_95"],
        cal_pred["var_99"],
        cal_pred["cvar_99"],
        df_t100_cal["lap_time_s"].to_numpy(),
        cal_pred["lap_time_s"],
    )

    # Evaluate across all 4 unseen airframes (apples-to-apples post-prefix split + full zero-shot)
    per_airframe: Dict[str, Any] = {}
    full_zeroshot: Dict[str, Any] = {}
    all_method_names = [
        "Pure_Momentum",
        "BlackBox_HistGBDT",
        "CMU_Style_ResidualMLP",
        "NeuroBEM_ZeroShot_K0",
        "NeuroBEM_Online_K1",
        "NeuroBEM_Online_K3",
        "NeuroBEM_Online_K5",
    ]
    agg_preds: Dict[str, Dict[str, List[np.ndarray]]] = {
        m: {"yt": [], "yp": [], "v95": [], "c95": [], "v99": [], "c99": [], "tt": [], "tp": []}
        for m in all_method_names
    }

    for af in UNSEEN_AIRFRAMES:
        df_af = df[df["drone_type"] == af].reset_index(drop=True)
        sp_af = ha.get_airframe_spec(af)
        prefixes, df_eval = split_prefix_and_eval_by_owner(df_af, k_max=5, group_cols=("owner",))
        yt = df_eval["soc_drop_pp"].to_numpy(dtype=np.float64)
        tt = df_eval["lap_time_s"].to_numpy(dtype=np.float64)

        preds_map: Dict[str, Dict[str, np.ndarray]] = {}
        preds_map["Pure_Momentum"] = m_pure.predict(df_eval, sp_af)
        preds_map["BlackBox_HistGBDT"] = m_gbdt.predict(df_eval)
        preds_map["CMU_Style_ResidualMLP"] = m_cmu.predict(df_eval, seed=42)

        adapter_diag: Dict[str, Any] = {}
        for k in K_SHOTS:
            mname = "NeuroBEM_ZeroShot_K0" if k == 0 else f"NeuroBEM_Online_K{k}"
            p_k, st_k = eval_neurobem_kshot(m_neuro, prefixes, df_eval, k_shots=k, group_cols=("owner",))
            preds_map[mname] = p_k
            adapter_diag[mname] = st_k

        af_res: Dict[str, Any] = {
            "n_total_laps": int(len(df_af)),
            "n_eval_laps": int(len(df_eval)),
            "n_owners_eval": int(len(prefixes)),
            "models": {},
            "adapter_states": adapter_diag,
        }
        for mname in all_method_names:
            p = preds_map[mname]
            af_res["models"][mname] = ha.compute_tail_risk_metrics(
                yt, p["soc_drop_pp"], p["var_95"], p["cvar_95"], p["var_99"], p["cvar_99"], tt, p["lap_time_s"]
            )
            agg_preds[mname]["yt"].append(yt)
            agg_preds[mname]["yp"].append(p["soc_drop_pp"])
            agg_preds[mname]["v95"].append(p["var_95"])
            agg_preds[mname]["c95"].append(p["cvar_95"])
            agg_preds[mname]["v99"].append(p["var_99"])
            agg_preds[mname]["c99"].append(p["cvar_99"])
            agg_preds[mname]["tt"].append(tt)
            agg_preds[mname]["tp"].append(p["lap_time_s"])
        per_airframe[af] = af_res

        # Full-airframe zero-shot metrics (all 100% of laps, K=0)
        yt_full = df_af["soc_drop_pp"].to_numpy(dtype=np.float64)
        tt_full = df_af["lap_time_s"].to_numpy(dtype=np.float64)
        p_n0 = m_neuro.predict(df_af, sp_af)
        p_pm = m_pure.predict(df_af, sp_af)
        p_gb = m_gbdt.predict(df_af)
        p_cm = m_cmu.predict(df_af, seed=42)
        full_zeroshot[af] = {
            "Pure_Momentum": ha.compute_tail_risk_metrics(yt_full, p_pm["soc_drop_pp"], p_pm["var_95"], p_pm["cvar_95"], p_pm["var_99"], p_pm["cvar_99"], tt_full, p_pm["lap_time_s"]),
            "BlackBox_HistGBDT": ha.compute_tail_risk_metrics(yt_full, p_gb["soc_drop_pp"], p_gb["var_95"], p_gb["cvar_95"], p_gb["var_99"], p_gb["cvar_99"], tt_full, p_gb["lap_time_s"]),
            "CMU_Style_ResidualMLP": ha.compute_tail_risk_metrics(yt_full, p_cm["soc_drop_pp"], p_cm["var_95"], p_cm["cvar_95"], p_cm["var_99"], p_cm["cvar_99"], tt_full, p_cm["lap_time_s"]),
            "NeuroBEM_ZeroShot_K0": ha.compute_tail_risk_metrics(yt_full, p_n0["soc_drop_pp"], p_n0["var_95"], p_n0["cvar_95"], p_n0["var_99"], p_n0["cvar_99"], tt_full, p_n0["lap_time_s"]),
        }

    # Aggregate (pooled sample-weighted & macro-unweighted across the 4 unseen airframes)
    pooled_unseen: Dict[str, Any] = {}
    macro_unseen: Dict[str, Any] = {}
    macro_keys = [
        "soc_mae_pp", "tau_mae_s", "pinball_95", "pinball_99",
        "tvr_95_pct", "tvr_99_pct", "esce_95", "esce_99", "ru_obj_95", "ru_obj_99",
    ]
    for mname in all_method_names:
        d = agg_preds[mname]
        pooled_unseen[mname] = ha.compute_tail_risk_metrics(
            np.concatenate(d["yt"]),
            np.concatenate(d["yp"]),
            np.concatenate(d["v95"]),
            np.concatenate(d["c95"]),
            np.concatenate(d["v99"]),
            np.concatenate(d["c99"]),
            np.concatenate(d["tt"]),
            np.concatenate(d["tp"]),
        )
        macro_unseen[mname] = {
            k: round(float(np.mean([per_airframe[af]["models"][mname][k] for af in UNSEEN_AIRFRAMES])), 4)
            for k in macro_keys
        }

    print(f"[Exp 1A-i] Completed cross-airframe transfer in {time.time() - t0:.1f}s", flush=True)
    return {
        "t100_split": {"total": len(df_t100), "train": len(df_t100_tr), "cal": len(df_t100_cal)},
        "t100_physics_params": m_neuro.physics_params_,
        "t100_conformal_cal": m_neuro.train_meta_,
        "t100_cal_metrics": t100_cal_metrics,
        "latency_benchmark": {
            "neurobem_conformal_ms_per_1k_laps": round(neuro_ms_per_1k, 3),
            "cmu_mc500_ms_per_1k_laps": round(cmu_mc_ms_per_1k, 3),
            "speedup_vs_cmu_mc": round(cmu_mc_ms_per_1k / max(neuro_ms_per_1k, 1e-6), 1),
            "neurobem_single_lap_us": round(neuro_us_per_single, 2),
            "npz_roundtrip_max_abs_diff": max_diff,
        },
        "per_airframe": per_airframe,
        "full_zeroshot": full_zeroshot,
        "pooled_unseen_4af": pooled_unseen,
        "macro_unseen_4af": macro_unseen,
    }, m_neuro


def run_exp1a_cross_province(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Strict Zero-Leakage Cross-Province Transfer:
      Train ONLY on Sichuan T100 (15,875 laps; 80/20 flight-grouped).
      Evaluate on ALL unseen provinces: Fujian, Jiangxi, Yunnan (zero province overlap,
      and for T100S/T70/T70P also unseen airframe!).
    """
    t0 = time.time()
    df_sc_t100 = df[(df["prov"] == "四川") & (df["drone_type"] == "T100")].reset_index(drop=True)
    tr_mask, cal_mask = ha.flight_grouped_train_cal_split(df_sc_t100, cal_frac=0.20, seed=42)
    df_tr = df_sc_t100.iloc[np.where(tr_mask)[0]].reset_index(drop=True)
    df_cal = df_sc_t100.iloc[np.where(cal_mask)[0]].reset_index(drop=True)

    print(f"[Exp 1A-ii] Sichuan T100 strict split: total={len(df_sc_t100)}, train={len(df_tr)}, cal={len(df_cal)}", flush=True)

    t100_spec = ha.get_airframe_spec("T100")
    m_pure = PureMomentumGaussianBaseline(t100_spec).fit(df_tr)
    m_gbdt = BlackBoxHistGBDTBaseline(n_estimators=120, max_depth=5, learning_rate=0.07).fit(df_tr, df_cal)
    m_cmu = CMUStyleResidualMLPBaseline(seed=42, n_mc=500).fit(df_tr)
    m_neuro = ha.NeuroBEMConformalAeroModel(source_spec=t100_spec, seed=42).fit(df_sc_t100, cal_frac=0.20, seed=42)

    all_method_names = [
        "Pure_Momentum",
        "BlackBox_HistGBDT",
        "CMU_Style_ResidualMLP",
        "NeuroBEM_ZeroShot_K0",
        "NeuroBEM_Online_K1",
        "NeuroBEM_Online_K3",
        "NeuroBEM_Online_K5",
    ]
    agg_preds: Dict[str, Dict[str, List[np.ndarray]]] = {
        m: {"yt": [], "yp": [], "v95": [], "c95": [], "v99": [], "c99": [], "tt": [], "tp": []}
        for m in all_method_names
    }
    per_province: Dict[str, Any] = {}

    for prov_cn, prov_en in UNSEEN_PROVINCES:
        df_p = df[df["prov"] == prov_cn].reset_index(drop=True)
        prefixes, df_eval = split_prefix_and_eval_by_owner(df_p, k_max=5, group_cols=("owner", "drone_type"))
        yt = df_eval["soc_drop_pp"].to_numpy(dtype=np.float64)
        tt = df_eval["lap_time_s"].to_numpy(dtype=np.float64)

        preds_map: Dict[str, Dict[str, np.ndarray]] = {}
        preds_map["Pure_Momentum"] = m_pure.predict_multi_airframe(df_eval)
        preds_map["BlackBox_HistGBDT"] = m_gbdt.predict(df_eval)
        preds_map["CMU_Style_ResidualMLP"] = m_cmu.predict(df_eval, seed=42)

        adapter_diag: Dict[str, Any] = {}
        for k in K_SHOTS:
            mname = "NeuroBEM_ZeroShot_K0" if k == 0 else f"NeuroBEM_Online_K{k}"
            p_k, st_k = eval_neurobem_kshot(m_neuro, prefixes, df_eval, k_shots=k, group_cols=("owner", "drone_type"))
            preds_map[mname] = p_k
            adapter_diag[mname] = st_k

        p_res: Dict[str, Any] = {
            "prov_cn": prov_cn,
            "n_total_laps": int(len(df_p)),
            "n_eval_laps": int(len(df_eval)),
            "airframe_counts": {str(k): int(v) for k, v in df_eval["drone_type"].value_counts().to_dict().items()},
            "n_groups_eval": int(len(prefixes)),
            "models": {},
            "adapter_states": adapter_diag,
        }
        for mname in all_method_names:
            p = preds_map[mname]
            p_res["models"][mname] = ha.compute_tail_risk_metrics(
                yt, p["soc_drop_pp"], p["var_95"], p["cvar_95"], p["var_99"], p["cvar_99"], tt, p["lap_time_s"]
            )
            agg_preds[mname]["yt"].append(yt)
            agg_preds[mname]["yp"].append(p["soc_drop_pp"])
            agg_preds[mname]["v95"].append(p["var_95"])
            agg_preds[mname]["c95"].append(p["cvar_95"])
            agg_preds[mname]["v99"].append(p["var_99"])
            agg_preds[mname]["c99"].append(p["cvar_99"])
            agg_preds[mname]["tt"].append(tt)
            agg_preds[mname]["tp"].append(p["lap_time_s"])
        per_province[prov_en] = p_res

    pooled_prov: Dict[str, Any] = {}
    for mname in all_method_names:
        d = agg_preds[mname]
        pooled_prov[mname] = ha.compute_tail_risk_metrics(
            np.concatenate(d["yt"]),
            np.concatenate(d["yp"]),
            np.concatenate(d["v95"]),
            np.concatenate(d["c95"]),
            np.concatenate(d["v99"]),
            np.concatenate(d["c99"]),
            np.concatenate(d["tt"]),
            np.concatenate(d["tp"]),
        )

    print(f"[Exp 1A-ii] Completed cross-province transfer in {time.time() - t0:.1f}s", flush=True)
    return {
        "source_train": "Sichuan T100 ONLY",
        "source_split": {"total": len(df_sc_t100), "train": len(df_tr), "cal": len(df_cal)},
        "per_province": per_province,
        "pooled_unseen_provinces": pooled_prov,
    }


# ==============================================================================
# Exp 1B: Log-Log Data-Scale Learning Curve Worker
# ==============================================================================
def _add_spec_columns(df: pd.DataFrame) -> np.ndarray:
    afs = df["drone_type"].astype(str).to_numpy()
    m_e = np.empty(len(df), dtype=np.float64)
    cap = np.empty(len(df), dtype=np.float64)
    kwh = np.empty(len(df), dtype=np.float64)
    asc = np.empty(len(df), dtype=np.float64)
    for af in np.unique(afs):
        m = afs == af
        sp = ha.get_airframe_spec(str(af))
        m_e[m] = sp["empty_kg"]
        cap[m] = sp["cap_kg"]
        kwh[m] = sp["nominal_kwh"]
        asc[m] = sp["rotor_disc_scale"]
    return np.column_stack([
        df["d_m"].to_numpy(dtype=np.float64),
        df["dh_m"].to_numpy(dtype=np.float64),
        df["loaded_kg"].to_numpy(dtype=np.float64),
        df["soc_start_lap"].to_numpy(dtype=np.float64),
        df["lap_is_first"].to_numpy(dtype=np.float64),
        m_e,
        cap,
        kwh,
        asc,
    ])


def _sample_n_laps_by_flight(df_pool: pd.DataFrame, target_n: int, seed: int) -> pd.DataFrame:
    """Subsample `target_n` laps grouped strictly by flight (`rid`) without replacement."""
    rng = np.random.default_rng(seed)
    fl_groups = df_pool.groupby("rid", sort=False).indices
    rids = np.array(sorted(fl_groups.keys()))
    rng.shuffle(rids)
    chosen_idx: List[np.ndarray] = []
    count = 0
    for rid in rids:
        idx = fl_groups[rid]
        chosen_idx.append(idx)
        count += len(idx)
        if count >= target_n:
            break
    all_idx = np.concatenate(chosen_idx)
    if len(all_idx) > target_n:
        # Trim only the last flight's overflow so exact count == target_n
        all_idx = all_idx[:target_n]
    return df_pool.iloc[all_idx].reset_index(drop=True)


def _eval_rare_mountain_tail(
    yt: np.ndarray,
    yp: np.ndarray,
    v95: np.ndarray,
    v99: np.ndarray,
    c99: np.ndarray,
    p98_thresh: float,
) -> Dict[str, float]:
    tail_mask = yt >= p98_thresh
    yt_t = yt[tail_mask]
    yp_t = yp[tail_mask]
    v95_t = v95[tail_mask]
    v99_t = v99[tail_mask]
    c99_t = c99[tail_mask]

    # 1. Tail Coverage Recall @99: fraction of top-2% extreme mountain laps safely within VaR@99 / CVaR@99
    cov_var99 = float(np.mean(yt_t <= v99_t) * 100.0)
    cov_cvar99 = float(np.mean(yt_t <= c99_t) * 100.0)
    # 2. High-Energy Hazard Detection Recall: fraction of true top-2% extreme laps whose predicted
    #    VaR@95 crosses the 98th-percentile critical energy threshold (proactive mission-abort warning)
    hazard_recall_v95 = float(np.mean(v95_t >= p98_thresh) * 100.0)
    hazard_recall_v99 = float(np.mean(v99_t >= p98_thresh) * 100.0)
    # 3. Point MAE & under-prediction bias specifically on the top-2% mountain tail
    tail_mae = float(np.mean(np.abs(yp_t - yt_t)))
    tail_under_pp = float(np.mean(np.maximum(yt_t - v99_t, 0.0)))
    return {
        "n_tail_top2": int(np.sum(tail_mask)),
        "tail_top2_coverage_var99_pct": round(cov_var99, 2),
        "tail_top2_coverage_cvar99_pct": round(cov_cvar99, 2),
        "tail_top2_hazard_recall_v95_pct": round(hazard_recall_v95, 2),
        "tail_top2_hazard_recall_v99_pct": round(hazard_recall_v99, 2),
        "tail_top2_mae_pp": round(tail_mae, 4),
        "tail_top2_mean_shortfall_over_var99_pp": round(tail_under_pp, 4),
    }


def _exp1b_worker(args: Tuple[int, int, str]) -> Dict[str, Any]:
    """Worker evaluating one (N, seed) point on the fixed chronological+spatial test set."""
    target_n, seed, cache_path = args
    t0 = time.time()
    data = np.load(cache_path, allow_pickle=True)
    # Reload parquet & masks directly for zero serialization overhead
    df = pd.read_parquet(LAPS_PQ)
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    pilots = pd.read_sql("SELECT owner, prov FROM pilots_pool", con)
    con.close()
    df = df.merge(pilots, on="owner", how="left")
    df["prov"] = df["prov"].fillna("未标注")
    df["lap_is_first"] = (df["lap_idx"].to_numpy(dtype=np.int64) == 0).astype(np.float64)

    train_idx = data["train_idx"]
    test_idx = data["test_idx"]
    p98_thresh = float(data["p98_thresh"].ravel()[0])

    df_pool = df.iloc[train_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)
    yt_test = df_test["soc_drop_pp"].to_numpy(dtype=np.float64)
    tt_test = df_test["lap_time_s"].to_numpy(dtype=np.float64)

    df_sub = _sample_n_laps_by_flight(df_pool, target_n=target_n, seed=seed)

    # 1. NeuroBEM + Split Conformal Rockafellar-Uryasev CVaR (80/20 flight-grouped inside N)
    m_neuro = ha.NeuroBEMConformalAeroModel(
        source_spec=ha.get_airframe_spec("T100"),
        mlp_hidden=(32, 16),
        mlp_l2=5.0e-4,
        mlp_epochs=60,
        seed=seed,
    ).fit(df_sub, cal_frac=0.20, seed=seed, multi_airframe=True)
    p_neuro = m_neuro.predict_multi_airframe(df_test)
    met_neuro = ha.compute_tail_risk_metrics(
        yt_test, p_neuro["soc_drop_pp"], p_neuro["var_95"], p_neuro["cvar_95"],
        p_neuro["var_99"], p_neuro["cvar_99"], tt_test, p_neuro["lap_time_s"]
    )
    met_neuro.update(_eval_rare_mountain_tail(
        yt_test, p_neuro["soc_drop_pp"], p_neuro["var_95"], p_neuro["var_99"], p_neuro["cvar_99"], p98_thresh
    ))
    met_neuro["q95"] = round(float(m_neuro.calibrator_.q_map_[0.95]), 4)
    met_neuro["q99"] = round(float(m_neuro.calibrator_.q_map_[0.99]), 4)
    met_neuro["c99"] = round(float(m_neuro.calibrator_.cvar_map_[0.99]), 4)
    met_neuro["n_cal"] = int(m_neuro.calibrator_.n_cal_)
    met_neuro["tvr_99_abs_err_pct"] = round(abs(met_neuro["tvr_99_pct"] - 1.0), 3)

    # 2. BlackBox HistGBDT + Empirical Residual Split Conformal (same 80/20 split, with spec features)
    tr_m, cal_m = ha.flight_grouped_train_cal_split(df_sub, cal_frac=0.20, seed=seed)
    df_tr = df_sub.iloc[np.where(tr_m)[0]].reset_index(drop=True)
    df_cal = df_sub.iloc[np.where(cal_m)[0]].reset_index(drop=True)
    X_tr = _add_spec_columns(df_tr)
    X_cal = _add_spec_columns(df_cal)
    X_te = _add_spec_columns(df_test)

    gbdt_soc = NumpyHistGBDT(n_estimators=80, max_depth=5, learning_rate=0.07).fit(
        X_tr, df_tr["soc_drop_pp"].to_numpy(dtype=np.float64)
    )
    gbdt_tau = NumpyHistGBDT(n_estimators=80, max_depth=5, learning_rate=0.07).fit(
        X_tr, df_tr["lap_time_s"].to_numpy(dtype=np.float64)
    )
    res_cal = df_cal["soc_drop_pp"].to_numpy(dtype=np.float64) - np.maximum(gbdt_soc.predict(X_cal), 0.1)
    r_s = np.sort(res_cal)
    nc = len(r_s)
    q95_g = float(r_s[min(nc, max(1, int(math.ceil((nc + 1) * 0.95)))) - 1])
    q99_g = float(r_s[min(nc, max(1, int(math.ceil((nc + 1) * 0.99)))) - 1])
    c95_g = float(q95_g + float(np.mean(np.maximum(r_s - q95_g, 0.0))) / 0.05)
    c99_g = float(q99_g + float(np.mean(np.maximum(r_s - q99_g, 0.0))) / 0.01)

    yp_g = np.maximum(gbdt_soc.predict(X_te), 0.1)
    tp_g = np.maximum(gbdt_tau.predict(X_te), 15.0)
    v95_g = np.maximum(yp_g + q95_g, 0.0)
    c95_ga = np.maximum(yp_g + c95_g, 0.0)
    v99_g = np.maximum(yp_g + q99_g, 0.0)
    c99_ga = np.maximum(yp_g + c99_g, 0.0)

    met_gbdt = ha.compute_tail_risk_metrics(yt_test, yp_g, v95_g, c95_ga, v99_g, c99_ga, tt_test, tp_g)
    met_gbdt.update(_eval_rare_mountain_tail(yt_test, yp_g, v95_g, v99_g, c99_ga, p98_thresh))
    met_gbdt["q99"] = round(q99_g, 4)
    met_gbdt["c99"] = round(c99_g, 4)
    met_gbdt["tvr_99_abs_err_pct"] = round(abs(met_gbdt["tvr_99_pct"] - 1.0), 3)

    return {
        "N": int(target_n),
        "seed": int(seed),
        "n_flights_sampled": int(df_sub["rid"].nunique()),
        "elapsed_s": round(time.time() - t0, 2),
        "NeuroBEM_Conformal_CVaR": met_neuro,
        "BlackBox_HistGBDT": met_gbdt,
    }


def _fit_power_law(ns: List[int], ys: List[float]) -> Dict[str, float]:
    """Fit log10(y) = a + b * log10(N) on positive values."""
    xs = np.array([math.log10(float(n)) for n, y in zip(ns, ys) if y > 0], dtype=np.float64)
    ly = np.array([math.log10(float(y)) for n, y in zip(ns, ys) if y > 0], dtype=np.float64)
    if len(xs) < 2:
        return {"slope_b": float("nan"), "intercept_a": float("nan"), "r2": float("nan")}
    b, a = np.polyfit(xs, ly, 1)
    pred = a + b * xs
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {"slope_b": round(float(b), 4), "intercept_a": round(float(a), 4), "r2": round(float(r2), 4)}


def run_exp1b_data_scale(df: pd.DataFrame) -> Dict[str, Any]:
    t0 = time.time()
    # Fixed chronological + spatial held-out test set
    spatial_mask = df["prov"].isin(["福建", "江西", "云南"]).to_numpy()
    rem = df[~spatial_mask]
    fl_ts = rem.groupby("rid")["start_ts_ms"].min().sort_values()
    fl_counts = rem.groupby("rid").size().loc[fl_ts.index]
    cum_end = fl_counts.iloc[::-1].cumsum()
    n_chrono_flights = int((cum_end <= 19000).sum())
    chrono_rids = set(fl_ts.index[-n_chrono_flights:])
    chrono_mask = df["rid"].isin(chrono_rids).to_numpy()
    test_mask = spatial_mask | chrono_mask

    train_idx = np.where(~test_mask)[0]
    test_idx = np.where(test_mask)[0]
    yt_test = df["soc_drop_pp"].to_numpy(dtype=np.float64)[test_idx]
    p98_thresh = float(np.quantile(yt_test, 0.98))
    p99_thresh = float(np.quantile(yt_test, 0.99))

    cache_path = OUT_DIR / "_exp1b_split_cache.npz"
    np.savez(
        str(cache_path),
        train_idx=train_idx,
        test_idx=test_idx,
        p98_thresh=np.array([p98_thresh], dtype=np.float64),
    )

    print(
        f"[Exp 1B] Fixed test={len(test_idx)} (spatial={int(spatial_mask.sum())}, chrono={int(chrono_mask.sum())}), "
        f"train_pool={len(train_idx)}, p98_thresh={p98_thresh:.2f}pp, p99_thresh={p99_thresh:.2f}pp",
        flush=True,
    )

    tasks = [(n, s, str(cache_path)) for n in SCALE_NS for s in SCALE_SEEDS]
    raw_runs: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_exp1b_worker, t) for t in tasks]
        for f in as_completed(futs):
            res = f.result()
            raw_runs.append(res)
            print(
                f"  [Exp 1B] N={res['N']:6d} seed={res['seed']} ({res['elapsed_s']}s) | "
                f"NeuroBEM: MAE={res['NeuroBEM_Conformal_CVaR']['soc_mae_pp']:.3f}, "
                f"TVR99={res['NeuroBEM_Conformal_CVaR']['tvr_99_pct']:.2f}%, "
                f"ESCE99={res['NeuroBEM_Conformal_CVaR']['esce_99']:.2f}, "
                f"Top2Cov99={res['NeuroBEM_Conformal_CVaR']['tail_top2_coverage_var99_pct']:.1f}%",
                flush=True,
            )

    if cache_path.exists():
        cache_path.unlink()

    # Aggregate mean +/- std across the 5 seeds per N
    agg_keys = [
        "soc_mae_pp",
        "tau_mae_s",
        "pinball_95",
        "pinball_99",
        "tvr_95_pct",
        "tvr_99_pct",
        "tvr_99_abs_err_pct",
        "esce_95",
        "esce_99",
        "ru_obj_99",
        "tail_top2_coverage_var99_pct",
        "tail_top2_coverage_cvar99_pct",
        "tail_top2_hazard_recall_v95_pct",
        "tail_top2_hazard_recall_v99_pct",
        "tail_top2_mae_pp",
        "tail_top2_mean_shortfall_over_var99_pp",
        "q99",
        "c99",
    ]
    curve: Dict[str, List[Dict[str, Any]]] = {"NeuroBEM_Conformal_CVaR": [], "BlackBox_HistGBDT": []}
    for model_key in ("NeuroBEM_Conformal_CVaR", "BlackBox_HistGBDT"):
        for n in SCALE_NS:
            runs_n = [r for r in raw_runs if r["N"] == n]
            row: Dict[str, Any] = {
                "N": int(n),
                "n_seeds": len(runs_n),
                "mean_flights": round(float(np.mean([r["n_flights_sampled"] for r in runs_n])), 1),
            }
            for k in agg_keys:
                vals = np.array([float(r[model_key][k]) for r in runs_n], dtype=np.float64)
                row[f"{k}_mean"] = round(float(np.mean(vals)), 4)
                row[f"{k}_std"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0
            curve[model_key].append(row)

    # Power-law scaling exponents
    power_laws: Dict[str, Any] = {}
    for model_key in ("NeuroBEM_Conformal_CVaR", "BlackBox_HistGBDT"):
        rows = curve[model_key]
        ns = [r["N"] for r in rows]
        power_laws[model_key] = {
            "soc_mae_pp": _fit_power_law(ns, [r["soc_mae_pp_mean"] for r in rows]),
            "pinball_99": _fit_power_law(ns, [r["pinball_99_mean"] for r in rows]),
            "esce_99": _fit_power_law(ns, [r["esce_99_mean"] for r in rows]),
            "tvr_99_abs_err_pct": _fit_power_law(ns, [r["tvr_99_abs_err_pct_mean"] for r in rows]),
            "q99_seed_std": _fit_power_law(ns, [max(r["q99_std"], 1e-6) for r in rows]),
            "tail_top2_shortfall_pp": _fit_power_law(
                ns, [max(r["tail_top2_mean_shortfall_over_var99_pp_mean"], 1e-6) for r in rows]
            ),
        }

    cutoff_ts = str(pd.to_datetime(fl_ts.iloc[-n_chrono_flights], unit="ms"))
    print(f"[Exp 1B] Completed data-scale learning curves in {time.time() - t0:.1f}s", flush=True)
    return {
        "split_info": {
            "n_train_pool_laps": int(len(train_idx)),
            "n_test_laps": int(len(test_idx)),
            "n_test_spatial_ood": int(spatial_mask.sum()),
            "n_test_chrono_ood": int(chrono_mask.sum()),
            "chrono_cutoff_utc": cutoff_ts,
            "p98_soc_drop_thresh_pp": round(p98_thresh, 3),
            "p99_soc_drop_thresh_pp": round(p99_thresh, 3),
            "n_tail_top2_laps": int(np.sum(yt_test >= p98_thresh)),
            "test_airframes": {str(k): int(v) for k, v in df.iloc[test_idx]["drone_type"].value_counts().to_dict().items()},
            "scale_Ns": SCALE_NS,
            "seeds": SCALE_SEEDS,
        },
        "curves": curve,
        "loglog_power_laws": power_laws,
        "raw_runs": sorted(raw_runs, key=lambda x: (x["N"], x["seed"])),
    }


# ==============================================================================
# Markdown Summary Generator (Clean Publication-Grade Tables)
# ==============================================================================
def write_summary_md(report: Dict[str, Any], out_path: Path) -> None:
    e1a = report["exp1a_cross_airframe"]
    e1p = report["exp1a_cross_province"]
    e1b = report["exp1b_data_scale"]
    lat = e1a["latency_benchmark"]
    cal = e1a["t100_conformal_cal"]

    lines: List[str] = []
    lines.append("# Track 1 Final Report: NeuroBEM Hybrid Physics + Rockafellar-Uryasev Conformal CVaR + RAPTOR Online Adaptation + Data-Scale Laws")
    lines.append("")
    lines.append("## 1. Architecture & Strict Zero-Leakage Protocol")
    lines.append("")
    lines.append("- **Pure-NumPy Inference Module**: `/data/bamboo_mujoco_sim/zhushan_env/hybrid_aero.py` (mirrored to `worker14`, `allow_pickle=False` `.npz` persistence verified to max diff `" + f"{lat['npz_roundtrip_max_abs_diff']:.2e}" + "`).")
    lines.append("- **Saved Artifacts**: `neurobem_conformal_cvar_params.npz` (also deployed to `/data/bamboo_mujoco_sim/zhushan_env/deploy_real_flight/neurobem_conformal_cvar_params.npz`).")
    lines.append(f"- **T100-Only Strict Zero-Leakage Split**: `25,213` T100 laps split strictly by flight (`rid`) into `{e1a['t100_split']['train']}` train laps (80%) and `{e1a['t100_split']['cal']}` held-out calibration laps (20%). Zero target-airframe labels (`T100S`, `DJI FlyCart 200`, `T70`, `T70P`) are touched in fitting, residual MLP training, heteroscedastic scale fitting, or conformal calibration.")
    lines.append(
        "- **Conformal Split Quantiles & Rockafellar-Uryasev CVaR Multipliers (T100 Cal)**: "
        + f"$q_{{90}} = {cal['q_map']['90']:.3f}$, $q_{{95}} = {cal['q_map']['95']:.3f}$, $q_{{99}} = {cal['q_map']['99']:.3f}$ | "
        + f"$c_{{90}}^{{\\text{{RU}}}} = {cal['cvar_map']['90']:.3f}$, $c_{{95}}^{{\\text{{RU}}}} = {cal['cvar_map']['95']:.3f}$, $c_{{99}}^{{\\text{{RU}}}} = {cal['cvar_map']['99']:.3f}$."
    )
    lines.append(
        "- **Inference Latency vs CMU ICRA'21 Open-Loop MC (500 draws)**: "
        + f"NeuroBEM Conformal RU CVaR = **{lat['neurobem_conformal_ms_per_1k_laps']:.2f} ms / 1,000 laps** "
        + f"(**{lat['neurobem_single_lap_us']:.1f} us/lap** single-call) vs CMU MC-500 = **{lat['cmu_mc500_ms_per_1k_laps']:.2f} ms / 1,000 laps** "
        + f"(**{lat['speedup_vs_cmu_mc']:.1f}x faster**, closed-form with finite-sample distribution-free guarantees)."
    )
    lines.append("")
    lines.append("**Metric Definitions**:")
    lines.append("- `Pinball@a`: Check/quantile loss on $\\widehat{\\text{VaR}}_a(x)$ (lower is sharper & better).")
    lines.append("- `TVR@a (%)`: Empirical Tail Violation Rate $\\Pr(y > \\widehat{\\text{VaR}}_a(x))$ (safety target: $\\le 5.0\\%$ at 95%, $\\le 1.0\\%$ at 99%).")
    lines.append("- `ESCE@a (pp)`: Rockafellar-Uryasev Expected Shortfall Calibration Error $|\\text{mean}(\\widehat{\\text{CVaR}}_a) - \\text{mean}(\\widehat{\\text{VaR}}_a + (y - \\widehat{\\text{VaR}}_a)_+/(1-a))|$ (lower is tighter CVaR calibration).")
    lines.append("")

    # Table 1: Cross-Airframe Transfer
    lines.append("## 2. Exp 1A-i: Cross-Airframe Transfer (`Train ONLY on T100` -> 4 Unseen Airframes)")
    lines.append("")
    lines.append("### Table 1A: Sample-Weighted & Macro Averages Across All 4 Unseen Airframes (`T100S`, `DJI FlyCart 200`, `T70`, `T70P`)")
    lines.append("")
    lines.append("| Model | Pooled SOC MAE (pp) | Pooled Tau MAE (s) | Pooled Pinball@95 | Pooled Pinball@99 | Pooled TVR@95 (%) | Pooled TVR@99 (%) | Pooled ESCE@95 | Pooled ESCE@99 | Macro-4AF SOC MAE (pp) | Macro-4AF TVR@99 (%) | Macro-4AF ESCE@99 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    methods = [
        "Pure_Momentum",
        "BlackBox_HistGBDT",
        "CMU_Style_ResidualMLP",
        "NeuroBEM_ZeroShot_K0",
        "NeuroBEM_Online_K1",
        "NeuroBEM_Online_K3",
        "NeuroBEM_Online_K5",
    ]
    for m in methods:
        p = e1a["pooled_unseen_4af"][m]
        mc = e1a["macro_unseen_4af"][m]
        lines.append(
            f"| **{m}** | {p['soc_mae_pp']:.3f} | {p['tau_mae_s']:.2f} | {p['pinball_95']:.3f} | {p['pinball_99']:.3f} | "
            f"{p['tvr_95_pct']:.2f}% | {p['tvr_99_pct']:.2f}% | {p['esce_95']:.3f} | {p['esce_99']:.3f} | "
            f"{mc['soc_mae_pp']:.3f} | {mc['tvr_99_pct']:.2f}% | {mc['esce_99']:.3f} |"
        )
    lines.append("")

    lines.append("### Table 1B: Per-Airframe Breakdown Across Unseen Airframes (Post-Prefix Eval Set, Strictly Causal K-Shot)")
    lines.append("")
    lines.append("| Airframe (`n_eval`) | Model | SOC MAE (pp) | Tau MAE (s) | Bias (%) | Pinball@95 | Pinball@99 | TVR@95 (%) | TVR@99 (%) | ESCE@95 | ESCE@99 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for af in UNSEEN_AIRFRAMES:
        n_ev = e1a["per_airframe"][af]["n_eval_laps"]
        for i, m in enumerate(methods):
            r = e1a["per_airframe"][af]["models"][m]
            af_lbl = f"**{af}** (`{n_ev}`)" if i == 0 else ""
            lines.append(
                f"| {af_lbl} | {m} | {r['soc_mae_pp']:.3f} | {r['tau_mae_s']:.2f} | {r['soc_bias_pct']:+.1f}% | "
                f"{r['pinball_95']:.3f} | {r['pinball_99']:.3f} | {r['tvr_95_pct']:.2f}% | {r['tvr_99_pct']:.2f}% | "
                f"{r['esce_95']:.3f} | {r['esce_99']:.3f} |"
            )
    lines.append("")

    # Table 2: Cross-Province Transfer
    lines.append("## 3. Exp 1A-ii: Cross-Province Transfer (`Train ONLY on Sichuan T100` -> `Fujian, Jiangxi, Yunnan`)")
    lines.append("")
    lines.append("| Province (`n_eval`) | Model | SOC MAE (pp) | Tau MAE (s) | Pinball@95 | Pinball@99 | TVR@95 (%) | TVR@99 (%) | ESCE@95 | ESCE@99 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, prov_en in UNSEEN_PROVINCES:
        n_ev = e1p["per_province"][prov_en]["n_eval_laps"]
        for i, m in enumerate(methods):
            r = e1p["per_province"][prov_en]["models"][m]
            plbl = f"**{prov_en}** (`{n_ev}`)" if i == 0 else ""
            lines.append(
                f"| {plbl} | {m} | {r['soc_mae_pp']:.3f} | {r['tau_mae_s']:.2f} | "
                f"{r['pinball_95']:.3f} | {r['pinball_99']:.3f} | {r['tvr_95_pct']:.2f}% | {r['tvr_99_pct']:.2f}% | "
                f"{r['esce_95']:.3f} | {r['esce_99']:.3f} |"
            )
    # Pooled unseen provinces
    for i, m in enumerate(methods):
        r = e1p["pooled_unseen_provinces"][m]
        plbl = f"**All Unseen Prov** (`{r['n_laps']}`)" if i == 0 else ""
        lines.append(
            f"| {plbl} | {m} | {r['soc_mae_pp']:.3f} | {r['tau_mae_s']:.2f} | "
            f"{r['pinball_95']:.3f} | {r['pinball_99']:.3f} | {r['tvr_95_pct']:.2f}% | {r['tvr_99_pct']:.2f}% | "
            f"{r['esce_95']:.3f} | {r['esce_99']:.3f} |"
        )
    lines.append("")

    # Table 3: Exp 1B Data-Scale Learning Curves
    sp_info = e1b["split_info"]
    lines.append("## 4. Exp 1B: Log-Log Data-Scale Learning Curve (`N = 200` to `130,000` Laps, 5 Seeds Each)")
    lines.append("")
    lines.append(
        f"- **Fixed Chronological + Spatial Held-Out Test Set**: `{sp_info['n_test_laps']}` laps "
        f"(`{sp_info['n_test_spatial_ood']}` spatial OOD from Fujian/Jiangxi/Yunnan + "
        f"`{sp_info['n_test_chrono_ood']}` chronological OOD after `{sp_info['chrono_cutoff_utc']}`). "
        f"Top-2% rare mountain high-energy threshold: `soc_drop_pp >= {sp_info['p98_soc_drop_thresh_pp']:.2f} pp` (`n = {sp_info['n_tail_top2_laps']}` laps)."
    )
    lines.append("")
    lines.append("### Table 3A: NeuroBEM + Split Conformal Rockafellar-Uryasev CVaR Scaling Law (Mean +/- Std over 5 Seeds)")
    lines.append("")
    lines.append("| Train Laps `N` (Flights) | SOC MAE (pp) | Pinball@99 | TVR@99 (%) | |TVR@99 - 1%| (%) | ESCE@99 (pp) | q99 Seed Std | Top-2% Tail Cov@VaR99 (%) | Top-2% Hazard Recall@VaR95 (%) | Top-2% Tail Shortfall (pp) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in e1b["curves"]["NeuroBEM_Conformal_CVaR"]:
        lines.append(
            f"| **{r['N']:,}** ({r['mean_flights']:.0f}) | "
            f"{r['soc_mae_pp_mean']:.3f} +/- {r['soc_mae_pp_std']:.3f} | "
            f"{r['pinball_99_mean']:.3f} +/- {r['pinball_99_std']:.3f} | "
            f"{r['tvr_99_pct_mean']:.2f} +/- {r['tvr_99_pct_std']:.2f} | "
            f"{r['tvr_99_abs_err_pct_mean']:.2f} +/- {r['tvr_99_abs_err_pct_std']:.2f} | "
            f"{r['esce_99_mean']:.2f} +/- {r['esce_99_std']:.2f} | "
            f"{r['q99_std']:.3f} | "
            f"{r['tail_top2_coverage_var99_pct_mean']:.1f} +/- {r['tail_top2_coverage_var99_pct_std']:.1f} | "
            f"{r['tail_top2_hazard_recall_v95_pct_mean']:.1f} +/- {r['tail_top2_hazard_recall_v95_pct_std']:.1f} | "
            f"{r['tail_top2_mean_shortfall_over_var99_pp_mean']:.3f} |"
        )
    lines.append("")

    lines.append("### Table 3B: BlackBox HistGBDT + Empirical Tail Scaling Law (Mean +/- Std over 5 Seeds)")
    lines.append("")
    lines.append("| Train Laps `N` (Flights) | SOC MAE (pp) | Pinball@99 | TVR@99 (%) | |TVR@99 - 1%| (%) | ESCE@99 (pp) | q99 Seed Std | Top-2% Tail Cov@VaR99 (%) | Top-2% Hazard Recall@VaR95 (%) | Top-2% Tail Shortfall (pp) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in e1b["curves"]["BlackBox_HistGBDT"]:
        lines.append(
            f"| **{r['N']:,}** ({r['mean_flights']:.0f}) | "
            f"{r['soc_mae_pp_mean']:.3f} +/- {r['soc_mae_pp_std']:.3f} | "
            f"{r['pinball_99_mean']:.3f} +/- {r['pinball_99_std']:.3f} | "
            f"{r['tvr_99_pct_mean']:.2f} +/- {r['tvr_99_pct_std']:.2f} | "
            f"{r['tvr_99_abs_err_pct_mean']:.2f} +/- {r['tvr_99_abs_err_pct_std']:.2f} | "
            f"{r['esce_99_mean']:.2f} +/- {r['esce_99_std']:.2f} | "
            f"{r['q99_std']:.3f} | "
            f"{r['tail_top2_coverage_var99_pct_mean']:.1f} +/- {r['tail_top2_coverage_var99_pct_std']:.1f} | "
            f"{r['tail_top2_hazard_recall_v95_pct_mean']:.1f} +/- {r['tail_top2_hazard_recall_v95_pct_std']:.1f} | "
            f"{r['tail_top2_mean_shortfall_over_var99_pp_mean']:.3f} |"
        )
    lines.append("")

    pl_n = e1b["loglog_power_laws"]["NeuroBEM_Conformal_CVaR"]
    pl_g = e1b["loglog_power_laws"]["BlackBox_HistGBDT"]
    lines.append("### Log-Log Power-Law Scaling Exponents (`log10(metric) = a + b * log10(N)`)")
    lines.append("")
    lines.append(f"- **NeuroBEM Conformal CVaR**: `SOC MAE` slope $b = {pl_n['soc_mae_pp']['slope_b']}$ ($R^2={pl_n['soc_mae_pp']['r2']}$), `Pinball@99` slope $b = {pl_n['pinball_99']['slope_b']}$ ($R^2={pl_n['pinball_99']['r2']}$), `ESCE@99` slope $b = {pl_n['esce_99']['slope_b']}$ ($R^2={pl_n['esce_99']['r2']}$), `|TVR@99 - 1%|` slope $b = {pl_n['tvr_99_abs_err_pct']['slope_b']}$ ($R^2={pl_n['tvr_99_abs_err_pct']['r2']}$), `q99 seed std` slope $b = {pl_n['q99_seed_std']['slope_b']}$ ($R^2={pl_n['q99_seed_std']['r2']}$).")
    lines.append(f"- **BlackBox HistGBDT**: `SOC MAE` slope $b = {pl_g['soc_mae_pp']['slope_b']}$ ($R^2={pl_g['soc_mae_pp']['r2']}$), `Pinball@99` slope $b = {pl_g['pinball_99']['slope_b']}$ ($R^2={pl_g['pinball_99']['r2']}$), `ESCE@99` slope $b = {pl_g['esce_99']['slope_b']}$ ($R^2={pl_g['esce_99']['r2']}$), `|TVR@99 - 1%|` slope $b = {pl_g['tvr_99_abs_err_pct']['slope_b']}$ ($R^2={pl_g['tvr_99_abs_err_pct']['r2']}$), `q99 seed std` slope $b = {pl_g['q99_seed_std']['slope_b']}$ ($R^2={pl_g['q99_seed_std']['r2']}$).")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)

    print("[Track 1] Loading 166,641 clean laps + province mapping...", flush=True)
    df = load_laps_with_provinces()
    print(f"[Track 1] Loaded {len(df):,} laps across {df['drone_type'].nunique()} airframes.", flush=True)

    exp1a_af, _ = run_exp1a_cross_airframe(df)
    exp1a_prov = run_exp1a_cross_province(df)
    exp1b_scale = run_exp1b_data_scale(df)

    report = {
        "meta": {
            "total_laps": int(len(df)),
            "total_flights": int(df["rid"].nunique()),
            "total_elapsed_s": round(time.time() - t_start, 2),
            "artifacts": {
                "module": str(ZHUSHAN_ENV_DIR / "hybrid_aero.py"),
                "params_npz": str(OUT_DIR / "neurobem_conformal_cvar_params.npz"),
                "deploy_params_npz": str(DEPLOY_DIR / "neurobem_conformal_cvar_params.npz"),
                "report_json": str(OUT_DIR / "track1_report.json"),
                "summary_md": str(OUT_DIR / "summary.md"),
            },
        },
        "exp1a_cross_airframe": exp1a_af,
        "exp1a_cross_province": exp1a_prov,
        "exp1b_data_scale": exp1b_scale,
    }

    report_path = OUT_DIR / "track1_report.json"
    summary_path = OUT_DIR / "summary.md"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_summary_md(report, summary_path)
    print(f"[Track 1] ALL DONE in {time.time() - t_start:.1f}s -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
