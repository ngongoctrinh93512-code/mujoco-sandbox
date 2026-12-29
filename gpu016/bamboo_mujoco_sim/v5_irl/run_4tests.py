"""Master V5.0 Structural Verification Suite: Test 0 (Triangle Alignment) & Tests 1-4.

Executes the complete Rust (1987) / MaxEnt-IRL 3-Layer Closed-Loop pipeline on
02_竹山架次.parquet and mujoco_physics_grid.csv with strict site_id holdout and
zero target-airframe or post-rain data leakage, outputting v5_results.json and
V5_STRUCTURAL_REPORT.md.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

import physics_layer as pl
import rust_irl as ri
import selection_layer as sl

V5_DIR = Path("/data/bamboo_mujoco_sim/v5_irl")
PARQUET_PATH = Path("/data/bamboo_mujoco_sim/inputs/zhushan_v2/02_竹山架次.parquet")
MUJOCO_GRID_CSV = V5_DIR / "mujoco_physics_grid.csv"
RESULTS_JSON = V5_DIR / "v5_results.json"
REPORT_MD = V5_DIR / "V5_STRUCTURAL_REPORT.md"


class HistGBDT:
    """Fast pure-NumPy Histogram GBDT baseline (no sklearn dependency)."""

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth: int = 5,
        lr: float = 0.06,
        max_bins: int = 64,
        min_samples_leaf: int = 30,
        l2: float = 1.0,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.lr = lr
        self.max_bins = max_bins
        self.min_samples_leaf = min_samples_leaf
        self.l2 = l2
        self.trees: List[Any] = []
        self.init_val = 0.0
        self.edges: List[np.ndarray] = []

    def _fit_tree(self, X_binned: np.ndarray, r: np.ndarray, depth: int) -> Any:
        n = len(r)
        sum_r = float(r.sum())
        val = sum_r / (n + self.l2)
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            return ("leaf", val)
        best_gain = 0.0
        best_feat = -1
        best_thr = -1
        parent_score = (sum_r * sum_r) / (n + self.l2)
        for j in range(X_binned.shape[1]):
            nb = len(self.edges[j]) + 1
            if nb <= 1:
                continue
            col = X_binned[:, j]
            cnts = np.bincount(col, minlength=nb)
            sums = np.bincount(col, weights=r, minlength=nb)
            c_left = np.cumsum(cnts)[:-1]
            s_left = np.cumsum(sums)[:-1]
            c_right = n - c_left
            s_right = sum_r - s_left
            valid = (c_left >= self.min_samples_leaf) & (c_right >= self.min_samples_leaf)
            if not np.any(valid):
                continue
            gains = np.where(
                valid,
                (s_left ** 2) / (c_left + self.l2) + (s_right ** 2) / (c_right + self.l2) - parent_score,
                -1.0,
            )
            idx = int(np.argmax(gains))
            if gains[idx] > best_gain:
                best_gain = float(gains[idx])
                best_feat = j
                best_thr = idx
        if best_feat < 0 or best_gain <= 1e-6:
            return ("leaf", val)
        mask = X_binned[:, best_feat] <= best_thr
        left = self._fit_tree(X_binned[mask], r[mask], depth + 1)
        right = self._fit_tree(X_binned[~mask], r[~mask], depth + 1)
        return ("node", best_feat, float(self.edges[best_feat][best_thr]), left, right)

    def _pred_tree(self, node: Any, X: np.ndarray) -> np.ndarray:
        if node[0] == "leaf":
            return np.full(len(X), node[1], dtype=np.float64)
        _, feat, thr, left, right = node
        mask = X[:, feat] <= thr
        out = np.empty(len(X), dtype=np.float64)
        if np.any(mask):
            out[mask] = self._pred_tree(left, X[mask])
        if np.any(~mask):
            out[~mask] = self._pred_tree(right, X[~mask])
        return out

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HistGBDT":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.edges = []
        Xb = np.empty_like(X, dtype=np.int32)
        q_pts = np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1]
        for j in range(X.shape[1]):
            ed = np.unique(np.quantile(X[:, j], q_pts))
            self.edges.append(ed)
            Xb[:, j] = np.searchsorted(ed, X[:, j], side="left")
        self.init_val = float(np.mean(y))
        pred = np.full(len(y), self.init_val, dtype=np.float64)
        self.trees = []
        for _ in range(self.n_estimators):
            r = y - pred
            t = self._fit_tree(Xb, r, 0)
            self.trees.append(t)
            pred += self.lr * self._pred_tree(t, X)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        pred = np.full(len(X), self.init_val, dtype=np.float64)
        for t in self.trees:
            pred += self.lr * self._pred_tree(t, X)
        return pred


def _clean_laps_subset(sub: pd.DataFrame) -> pd.DataFrame:
    return sub[
        sub["platform_laps"].notna()
        & sub["platform_laps"].between(1, ri.MAX_LAPS)
        & sub["payload_per_lap_kg"].notna()
        & sub["payload_per_lap_kg"].between(15.0, 135.0)
    ].copy()


def _clean_bat_subset(sub: pd.DataFrame) -> pd.DataFrame:
    s = _clean_laps_subset(sub)
    return s[
        s["battery_has_measurement"].fillna(False)
        & (s["battery_start_pct"] > s["battery_end_pct"])
        & s["battery_start_pct"].between(10.0, 100.0)
        & s["battery_end_pct"].between(0.0, 99.0)
    ].copy()


def _pair_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    rel = (pred - target) / np.maximum(np.abs(target), 1e-6)
    r = float(np.corrcoef(pred, target)[0, 1]) if len(pred) > 2 and np.std(pred) > 1e-9 and np.std(target) > 1e-9 else 0.0
    return {
        "n": int(len(pred)),
        "mdape_pct": float(np.median(np.abs(rel)) * 100.0),
        "mean_rel_bias_pct": float(np.mean(rel) * 100.0),
        "mae": float(np.mean(np.abs(pred - target))),
        "pearson_r": r,
    }


def audit_triangle_alignment(
    mujoco_grid_csv: Path,
    phi_models: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Test 0: Three-Way Triangle Alignment Gate (Real <-> MuJoCo <-> Reduced-Order)."""
    if not mujoco_grid_csv.exists():
        return {"status": "PENDING_MUJOCO_GRID"}

    g = pd.read_csv(mujoco_grid_csv)
    if len(g) == 0:
        return {"status": "PENDING_MUJOCO_GRID"}

    g["eval_soc"] = np.where(g["grid_type"] == "real_matched_16", 70.0, 98.0)

    ro_tau, ro_e, ro_pp = [], [], []
    for _, r in g.iterrows():
        af = str(r["airframe"])
        phi = phi_models[af]
        t, e = pl.predict_lap_physics(
            float(r["d_m"]),
            float(r["dh_m"]),
            float(r["slope_far_deg"]),
            float(r["elev_base_m"]),
            float(r["wind_ms"]),
            float(r["payload_kg"]),
            phi,
        )
        ro_tau.append(float(t))
        ro_e.append(float(e))
        ro_pp.append(float(pl.soc_drop(float(e), float(r["eval_soc"]), nominal_kwh=float(phi["nominal_kwh"]))))

    g["ro_tau"] = ro_tau
    g["ro_e"] = ro_e
    g["ro_pp"] = ro_pp

    # 1. MuJoCo <-> Reduced-Order across all 52 rows
    m_tau = _pair_metrics(g["ro_tau"].to_numpy(), g["cycle_time_s"].to_numpy())
    m_e = _pair_metrics(g["ro_e"].to_numpy(), g["total_energy_Wh"].to_numpy())
    m_pp = _pair_metrics(g["ro_pp"].to_numpy(), g["soc_drop_pp"].to_numpy())

    for m_obj in (m_tau, m_e, m_pp):
        m_obj["pass_gate"] = bool(
            m_obj["mdape_pct"] <= 8.0 and abs(m_obj["mean_rel_bias_pct"]) <= 5.0 and m_obj["pearson_r"] >= 0.92
        )

    per_airframe: Dict[str, Any] = {}
    for af in ("T100S", "T100", "T70", "Future120"):
        sub = g[g["airframe"] == af]
        if len(sub):
            per_airframe[af] = {
                "n": int(len(sub)),
                "tau": _pair_metrics(sub["ro_tau"].to_numpy(), sub["cycle_time_s"].to_numpy()),
                "e_wh": _pair_metrics(sub["ro_e"].to_numpy(), sub["total_energy_Wh"].to_numpy()),
                "soc_pp": _pair_metrics(sub["ro_pp"].to_numpy(), sub["soc_drop_pp"].to_numpy()),
            }

    # 2. Real Flights <-> MuJoCo & Reduced-Order on real_matched_16
    rm = g[g["grid_type"] == "real_matched_16"].copy()
    mj_vs_obs_tau = _pair_metrics(rm["cycle_time_s"].to_numpy(), rm["obs_lap_s"].to_numpy())
    mj_vs_obs_pp = _pair_metrics(rm["soc_drop_pp"].to_numpy(), rm["obs_lap_pp"].to_numpy())
    ro_vs_obs_tau = _pair_metrics(rm["ro_tau"].to_numpy(), rm["obs_lap_s"].to_numpy())
    ro_vs_obs_pp = _pair_metrics(rm["ro_pp"].to_numpy(), rm["obs_lap_pp"].to_numpy())

    for m_obj in (mj_vs_obs_tau, mj_vs_obs_pp, ro_vs_obs_tau, ro_vs_obs_pp):
        m_obj["pass_gate"] = bool(m_obj["mdape_pct"] <= 15.0 and abs(m_obj["mean_rel_bias_pct"]) <= 8.0)

    # 3. Upslope (dh<0 loaded climb) > Downslope (dh>0 loaded descent) > Flat (dh=0) energy sign
    syn_100s = g[(g["grid_type"] == "synthetic_4airframes") & (g["airframe"] == "T100S") & (g["d_m"] == 250.0)]
    mj_up = float(syn_100s.loc[syn_100s["dh_m"] == -60.0, "total_energy_Wh"].iloc[0])
    mj_fl = float(syn_100s.loc[syn_100s["dh_m"] == 0.0, "total_energy_Wh"].iloc[0])
    mj_dn = float(syn_100s.loc[syn_100s["dh_m"] == 60.0, "total_energy_Wh"].iloc[0])
    ro_up = float(syn_100s.loc[syn_100s["dh_m"] == -60.0, "ro_e"].iloc[0])
    ro_fl = float(syn_100s.loc[syn_100s["dh_m"] == 0.0, "ro_e"].iloc[0])
    ro_dn = float(syn_100s.loc[syn_100s["dh_m"] == 60.0, "ro_e"].iloc[0])
    sign_ok = bool((mj_up > mj_dn) and (mj_up > mj_fl) and (ro_up > ro_dn) and (ro_up > ro_fl))

    f120_rows = g[g["airframe"] == "Future120"]
    f120_summary = {
        "n_rows": int(len(f120_rows)),
        "mj_mean_tau_s": float(f120_rows["cycle_time_s"].mean()),
        "mj_mean_power_kw": float(f120_rows["mean_power_kW"].mean()),
        "mj_mean_e_wh": float(f120_rows["total_energy_Wh"].mean()),
        "mj_mean_soc_pp": float(f120_rows["soc_drop_pp"].mean()),
        "ro_mean_tau_s": float(f120_rows["ro_tau"].mean()),
        "ro_mean_e_wh": float(f120_rows["ro_e"].mean()),
        "ro_mean_soc_pp": float(f120_rows["ro_pp"].mean()),
    }

    all_passed = bool(
        m_tau["pass_gate"]
        and m_e["pass_gate"]
        and m_pp["pass_gate"]
        and mj_vs_obs_tau["pass_gate"]
        and mj_vs_obs_pp["pass_gate"]
        and ro_vs_obs_tau["pass_gate"]
        and ro_vs_obs_pp["pass_gate"]
        and sign_ok
    )

    return {
        "status": "PASSED" if all_passed else "PARTIAL",
        "n_rows_total": int(len(g)),
        "n_synthetic": int((g["grid_type"] == "synthetic_4airframes").sum()),
        "n_real_matched": int(len(rm)),
        "mujoco_vs_reduced_order": {
            "tau_s": m_tau,
            "e_wh": m_e,
            "soc_drop_pp": m_pp,
            "per_airframe": per_airframe,
        },
        "mujoco_vs_real_flights": {
            "obs_lap_s": mj_vs_obs_tau,
            "obs_lap_pp": mj_vs_obs_pp,
        },
        "reduced_order_vs_real_flights": {
            "obs_lap_s": ro_vs_obs_tau,
            "obs_lap_pp": ro_vs_obs_pp,
        },
        "upslope_downslope_energy_sign": {
            "mj_250m_wh": {"dh_minus60_up": mj_up, "dh_0_flat": mj_fl, "dh_plus60_dn": mj_dn},
            "ro_250m_wh": {"dh_minus60_up": ro_up, "dh_0_flat": ro_fl, "dh_plus60_dn": ro_dn},
            "sign_match": sign_ok,
        },
        "future120_grid_summary": f120_summary,
    }


def _student_predict(sub: pd.DataFrame, nom_kwh: float = 2.1525) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = sub["range_m"].to_numpy(dtype=np.float64)
    bs = sub["battery_start_pct"].to_numpy(dtype=np.float64)
    tau = 74.6 + 2.0 * d / 11.98
    e = 11.0 * (tau / 3.6)
    budg = pl.soc_drop_to_wh(bs, np.full_like(bs, 10.0), nominal_kwh=nom_kwh)
    laps = np.clip(np.floor(budg / np.maximum(e, 1.0)), 1.0, 12.0)
    soc_end = np.clip(bs - pl.soc_drop(laps * e, bs, nominal_kwh=nom_kwh), 0.0, 100.0)
    return laps, soc_end, laps * e


def _phys90_predict(sub: pd.DataFrame, phi: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = sub["range_m"].to_numpy(dtype=np.float64)
    dh = sub["dh_m"].to_numpy(dtype=np.float64)
    sl = sub["slope_far"].to_numpy(dtype=np.float64)
    el = sub["elev_base"].to_numpy(dtype=np.float64)
    w = sub["wind_ms"].fillna(1.13).to_numpy(dtype=np.float64)
    q = sub["payload_per_lap_kg"].to_numpy(dtype=np.float64)
    bs = sub["battery_start_pct"].to_numpy(dtype=np.float64)
    _, e = pl.predict_lap_physics(d, dh, sl, el, w, q, phi)
    budg = pl.soc_drop_to_wh(bs, np.full_like(bs, 10.0), nominal_kwh=float(phi["nominal_kwh"]))
    laps = np.clip(np.floor(budg / np.maximum(e, 1.0)), 1.0, 12.0)
    soc_end = np.clip(bs - pl.soc_drop(laps * e, bs, nominal_kwh=float(phi["nominal_kwh"])), 0.0, 100.0)
    return laps, soc_end, laps * e


def _eval_tail_model(
    laps_pred: np.ndarray,
    soc_pred: np.ndarray,
    wh_pred: np.ndarray,
    laps_obs: np.ndarray,
    soc_obs: np.ndarray,
    wh_obs: np.ndarray,
    range_m: np.ndarray,
    pmf_pred_avg: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    obs_pmf = np.bincount(laps_obs.astype(int), minlength=13)[1:13] / float(len(laps_obs))
    if pmf_pred_avg is not None:
        w1 = float(wasserstein_distance(np.arange(1, 13), np.arange(1, 13), obs_pmf, pmf_pred_avg))
    else:
        w1 = float(wasserstein_distance(laps_obs, np.round(np.clip(laps_pred, 1.0, 12.0))))

    def _bin_stats(mask: np.ndarray) -> Dict[str, Any]:
        return {
            "n": int(mask.sum()),
            "laps_bias": float(np.mean(laps_pred[mask] - laps_obs[mask])) if mask.any() else 0.0,
            "soc_bias": float(np.mean(soc_pred[mask] - soc_obs[mask])) if mask.any() else 0.0,
        }

    return {
        "laps_mae": float(np.mean(np.abs(laps_pred - laps_obs))),
        "soc_mae": float(np.mean(np.abs(soc_pred - soc_obs))),
        "wh_mae": float(np.mean(np.abs(wh_pred - wh_obs))),
        "wasserstein_laps": w1,
        "bin_1_2": _bin_stats(laps_obs <= 2),
        "bin_3_5": _bin_stats((laps_obs >= 3) & (laps_obs <= 5)),
        "bin_6_10": _bin_stats(laps_obs >= 6),
        "pretask_strata": {
            "short_lt180m": _bin_stats(range_m < 180.0),
            "mid_180_400m": _bin_stats((range_m >= 180.0) & (range_m < 400.0)),
            "long_gt400m": _bin_stats(range_m >= 400.0),
        },
        "lap_pmf_pred": (pmf_pred_avg.tolist() if pmf_pred_avg is not None else (np.bincount(np.round(np.clip(laps_pred, 1, 12)).astype(int), minlength=13)[1:13] / len(laps_pred)).tolist()),
        "lap_pmf_obs": obs_pmf.tolist(),
    }


def _build_bellman_demo(
    phi_models: Dict[str, Dict[str, Any]],
    theta: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute exact Bellman value, policy, and cumulative profit curves for case80505."""
    # Case80505 contract anchor (d=243m, dh=-29m, wind=4.0m/s) + MuJoCo terrain scene (255.1m, -50.4m)
    airframes_demo: Dict[str, Any] = {}
    for af, q_ref in (("T100S", 72.0), ("T100", 67.0), ("Future120", 110.0)):
        ph = phi_models[af]
        z_case = pd.DataFrame([{
            "d_m": 243.0,
            "dh_m": -29.0,
            "slope_far_deg": 24.5,
            "elev_base_m": 580.0,
            "wind_ms": 4.0,
            "payload_kg": q_ref,
            "b_start": ri.B_START_DEFAULT,
        }])
        tau_s, e_wh = pl.predict_lap_physics(243.0, -29.0, 24.5, 580.0, 4.0, q_ref, ph)
        sol = ri.solve_bellman(z_case, ph, theta, nominal_kwh=float(ph["nominal_kwh"]))
        v_cont = sol["v1"][0]
        v_swap = sol["v0"][0]
        p_cont = sol["p_cont"][0]
        diff = v_cont - v_swap
        soc_star = 24.0
        for i in range(len(ri.SOC_GRID) - 1):
            if diff[i] <= 0.0 <= diff[i + 1] or diff[i] >= 0.0 >= diff[i + 1]:
                denom = diff[i + 1] - diff[i]
                frac = -diff[i] / denom if abs(denom) > 1e-9 else 0.5
                soc_star = float(ri.SOC_GRID[i] + frac * (ri.SOC_GRID[i + 1] - ri.SOC_GRID[i]))
                break

        delta_soc = float(pl.soc_drop(float(e_wh), 98.0, nominal_kwh=float(ph["nominal_kwh"])))
        rev_lap = float(theta["rev_param"]) * (q_ref / 1000.0) if theta["regime"] == "piece_ton" else float(theta["rev_param"])
        net_lap = rev_lap - float(theta["w_time"]) * (float(tau_s) / 3600.0) - float(theta["c_elec"]) * (float(e_wh) / 1000.0)
        # Cumulative net profit from 98% down to SOC grid state s
        laps_used = np.maximum((98.0 - ri.SOC_GRID) / max(delta_soc, 1.0), 0.0)
        cum_profit = laps_used * net_lap - float(theta["c_swap"])

        airframes_demo[af] = {
            "d_m": 243.0,
            "dh_m": -29.0,
            "wind_ms": 4.0,
            "payload_kg": q_ref,
            "tau_s": float(tau_s),
            "e_wh": float(e_wh),
            "delta_soc_per_lap": delta_soc,
            "expected_laps": float(sol["expected_laps"][0]),
            "expected_soc_end": float(sol["expected_soc_end"][0]),
            "soc_star": soc_star,
            "soc_grid": ri.SOC_GRID.tolist(),
            "v_cont": v_cont.tolist(),
            "v_swap": v_swap.tolist(),
            "p_cont": p_cont.tolist(),
            "cum_profit_yuan": cum_profit.tolist(),
            "lap_pmf": sol["lap_pmf"][0].tolist(),
        }

    top = dict(airframes_demo["T100S"])
    top["airframes"] = airframes_demo
    return top


def main() -> None:
    t_start = time.time()
    print("[V5] Loading 02_竹山架次.parquet...")
    df = pd.read_parquet(PARQUET_PATH)
    m_main = df["sample_bamboo_main"].fillna(False)
    df_main = df[m_main].copy()

    n_total_raw = int(len(df))
    n_total_v2 = int(len(df_main))
    n_t100s = int((df_main["model"] == "T100S").sum())
    n_t100 = int((df_main["model"] == "T100").sum())
    n_t70 = int((df_main["model"] == "T70").sum())

    # Strict site_id-grouped 80/20 split on T100S (zero leakage!)
    t100s_all = df_main[df_main["model"] == "T100S"].copy()
    rng = np.random.default_rng(42)
    sites = np.array(sorted(t100s_all["site_id"].dropna().unique()))
    rng.shuffle(sites)
    n_test_sites = max(1, int(0.20 * len(sites)))
    test_sites = set(sites[:n_test_sites])
    df_t100s_train = t100s_all[~t100s_all["site_id"].isin(test_sites)].copy()
    df_t100s_test = t100s_all[t100s_all["site_id"].isin(test_sites)].copy()

    print(f"[V5] T100S sites: total={len(sites)}, train={len(sites)-len(test_sites)} ({len(df_t100s_train)} rows), holdout={len(test_sites)} ({len(df_t100s_test)} rows)")

    # Layer 1: Fit physics strictly on T100S training sites, zero-label duration-coupled transfer to T100/T70/Future120
    phi_t100s = pl.fit_physics_model(df_t100s_train, "T100S")
    phi_t100 = pl.physics_transfer_from_t100s(phi_t100s, "T100")
    phi_t70 = pl.physics_transfer_from_t100s(phi_t100s, "T70")
    phi_f120_raw = pl.physics_transfer_from_t100s(phi_t100s, "Future120")
    phi_f120, diag_f120 = pl.align_future120_with_mujoco_grid(phi_f120_raw, MUJOCO_GRID_CSV)
    phi_f120_215 = dict(phi_f120)
    phi_f120_215["nominal_kwh"] = 2.1525

    phi_models = {
        "T100S": phi_t100s,
        "T100": phi_t100,
        "T70": phi_t70,
        "Future120": phi_f120,
        "Future120_raw_transfer": phi_f120_raw,
        "Future120_215kwh": phi_f120_215,
    }

    # Test 0: Three-Way Triangle Alignment Gate
    print("[V5] Running Test 0 (Triangle Alignment Gate)...")
    test0 = audit_triangle_alignment(MUJOCO_GRID_CSV, phi_models)
    test0["future120_alignment"] = diag_f120
    print(f"[V5] Test 0 status={test0['status']}")

    # Layer 2: Pay-Regime Identification + c_swap sensitivity
    print("[V5] Fitting Layer 2 Rust IRL across pay regimes & c_swap sensitivity...")
    pay_regimes: Dict[str, Any] = {}
    for key_nm, reg, cs in (
        ("piece_ton", "piece_ton", 18.66),
        ("per_lap", "per_lap", 18.66),
        ("daily_wage", "daily_wage", 18.66),
        ("piece_ton_cswap1066", "piece_ton", 10.66),
    ):
        t0 = time.time()
        fit = ri.fit_rust_irl(df_t100s_train, phi_t100s, regime=reg, c_swap=cs, max_sample=12000, seed=42)
        ev = ri.evaluate_log_likelihood(df_t100s_test, phi_t100s, fit["theta"])
        pay_regimes[key_nm] = {
            "regime": reg,
            "c_swap_yuan": float(cs),
            "n_train": fit["n_train"],
            "n_test": ev["n_eval"],
            "ll_train": fit["ll_joint"],
            "ll_laps_train": fit["ll_laps"],
            "ll_test": ev["ll_joint"],
            "ll_laps_test": ev["ll_laps"],
            "bic": fit["bic"],
            "laps_mae": ev["laps_mae"],
            "soc_mae": ev["soc_mae"],
            "mean_V_bstart_yuan": fit["mean_V_bstart_yuan"],
            "mean_net_profit_yuan": fit["mean_net_profit_yuan"],
            "ir_satisfied": fit["ir_satisfied"],
            "converged": fit["converged"],
            "theta": fit["theta"],
            "se": fit["se"],
            "economic_interp": fit["economic_interp"],
        }
        print(f"  {key_nm:22s} ({time.time()-t0:.1f}s): test_LL={ev['ll_joint']:.1f}, laps_MAE={ev['laps_mae']:.3f}, soc_MAE={ev['soc_mae']:.2f}, V_b0={fit['mean_V_bstart_yuan']:.1f}, IR={fit['ir_satisfied']}")

    theta_main = dict(pay_regimes["piece_ton"]["theta"])

    # Test 1: Held-Out Laps, SOC & Tail Bias Elimination on T100S
    print("[V5] Running Test 1 (Held-out Tail Bias on T100S)...")
    tr_bat = _clean_bat_subset(df_t100s_train)
    te_bat = _clean_bat_subset(df_t100s_test)
    feats = ["range_m", "dh_m", "slope_far", "elev_base", "wind_ms", "payload_per_lap_kg", "battery_start_pct"]
    X_tr = tr_bat[feats].fillna({"wind_ms": 1.13}).to_numpy(dtype=np.float64)
    X_te = te_bat[feats].fillna({"wind_ms": 1.13}).to_numpy(dtype=np.float64)

    gbdt_L = HistGBDT(n_estimators=150, max_depth=5, lr=0.06).fit(X_tr, tr_bat["platform_laps"].to_numpy(dtype=np.float64))
    gbdt_S = HistGBDT(n_estimators=150, max_depth=5, lr=0.06).fit(X_tr, tr_bat["battery_end_pct"].to_numpy(dtype=np.float64))

    sol_te1 = ri.solve_bellman(te_bat, phi_t100s, theta_main)
    gb_l1 = np.clip(gbdt_L.predict(X_te), 1.0, 12.0)
    gb_s1 = np.clip(gbdt_S.predict(X_te), 0.0, 99.0)
    _, e_lap_te1 = pl.predict_lap_physics(
        te_bat["range_m"].to_numpy(dtype=np.float64),
        te_bat["dh_m"].to_numpy(dtype=np.float64),
        te_bat["slope_far"].to_numpy(dtype=np.float64),
        te_bat["elev_base"].to_numpy(dtype=np.float64),
        te_bat["wind_ms"].fillna(1.13).to_numpy(dtype=np.float64),
        te_bat["payload_per_lap_kg"].to_numpy(dtype=np.float64),
        phi_t100s,
    )
    gb_wh1 = gb_l1 * e_lap_te1
    st_l1, st_s1, st_wh1 = _student_predict(te_bat, 2.1525)
    p90_l1, p90_s1, p90_wh1 = _phys90_predict(te_bat, phi_t100s)

    L_obs1 = te_bat["platform_laps"].to_numpy(dtype=np.float64)
    S_obs1 = te_bat["battery_end_pct"].to_numpy(dtype=np.float64)
    wh_obs1 = pl.soc_drop_to_wh(te_bat["battery_start_pct"].to_numpy(dtype=np.float64), S_obs1, nominal_kwh=2.1525)
    rng_te1 = te_bat["range_m"].to_numpy(dtype=np.float64)

    test1_tail_bias = {
        "n_test": int(len(te_bat)),
        "n_test_sites": int(te_bat["site_id"].nunique()),
        "V5_IRL": _eval_tail_model(sol_te1["expected_laps"], sol_te1["expected_soc_end"], sol_te1["expected_energy_wh"], L_obs1, S_obs1, wh_obs1, rng_te1, sol_te1["lap_pmf"].mean(axis=0)),
        "BlackBox_GBDT": _eval_tail_model(gb_l1, gb_s1, gb_wh1, L_obs1, S_obs1, wh_obs1, rng_te1, None),
        "Physics_90DOD": _eval_tail_model(p90_l1, p90_s1, p90_wh1, L_obs1, S_obs1, wh_obs1, rng_te1, None),
        "Student": _eval_tail_model(st_l1, st_s1, st_wh1, L_obs1, S_obs1, wh_obs1, rng_te1, None),
    }

    # Test 2: Zero-Shot Airframe Transfer (T100S -> T100 & T70, ZERO retraining of theta)
    print("[V5] Running Test 2 (Zero-Shot Airframe Transfer T100S -> T100 & T70)...")
    test2_zeroshot: Dict[str, Any] = {}
    for mdl in ("T100", "T70"):
        df_m_full = _clean_laps_subset(df_main[df_main["model"] == mdl])
        df_m_full["battery_start_pct"] = df_m_full["battery_start_pct"].where(
            df_m_full["battery_has_measurement"].fillna(False) & df_m_full["battery_start_pct"].between(10.0, 100.0),
            98.0,
        )
        df_m_bat = _clean_bat_subset(df_main[df_main["model"] == mdl])
        phi_t = phi_models[mdl]
        phi_mass_only = dict(phi_t)
        phi_mass_only["power_blend_alpha"] = 0.0

        sol_ps = ri.solve_bellman(df_m_full, phi_t, theta_main)
        sol_ms = ri.solve_bellman(df_m_full, phi_mass_only, theta_main)
        Xz = df_m_full[feats].fillna({"wind_ms": 1.13}).to_numpy(dtype=np.float64)
        gb_lz = np.clip(gbdt_L.predict(Xz), 1.0, 12.0)
        st_lz, _, _ = _student_predict(df_m_full, float(phi_t["nominal_kwh"]))
        p90_lz, _, _ = _phys90_predict(df_m_full, phi_t)

        Lo = df_m_full["platform_laps"].to_numpy(dtype=np.float64)
        obs_pmf_z = (np.bincount(Lo.astype(int), minlength=13)[1:13] / float(len(Lo))).tolist()

        # Battery SOC MAE on battery-measured subset
        sol_ps_b = ri.solve_bellman(df_m_bat, phi_t, theta_main)
        sol_ms_b = ri.solve_bellman(df_m_bat, phi_mass_only, theta_main)
        gb_sb = np.clip(gbdt_S.predict(df_m_bat[feats].fillna({"wind_ms": 1.13}).to_numpy(dtype=np.float64)), 0.0, 99.0)
        _, st_sb, _ = _student_predict(df_m_bat, float(phi_t["nominal_kwh"]))
        _, p90_sb, _ = _phys90_predict(df_m_bat, phi_t)
        So = df_m_bat["battery_end_pct"].to_numpy(dtype=np.float64)

        def _t2_entry(lp: np.ndarray, sp: np.ndarray, pmf_pred: Optional[np.ndarray]) -> Dict[str, Any]:
            w1 = (
                float(wasserstein_distance(np.arange(1, 13), np.arange(1, 13), obs_pmf_z, pmf_pred))
                if pmf_pred is not None
                else float(wasserstein_distance(Lo, np.round(np.clip(lp, 1.0, 12.0))))
            )
            pmf_out = (
                pmf_pred.tolist()
                if pmf_pred is not None
                else (np.bincount(np.round(np.clip(lp, 1, 12)).astype(int), minlength=13)[1:13] / float(len(lp))).tolist()
            )
            return {
                "mean_laps": float(np.mean(lp)),
                "med_laps": float(np.median(np.round(lp))),
                "laps_mae": float(np.mean(np.abs(lp - Lo))),
                "soc_mae": float(np.mean(np.abs(sp - So))),
                "wasserstein_laps": w1,
                "lap_pmf_pred": pmf_out,
            }

        test2_zeroshot[mdl] = {
            "n_laps": int(len(df_m_full)),
            "n_bat": int(len(df_m_bat)),
            "Observed": {
                "mean_laps": float(np.mean(Lo)),
                "med_laps": float(np.median(Lo)),
                "mean_end_soc": float(np.mean(So)),
                "lap_pmf": obs_pmf_z,
            },
            "V5_IRL_physics_swap": _t2_entry(sol_ps["expected_laps"], sol_ps_b["expected_soc_end"], sol_ps["lap_pmf"].mean(axis=0)),
            "V5_IRL_mass_scaled": _t2_entry(sol_ms["expected_laps"], sol_ms_b["expected_soc_end"], sol_ms["lap_pmf"].mean(axis=0)),
            "BlackBox_GBDT_T100S": _t2_entry(gb_lz, gb_sb, None),
            "Physics_90DOD": _t2_entry(p90_lz, p90_sb, None),
            "Student": _t2_entry(st_lz, st_sb, None),
        }

    # Test 3: Exogenous Rain Shock (Strictly Dry-Only Training!)
    print("[V5] Running Test 3 (Exogenous Rain Shock — Dry-Only Training)...")
    t100s_dry_all = df_main[(df_main["model"] == "T100S") & (df_main["weather_regime"] == "前干今晴")].copy()
    phi_dry = pl.fit_physics_model(t100s_dry_all, "T100S")
    fit_dry = ri.fit_rust_irl(t100s_dry_all, phi_dry, regime="piece_ton", c_swap=18.66, max_sample=10000, seed=42)
    theta_dry = fit_dry["theta"]

    sel_fit = sl.fit_selection_logit(
        t100s_dry_all,
        phi_dry,
        theta_dry,
        solve_bellman_fn=ri.solve_bellman,
        predict_physics_fn=pl.predict_lap_physics,
        soc_drop_fn=pl.soc_drop,
        airframes=pl.AIRFRAMES,
        model="T100S",
        max_obs_sample=8000,
        seed=42,
    )
    gamma_dry = float(sel_fit["gamma"])
    p_cal = dict(sel_fit["calibrated_params"])

    # Landscape sample drawn strictly from dry-sunny observations + realistic near-road/far background
    rng3 = np.random.default_rng(101)
    dry_samp = t100s_dry_all.sample(min(4000, len(t100s_dry_all)), random_state=42)
    n_s = len(dry_samp)
    n_bg3 = n_s
    idx_b = rng3.integers(0, n_s, size=n_bg3)
    d_b3 = np.concatenate([rng3.uniform(15.0, 130.0, n_bg3 // 2), rng3.uniform(620.0, 1250.0, n_bg3 - n_bg3 // 2)])
    road_b3 = np.concatenate([np.minimum(rng3.uniform(5.0, 70.0, n_bg3 // 2), 1.1 * d_b3[: n_bg3 // 2]), rng3.uniform(20.0, 180.0, n_bg3 - n_bg3 // 2)])
    sl_b3 = np.concatenate([rng3.uniform(5.0, 22.0, n_bg3 // 2), dry_samp["slope_far"].to_numpy()[idx_b[n_bg3 // 2 :]]])

    d_land = np.concatenate([dry_samp["range_m"].to_numpy(dtype=np.float64), d_b3])
    road_land = np.concatenate([dry_samp["road_far_any_m"].to_numpy(dtype=np.float64), road_b3])
    sl_land = np.concatenate([dry_samp["slope_far"].to_numpy(dtype=np.float64), sl_b3])
    dh_land = np.concatenate([dry_samp["dh_m"].to_numpy(dtype=np.float64), dry_samp["dh_m"].to_numpy(dtype=np.float64)[idx_b]])
    el_land = np.concatenate([dry_samp["elev_base"].to_numpy(dtype=np.float64), dry_samp["elev_base"].to_numpy(dtype=np.float64)[idx_b]])
    w_land = np.concatenate([dry_samp["wind_ms"].fillna(1.13).to_numpy(dtype=np.float64), dry_samp["wind_ms"].fillna(1.13).to_numpy(dtype=np.float64)[idx_b]])
    q_land = np.concatenate([dry_samp["payload_per_lap_kg"].fillna(72.7).clip(20.0, 93.4).to_numpy(dtype=np.float64), dry_samp["payload_per_lap_kg"].fillna(72.7).clip(20.0, 93.4).to_numpy(dtype=np.float64)[idx_b]])

    tau_l, e_l = pl.predict_lap_physics(d_land, dh_land, sl_land, el_land, w_land, q_land, phi_dry)
    b_out_l = sl._call_solve_bellman(ri.solve_bellman, d_land, dh_land, sl_land, el_land, w_land, q_land, tau_l, e_l, "T100S", phi_dry, theta_dry, 2.1525)
    drop1_l = pl.soc_drop(e_l, np.full_like(e_l, p_cal["b_start_default"]), nominal_kwh=2.1525)

    # Empirical stats across all 4 weather regimes on df_main
    site_w = df_main[df_main["weather_regime"].notna()].groupby(["site_id", "weather_regime"]).agg(
        n=("record_id", "count"), n_days=("date", "nunique")
    ).reset_index()
    site_w["rate"] = site_w["n"] / site_w["n_days"]
    piv_w = site_w.pivot(index="site_id", columns="weather_regime", values="rate")

    regime_defs = [
        ("前干今晴", 0, 0),
        ("前湿今晴", 1, 0),
        ("前干今雨", 0, 1),
        ("前湿今雨", 1, 1),
    ]
    dry_obs_date_rate = float(len(df_main[df_main["weather_regime"] == "前干今晴"]) / max(df_main.loc[df_main["weather_regime"] == "前干今晴", "date"].nunique(), 1))
    dry_pred_eff = None
    regimes_out: List[Dict[str, Any]] = []
    for r_name, wet_v, rain_v in regime_defs:
        g_w = df_main[df_main["weather_regime"] == r_name]
        n_w = int(len(g_w))
        n_dates_w = int(g_w["date"].nunique())
        n_sd_w = int(g_w["site_day_id"].nunique())
        rate_date = float(n_w / max(n_dates_w, 1))
        rate_sd = float(n_w / max(n_sd_w, 1))
        within_ratio = 1.0
        if r_name != "前干今晴" and "前干今晴" in piv_w.columns and r_name in piv_w.columns:
            both = piv_w[["前干今晴", r_name]].dropna()
            within_ratio = float((both[r_name] / both["前干今晴"]).mean()) if len(both) else 1.0

        uav_w = sl.compute_uav_cost(b_out_l, tau_l, e_l, q_land, theta_dry, airframe_spec=pl.AIRFRAMES["T100S"], rain_today=rain_v, params=p_cal, single_lap_soc_drop=drop1_l)
        cg_w = sl.compute_ground_cost(d_land, road_land, sl_land, dh_m=dh_land, wet=wet_v, params=p_cal)
        pu = sl.predict_uav_adoption(cg_w, uav_w["c_uav_yuan_t"], gamma=gamma_dry, battery_feasible=uav_w["battery_feasible"])
        eff = pu * (1.0 - p_cal["rain_halt_prob"] * rain_v)
        mean_eff = float(np.mean(eff))
        if dry_pred_eff is None:
            dry_pred_eff = mean_eff
        exp_range = float(np.sum(pu * d_land) / max(float(np.sum(pu)), 1e-9))

        regimes_out.append({
            "name": r_name,
            "wet": wet_v,
            "rain_today": rain_v,
            "obs_n": n_w,
            "obs_dates": n_dates_w,
            "obs_sorties_per_date": rate_date,
            "obs_sorties_per_site_day": rate_sd,
            "obs_daily": float(rate_date / dry_obs_date_rate),
            "obs_within_site_ratio": within_ratio,
            "obs_med_range_m": float(g_w["range_m"].median()),
            "obs_mean_range_m": float(g_w["range_m"].mean()),
            "pred_p_uav": float(np.mean(pu)),
            "pred_eff_rate": mean_eff,
            "pred_daily": float(mean_eff / max(dry_pred_eff, 1e-9)),
            "pred_c_uav_yuan_t": float(np.mean(uav_w["c_uav_yuan_t"])),
            "pred_c_ground_yuan_t": float(np.mean(cg_w)),
            "pred_expected_range_m": exp_range,
        })

    r_map = {r["name"]: r for r in regimes_out}
    test3_rain_shock = {
        "n_dry_t100s_total": int(len(t100s_dry_all)),
        "dry_calibration": {
            "gamma": gamma_dry,
            "b_M0": float(sel_fit["b_M0"]),
            "share_cost_beat_obs": float(sel_fit["share_cost_beat_obs"]),
            "share_cost_beat_bg": float(sel_fit["share_cost_beat_bg"]),
            "theta_dry": theta_dry,
        },
        "regimes": regimes_out,
        "pulse_obs_ratio": float(r_map["前湿今晴"]["obs_sorties_per_date"] / max(r_map["前湿今雨"]["obs_sorties_per_date"], 1e-9)),
        "pulse_pred_ratio": float(r_map["前湿今晴"]["pred_eff_rate"] / max(r_map["前湿今雨"]["pred_eff_rate"], 1e-9)),
        "wet_adoption_pred_jump": float(r_map["前湿今晴"]["pred_p_uav"] / max(r_map["前干今晴"]["pred_p_uav"], 1e-9)),
        "wet_within_site_obs_mean_ratio": float(r_map["前湿今晴"]["obs_within_site_ratio"]),
        "obs_wet_range_shift_m": float(r_map["前湿今晴"]["obs_med_range_m"] - r_map["前干今晴"]["obs_med_range_m"]),
        "pred_wet_range_shift_m": float(r_map["前湿今晴"]["pred_expected_range_m"] - r_map["前干今晴"]["pred_expected_range_m"]),
    }

    # Test 4: Service Distance Band [d_min, d_max] & 120 kg Counterfactual
    print("[V5] Running Test 4 (Service Distance Band & 120 kg Counterfactual)...")
    # Calibrate selection logit on main model T100S dry-sunny with main theta_main
    sel_main = sl.fit_selection_logit(
        df_t100s_train[df_t100s_train["weather_regime"] == "前干今晴"],
        phi_t100s,
        theta_main,
        solve_bellman_fn=ri.solve_bellman,
        predict_physics_fn=pl.predict_lap_physics,
        soc_drop_fn=pl.soc_drop,
        airframes=pl.AIRFRAMES,
        model="T100S",
        max_obs_sample=8000,
        seed=42,
    )
    gamma_main = float(sel_main["gamma"])
    p_main = dict(sel_main["calibrated_params"])

    df_113k = df_main[df_main["model"].isin(["T100S", "T100"])].copy()
    slope_defs = [
        (0.0, 15.0, "<15° 平缓"),
        (15.0, 25.0, "15-25° 中坡"),
        (25.0, 35.0, "25-35° 陡坡"),
        (35.0, 90.0, ">35° 极陡"),
    ]
    road_defs = [
        (0.0, 75.0, "0-75m"),
        (75.0, 150.0, "75-150m"),
        (150.0, 250.0, "150-250m"),
        (250.0, 1000.0, ">250m"),
    ]

    grid_4x4: List[Dict[str, Any]] = []
    for s_lo, s_hi, s_lbl in slope_defs:
        for r_lo, r_hi, r_lbl in road_defs:
            cell = df_113k[df_113k["slope_far"].between(s_lo, s_hi, inclusive="left") & df_113k["road_far_any_m"].between(r_lo, r_hi, inclusive="left")]
            med_sl = float(cell["slope_far"].median()) if len(cell) else 0.5 * (s_lo + min(s_hi, 45.0))
            med_rd = float(cell["road_far_any_m"].median()) if len(cell) else 0.5 * (r_lo + min(r_hi, 350.0))
            med_dh = float(cell["dh_m"].median()) if len(cell) else 63.0
            sb = sl.compute_service_distance_band(
                med_sl, med_rd, 0, phi_t100s, theta_main,
                solve_bellman_fn=ri.solve_bellman, predict_physics_fn=pl.predict_lap_physics,
                soc_drop_fn=pl.soc_drop, airframes=pl.AIRFRAMES, model="T100S",
                dh_m=med_dh, gamma=gamma_main, params=p_main,
            )
            q_obs = cell["range_m"].quantile([0.05, 0.50, 0.95]) if len(cell) else pd.Series({0.05: 0.0, 0.50: 0.0, 0.95: 0.0})
            grid_4x4.append({
                "slope_label": s_lbl,
                "road_label": r_lbl,
                "n_obs": int(len(cell)),
                "med_slope": med_sl,
                "med_road_m": med_rd,
                "d_min": sb["d_min_m"],
                "d_max": sb["d_max_m"],
                "obs_p05": float(q_obs[0.05]),
                "obs_p50": float(q_obs[0.50]),
                "obs_p95": float(q_obs[0.95]),
                "c_uav_at_250": sb["c_uav_at_250"],
                "c_ground_at_250": sb["c_ground_at_250"],
            })

    # Slope bands averaged across empirical road_far_any_m distribution inside each slope bin
    d_eval_grid = np.linspace(20.0, 1400.0, 139)
    slope_bands: List[Dict[str, Any]] = []
    for s_lo, s_hi, s_lbl in slope_defs:
        scell = df_113k[df_113k["slope_far"].between(s_lo, s_hi, inclusive="left")]
        med_sl = float(scell["slope_far"].median())
        med_dh = float(scell["dh_m"].median())
        road_samples = scell["road_far_any_m"].quantile([0.25, 0.50, 0.75, 0.90]).to_numpy(dtype=np.float64)
        # Solve expected P(UAV | d) weighted across landscape road proximity (0.25 each quartile)
        p_mix = np.zeros_like(d_eval_grid)
        for rd_q in road_samples:
            tau_s, e_wh = pl.predict_lap_physics(d_eval_grid, np.full_like(d_eval_grid, med_dh), np.full_like(d_eval_grid, med_sl), np.full_like(d_eval_grid, 578.0), np.full_like(d_eval_grid, 1.13), np.full_like(d_eval_grid, 72.7), phi_t100s)
            b_o = sl._call_solve_bellman(ri.solve_bellman, d_eval_grid, np.full_like(d_eval_grid, med_dh), np.full_like(d_eval_grid, med_sl), np.full_like(d_eval_grid, 578.0), np.full_like(d_eval_grid, 1.13), np.full_like(d_eval_grid, 72.7), tau_s, e_wh, "T100S", phi_t100s, theta_main, 2.1525)
            d1 = pl.soc_drop(e_wh, np.full_like(e_wh, p_main["b_start_default"]), 2.1525)
            ui = sl.compute_uav_cost(b_o, tau_s, e_wh, np.full_like(e_wh, 72.7), theta_main, pl.AIRFRAMES["T100S"], 0, p_main, d1)
            cg = sl.compute_ground_cost(d_eval_grid, np.full_like(d_eval_grid, rd_q), np.full_like(d_eval_grid, med_sl), med_dh, 0, p_main)
            p_mix += 0.25 * sl.predict_uav_adoption(cg, ui["c_uav_yuan_t"], gamma_main, ui["battery_feasible"])

        # Also evaluate at P75 road distance (representative off-road forestry parcel)
        sb_p75 = sl.compute_service_distance_band(
            med_sl, float(scell["road_far_any_m"].quantile(0.70)), 0, phi_t100s, theta_main,
            solve_bellman_fn=ri.solve_bellman, predict_physics_fn=pl.predict_lap_physics,
            soc_drop_fn=pl.soc_drop, airframes=pl.AIRFRAMES, model="T100S",
            dh_m=med_dh, gamma=gamma_main, params=p_main,
        )
        q_obs_s = scell["range_m"].quantile([0.05, 0.50, 0.95])
        slope_bands.append({
            "label": s_lbl,
            "n_obs": int(len(scell)),
            "med_road_m": float(scell["road_far_any_m"].median()),
            "p70_road_m": float(scell["road_far_any_m"].quantile(0.70)),
            "d_min": sb_p75["d_min_m"],
            "d_max": sb_p75["d_max_m"],
            "obs_p05": float(q_obs_s[0.05]),
            "obs_p50": float(q_obs_s[0.50]),
            "obs_p95": float(q_obs_s[0.95]),
        })

    # Future120 (120 kg) Counterfactual at representative hillside road=160m, slope=25°, dh=63m
    # Sweep payload q for T100S (up to 93.4 kg) and Future120 (up to 120 kg, both 2.80 kWh & 2.1525 kWh)
    def _opt_payload(af_name: str, ph: Dict[str, Any], q_grid: np.ndarray) -> Dict[str, Any]:
        best_res = None
        spec_m = dict(pl.AIRFRAMES[af_name])
        spec_m["nominal_kwh"] = float(ph["nominal_kwh"])
        for qv in q_grid:
            sb = sl.compute_service_distance_band(
                25.0, 160.0, 0, ph, theta_main,
                solve_bellman_fn=ri.solve_bellman, predict_physics_fn=pl.predict_lap_physics,
                soc_drop_fn=pl.soc_drop, airframes={af_name: spec_m}, model=af_name,
                payload_kg=float(qv), dh_m=63.0, gamma=gamma_main, params=p_main,
            )
            if best_res is None or sb["c_uav_at_250"] < best_res["c_uav_yuan_t"]:
                best_res = {
                    "model": af_name,
                    "nominal_kwh": float(ph["nominal_kwh"]),
                    "q_kg": float(qv),
                    "expected_laps": sb["expected_laps_at_250"],
                    "end_soc": sb["end_soc_at_250"],
                    "utilization_t_hr": sb["utilization_t_hr_at_250"],
                    "c_uav_yuan_t": sb["c_uav_at_250"],
                    "d_min": sb["d_min_m"],
                    "d_max": sb["d_max_m"],
                    "battery_d_max_m": sb["battery_d_max_m"],
                }
        assert best_res is not None
        return best_res

    cf_t100s_obs = _opt_payload("T100S", phi_t100s, np.array([72.7]))
    cf_t100s_opt = _opt_payload("T100S", phi_t100s, np.linspace(65.0, 90.0, 6))
    cf_f120_280 = _opt_payload("Future120", phi_f120, np.linspace(90.0, 120.0, 7))
    cf_f120_215 = _opt_payload("Future120", phi_f120_215, np.linspace(90.0, 120.0, 7))

    test4 = {
        "slope_bands": slope_bands,
        "grid_4x4": grid_4x4,
        "denominator_caveat": "02_竹山架次.parquet仅观测到已选用无人机作业的架次，未包含道路旁自始采用人工/三轮车而未起飞的近距地块；因此近距 cell (road < 75m) 的理论内生门槛为 [None, None] (地面更优)，实测观测中偶发近距飞行为极端微地形受阻地块。",
        "counterfactual_120kg": {
            "T100S_baseline_72kg": cf_t100s_obs,
            "T100S": cf_t100s_opt,
            "Future120": cf_f120_280,
            "Future120_same_batt_215kwh": cf_f120_215,
        },
    }

    bellman_demo = _build_bellman_demo(phi_models, theta_main)

    results = {
        "meta": {
            "n_total_raw": n_total_raw,
            "n_total_v2": n_total_v2,
            "n_t100s_t100": n_t100s + n_t100,
            "n_t100s": n_t100s,
            "n_t100": n_t100,
            "n_t70": n_t70,
            "n_dry_t100s_t100": int((df_main["model"].isin(["T100S", "T100"]) & (df_main["weather_regime"] == "前干今晴")).sum()),
            "c_bat_yuan": ri.C_BAT_YUAN,
            "c_fuel_yuan": ri.C_FUEL_YUAN,
            "c_swap_yuan": ri.C_SWAP_DEFAULT,
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        },
        "triangle_alignment": test0,
        "pay_regimes": pay_regimes,
        "theta_main": theta_main,
        "phi_models": phi_models,
        "test1_tail_bias": test1_tail_bias,
        "test2_zeroshot_transfer": test2_zeroshot,
        "test3_rain_shock": test3_rain_shock,
        "test4_distance_band_and_120kg": test4,
        "bellman_demo": bellman_demo,
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[V5] Saved {RESULTS_JSON} in {time.time()-t_start:.1f}s")

    _write_structural_report(results, REPORT_MD)
    print(f"[V5] Saved {REPORT_MD}")


def _write_structural_report(res: Dict[str, Any], out_md: Path) -> None:
    meta = res["meta"]
    t0 = res["triangle_alignment"]
    pr = res["pay_regimes"]
    t1 = res["test1_tail_bias"]
    t2 = res["test2_zeroshot_transfer"]
    t3 = res["test3_rain_shock"]
    t4 = res["test4_distance_band_and_120kg"]

    lines: List[str] = [
        "# V5.0 结构计量闭环实证报告 (Rust 1987 / MaxEnt-IRL 3-Layer Closed Loop)",
        "",
        f"- 生成时间: `{meta['timestamp']}`",
        f"- 数据底座: `02_竹山架次.parquet` (全量 `{meta['n_total_raw']:,}` 行 -> 主竹山样本 `{meta['n_total_v2']:,}` 行; `T100S={meta['n_t100s']:,}`, `T100={meta['n_t100']:,}`, `T70={meta['n_t70']:,}`)",
        f"- 货币单位锚 (Numeraire): 电池循环折旧 `c_bat={meta['c_bat_yuan']:.2f}` 元/次 + 现场汽油发电 `c_fuel={meta['c_fuel_yuan']:.2f}` 元/次 = 基准换电成本 `c_swap={meta['c_swap_yuan']:.2f}` 元/次 (另含 `10.66` 元纯电池敏感性)",
        "",
        "## Test 0：三方物理对账门禁 (实飞 ↔ MuJoCo 3D ↔ 降阶可微层)",
        "",
        f"状态: **`{t0.get('status', 'PENDING')}`** (网格总样本 `N={t0.get('n_rows_total', 0)}`: `36` 跨机型合成网格 + `16` 真实 FABDEM 实飞配对)。",
        "",
    ]

    if t0.get("status") != "PENDING_MUJOCO_GRID":
        mr = t0["mujoco_vs_reduced_order"]
        mo = t0["mujoco_vs_real_flights"]
        ro = t0["reduced_order_vs_real_flights"]
        sgn = t0["upslope_downslope_energy_sign"]
        lines.extend([
            "| 对账边 | 物理量 | MdAPE (%) | Mean Rel Bias (%) | Pearson r | 门禁要求 | 结论 |",
            "|---|---|---:|---:|---:|---|---|",
            f"| MuJoCo ↔ 降阶层 (52行) | 单趟时长 `tau_s` | {mr['tau_s']['mdape_pct']:.2f}% | {mr['tau_s']['mean_rel_bias_pct']:+.2f}% | {mr['tau_s']['pearson_r']:.4f} | MdAPE≤8%, |bias|≤5%, r≥0.92 | {'PASS' if mr['tau_s']['pass_gate'] else 'PARTIAL'} |",
            f"| MuJoCo ↔ 降阶层 (52行) | 单趟电耗 `e_wh` | {mr['e_wh']['mdape_pct']:.2f}% | {mr['e_wh']['mean_rel_bias_pct']:+.2f}% | {mr['e_wh']['pearson_r']:.4f} | MdAPE≤8%, |bias|≤5%, r≥0.92 | {'PASS' if mr['e_wh']['pass_gate'] else 'PARTIAL'} |",
            f"| MuJoCo ↔ 降阶层 (52行) | SOC 降幅 `pp` | {mr['soc_drop_pp']['mdape_pct']:.2f}% | {mr['soc_drop_pp']['mean_rel_bias_pct']:+.2f}% | {mr['soc_drop_pp']['pearson_r']:.4f} | MdAPE≤8%, |bias|≤5%, r≥0.92 | {'PASS' if mr['soc_drop_pp']['pass_gate'] else 'PARTIAL'} |",
            f"| MuJoCo ↔ 实飞 (16条) | `obs_lap_s` | {mo['obs_lap_s']['mdape_pct']:.2f}% | {mo['obs_lap_s']['mean_rel_bias_pct']:+.2f}% | {mo['obs_lap_s']['pearson_r']:.4f} | MdAPE≤15%, |bias|≤8% | {'PASS' if mo['obs_lap_s']['pass_gate'] else 'PARTIAL'} |",
            f"| MuJoCo ↔ 实飞 (16条) | `obs_lap_pp` | {mo['obs_lap_pp']['mdape_pct']:.2f}% | {mo['obs_lap_pp']['mean_rel_bias_pct']:+.2f}% | {mo['obs_lap_pp']['pearson_r']:.4f} | MdAPE≤15%, |bias|≤8% | {'PASS' if mo['obs_lap_pp']['pass_gate'] else 'PARTIAL'} |",
            f"| 降阶层 ↔ 实飞 (16条) | `obs_lap_s` | {ro['obs_lap_s']['mdape_pct']:.2f}% | {ro['obs_lap_s']['mean_rel_bias_pct']:+.2f}% | {ro['obs_lap_s']['pearson_r']:.4f} | MdAPE≤15%, |bias|≤8% | {'PASS' if ro['obs_lap_s']['pass_gate'] else 'PARTIAL'} |",
            f"| 降阶层 ↔ 实飞 (16条) | `obs_lap_pp` | {ro['obs_lap_pp']['mdape_pct']:.2f}% | {ro['obs_lap_pp']['mean_rel_bias_pct']:+.2f}% | {ro['obs_lap_pp']['pearson_r']:.4f} | MdAPE≤15%, |bias|≤8% | {'PASS' if ro['obs_lap_pp']['pass_gate'] else 'PARTIAL'} |",
            "",
            f"- 载重上坡 (`dh=-60m`) vs 载重下坡 (`dh=+60m`) 功耗符号一致: `{sgn['sign_match']}` (MuJoCo: `{sgn['mj_250m_wh']['dh_minus60_up']:.1f} > {sgn['mj_250m_wh']['dh_plus60_dn']:.1f} > {sgn['mj_250m_wh']['dh_0_flat']:.1f}` Wh; 降阶层: `{sgn['ro_250m_wh']['dh_minus60_up']:.1f} > {sgn['ro_250m_wh']['dh_plus60_dn']:.1f} > {sgn['ro_250m_wh']['dh_0_flat']:.1f}` Wh)。",
            f"- `Future120` MuJoCo 锚定: `pre-align tau MdAPE={t0['future120_alignment'].get('pre_align_tau_mdape_pct', 0):.2f}%, e MdAPE={t0['future120_alignment'].get('pre_align_e_mdape_pct', 0):.2f}%` -> `post-align tau MdAPE={t0['future120_alignment'].get('post_align_tau_mdape_pct', 0):.2f}%, e MdAPE={t0['future120_alignment'].get('post_align_e_mdape_pct', 0):.2f}%`。",
            "",
        ])

    lines.extend([
        "## 计酬制度识别与结构参数估计 (Layer 2 Rust 1987 NFXP)",
        "",
        "| 制度假设 | `c_swap` (元) | 留出 `LL_joint` | 留出 `LL_laps` | 留出趟数 MAE | 留出电量 MAE (pp) | 均衡价值 `V(b0)` (元) | 参与约束 IR | 经济学含义 |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for k in ("piece_ton", "per_lap", "daily_wage", "piece_ton_cswap1066"):
        r = pr[k]
        lines.append(
            f"| `{k}` | {r['c_swap_yuan']:.2f} | {r['ll_test']:.1f} | {r['ll_laps_test']:.1f} | {r['laps_mae']:.3f} | {r['soc_mae']:.2f} | {r['mean_V_bstart_yuan']:+.2f} | {'满足' if r['ir_satisfied'] else '违反 (V<0)'} | {r['economic_interp']['pay_regime_desc']} |"
        )

    th = res["theta_main"]
    lines.extend([
        "",
        f"主模型 (`piece_ton`, `c_swap=18.66`) 结构参数: `rev={th['rev_param']:.2f} 元/t`, `w_time={th['w_time']:.2f} 元/h`, `c_elec={th['c_elec']:.3f} 元/kWh`, `lambda_risk={th['lambda_risk']:.3f}`, `b_safe={th['b_safe']:.2f}%`, `s_risk={th['s_risk']:.2f}%`, `sigma_eps={th['sigma_eps']:.2f} 元`, `h_pile={th['h_pile']:.4f}`。",
        "",
        "## Test 1：留出山场趟数、SOC 与尾部偏误对比 (`T100S` 按 `site_id` 留出)",
        "",
        f"留出山场样本: `N={t1['n_test']:,}` 架次 (`{t1['n_test_sites']}` 个独立山场)。",
        "",
        "| 模型 | Laps MAE | SOC MAE (pp) | Wh MAE | Wasserstein W1 | 1-2趟偏误 (趟/pp) | 3-5趟偏误 (趟/pp) | 6-10趟偏误 (趟/pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m_name in ("V5_IRL", "BlackBox_GBDT", "Physics_90DOD", "Student"):
        d = t1[m_name]
        lines.append(
            f"| `{m_name}` | {d['laps_mae']:.3f} | {d['soc_mae']:.2f} | {d['wh_mae']:.1f} | {d['wasserstein_laps']:.3f} | {d['bin_1_2']['laps_bias']:+.2f} / {d['bin_1_2']['soc_bias']:+.1f} | {d['bin_3_5']['laps_bias']:+.2f} / {d['bin_3_5']['soc_bias']:+.1f} | {d['bin_6_10']['laps_bias']:+.2f} / {d['bin_6_10']['soc_bias']:+.1f} |"
        )

    lines.extend([
        "",
        "## Test 2：跨机型零样本迁移 (`T100S → T100 / T70`, 零重训 `theta`)",
        "",
        "| 目标机型 | 模型 | 预测均值 / 观测均值 (趟) | Laps MAE | SOC MAE (pp) | Wasserstein W1 |",
        "|---|---|---|---:|---:|---:|",
    ])
    for af in ("T100", "T70"):
        obs_m = t2[af]["Observed"]["mean_laps"]
        for m_name in ("V5_IRL_physics_swap", "V5_IRL_mass_scaled", "BlackBox_GBDT_T100S", "Physics_90DOD", "Student"):
            d = t2[af][m_name]
            lines.append(
                f"| `{af}` (`n={t2[af]['n_laps']:,}`) | `{m_name}` | {d['mean_laps']:.3f} / {obs_m:.3f} | {d['laps_mae']:.3f} | {d['soc_mae']:.2f} | {d['wasserstein_laps']:.3f} |"
            )

    lines.extend([
        "",
        "## Test 3：外生降雨冲击反事实 (纯晴天 `前干今晴` 训练, 零雨后数据)",
        "",
        "| 天气状态 | 观测架次/日 | 观测同山场倍率 | 观测中位距 (m) | 模型 `P(UAV)` | 模型有效作业率 (含停飞窗口) | 模型预测中位距 (m) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in t3["regimes"]:
        lines.append(
            f"| `{r['name']}` (`n={r['obs_n']:,}`) | {r['obs_sorties_per_date']:.1f} ({r['obs_daily']:.2f}x) | {r['obs_within_site_ratio']:.2f}x | {r['obs_med_range_m']:.1f} | {r['pred_p_uav']:.3f} | {r['pred_eff_rate']:.3f} ({r['pred_daily']:.2f}x) | {r['pred_expected_range_m']:.1f} |"
        )
    lines.extend([
        "",
        f"- 停雨恢复脉冲 (`前湿今晴 / 前湿今雨`): 实测日均架次脉冲 = **`{t3['pulse_obs_ratio']:.2f}x`**，模型外生泥泞+降雨停飞结构预测 = **`{t3['pulse_pred_ratio']:.2f}x`** (纯晴湿跃迁 `P(UAV)` 升幅 = `{t3['wet_adoption_pred_jump']:.2f}x`，作业距外推 `+{t3['pred_wet_range_shift_m']:.1f} m` vs 实测 `+{t3['obs_wet_range_shift_m']:.1f} m`)。",
        "",
        "## Test 4：内生服务距离带 `[d_min, d_max]` 与 `120 kg` (`Future120`) 反事实",
        "",
        "| 坡度分层 | 样本数 | 代表距路 P70 (m) | 模型内生带 `[d_min, d_max]` (m) | 实测 `[P05, P50, P95]` (m) |",
        "|---|---:|---:|---|---|",
    ])
    for b in t4["slope_bands"]:
        dmin_s = f"{b['d_min']:.0f}" if b["d_min"] is not None else "None"
        dmax_s = f"{b['d_max']:.0f}" if b["d_max"] is not None else "None"
        lines.append(
            f"| `{b['label']}` | {b['n_obs']:,} | {b['p70_road_m']:.1f} | [{dmin_s}, {dmax_s}] | [{b['obs_p05']:.0f}, {b['obs_p50']:.0f}, {b['obs_p95']:.0f}] |"
        )

    cf = t4["counterfactual_120kg"]
    lines.extend([
        "",
        f"> 注: {t4['denominator_caveat']}",
        "",
        "| 机型情景 (25°坡, 距路160m, 250m基线) | 最优载重 `q` (kg) | 电池容量 (kWh) | 内生期望趟数 | 终点 SOC (%) | 产能 (t/h) | 内生单位成本 (元/t) | 服务带 `[d_min, d_max]` (m) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for k in ("T100S_baseline_72kg", "T100S", "Future120", "Future120_same_batt_215kwh"):
        c = cf[k]
        dmin_s = f"{c['d_min']:.0f}" if c["d_min"] is not None else "None"
        dmax_s = f"{c['d_max']:.0f}" if c["d_max"] is not None else "None"
        lines.append(
            f"| `{k}` | {c['q_kg']:.1f} | {c['nominal_kwh']:.4f} | {c['expected_laps']:.2f} | {c['end_soc']:.1f}% | {c['utilization_t_hr']:.2f} | {c['c_uav_yuan_t']:.1f} | [{dmin_s}, {dmax_s}] |"
        )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
