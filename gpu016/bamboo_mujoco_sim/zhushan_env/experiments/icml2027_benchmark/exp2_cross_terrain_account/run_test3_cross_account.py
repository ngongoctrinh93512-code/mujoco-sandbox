"""ICML Test 3: Cross-Account (Unseen Operator Unit) OOD & Physical vs Behavioral Variance Decomposition.

Explicitly distinguishes registered operator account (`owner` / `account_fe`) from individual pilot (`pilot_fe`).
Zero account overlap between train & test folds in all cross-account evaluations.
"""
from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

EXP_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/icml2027_benchmark/exp2_cross_terrain_account")
for _p in (str(EXP_DIR), "/data/bamboo_mujoco_sim", "/data/bamboo_mujoco_sim/v5_irl"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ml_models as mm
import physics_layer as pl
import rust_irl as ri
import run_test1a_spatial_slope as t1a
import run_test1b_cross_province as t1b

LAPS_10HZ_PATH = EXP_DIR / "lift_laps_10hz.parquet"
FLIGHTS_10HZ_PATH = EXP_DIR / "lift_flights_10hz.parquet"


def compute_icc_oneway(values: np.ndarray, groups: np.ndarray) -> Dict[str, float]:
    """One-way random-effects ANOVA ICC(1) measuring between-account variance share."""
    v = np.asarray(values, dtype=np.float64)
    g = np.asarray(groups)
    m = np.isfinite(v)
    v, g = v[m], g[m]
    uniq, inv, counts = np.unique(g, return_inverse=True, return_counts=True)
    k = len(uniq)
    n_tot = len(v)
    if k < 2 or n_tot <= k:
        return {"icc": float("nan"), "var_between": float("nan"), "var_within": float("nan"), "k_groups": int(k)}
    grand_mean = float(np.mean(v))
    group_means = np.bincount(inv, weights=v) / counts
    ss_between = float(np.sum(counts * (group_means - grand_mean) ** 2))
    ss_within = float(np.sum((v - group_means[inv]) ** 2))
    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (n_tot - k)
    # Effective group size n0 for unbalanced designs
    n0 = (n_tot - float(np.sum(counts ** 2)) / n_tot) / (k - 1)
    var_between = max(0.0, (ms_between - ms_within) / max(n0, 1e-6))
    var_within = max(0.0, ms_within)
    icc = var_between / max(var_between + var_within, 1e-12)
    return {
        "icc": round(float(icc), 4),
        "var_between": round(float(var_between), 3),
        "var_within": round(float(var_within), 3),
        "total_std": round(float(np.std(v)), 3),
        "between_std": round(float(math.sqrt(var_between)), 3),
        "within_std": round(float(math.sqrt(var_within)), 3),
        "k_groups": int(k),
        "n_obs": int(n_tot),
    }


def _phys_stop_10hz(df_lp: pd.DataFrame, ds_next: np.ndarray, tau_p: np.ndarray) -> np.ndarray:
    sa = df_lp["soc_after"].to_numpy(dtype=np.float64)
    margin = sa - ds_next
    return np.column_stack([
        margin,
        np.maximum(0.0, 20.0 - margin),
        np.maximum(0.0, 15.0 - margin),
        ds_next,
        tau_p / 60.0,
        df_lp["lap_idx"].to_numpy(dtype=np.float64),
    ])


def _run_10hz_account_fold(args: Tuple[pd.DataFrame, pd.DataFrame, set, set, str, int]) -> Dict[str, Any]:
    laps, fl, tr_owners, te_owners, tag, seed = args
    t0 = time.time()
    assert len(tr_owners & te_owners) == 0, "Account leakage in 10Hz fold!"

    lp_tr = laps[laps["owner"].isin(tr_owners)].reset_index(drop=True)
    lp_te = laps[laps["owner"].isin(te_owners)].reset_index(drop=True)
    fl_tr = fl[fl["owner"].isin(tr_owners)].reset_index(drop=True)
    fl_te = fl[fl["owner"].isin(te_owners)].reset_index(drop=True)

    # 1. Fit Physics-Grounded 10Hz strictly on train accounts
    phi_tr = mm.fit_physics_10hz(lp_tr, group_col="owner")
    fl_tr_in = pd.DataFrame({
        "d_m": fl_tr["med_d_m"], "dh_m": fl_tr["med_dh_m"],
        "load_kg": fl_tr["med_load_kg"], "soc_before": fl_tr["soc_start"],
        "drone_type": fl_tr["drone_type"],
    })
    tau_ftr, e_ftr, _ = mm.predict_physics_10hz(fl_tr_in, phi_tr)
    df_irl_tr = pd.DataFrame({
        "model": fl_tr["drone_type"].astype(str),
        "platform_laps": fl_tr["n_laps"].to_numpy(dtype=np.float64),
        "battery_has_measurement": True,
        "battery_start_pct": fl_tr["soc_start"].to_numpy(dtype=np.float64),
        "battery_end_pct": fl_tr["soc_end"].to_numpy(dtype=np.float64),
        "payload_per_lap_kg": fl_tr["med_load_kg"].to_numpy(dtype=np.float64),
        "tau_s": tau_ftr,
        "e_wh": e_ftr,
    })
    phi_stub = {"model": "T100S", "nominal_kwh": 2.1525, "cap_kg": 93.4}
    irl_fit = ri.fit_rust_irl(df_irl_tr, phi_stub, regime="piece_ton", c_swap=ri.C_SWAP_DEFAULT, max_sample=2000, seed=seed)
    theta_tr = irl_fit["theta"]

    # 2. Lap-level physics regression on unseen accounts
    X_lp_tr = t1b.make_lap_X_10hz(lp_tr)
    X_lp_te = t1b.make_lap_X_10hz(lp_te)
    rng = np.random.default_rng(seed)
    sub_lp = rng.choice(len(lp_tr), size=min(80000, len(lp_tr)), replace=False)

    tau_p, e_p, dsoc_p = mm.predict_physics_10hz(lp_te, phi_tr)
    prod_lp_p = (lp_te["load_kg"].to_numpy(dtype=np.float64) / 1000.0) / (tau_p / 3600.0)
    phys_lp = {"tau_s": tau_p, "soc_drop_pp": dsoc_p, "prod_t_h_pure": prod_lp_p}

    preds_lp: Dict[str, Dict[str, np.ndarray]] = {}
    for tname in ("tau_s", "soc_drop_pp", "prod_t_h_pure"):
        y_tr = lp_tr[tname].to_numpy(dtype=np.float64)
        y_te = lp_te[tname].to_numpy(dtype=np.float64)
        preds_lp[tname] = {
            "y_true": y_te,
            "Mean": mm.MeanBaseline().fit(X_lp_tr, y_tr).predict(X_lp_te),
            "Linear": mm.RidgeRegressor(alpha=10.0).fit(X_lp_tr, y_tr).predict(X_lp_te),
            "GBDT": mm.FastHistGBDT("regression", n_estimators=120, learning_rate=0.08, max_depth=5, min_samples_leaf=30, l2_reg=5.0, seed=seed).fit(X_lp_tr[sub_lp], y_tr[sub_lp]).predict(X_lp_te),
            "MLP": mm.FastMLP("regression", hidden=(64, 32), lr=3e-3, weight_decay=1e-4, batch_size=512, epochs=35, seed=seed).fit(X_lp_tr[sub_lp], y_tr[sub_lp]).predict(X_lp_te),
            "Physics": phys_lp[tname],
        }

    # 3. Flight-level ex-ante productivity, n_laps, soc_end
    X_fl_tr = t1b.make_flight_X_10hz(fl_tr)
    X_fl_te = t1b.make_flight_X_10hz(fl_te)
    fl_te_in = pd.DataFrame({
        "d_m": fl_te["med_d_m"], "dh_m": fl_te["med_dh_m"],
        "load_kg": fl_te["med_load_kg"], "soc_before": fl_te["soc_start"],
        "drone_type": fl_te["drone_type"],
    })
    tau_fp, e_fp, _ = mm.predict_physics_10hz(fl_te_in, phi_tr)
    exp_laps = np.empty(len(fl_te), dtype=np.float64)
    exp_soc = np.empty(len(fl_te), dtype=np.float64)
    m_arr = fl_te["drone_type"].astype(str).to_numpy()
    for mn in np.unique(m_arr):
        idx = np.flatnonzero(m_arr == mn)
        spec = mm.EXTENDED_AIRFRAMES.get(mn, mm.EXTENDED_AIRFRAMES["T100S"])
        nom_kw = float(spec["nominal_kwh"])
        z_df = pd.DataFrame({
            "tau_s": tau_fp[idx], "e_wh": e_fp[idx],
            "payload_per_lap_kg": fl_te["med_load_kg"].to_numpy(dtype=np.float64)[idx],
            "battery_start_pct": fl_te["soc_start"].to_numpy(dtype=np.float64)[idx],
        })
        sol = ri.solve_bellman(z_df, {"nominal_kwh": nom_kw}, theta_tr, nominal_kwh=nom_kw)
        exp_laps[idx] = sol["expected_laps"]
        exp_soc[idx] = sol["expected_soc_end"]
    prod_fp = (fl_te["med_load_kg"].to_numpy(dtype=np.float64) * exp_laps / 1000.0) / ((25.0 + exp_laps * tau_fp + ri.TAU_SWAP_S) / 3600.0)
    phys_fl = {"prod_t_h": prod_fp, "n_laps": exp_laps, "soc_end": exp_soc}

    preds_fl: Dict[str, Dict[str, np.ndarray]] = {}
    for tname in ("prod_t_h", "n_laps", "soc_end"):
        y_tr = fl_tr[tname].to_numpy(dtype=np.float64)
        y_te = fl_te[tname].to_numpy(dtype=np.float64)
        preds_fl[tname] = {
            "y_true": y_te,
            "Mean": mm.MeanBaseline().fit(X_fl_tr, y_tr).predict(X_fl_te),
            "Linear": mm.RidgeRegressor(alpha=10.0).fit(X_fl_tr, y_tr).predict(X_fl_te),
            "GBDT": mm.FastHistGBDT("regression", n_estimators=120, learning_rate=0.08, max_depth=5, min_samples_leaf=25, l2_reg=5.0, seed=seed).fit(X_fl_tr, y_tr).predict(X_fl_te),
            "MLP": mm.FastMLP("regression", hidden=(64, 32), lr=3e-3, weight_decay=1e-4, batch_size=512, epochs=35, seed=seed).fit(X_fl_tr, y_tr).predict(X_fl_te),
            "Physics": phys_fl[tname],
        }

    # 4. Direct 10Hz lap-boundary stopping decision (continue vs swap) on unseen accounts
    Xs_tr = t1b.make_stop_X_10hz(lp_tr)
    ys_tr = lp_tr["continue_next"].to_numpy(dtype=np.float64)
    Xs_te = t1b.make_stop_X_10hz(lp_te)
    ys_te = lp_te["continue_next"].to_numpy(dtype=np.float64)

    tau_tr_p, e_tr_p, _ = mm.predict_physics_10hz(lp_tr, phi_tr)
    kw_tr = np.array([float(mm.EXTENDED_AIRFRAMES.get(m, mm.EXTENDED_AIRFRAMES["T100S"])["nominal_kwh"]) for m in lp_tr["drone_type"].astype(str)])
    kw_te = np.array([float(mm.EXTENDED_AIRFRAMES.get(m, mm.EXTENDED_AIRFRAMES["T100S"])["nominal_kwh"]) for m in lp_te["drone_type"].astype(str)])
    ds_next_tr = pl.soc_drop(e_tr_p, lp_tr["soc_after"].to_numpy(dtype=np.float64), nominal_kwh=kw_tr)
    ds_next_te = pl.soc_drop(e_p, lp_te["soc_after"].to_numpy(dtype=np.float64), nominal_kwh=kw_te)
    Xps_tr = _phys_stop_10hz(lp_tr, ds_next_tr, tau_tr_p)
    Xps_te = _phys_stop_10hz(lp_te, ds_next_te, tau_p)

    c_soc1d = mm.LogisticClassifier(l2=1.0).fit(lp_tr[["soc_after"]].to_numpy(dtype=np.float64), ys_tr)
    c_lin = mm.LogisticClassifier(l2=1.0).fit(Xs_tr, ys_tr)
    c_gbdt = mm.FastHistGBDT("classification", n_estimators=120, learning_rate=0.08, max_depth=5, min_samples_leaf=30, l2_reg=5.0, seed=seed).fit(Xs_tr[sub_lp], ys_tr[sub_lp])
    c_mlp = mm.FastMLP("classification", hidden=(64, 32), lr=3e-3, weight_decay=1e-4, batch_size=512, epochs=30, seed=seed).fit(Xs_tr[sub_lp], ys_tr[sub_lp])
    c_ph_logit = mm.LogisticClassifier(l2=1.0).fit(Xps_tr, ys_tr)
    p_bellman = mm.bellman_continue_probs_at_soc(
        tau_p, e_p, lp_te["load_kg"].to_numpy(dtype=np.float64),
        lp_te["soc_after"].to_numpy(dtype=np.float64),
        lp_te["drone_type"].astype(str).to_numpy(),
        theta_tr, phi_stub,
    )

    preds_stop = {
        "y_true": ys_te,
        "owner": lp_te["owner"].astype(str).to_numpy(),
        "SOC_Threshold_1D": c_soc1d.predict_proba(lp_te[["soc_after"]].to_numpy(dtype=np.float64)),
        "Global_Linear": c_lin.predict_proba(Xs_te),
        "Global_GBDT": c_gbdt.predict_proba(Xs_te),
        "Global_MLP": c_mlp.predict_proba(Xs_te),
        "Global_Physics_RustIRL": p_bellman,
        "Global_Physics_StructLogit": c_ph_logit.predict_proba(Xps_te),
    }
    print(f"  [Test3-10Hz:{tag}] te_owners={len(te_owners)}, te_laps={len(lp_te)}, te_flights={len(fl_te)} done in {time.time()-t0:.1f}s")
    return {
        "tag": tag,
        "n_te_owners": len(te_owners),
        "n_te_laps": len(lp_te),
        "n_te_flights": len(fl_te),
        "preds_lp": preds_lp,
        "preds_fl": preds_fl,
        "preds_stop": preds_stop,
    }


def compute_within_account_upper_bound_10hz(laps: pd.DataFrame) -> Dict[str, Any]:
    """Oracle within-account 5-fold flight-grouped CV upper bound for stopping rule per account."""
    t0 = time.time()
    # Use global physics parameters (fit on all T100S laps) purely for physical feature transform
    phi_all = mm.fit_physics_10hz(laps, group_col="owner")
    tau_all, e_all, _ = mm.predict_physics_10hz(laps, phi_all)
    kw_all = np.array([float(mm.EXTENDED_AIRFRAMES.get(m, mm.EXTENDED_AIRFRAMES["T100S"])["nominal_kwh"]) for m in laps["drone_type"].astype(str)])
    ds_next_all = pl.soc_drop(e_all, laps["soc_after"].to_numpy(dtype=np.float64), nominal_kwh=kw_all)
    Xps_all = _phys_stop_10hz(laps, ds_next_all, tau_all)
    Xs_all = t1b.make_stop_X_10hz(laps)
    ys_all = laps["continue_next"].to_numpy(dtype=np.float64)

    p_acc_phys = np.full(len(laps), np.nan, dtype=np.float64)
    p_acc_gbdt = np.full(len(laps), np.nan, dtype=np.float64)
    p_acc_soc1d = np.full(len(laps), np.nan, dtype=np.float64)
    per_account_stats: List[Dict[str, Any]] = []

    for own, grp_idx in laps.groupby("owner").groups.items():
        idx = np.asarray(grp_idx, dtype=np.int64)
        rids = laps.iloc[idx]["rid"].to_numpy()
        uniq_r = np.unique(rids)
        if len(uniq_r) < 5:
            continue
        splits = mm.make_balanced_group_kfold(rids, n_splits=5)
        for tr_loc, te_loc in splits:
            tr_i = idx[tr_loc]
            te_i = idx[te_loc]
            y_tr = ys_all[tr_i]
            if len(np.unique(y_tr)) < 2:
                p_acc_phys[te_i] = float(np.mean(y_tr))
                p_acc_gbdt[te_i] = float(np.mean(y_tr))
                p_acc_soc1d[te_i] = float(np.mean(y_tr))
                continue
            p_acc_soc1d[te_i] = mm.LogisticClassifier(l2=1.0).fit(laps.iloc[tr_i][["soc_after"]].to_numpy(dtype=np.float64), y_tr).predict_proba(laps.iloc[te_i][["soc_after"]].to_numpy(dtype=np.float64))
            p_acc_phys[te_i] = mm.LogisticClassifier(l2=1.0).fit(Xps_all[tr_i], y_tr).predict_proba(Xps_all[te_i])
            if len(tr_i) >= 150:
                p_acc_gbdt[te_i] = mm.FastHistGBDT("classification", n_estimators=80, learning_rate=0.08, max_depth=4, min_samples_leaf=15, l2_reg=5.0, seed=42).fit(Xs_all[tr_i], y_tr).predict_proba(Xs_all[te_i])
            else:
                p_acc_gbdt[te_i] = p_acc_phys[te_i]

        # Estimate account-specific implied 50% continuation SOC threshold b_50
        y_own = ys_all[idx]
        soc_own = laps.iloc[idx]["soc_after"].to_numpy(dtype=np.float64)
        if len(np.unique(y_own)) == 2:
            c1 = mm.LogisticClassifier(l2=0.5).fit(soc_own[:, None], y_own)
            w_eff = float(c1.w_[0] / c1.sd_[0])
            b_50 = float(c1.mu_[0] - c1.b_ / w_eff) if abs(w_eff) > 1e-6 else float("nan")
        else:
            b_50 = float("nan")
        per_account_stats.append({
            "owner": str(own),
            "prov": str(laps.iloc[idx[0]]["prov"]),
            "n_flights": int(len(uniq_r)),
            "n_laps": int(len(idx)),
            "median_soc_end": round(float(laps.iloc[idx].groupby("rid")["soc_flight_end"].first().median()), 2),
            "implied_b50_soc": round(b_50, 2) if math.isfinite(b_50) else None,
        })

    print(f"  [Test3-10Hz] Within-account oracle upper bound computed across {len(per_account_stats)} accounts in {time.time()-t0:.1f}s")
    return {
        "p_acc_soc1d": p_acc_soc1d,
        "p_acc_phys": p_acc_phys,
        "p_acc_gbdt": p_acc_gbdt,
        "per_account_stats": per_account_stats,
    }


def run_test3a_10hz_40accounts() -> Dict[str, Any]:
    t0 = time.time()
    laps_raw = pd.read_parquet(LAPS_10HZ_PATH)
    laps = laps_raw[
        laps_raw["tau_s"].between(15.0, 600.0)
        & laps_raw["d_m"].between(10.0, 2000.0)
        & laps_raw["load_kg"].between(15.0, 220.0)
        & laps_raw["soc_drop_pp"].between(0.5, 90.0)
        & laps_raw["soc_before"].between(10.0, 100.0)
        & laps_raw["soc_after"].between(0.0, 99.0)
    ].copy().reset_index(drop=True)
    laps["prod_t_h_pure"] = (laps["load_kg"] / 1000.0) / (laps["tau_s"] / 3600.0)

    fl = pd.read_parquet(FLIGHTS_10HZ_PATH)
    fl = fl[
        fl["med_d_m"].between(10.0, 2000.0)
        & fl["med_load_kg"].between(15.0, 220.0)
        & fl["soc_start"].between(20.0, 100.0)
        & fl["soc_end"].between(0.0, 95.0)
        & (fl["soc_start"] > fl["soc_end"])
        & fl["n_laps"].between(1, 15)
        & fl["flight_dur_s"].between(30.0, 3600.0)
    ].copy().reset_index(drop=True)

    owners_all = laps["owner"].astype(str).to_numpy()
    uniq_owners = np.unique(owners_all)
    print(f"[Test 3A-10Hz] Clean laps={len(laps)}, flights={len(fl)}, unique_owners={len(uniq_owners)}")

    # 5-fold balanced GroupKFold strictly by owner (zero owner overlap!)
    splits_lp = mm.make_balanced_group_kfold(owners_all, n_splits=5)
    fold_tasks = []
    for f, (tr_i, te_i) in enumerate(splits_lp):
        tr_o = set(owners_all[tr_i])
        te_o = set(owners_all[te_i])
        assert len(tr_o & te_o) == 0
        fold_tasks.append((laps, fl, tr_o, te_o, f"acct_fold{f}", 200 + f))

    with ProcessPoolExecutor(max_workers=5) as ex:
        fold_results = list(ex.map(_run_10hz_account_fold, fold_tasks))

    # Pool OOF predictions across all 40 accounts
    oof_lp: Dict[str, Dict[str, np.ndarray]] = {}
    for tname in ("tau_s", "soc_drop_pp", "prod_t_h_pure"):
        oof_lp[tname] = {k: np.concatenate([fr["preds_lp"][tname][k] for fr in fold_results]) for k in ("y_true", "Mean", "Linear", "GBDT", "MLP", "Physics")}
    oof_fl: Dict[str, Dict[str, np.ndarray]] = {}
    for tname in ("prod_t_h", "n_laps", "soc_end"):
        oof_fl[tname] = {k: np.concatenate([fr["preds_fl"][tname][k] for fr in fold_results]) for k in ("y_true", "Mean", "Linear", "GBDT", "MLP", "Physics")}
    oof_stop: Dict[str, np.ndarray] = {}
    for k in ("y_true", "owner", "SOC_Threshold_1D", "Global_Linear", "Global_GBDT", "Global_MLP", "Global_Physics_RustIRL", "Global_Physics_StructLogit"):
        oof_stop[k] = np.concatenate([fr["preds_stop"][k] for fr in fold_results])

    # Within-account Oracle Upper Bound
    oracle = compute_within_account_upper_bound_10hz(laps)
    ys_all = laps["continue_next"].to_numpy(dtype=np.float64)

    # Summarize all 40 owners AND sensitivity on 39 named pool+zh121 owners (excluding s41/'details')
    def _summarize_subset(mask_lp: np.ndarray, mask_fl: np.ndarray, mask_stop: np.ndarray, oracle_mask: np.ndarray) -> Dict[str, Any]:
        lp_m = {tn: {mn: mm.regression_metrics(oof_lp[tn]["y_true"][mask_lp], oof_lp[tn][mn][mask_lp]) for mn in ("Mean", "Linear", "GBDT", "MLP", "Physics")} for tn in oof_lp}
        fl_m = {tn: {mn: mm.regression_metrics(oof_fl[tn]["y_true"][mask_fl], oof_fl[tn][mn][mask_fl]) for mn in ("Mean", "Linear", "GBDT", "MLP", "Physics")} for tn in oof_fl}
        stop_m: Dict[str, Any] = {}
        yt_s = oof_stop["y_true"][mask_stop]
        for mn in ("SOC_Threshold_1D", "Global_Linear", "Global_GBDT", "Global_MLP", "Global_Physics_RustIRL", "Global_Physics_StructLogit"):
            stop_m[mn] = mm.classification_metrics(yt_s, oof_stop[mn][mask_stop])
        # Oracle upper bounds
        stop_m["Oracle_Account_SOC1D"] = mm.classification_metrics(ys_all[oracle_mask], oracle["p_acc_soc1d"][oracle_mask])
        stop_m["Oracle_Account_PhysicsLogit"] = mm.classification_metrics(ys_all[oracle_mask], oracle["p_acc_phys"][oracle_mask])
        stop_m["Oracle_Account_GBDT"] = mm.classification_metrics(ys_all[oracle_mask], oracle["p_acc_gbdt"][oracle_mask])

        # Variance decomposition (LogLoss & McFadden R2)
        p_bar = float(np.mean(yt_s))
        ll_null = float(-(p_bar * math.log(p_bar) + (1.0 - p_bar) * math.log(1.0 - p_bar)))
        ll_g_phys = float(stop_m["Global_Physics_StructLogit"]["logloss"])
        ll_g_irl = float(stop_m["Global_Physics_RustIRL"]["logloss"])
        ll_acc_phys = float(stop_m["Oracle_Account_PhysicsLogit"]["logloss"])
        ll_acc_gbdt = float(stop_m["Oracle_Account_GBDT"]["logloss"])
        ll_best_acc = min(ll_acc_phys, ll_acc_gbdt)
        tot_explainable = max(ll_null - ll_best_acc, 1e-6)
        phys_gain = max(ll_null - ll_g_phys, 0.0)
        acct_gain = max(ll_g_phys - ll_best_acc, 0.0)
        decomp = {
            "ll_null": round(ll_null, 4),
            "ll_global_physics_struct": round(ll_g_phys, 4),
            "ll_global_rust_irl": round(ll_g_irl, 4),
            "ll_oracle_account_phys": round(ll_acc_phys, 4),
            "ll_oracle_account_gbdt": round(ll_acc_gbdt, 4),
            "universal_physics_share_of_explainable_pct": round(phys_gain / tot_explainable * 100.0, 2),
            "account_heterogeneity_share_of_explainable_pct": round(acct_gain / tot_explainable * 100.0, 2),
            "mcfadden_r2_global_physics": round(1.0 - ll_g_phys / ll_null, 4),
            "mcfadden_r2_oracle_account": round(1.0 - ll_best_acc / ll_null, 4),
            "brier_global_physics": stop_m["Global_Physics_StructLogit"]["brier"],
            "brier_oracle_account": min(stop_m["Oracle_Account_PhysicsLogit"]["brier"], stop_m["Oracle_Account_GBDT"]["brier"]),
        }
        return {
            "lap_level_physics_ood": lp_m,
            "flight_level_exante_ood": fl_m,
            "stopping_rule_ood_vs_oracle": stop_m,
            "physical_vs_behavioral_decomposition": decomp,
        }

    # Build exact masks for All 40 owners vs 39 named owners (excluding 'details')
    m_lp_all = np.ones(len(oof_stop["owner"]), dtype=bool)
    m_lp_39 = oof_stop["owner"] != "details"
    fl_owners_oof = np.concatenate([fl[fl["owner"].isin(ft[3])]["owner"].astype(str).to_numpy() for ft in fold_tasks])
    m_fl_all = np.ones(len(fl_owners_oof), dtype=bool)
    m_fl_39 = fl_owners_oof != "details"
    m_orc_all = np.isfinite(oracle["p_acc_phys"])
    m_orc_39 = m_orc_all & (laps["owner"].astype(str).to_numpy() != "details")

    icc_all = compute_icc_oneway(fl["soc_end"].to_numpy(), fl["owner"].astype(str).to_numpy())
    fl_39 = fl[fl["owner"] != "details"]
    icc_39 = compute_icc_oneway(fl_39["soc_end"].to_numpy(), fl_39["owner"].astype(str).to_numpy())
    icc_tau_all = compute_icc_oneway(laps["tau_s"].to_numpy(), laps["owner"].astype(str).to_numpy())
    icc_dsoc_all = compute_icc_oneway(laps["soc_drop_pp"].to_numpy(), laps["owner"].astype(str).to_numpy())

    b50_vals = np.array([s["implied_b50_soc"] for s in oracle["per_account_stats"] if s["implied_b50_soc"] is not None], dtype=np.float64)
    med_soc_vals = np.array([s["median_soc_end"] for s in oracle["per_account_stats"]], dtype=np.float64)

    return {
        "n_unique_owners_all": int(len(uniq_owners)),
        "n_named_pool_zh121_owners": int(len(uniq_owners) - (1 if "details" in uniq_owners else 0)),
        "note_account_vs_pilot": "owner represents a registered operator account / fleet unit (not necessarily a single individual pilot); 'details' is the aggregated s41 legacy bucket.",
        "all_40_owners": _summarize_subset(m_lp_all, m_fl_all, m_lp_all, m_orc_all),
        "named_39_owners_sensitivity": _summarize_subset(m_lp_39, m_fl_39, m_lp_39, m_orc_39),
        "cross_account_heterogeneity_stats": {
            "icc_stopping_soc_end_all40": icc_all,
            "icc_stopping_soc_end_named39": icc_39,
            "icc_lap_time_tau_s": icc_tau_all,
            "icc_lap_soc_drop_pp": icc_dsoc_all,
            "account_median_soc_end_quantiles": {
                "min": round(float(np.min(med_soc_vals)), 2),
                "p10": round(float(np.quantile(med_soc_vals, 0.10)), 2),
                "p25": round(float(np.quantile(med_soc_vals, 0.25)), 2),
                "median": round(float(np.quantile(med_soc_vals, 0.50)), 2),
                "p75": round(float(np.quantile(med_soc_vals, 0.75)), 2),
                "p90": round(float(np.quantile(med_soc_vals, 0.90)), 2),
                "max": round(float(np.max(med_soc_vals)), 2),
            },
            "account_implied_b50_soc_quantiles": {
                "n_accounts": int(len(b50_vals)),
                "min": round(float(np.min(b50_vals)), 2),
                "p10": round(float(np.quantile(b50_vals, 0.10)), 2),
                "p25": round(float(np.quantile(b50_vals, 0.25)), 2),
                "median": round(float(np.quantile(b50_vals, 0.50)), 2),
                "p75": round(float(np.quantile(b50_vals, 0.75)), 2),
                "p90": round(float(np.quantile(b50_vals, 0.90)), 2),
                "max": round(float(np.max(b50_vals)), 2),
            },
            "per_account_table": sorted(oracle["per_account_stats"], key=lambda r: -r["n_flights"]),
        },
        "runtime_s": round(time.time() - t0, 2),
    }


def run_test3b_zhushan_account_fe() -> Dict[str, Any]:
    """Strict 5-fold GroupKFold by account_fe on 02_竹山架次.parquet (zero account_fe & zero pilot_fe overlap)."""
    t0 = time.time()
    df_all = t1a.load_clean_zhushan(sichuan_only=False)
    # Build connected components of (account_fe, pilot_fe) so NEITHER account_fe NOR pilot_fe overlaps!
    accts = df_all["account_fe"].astype(str).to_numpy()
    pilots = df_all["pilot_fe"].astype(str).to_numpy()
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for a, p in zip(accts, pilots):
        ka, kp = "A:" + a, "P:" + p
        parent.setdefault(ka, ka)
        parent.setdefault(kp, kp)
        union(ka, kp)
    clusters = np.array([find("A:" + a) for a in accts])

    splits = mm.make_balanced_group_kfold(clusters, n_splits=5)
    for f, (tr_i, te_i) in enumerate(splits):
        assert len(set(accts[tr_i]) & set(accts[te_i])) == 0
        assert len(set(pilots[tr_i]) & set(pilots[te_i])) == 0

    print(f"[Test 3B-Zhushan] Clean sorties={len(df_all)}, unique account_fe={df_all['account_fe'].nunique()}, unique pilot_fe={df_all['pilot_fe'].nunique()}, connected_clusters={len(np.unique(clusters))}")

    with ProcessPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(t1a._fold_worker, (df_all, tr_i, te_i, f"zh_acct_fold{f}", 300 + f)) for f, (tr_i, te_i) in enumerate(splits)]
        fold_results = [f.result() for f in futs]

    oof_reg: Dict[str, Dict[str, np.ndarray]] = {}
    for tname in ("tau_s", "soc_drop_pp", "battery_used_pct", "prod_t_h", "n_laps", "soc_end"):
        oof_reg[tname] = {k: np.concatenate([fr["preds_reg"][tname][k] for fr in fold_results]) for k in ("y_true", "Mean", "Linear", "GBDT", "MLP", "Physics")}
    oof_cls: Dict[str, np.ndarray] = {}
    for k in ("y_true", "Linear", "GBDT", "MLP", "Physics_RustIRL", "Physics_StructLogit"):
        oof_cls[k] = np.concatenate([fr["preds_cls"][k] for fr in fold_results])

    icc_soc = compute_icc_oneway(df_all["battery_end_pct"].to_numpy(), accts)
    return {
        "n_sorties": int(len(df_all)),
        "unique_account_fe": int(df_all["account_fe"].nunique()),
        "unique_pilot_fe": int(df_all["pilot_fe"].nunique()),
        "zero_account_and_pilot_overlap_verified": True,
        "pooled_oof": t1a.summarize_predictions(oof_reg, oof_cls),
        "icc_battery_end_pct_by_account_fe": icc_soc,
        "runtime_s": round(time.time() - t0, 2),
    }


def main() -> None:
    t0 = time.time()
    res_3a = run_test3a_10hz_40accounts()
    res_3b = run_test3b_zhushan_account_fe()
    out = {
        "meta": {"runtime_s": round(time.time() - t0, 2)},
        "test3a_parquet_10hz_40_accounts": res_3a,
        "test3b_zhushan_35_accounts": res_3b,
    }
    out_path = EXP_DIR / "test3_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[Test 3] Saved {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
