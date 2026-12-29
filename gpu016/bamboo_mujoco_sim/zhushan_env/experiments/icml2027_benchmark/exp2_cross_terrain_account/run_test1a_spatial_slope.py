"""ICML Test 1A: Cross-Mountain Spatial OOD (Unseen Mountains in Sichuan) + Extreme-Slope Extrapolation OOD."""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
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

DATA_PATH = Path("/data/bamboo_mujoco_sim/inputs/zhushan_v2/02_竹山架次.parquet")


def load_clean_zhushan(sichuan_only: bool = True) -> pd.DataFrame:
    cols = [
        "record_id", "province_name", "county_name", "far_grid_id_2km", "site_id",
        "account_fe", "pilot_fe", "model", "sample_bamboo_clean", "battery_has_measurement",
        "range_m", "dh_m", "slope_far", "elev_base", "wind_ms",
        "flight_s", "payload_per_lap_kg", "platform_laps",
        "battery_start_pct", "battery_end_pct", "battery_used_pct",
    ]
    df = pd.read_parquet(DATA_PATH, columns=cols)
    m = (
        (df["sample_bamboo_clean"] == 1)
        & df["battery_used_pct"].notna() & df["battery_used_pct"].between(1.0, 95.0)
        & df["battery_start_pct"].notna() & df["battery_start_pct"].between(20.0, 100.0)
        & df["battery_end_pct"].notna() & df["battery_end_pct"].between(0.0, 95.0)
        & (df["battery_start_pct"] > df["battery_end_pct"])
        & df["platform_laps"].notna() & df["platform_laps"].between(1, 15)
        & df["flight_s"].notna() & df["flight_s"].between(60.0, 3600.0)
        & df["range_m"].notna() & df["range_m"].between(10.0, 2000.0)
        & df["dh_m"].notna() & df["slope_far"].notna() & df["elev_base"].notna()
        & df["payload_per_lap_kg"].notna() & df["payload_per_lap_kg"].between(15.0, 135.0)
        & df["model"].isin(["T100S", "T100", "T70"])
    )
    if sichuan_only:
        m = m & (df["province_name"] == "四川省")
    sub = df[m].copy().reset_index(drop=True)
    sub["wind_ms"] = sub["wind_ms"].fillna(1.13).clip(0.0, 15.0)
    sub["battery_has_measurement"] = True
    # Targets (consistent with V5 physics_layer.py & env_gym.py)
    sub["tau_s"] = np.maximum((sub["flight_s"] - pl.SORTIE_OVERHEAD_S) / sub["platform_laps"], 15.0)
    sub["soc_drop_pp"] = sub["battery_used_pct"] / sub["platform_laps"]
    sub["prod_t_h"] = (sub["payload_per_lap_kg"] * sub["platform_laps"] / 1000.0) / ((sub["flight_s"] + ri.TAU_SWAP_S) / 3600.0)
    return sub


def build_spatial_clusters(df: pd.DataFrame) -> np.ndarray:
    """Connected components of (far_grid_id_2km, site_id) so BOTH have strictly 0 train/test overlap."""
    grids = df["far_grid_id_2km"].astype(str).to_numpy()
    sites = df["site_id"].astype(str).to_numpy()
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

    for g, s in zip(grids, sites):
        kg, ks = "G:" + g, "S:" + s
        parent.setdefault(kg, kg)
        parent.setdefault(ks, ks)
        union(kg, ks)

    return np.array([find("G:" + g) for g in grids])


def make_exante_X(df: pd.DataFrame) -> np.ndarray:
    """Purely ex-ante tabular features (ZERO observed laps, flight_s, or battery_end_pct)."""
    m = df["model"].astype(str).to_numpy()
    return np.column_stack([
        df["range_m"].to_numpy(dtype=np.float64),
        df["dh_m"].to_numpy(dtype=np.float64),
        df["slope_far"].to_numpy(dtype=np.float64),
        df["elev_base"].to_numpy(dtype=np.float64),
        df["wind_ms"].to_numpy(dtype=np.float64),
        df["payload_per_lap_kg"].to_numpy(dtype=np.float64),
        df["battery_start_pct"].to_numpy(dtype=np.float64),
        (m == "T100").astype(np.float64),
        (m == "T70").astype(np.float64),
    ])


def make_decision_X(df_dec: pd.DataFrame) -> np.ndarray:
    m = df_dec["model"].astype(str).to_numpy()
    return np.column_stack([
        df_dec["soc_after"].to_numpy(dtype=np.float64),
        df_dec["lap_idx"].to_numpy(dtype=np.float64),
        df_dec["range_m"].to_numpy(dtype=np.float64),
        df_dec["dh_m"].to_numpy(dtype=np.float64),
        df_dec["slope_far"].to_numpy(dtype=np.float64),
        df_dec["elev_base"].to_numpy(dtype=np.float64),
        df_dec["wind_ms"].to_numpy(dtype=np.float64),
        df_dec["payload_per_lap_kg"].to_numpy(dtype=np.float64),
        (m == "T100").astype(np.float64),
        (m == "T70").astype(np.float64),
    ])


def _bellman_sortie_predict(
    df_te: pd.DataFrame,
    tau_hat: np.ndarray,
    e_hat: np.ndarray,
    phi_t100s: Dict[str, Any],
    theta: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict ex-ante expected n_laps and expected soc_end via exact 51-state Bellman rollout."""
    n = len(df_te)
    exp_laps = np.empty(n, dtype=np.float64)
    exp_soc = np.empty(n, dtype=np.float64)
    models = df_te["model"].astype(str).to_numpy()
    q = df_te["payload_per_lap_kg"].to_numpy(dtype=np.float64)
    b0 = df_te["battery_start_pct"].to_numpy(dtype=np.float64)

    for m_name in np.unique(models):
        idx = np.flatnonzero(models == m_name)
        spec = mm.EXTENDED_AIRFRAMES.get(m_name, mm.EXTENDED_AIRFRAMES["T100S"])
        nom_kwh = float(spec["nominal_kwh"])
        phi_m = dict(phi_t100s)
        phi_m["nominal_kwh"] = nom_kwh
        z_df = pd.DataFrame({
            "tau_s": tau_hat[idx],
            "e_wh": e_hat[idx],
            "payload_per_lap_kg": q[idx],
            "battery_start_pct": b0[idx],
        })
        sol = ri.solve_bellman(z_df, phi_m, theta, nominal_kwh=nom_kwh)
        exp_laps[idx] = sol["expected_laps"]
        exp_soc[idx] = sol["expected_soc_end"]
    return exp_laps, exp_soc


def run_single_split(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    tag: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train all models strictly on df_tr and return predictions & metrics on df_te."""
    t0 = time.time()
    X_tr = make_exante_X(df_tr)
    X_te = make_exante_X(df_te)

    # 1. Fit Physics-Grounded Model strictly on df_tr (ZERO test leakage)
    phi_tr = pl.fit_physics_model(df_tr, model="T100S")
    irl_fit = ri.fit_rust_irl(
        df_tr[df_tr["model"] == "T100S"], phi_tr,
        regime="piece_ton", c_swap=ri.C_SWAP_DEFAULT, max_sample=2000, seed=seed,
    )
    theta_tr = irl_fit["theta"]

    # Physics ex-ante predictions on df_te
    tau_ph, e_ph, _, _ = mm.predict_physics_zhushan(df_te, phi_tr)
    exp_laps_ph, exp_soc_ph = _bellman_sortie_predict(df_te, tau_ph, e_ph, phi_tr, theta_tr)
    b0_te = df_te["battery_start_pct"].to_numpy(dtype=np.float64)
    q_te = df_te["payload_per_lap_kg"].to_numpy(dtype=np.float64)
    # Ex-ante per-lap SOC drop using expected Bellman rollout (zero observed laps/b_end!)
    soc_used_exante_ph = np.maximum(b0_te - exp_soc_ph, 0.5)
    soc_drop_lap_exante_ph = soc_used_exante_ph / np.maximum(exp_laps_ph, 1.0)
    # Also exact single-lap nonlinear LiPo sag at midpoint SOC (ex-ante b_mid = 0.5*(b0 + exp_soc_ph))
    models_te = df_te["model"].astype(str).to_numpy()
    nom_kwh_te = np.array([float(mm.EXTENDED_AIRFRAMES.get(m, mm.EXTENDED_AIRFRAMES["T100S"])["nominal_kwh"]) for m in models_te])
    b_mid_exante = np.clip(0.5 * (b0_te + exp_soc_ph), 20.0, 98.0)
    soc_drop_lipo_ph = pl.soc_drop(e_ph, b_mid_exante, nominal_kwh=nom_kwh_te)
    # Ex-ante productivity (t/h) from physics tau_hat & Bellman E[n_laps]
    prod_ph = (q_te * exp_laps_ph / 1000.0) / ((pl.SORTIE_OVERHEAD_S + exp_laps_ph * tau_ph + ri.TAU_SWAP_S) / 3600.0)

    # 2. Regression targets: tau_s, soc_drop_pp, battery_used_pct, prod_t_h, platform_laps, battery_end_pct
    reg_targets = {
        "tau_s": (df_tr["tau_s"].to_numpy(), df_te["tau_s"].to_numpy(), tau_ph),
        "soc_drop_pp": (df_tr["soc_drop_pp"].to_numpy(), df_te["soc_drop_pp"].to_numpy(), soc_drop_lipo_ph),
        "battery_used_pct": (df_tr["battery_used_pct"].to_numpy(), df_te["battery_used_pct"].to_numpy(), soc_used_exante_ph),
        "prod_t_h": (df_tr["prod_t_h"].to_numpy(), df_te["prod_t_h"].to_numpy(), prod_ph),
        "n_laps": (df_tr["platform_laps"].to_numpy(dtype=np.float64), df_te["platform_laps"].to_numpy(dtype=np.float64), exp_laps_ph),
        "soc_end": (df_tr["battery_end_pct"].to_numpy(dtype=np.float64), df_te["battery_end_pct"].to_numpy(dtype=np.float64), exp_soc_ph),
    }

    preds_reg: Dict[str, Dict[str, np.ndarray]] = {}
    for tname, (y_tr, y_te, y_ph) in reg_targets.items():
        m_mean = mm.MeanBaseline().fit(X_tr, y_tr)
        m_lin = mm.RidgeRegressor(alpha=10.0).fit(X_tr, y_tr)
        m_gbdt = mm.FastHistGBDT("regression", n_estimators=120, learning_rate=0.08, max_depth=5, min_samples_leaf=25, l2_reg=5.0, seed=seed).fit(X_tr, y_tr)
        m_mlp = mm.FastMLP("regression", hidden=(64, 32), lr=3e-3, weight_decay=1e-4, batch_size=512, epochs=35, seed=seed).fit(X_tr, y_tr)
        preds_reg[tname] = {
            "y_true": y_te,
            "Mean": m_mean.predict(X_te),
            "Linear": m_lin.predict(X_te),
            "GBDT": m_gbdt.predict(X_te),
            "MLP": m_mlp.predict(X_te),
            "Physics": y_ph,
        }

    # 3. Lap-level stopping decision (continue=1 vs swap=0)
    dec_tr = mm.expand_sorties_to_lap_decisions(df_tr)
    dec_te = mm.expand_sorties_to_lap_decisions(df_te)
    Xd_tr = make_decision_X(dec_tr)
    yd_tr = dec_tr["continue_next"].to_numpy(dtype=np.float64)
    Xd_te = make_decision_X(dec_te)
    yd_te = dec_te["continue_next"].to_numpy(dtype=np.float64)

    # Physics sufficient statistics for Structural Logit (strictly using phi_tr!)
    tau_d_tr, e_d_tr, _, _ = mm.predict_physics_zhushan(dec_tr, phi_tr)
    tau_d_te, e_d_te, _, _ = mm.predict_physics_zhushan(dec_te, phi_tr)
    kw_d_tr = np.array([float(mm.EXTENDED_AIRFRAMES.get(m, mm.EXTENDED_AIRFRAMES["T100S"])["nominal_kwh"]) for m in dec_tr["model"].astype(str)])
    kw_d_te = np.array([float(mm.EXTENDED_AIRFRAMES.get(m, mm.EXTENDED_AIRFRAMES["T100S"])["nominal_kwh"]) for m in dec_te["model"].astype(str)])
    ds_next_tr = pl.soc_drop(e_d_tr, dec_tr["soc_after"].to_numpy(), nominal_kwh=kw_d_tr)
    ds_next_te = pl.soc_drop(e_d_te, dec_te["soc_after"].to_numpy(), nominal_kwh=kw_d_te)

    def _phys_stop_feats(dec_df: pd.DataFrame, ds_next: np.ndarray, tau_d: np.ndarray) -> np.ndarray:
        soc_a = dec_df["soc_after"].to_numpy(dtype=np.float64)
        margin = soc_a - ds_next
        return np.column_stack([
            margin,
            np.maximum(0.0, 20.0 - margin),
            np.maximum(0.0, 15.0 - margin),
            ds_next,
            tau_d / 60.0,
            dec_df["lap_idx"].to_numpy(dtype=np.float64),
        ])

    Xp_tr = _phys_stop_feats(dec_tr, ds_next_tr, tau_d_tr)
    Xp_te = _phys_stop_feats(dec_te, ds_next_te, tau_d_te)

    # Subsample decision rows for GBDT/MLP if > 80k for speed while deterministic
    rng = np.random.default_rng(seed)
    if len(Xd_tr) > 80000:
        sub_i = rng.choice(len(Xd_tr), size=80000, replace=False)
    else:
        sub_i = np.arange(len(Xd_tr))

    c_lin = mm.LogisticClassifier(l2=1.0).fit(Xd_tr, yd_tr)
    c_gbdt = mm.FastHistGBDT("classification", n_estimators=120, learning_rate=0.08, max_depth=5, min_samples_leaf=30, l2_reg=5.0, seed=seed).fit(Xd_tr[sub_i], yd_tr[sub_i])
    c_mlp = mm.FastMLP("classification", hidden=(64, 32), lr=3e-3, weight_decay=1e-4, batch_size=512, epochs=30, seed=seed).fit(Xd_tr[sub_i], yd_tr[sub_i])
    c_ph_logit = mm.LogisticClassifier(l2=1.0).fit(Xp_tr, yd_tr)

    p_bellman = mm.bellman_continue_probs_at_soc(
        tau_d_te, e_d_te, dec_te["payload_per_lap_kg"].to_numpy(dtype=np.float64),
        dec_te["soc_after"].to_numpy(dtype=np.float64),
        dec_te["model"].astype(str).to_numpy(),
        theta_tr, phi_tr,
    )

    preds_cls = {
        "y_true": yd_te,
        "slope_far": dec_te["slope_far"].to_numpy(dtype=np.float64),
        "Linear": c_lin.predict_proba(Xd_te),
        "GBDT": c_gbdt.predict_proba(Xd_te),
        "MLP": c_mlp.predict_proba(Xd_te),
        "Physics_RustIRL": p_bellman,
        "Physics_StructLogit": c_ph_logit.predict_proba(Xp_te),
    }
    print(f"  [Test1A:{tag}] n_tr={len(df_tr)}, n_te={len(df_te)}, n_dec_te={len(dec_te)} done in {time.time()-t0:.1f}s")
    return {
        "tag": tag,
        "n_tr": int(len(df_tr)),
        "n_te": int(len(df_te)),
        "n_dec_te": int(len(dec_te)),
        "preds_reg": preds_reg,
        "preds_cls": preds_cls,
        "theta": theta_tr,
        "phi_t100s": {k: float(v) for k, v in phi_tr.items() if isinstance(v, (int, float, np.floating, np.integer))},
    }


def summarize_predictions(preds_reg: Dict[str, Dict[str, np.ndarray]], preds_cls: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, Any]:
    out_reg: Dict[str, Dict[str, Any]] = {}
    for tname, d in preds_reg.items():
        yt = d["y_true"]
        out_reg[tname] = {}
        for mname in ("Mean", "Linear", "GBDT", "MLP", "Physics"):
            out_reg[tname][mname] = mm.regression_metrics(yt, d[mname])

    yt_c = preds_cls["y_true"]
    out_cls: Dict[str, Any] = {}
    for mname in ("Linear", "GBDT", "MLP", "Physics_RustIRL", "Physics_StructLogit"):
        out_cls[mname] = mm.classification_metrics(yt_c, preds_cls[mname])
    return {"regression": out_reg, "stopping_continue_vs_swap": out_cls}


def _fold_worker(args: Tuple[pd.DataFrame, np.ndarray, np.ndarray, str, int]) -> Dict[str, Any]:
    df_all, tr_idx, te_idx, tag, seed = args
    return run_single_split(df_all.iloc[tr_idx].reset_index(drop=True), df_all.iloc[te_idx].reset_index(drop=True), tag, seed)


def main() -> None:
    t_start = time.time()
    df_sc = load_clean_zhushan(sichuan_only=True)
    clusters = build_spatial_clusters(df_sc)
    print(f"[Test 1A] Sichuan clean sorties: {len(df_sc)}, far_grid_id_2km={df_sc.far_grid_id_2km.nunique()}, site_id={df_sc.site_id.nunique()}, connected_mountain_clusters={len(np.unique(clusters))}")

    splits = mm.make_balanced_group_kfold(clusters, n_splits=5)
    # Double-verify zero overlap in BOTH far_grid_id_2km and site_id!
    for f, (tr_i, te_i) in enumerate(splits):
        g_ov = set(df_sc.iloc[tr_i]["far_grid_id_2km"]) & set(df_sc.iloc[te_i]["far_grid_id_2km"])
        s_ov = set(df_sc.iloc[tr_i]["site_id"]) & set(df_sc.iloc[te_i]["site_id"])
        assert len(g_ov) == 0 and len(s_ov) == 0, f"Spatial leak in fold {f}!"
    print("[Test 1A] Verified 0 overlap in both far_grid_id_2km and site_id across all 5 folds.")

    # Prepare tasks: 5 spatial folds + Steep Extrapolation (Sichuan) + Steep Extrapolation (Spatially-Disjoint Sichuan)
    df_gentle = df_sc[df_sc["slope_far"] < 25.0].reset_index(drop=True)
    df_steep = df_sc[df_sc["slope_far"] >= 30.0].reset_index(drop=True)
    steep_grids = set(df_steep["far_grid_id_2km"])
    df_gentle_disjoint = df_gentle[~df_gentle["far_grid_id_2km"].isin(steep_grids)].reset_index(drop=True)
    print(f"[Test 1A] Steep extrapolation: gentle(<25deg)={len(df_gentle)} (disjoint={len(df_gentle_disjoint)}), steep(>=30deg)={len(df_steep)}")

    # Run all 7 splits in parallel (7 workers)
    with ProcessPoolExecutor(max_workers=7) as ex:
        fut_folds = [ex.submit(_fold_worker, (df_sc, tr_i, te_i, f"fold{f}", 42 + f)) for f, (tr_i, te_i) in enumerate(splits)]
        fut_steep = ex.submit(run_single_split, df_gentle, df_steep, "steep_extrap", 101)
        fut_steep_disj = ex.submit(run_single_split, df_gentle_disjoint, df_steep, "steep_extrap_disjoint", 102)

        fold_results = [f.result() for f in fut_folds]
        steep_res = fut_steep.result()
        steep_disj_res = fut_steep_disj.result()

    # Pool OOF predictions across all 5 spatial folds
    oof_reg: Dict[str, Dict[str, np.ndarray]] = {}
    for tname in ("tau_s", "soc_drop_pp", "battery_used_pct", "prod_t_h", "n_laps", "soc_end"):
        oof_reg[tname] = {}
        for k in ("y_true", "Mean", "Linear", "GBDT", "MLP", "Physics"):
            oof_reg[tname][k] = np.concatenate([fr["preds_reg"][tname][k] for fr in fold_results])

    oof_cls: Dict[str, np.ndarray] = {}
    for k in ("y_true", "Linear", "GBDT", "MLP", "Physics_RustIRL", "Physics_StructLogit"):
        oof_cls[k] = np.concatenate([fr["preds_cls"][k] for fr in fold_results])

    spatial_oof_summary = summarize_predictions(oof_reg, oof_cls)
    # Also compute per-fold std for key metrics
    fold_summaries = [summarize_predictions(fr["preds_reg"], fr["preds_cls"]) for fr in fold_results]
    spatial_fold_std: Dict[str, Dict[str, float]] = {}
    for tname in ("tau_s", "soc_drop_pp", "prod_t_h", "n_laps"):
        spatial_fold_std[tname] = {}
        for mname in ("Linear", "GBDT", "MLP", "Physics"):
            vals = [fs["regression"][tname][mname]["mae"] for fs in fold_summaries]
            spatial_fold_std[tname][mname + "_mae_std"] = round(float(np.std(vals, ddof=1)), 4)

    # Steep extrapolation summary + fine slope bins (30-35, 35-40, >=40)
    steep_summary = summarize_predictions(steep_res["preds_reg"], steep_res["preds_cls"])
    steep_disj_summary = summarize_predictions(steep_disj_res["preds_reg"], steep_disj_res["preds_cls"])

    sl_te = df_steep["slope_far"].to_numpy(dtype=np.float64)
    sl_dec = steep_res["preds_cls"]["slope_far"]
    slope_bins_out: Dict[str, Any] = {}
    for bname, lo, hi in [("30_to_35deg", 30.0, 35.0), ("35_to_40deg", 35.0, 40.0), ("ge_40deg_extreme", 40.0, 90.0)]:
        mb = (sl_te >= lo) & (sl_te < hi)
        md = (sl_dec >= lo) & (sl_dec < hi)
        sub_reg = {tn: {k: v[mb] for k, v in d.items()} for tn, d in steep_res["preds_reg"].items()}
        sub_cls = {k: v[md] for k, v in steep_res["preds_cls"].items()}
        slope_bins_out[bname] = {
            "n_sorties": int(np.sum(mb)),
            "n_decisions": int(np.sum(md)),
            "mean_slope_deg": round(float(np.mean(sl_te[mb])), 2),
            "metrics": summarize_predictions(sub_reg, sub_cls),
        }

    out = {
        "meta": {
            "dataset": str(DATA_PATH),
            "sichuan_clean_sorties": int(len(df_sc)),
            "unique_far_grid_id_2km": int(df_sc["far_grid_id_2km"].nunique()),
            "unique_site_id": int(df_sc["site_id"].nunique()),
            "connected_spatial_clusters": int(len(np.unique(clusters))),
            "zero_spatial_overlap_verified": True,
            "runtime_s": round(time.time() - t_start, 2),
        },
        "spatial_ood_5fold_sichuan": {
            "pooled_oof": spatial_oof_summary,
            "fold_mae_std": spatial_fold_std,
            "fold_sizes": [int(fr["n_te"]) for fr in fold_results],
        },
        "extreme_slope_extrapolation": {
            "train_gentle_n": int(len(df_gentle)),
            "train_gentle_mean_slope": round(float(df_gentle["slope_far"].mean()), 2),
            "test_steep_n": int(len(df_steep)),
            "test_steep_mean_slope": round(float(df_steep["slope_far"].mean()), 2),
            "all_ge30deg": steep_summary,
            "by_steepness_bin": slope_bins_out,
            "spatially_disjoint_sensitivity": {
                "train_gentle_disjoint_n": int(len(df_gentle_disjoint)),
                "zero_grid_overlap": True,
                "metrics": steep_disj_summary,
            },
        },
    }
    out_path = EXP_DIR / "test1a_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[Test 1A] Saved {out_path} in {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
