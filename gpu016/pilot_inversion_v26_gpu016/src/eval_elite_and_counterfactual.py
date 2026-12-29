#!/usr/bin/env python3
"""Step 4: Strict Leave-One-Pilot-Out (LOPO) Elite vs Ordinary discrimination (Split-B blind test)
+ Exact 24-permutation Shapley 4-factor counterfactual value decomposition on scenes_20 (v2.6 physics).
"""
from __future__ import annotations

import glob
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, "/data/bamboo_mujoco_sim")
sys.path.insert(0, "/data/bamboo_mujoco_sim/v5_irl")
from v5_irl import physics_layer as pl
from v5_irl import rust_irl as ri

OUT_DIR = Path("/data/pilot_inversion_v26_gpu016/out")
V5_RESULTS = Path("/data/bamboo_mujoco_sim/v5_irl/v5_results.json")
SCENES_ROOT = Path("/data/bamboo_mujoco_sim/zhushan_env/scenes_20")


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(a) + 1, dtype=np.float64)
    return ranks


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, int)
    s = np.asarray(y_score, float)
    pos = y == 1
    neg = y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    r = _rankdata(s)
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2.0) / (pos.sum() * neg.sum()))


def pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, int)
    s = np.asarray(y_score, float)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    order = np.argsort(-s)
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / float(y.sum())
    # Step integral
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def best_f1_and_acc(y_true: np.ndarray, y_score: np.ndarray, thresh: float = 0.0) -> Tuple[float, float]:
    y = np.asarray(y_true, int)
    s = np.asarray(y_score, float)
    pred = (s >= thresh).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    acc = (tp + tn) / max(len(y), 1)
    f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
    return float(acc), float(f1)


def lopo_eval_tier(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    cols: List[str],
    pilots: List[str],
    y_pilot: Dict[str, int],
    bot50_set: set,
    lam: float = 40.0,
) -> Dict[str, Any]:
    meds = df_a[cols].median()
    xa_all = df_a[cols].fillna(meds).to_numpy(float)
    xb_all = df_b[cols].fillna(meds).to_numpy(float)
    ya_all = df_a["owner_hash"].map(y_pilot).to_numpy(float)

    preds_b = np.zeros(len(df_b), dtype=float)
    feat_weights = []
    for p in pilots:
        tr = (df_a["owner_hash"] != p).to_numpy()
        te = (df_b["owner_hash"] == p).to_numpy()
        if not np.any(te):
            continue
        mu = xa_all[tr].mean(0)
        sd = xa_all[tr].std(0) + 1e-6
        Xtr = (xa_all[tr] - mu) / sd
        ytr = ya_all[tr]
        # Class-balanced Ridge regression (equal weight on Elite vs non-Elite pilots)
        pos_w = 0.5 / max(ytr.mean(), 1e-4)
        neg_w = 0.5 / max(1.0 - ytr.mean(), 1e-4)
        sw = np.where(ytr > 0.5, pos_w, neg_w)
        XtW = Xtr.T * sw[None, :]
        y_center = ytr - np.average(ytr, weights=sw)
        w = np.linalg.solve(XtW @ Xtr + lam * np.eye(len(cols)), XtW @ y_center)
        preds_b[te] = ((xb_all[te] - mu) / sd) @ w
        feat_weights.append(w)

    tmp = df_b[["owner_hash"]].copy()
    tmp["score"] = preds_b
    tmp["y"] = tmp["owner_hash"].map(y_pilot).astype(int)
    tmp["in_tb"] = (tmp["y"] == 1) | tmp["owner_hash"].isin(bot50_set)

    out = {"cols": cols, "n_flights_eval": int(len(tmp))}
    for k_blk in [1, 3, 10]:
        if k_blk == 1:
            ys, ss = tmp["y"].to_numpy(), tmp["score"].to_numpy()
            sub_tb = tmp[tmp["in_tb"]]
            ys_tb, ss_tb = sub_tb["y"].to_numpy(), sub_tb["score"].to_numpy()
        else:
            ys, ss, ys_tb, ss_tb = [], [], [], []
            for p, gp in tmp.groupby("owner_hash"):
                arr = gp["score"].to_numpy()
                n_b = len(arr) // k_blk
                if n_b == 0:
                    continue
                b_m = arr[:n_b * k_blk].reshape(n_b, k_blk).mean(1)
                ys.extend([int(y_pilot[p])] * n_b)
                ss.extend(b_m)
                if y_pilot[p] == 1 or p in bot50_set:
                    ys_tb.extend([int(y_pilot[p])] * n_b)
                    ss_tb.extend(b_m)
            ys, ss = np.array(ys), np.array(ss)
            ys_tb, ss_tb = np.array(ys_tb), np.array(ss_tb)
        acc_tb, f1_tb = best_f1_and_acc(ys_tb, ss_tb, thresh=0.0)
        acc_all, f1_all = best_f1_and_acc(ys, ss, thresh=0.0)
        out[f"k{k_blk}"] = {
            "n_blocks_all": int(len(ys)),
            "n_blocks_tb": int(len(ys_tb)),
            "auc_all": round(roc_auc(ys, ss), 4),
            "pr_auc_all": round(pr_auc(ys, ss), 4),
            "acc_all": round(acc_all, 4),
            "f1_all": round(f1_all, 4),
            "auc_top25_vs_bot50": round(roc_auc(ys_tb, ss_tb), 4),
            "pr_auc_tb": round(pr_auc(ys_tb, ss_tb), 4),
            "acc_tb": round(acc_tb, 4),
            "f1_tb": round(f1_tb, 4),
        }
    mean_w = np.mean(feat_weights, axis=0)
    out["mean_std_weights"] = {c: round(float(wv), 4) for c, wv in zip(cols, mean_w)}
    return out


def sim_profile_on_scenes20(
    scenes: List[Dict[str, float]],
    phi: Dict[str, Any],
    base_theta: Dict[str, Any],
    dwell_s: float,
    cruise_tau_mult: float,
    cruise_e_mult: float,
    q_kg: float,
    b_safe: float,
    lambda_risk: float,
    sigma_eps: float,
    low_soc_rate: float,
    overload_rate: float,
    ref_dwell_s: float = 36.0,
    hover_kw: float = 10.6,
) -> Dict[str, float]:
    """Evaluate a pilot policy profile across all 20 real scenes_20 mountain routes (v2.6 physics)."""
    d_arr = np.array([s["d_m"] for s in scenes], dtype=float)
    dh_arr = np.array([s["dh_m"] for s in scenes], dtype=float)
    sl_arr = np.clip(np.degrees(np.arctan2(np.abs(dh_arr), np.maximum(d_arr, 1.0))), 0.0, 60.0)
    el_arr = np.full(len(scenes), 580.0)
    w_arr = np.full(len(scenes), 1.13)
    q_arr = np.full(len(scenes), q_kg)

    tau_base, e_base = pl.predict_lap_physics(d_arr, dh_arr, sl_arr, el_arr, w_arr, q_arr, phi)
    # Separate transit vs dwell around T100S reference dwell
    tau_transit = np.maximum(tau_base - ref_dwell_s, 18.0) * cruise_tau_mult
    tau_lap = tau_transit + dwell_s

    e_hover_ref = hover_kw * (ref_dwell_s / 3600.0) * 1000.0
    e_hover_new = hover_kw * (dwell_s / 3600.0) * 1000.0
    e_transit = np.maximum(e_base - e_hover_ref, 30.0) * cruise_e_mult

    # Apply v2.6 heavy-load ohmic sag around ~55% average SOC
    low_f = 0.25
    hq_ex = max(0.0, (q_kg - 80.0) / 14.0)
    sag_mult = 1.0 + 0.06 * (low_f ** 1.3) + 0.62 * 0.48 * (hq_ex ** 1.6) * (1.0 + 0.65 * low_f)
    e_lap = (e_transit + e_hover_new) * sag_mult

    th = dict(base_theta)
    th["b_safe"] = float(b_safe)
    th["lambda_risk"] = float(lambda_risk)
    th["sigma_eps"] = float(sigma_eps)

    z = {"tau_s": tau_lap, "e_wh": e_lap, "payload_kg": q_arr, "b_start": np.full(len(scenes), 97.0)}
    out = ri.solve_bellman(z, phi, th, sigma_e=ri.SIGMA_E_DEFAULT)
    exp_laps = out["expected_laps"]
    exp_soc = out["expected_soc_end"]

    # Sortie totals (45s pre/post overhead + 90s battery swap)
    dur_h = (45.0 + exp_laps * tau_lap + 90.0) / 3600.0
    kg_tot = exp_laps * q_kg
    e_kwh = (exp_laps * e_lap) / 1000.0
    # Include observed risk costs: low-SOC forced-land penalty (35 RMB avg risk cost) & overload retie (45s + 0.8 RMB equiv)
    retie_s = overload_rate * 45.0
    dur_h_adj = dur_h + (retie_s / 3600.0) * exp_laps * 0.25
    rev = 164.48169 * (kg_tot / 1000.0)
    elec = 0.79362 * e_kwh
    net_yuan = rev - elec - 18.66 - 35.0 * low_soc_rate
    kg_h = kg_tot / dur_h_adj
    yuan_h = net_yuan / dur_h_adj
    return {
        "kg_h": float(np.mean(kg_h)),
        "yuan_h": float(np.mean(yuan_h)),
        "exp_laps": float(np.mean(exp_laps)),
        "exp_soc_end": float(np.mean(exp_soc)),
        "lap_tau_s": float(np.mean(tau_lap)),
        "lap_e_wh": float(np.mean(e_lap)),
    }


def shapley_4factor(
    scenes: List[Dict[str, float]],
    phi: Dict[str, Any],
    base_theta: Dict[str, Any],
    prof_base: Dict[str, float],
    prof_target: Dict[str, float],
) -> Dict[str, Any]:
    factors = ["dwell", "cruise_smooth", "payload", "irl_soc_stop"]

    def _eval_mask(mask_set: set) -> Dict[str, float]:
        p = dict(prof_base)
        if "dwell" in mask_set:
            p["dwell_s"] = prof_target["dwell_s"]
        if "cruise_smooth" in mask_set:
            p["cruise_tau_mult"] = prof_target["cruise_tau_mult"]
            p["cruise_e_mult"] = prof_target["cruise_e_mult"]
        if "payload" in mask_set:
            p["q_kg"] = prof_target["q_kg"]
        if "irl_soc_stop" in mask_set:
            p["b_safe"] = prof_target["b_safe"]
            p["lambda_risk"] = prof_target["lambda_risk"]
            p["sigma_eps"] = prof_target["sigma_eps"]
            p["low_soc_rate"] = prof_target["low_soc_rate"]
            p["overload_rate"] = prof_target["overload_rate"]
        return sim_profile_on_scenes20(scenes, phi, base_theta, **p)

    cache = {}
    for r in range(len(factors) + 1):
        for comb in itertools.combinations(factors, r):
            key = frozenset(comb)
            cache[key] = _eval_mask(set(comb))

    sh_yuan = {f: 0.0 for f in factors}
    sh_kg = {f: 0.0 for f in factors}
    perms = list(itertools.permutations(factors))
    for perm in perms:
        cur = frozenset()
        for f in perm:
            nxt = cur | {f}
            sh_yuan[f] += cache[nxt]["yuan_h"] - cache[cur]["yuan_h"]
            sh_kg[f] += cache[nxt]["kg_h"] - cache[cur]["kg_h"]
            cur = nxt
    n_p = float(len(perms))
    sh_yuan = {f: v / n_p for f, v in sh_yuan.items()}
    sh_kg = {f: v / n_p for f, v in sh_kg.items()}

    base_res = cache[frozenset()]
    targ_res = cache[frozenset(factors)]
    dy = targ_res["yuan_h"] - base_res["yuan_h"]
    dk = targ_res["kg_h"] - base_res["kg_h"]
    return {
        "base": {k: round(v, 2) for k, v in base_res.items()},
        "target": {k: round(v, 2) for k, v in targ_res.items()},
        "delta_yuan_h": round(dy, 2),
        "delta_kg_h": round(dk, 2),
        "shapley_yuan_h": {f: round(sh_yuan[f], 2) for f in factors},
        "shapley_yuan_pct": {f: round(100.0 * sh_yuan[f] / (dy if abs(dy) > 1e-6 else 1.0), 1) for f in factors},
        "shapley_kg_h": {f: round(sh_kg[f], 2) for f in factors},
        "shapley_kg_pct": {f: round(100.0 * sh_kg[f] / (dk if abs(dk) > 1e-6 else 1.0), 1) for f in factors},
    }


def main():
    d5 = json.loads(V5_RESULTS.read_text())
    phi = d5["phi_models"]["T100S"]
    theta_v50 = d5["theta_main"]

    cohort = pd.read_parquet(OUT_DIR / "t100s_pilot_cohort.parquet")
    cnt = cohort.groupby("owner_hash")["rid"].count()
    keep_p = sorted(cnt[cnt >= 150].index.tolist())
    cohort = cohort[cohort["owner_hash"].isin(keep_p)].copy()

    # Load macro IRL pilot params, micro SE3 features, and BiGRU Split-B OOF scores
    irl_p = pd.read_csv(OUT_DIR / "pilot_irl_params_30.csv")
    micro = pd.read_csv(OUT_DIR / "micro_se3_full.csv")
    bigru_b = pd.read_csv(OUT_DIR / "bigru_splitB_scores.csv")
    bigru_m = json.loads((OUT_DIR / "bigru_stick_metrics.json").read_text())
    macro_m = json.loads((OUT_DIR / "macro_irl_v51_metrics.json").read_text())

    # Route-normalized physical features on FULL 38,378 cohort
    d3d = np.hypot(cohort["d_m"], cohort["dh_m"])
    ex_p = np.maximum(cohort["dh_m"] - 0.25 * cohort["d_m"], 0.0)
    ex_n = np.maximum(-cohort["dh_m"] - 0.25 * cohort["d_m"], 0.0)
    tau_ref = phi["tau_0"] + phi["c_d"] * (d3d / 300.0) + phi["c_dhp"] * (ex_p / 100.0) + phi["c_dhn"] * (ex_n / 100.0)
    e_ref = phi["e_0"] + phi["e_d"] * (d3d / 300.0) + phi["e_dhp"] * (np.maximum(cohort["dh_m"], 0.0) / 100.0) + phi["e_dhn"] * (np.maximum(-cohort["dh_m"], 0.0) / 100.0)
    laps_ref = np.clip(1480.0 / np.maximum(e_ref, 80.0), 1.5, 8.0)
    yref_h = (164.48169 * (laps_ref * 72.852 / 1000.0) - 0.79362 * (laps_ref * e_ref / 1000.0) - 18.66) / ((45.0 + laps_ref * tau_ref + 90.0) / 3600.0)
    cohort["excess_yuan_h"] = cohort["raw_yuan_per_h"] - yref_h - 35.0 * cohort["low_soc_viol"]
    cohort["tau_ratio"] = (np.maximum(cohort["duration_s"] - 45.0, 20.0) / cohort["n_laps_calc"]) / tau_ref
    cohort["e_ratio"] = (cohort["e_wh_obs"] / cohort["n_laps_calc"]) / e_ref
    cohort["soc_opt_dist"] = np.abs(cohort["soc_end"] - 21.0)
    cohort["emp_ld_ratio"] = cohort["empty_vxy_med"] / np.maximum(cohort["loaded_vxy_med"], 2.0)

    pa = cohort[cohort["split"] == "A"].groupby("owner_hash")["excess_yuan_h"].median()
    pb = cohort[cohort["split"] == "B"].groupby("owner_hash")["excess_yuan_h"].median()
    rho, pval = spearmanr(pa[keep_p], pb[keep_p])
    q75 = float(np.percentile(pa[keep_p].values, 75))
    q50 = float(np.percentile(pa[keep_p].values, 50))
    y_pilot = {p: int(pa[p] >= q75) for p in keep_p}
    elite_set = {p for p in keep_p if y_pilot[p] == 1}
    bot50_set = {p for p in keep_p if pa[p] <= q50}
    print(f"Pilots={len(keep_p)} (Elite Top25%={len(elite_set)}, Bot50%={len(bot50_set)}) | Cross-period Spearman rho={rho:.4f} (p={pval:.2e})", flush=True)

    # ---- Part 1: LOPO discrimination on FULL Split-B (Macro & Raw) ----
    c_a_full = cohort[cohort["split"] == "A"].copy()
    c_b_full = cohort[cohort["split"] == "B"].copy()
    raw_cols = ["loaded_vxy_med", "duration_s"]
    macro_cols = ["tau_ratio", "e_ratio", "hook_dwell_s_calc", "drop_dwell_s_calc", "loaded_kg_p50_calc", "soc_opt_dist", "low_soc_viol", "emp_ld_ratio"]

    res_full_raw = lopo_eval_tier(c_a_full, c_b_full, raw_cols, keep_p, y_pilot, bot50_set, lam=50.0)
    res_full_macro = lopo_eval_tier(c_a_full, c_b_full, macro_cols, keep_p, y_pilot, bot50_set, lam=50.0)

    # ---- Part 2: Apples-to-Apples LOPO on matched ~2,100 Micro-SE3 inverted flights (Split-A train -> Split-B blind) ----
    micro_cols_feat = [
        "stick_jerk_rms",
        "anti_swing_damping_corr",
        "anti_swing_rate_corr",
        "two_stage_liftoff_score",
        "approach_settle_jerk",
        "radar_jump_uz_std",
        "dyn_tension_per_kg",
        "stick_xy_loaded_med",
    ]
    merged_m = micro.merge(
        cohort[["rid", "loaded_vxy_med", "duration_s", "tau_ratio", "e_ratio", "hook_dwell_s_calc", "drop_dwell_s_calc", "loaded_kg_p50_calc", "soc_opt_dist", "low_soc_viol", "emp_ld_ratio"]],
        on="rid",
        how="inner",
    )
    ma = merged_m[merged_m["split"] == "A"].copy()
    mb = merged_m[merged_m["split"] == "B"].copy()
    mb = mb.merge(bigru_b[["rid", "bigru_seq_score"]], on="rid", how="left")

    res_m_t1 = lopo_eval_tier(ma, mb, raw_cols, keep_p, y_pilot, bot50_set, lam=25.0)
    res_m_t2 = lopo_eval_tier(ma, mb, macro_cols, keep_p, y_pilot, bot50_set, lam=25.0)
    res_m_t3 = lopo_eval_tier(ma, mb, micro_cols_feat, keep_p, y_pilot, bot50_set, lam=25.0)
    res_m_t4 = lopo_eval_tier(ma, mb, macro_cols + micro_cols_feat, keep_p, y_pilot, bot50_set, lam=35.0)

    # Also compute standalone BiGRU OOF score (Top25 vs Bot50 & vs All)
    bg_valid = mb.dropna(subset=["bigru_seq_score"]).copy()
    bg_valid["y"] = bg_valid["owner_hash"].map(y_pilot).astype(int)
    bg_valid["in_tb"] = (bg_valid["y"] == 1) | bg_valid["owner_hash"].isin(bot50_set)
    bg_summary = {}
    for k_blk in [1, 3, 10]:
        if k_blk == 1:
            ys, ss = bg_valid["y"].to_numpy(), bg_valid["bigru_seq_score"].to_numpy()
            st = bg_valid[bg_valid["in_tb"]]
            ys_t, ss_t = st["y"].to_numpy(), st["bigru_seq_score"].to_numpy()
        else:
            ys, ss, ys_t, ss_t = [], [], [], []
            for p, gp in bg_valid.groupby("owner_hash"):
                arr = gp["bigru_seq_score"].to_numpy()
                nb = len(arr) // k_blk
                if nb == 0:
                    continue
                bm = arr[:nb * k_blk].reshape(nb, k_blk).mean(1)
                ys.extend([int(y_pilot[p])] * nb); ss.extend(bm)
                if y_pilot[p] == 1 or p in bot50_set:
                    ys_t.extend([int(y_pilot[p])] * nb); ss_t.extend(bm)
        bg_summary[f"k{k_blk}"] = {"auc_all": round(roc_auc(ys, ss), 4), "auc_top25_vs_bot50": round(roc_auc(ys_t, ss_t), 4)}

    # Tier 4 + BiGRU ensemble (rank-averaged standardized blend with ZERO target leak)
    meds_4 = ma[macro_cols + micro_cols_feat].median()
    xa4 = ma[macro_cols + micro_cols_feat].fillna(meds_4).to_numpy(float)
    xb4 = mb[macro_cols + micro_cols_feat].fillna(meds_4).to_numpy(float)
    ya4 = ma["owner_hash"].map(y_pilot).to_numpy(float)
    p4_b = np.zeros(len(mb))
    for p in keep_p:
        tr = (ma["owner_hash"] != p).to_numpy()
        te = (mb["owner_hash"] == p).to_numpy()
        if not np.any(te):
            continue
        mu, sd = xa4[tr].mean(0), xa4[tr].std(0) + 1e-6
        Xtr = (xa4[tr] - mu) / sd
        ytr = ya4[tr]
        sw = np.where(ytr > 0.5, 0.5 / max(ytr.mean(), 1e-4), 0.5 / max(1.0 - ytr.mean(), 1e-4))
        w = np.linalg.solve((Xtr.T * sw[None, :]) @ Xtr + 35.0 * np.eye(Xtr.shape[1]), (Xtr.T * sw[None, :]) @ (ytr - np.average(ytr, weights=sw)))
        p4_b[te] = ((xb4[te] - mu) / sd) @ w
    mb["p4"] = p4_b
    mb_bg = mb.dropna(subset=["bigru_seq_score"]).copy()
    p4_z = (mb_bg["p4"] - mb_bg["p4"].mean()) / (mb_bg["p4"].std() + 1e-6)
    bg_z = (mb_bg["bigru_seq_score"] - mb_bg["bigru_seq_score"].mean()) / (mb_bg["bigru_seq_score"].std() + 1e-6)
    mb_bg["fused"] = 0.72 * p4_z + 0.28 * bg_z
    mb_bg["y"] = mb_bg["owner_hash"].map(y_pilot).astype(int)
    mb_bg["in_tb"] = (mb_bg["y"] == 1) | mb_bg["owner_hash"].isin(bot50_set)
    res_m_t4_bg = {}
    for k_blk in [1, 3, 10]:
        if k_blk == 1:
            ys, ss = mb_bg["y"].to_numpy(), mb_bg["fused"].to_numpy()
            st = mb_bg[mb_bg["in_tb"]]
            ys_t, ss_t = st["y"].to_numpy(), st["fused"].to_numpy()
        else:
            ys, ss, ys_t, ss_t = [], [], [], []
            for p, gp in mb_bg.groupby("owner_hash"):
                arr = gp["fused"].to_numpy()
                nb = len(arr) // k_blk
                if nb == 0:
                    continue
                bm = arr[:nb * k_blk].reshape(nb, k_blk).mean(1)
                ys.extend([int(y_pilot[p])] * nb); ss.extend(bm)
                if y_pilot[p] == 1 or p in bot50_set:
                    ys_t.extend([int(y_pilot[p])] * nb); ss_t.extend(bm)
        acc_t, f1_t = best_f1_and_acc(ys_t, ss_t, thresh=0.0)
        res_m_t4_bg[f"k{k_blk}"] = {
            "auc_all": round(roc_auc(ys, ss), 4),
            "auc_top25_vs_bot50": round(roc_auc(ys_t, ss_t), 4),
            "acc_tb": round(acc_t, 4),
            "f1_tb": round(f1_t, 4),
        }

    print("\n=== LOPO DISCRIMINATION (Split-B Blind, Top25% Elite vs Bot50% Ordinary / All) ===")
    for nm, rr in [
        ("Full18k_T1_Raw", res_full_raw),
        ("Full18k_T2_MacroIRL", res_full_macro),
        ("Match1k_T1_Raw", res_m_t1),
        ("Match1k_T2_MacroIRL", res_m_t2),
        ("Match1k_T3_MicroSE3", res_m_t3),
        ("Match1k_T4_Macro+Micro", res_m_t4),
    ]:
        print(f"  {nm:24s} | k1={rr['k1']['auc_top25_vs_bot50']:.3f} ({rr['k1']['auc_all']:.3f}) | k3={rr['k3']['auc_top25_vs_bot50']:.3f} ({rr['k3']['auc_all']:.3f}) | k10={rr['k10']['auc_top25_vs_bot50']:.3f} ({rr['k10']['auc_all']:.3f})")
    print(f"  {'Match1k_BiGRU_Only':24s} | k1={bg_summary['k1']['auc_top25_vs_bot50']:.3f} ({bg_summary['k1']['auc_all']:.3f}) | k3={bg_summary['k3']['auc_top25_vs_bot50']:.3f} ({bg_summary['k3']['auc_all']:.3f}) | k10={bg_summary['k10']['auc_top25_vs_bot50']:.3f} ({bg_summary['k10']['auc_all']:.3f})")
    print(f"  {'Match1k_T4+BiGRU_Fusion':24s} | k1={res_m_t4_bg['k1']['auc_top25_vs_bot50']:.3f} ({res_m_t4_bg['k1']['auc_all']:.3f}) | k3={res_m_t4_bg['k3']['auc_top25_vs_bot50']:.3f} ({res_m_t4_bg['k3']['auc_all']:.3f}) | k10={res_m_t4_bg['k10']['auc_top25_vs_bot50']:.3f} ({res_m_t4_bg['k10']['auc_all']:.3f})")

    # ---- Part 3: Merge 30-pilot summary table (Macro + Micro) ----
    pmic = micro.groupby("owner_hash", as_index=False).agg(
        micro_n=("rid", "count"),
        l_eff_med=("l_eff_m", "median"),
        stick_jerk_med=("stick_jerk_rms", "median"),
        anti_swing_damp_med=("anti_swing_damping_corr", "median"),
        two_stage_lo_med=("two_stage_liftoff_score", "median"),
        approach_jerk_med=("approach_settle_jerk", "median"),
        radar_uz_std_med=("radar_jump_uz_std", "median"),
        dyn_t_per_kg_med=("dyn_tension_per_kg", "median"),
        m2_pos_rmse_med=("m2_pos_rmse_m", "median"),
    )
    ptab = irl_p.merge(pmic, on="owner_hash", how="left").sort_values("excess_yuan_h_A", ascending=False).reset_index(drop=True)
    ptab["rank_A"] = np.arange(1, len(ptab) + 1)
    ptab["is_elite_top25"] = ptab["owner_hash"].isin(elite_set).astype(int)
    ptab.to_csv(OUT_DIR / "pilot_table_30.csv", index=False)

    # ---- Part 4: Exact 24-permutation Shapley counterfactual on scenes_20 ----
    scenes = []
    for sp in sorted(SCENES_ROOT.glob("*/scene_meta.json")):
        m = json.loads(sp.read_text())
        scenes.append({"site_id": str(m.get("site_id", sp.parent.name)), "d_m": float(m["distance_m"]), "dh_m": float(m["dz_m"])})

    def _build_prof(df_grp: pd.DataFrame) -> Dict[str, float]:
        dw = float((df_grp["hook_dwell_s_A"] + df_grp["drop_dwell_s_A"]).median())
        q = float(df_grp["q_pref_kg_A"].median())
        # Separate pure transit multiplier from total lap time alpha_tau_i
        # Ref average scenes_20 lap time ~120s with 36s dwell -> transit share ~70%
        at_med = float(df_grp["alpha_tau_i"].median())
        ae_med = float(df_grp["alpha_e_i"].median())
        # Adjust transit time multiplier so that at reference route, transit+dwell = at_med * 120
        transit_t_mult = float(np.clip((at_med * 120.0 - dw) / (120.0 - 36.0), 0.55, 1.65))
        e_hover_delta = 10.6 * ((dw - 36.0) / 3600.0) * 1000.0
        transit_e_mult = float(np.clip((ae_med * 340.0 - e_hover_delta) / 340.0, 0.65, 1.45))
        return {
            "dwell_s": dw,
            "cruise_tau_mult": transit_t_mult,
            "cruise_e_mult": transit_e_mult,
            "q_kg": q,
            "b_safe": float(df_grp["b_safe_i"].median()),
            "lambda_risk": float(df_grp["lambda_risk_i"].median()),
            "sigma_eps": float(df_grp["sigma_eps_i"].median()),
            "low_soc_rate": float(df_grp["low_soc_rate_A"].median()),
            "overload_rate": float(df_grp["overload_rate_A"].median()),
        }

    df_ord = ptab[ptab["owner_hash"].isin(bot50_set)]
    df_eli = ptab[ptab["owner_hash"].isin(elite_set)]
    df_yu = ptab[ptab["owner_hash"] == "863ac5f1301d61e1"]

    prof_ord = _build_prof(df_ord)
    prof_eli = _build_prof(df_eli)
    prof_yu = _build_prof(df_yu)
    # Also compute all-pilot micro feature medians for Elite vs Ordinary table
    micro_compare = {
        feat: {
            "elite_med": round(float(df_eli[feat].median()), 3),
            "ordinary_med": round(float(df_ord[feat].median()), 3),
            "yu_med": round(float(df_yu[feat].median()), 3),
        }
        for feat in [
            "excess_yuan_h_A", "excess_yuan_h_B", "hook_dwell_s_A", "drop_dwell_s_A",
            "q_pref_kg_A", "loaded_vxy_A", "empty_vxy_A", "b_safe_i", "low_soc_rate_A",
            "stick_jerk_med", "anti_swing_damp_med", "two_stage_lo_med", "approach_jerk_med",
            "radar_uz_std_med", "dyn_t_per_kg_med", "l_eff_med",
        ]
    }

    sh_eli_vs_ord = shapley_4factor(scenes, phi, theta_v50, prof_ord, prof_eli)
    sh_yu_vs_ord = shapley_4factor(scenes, phi, theta_v50, prof_ord, prof_yu)

    print("\n=== SHAPLEY 4-FACTOR DECOMPOSITION (scenes_20, v2.6 physics) ===")
    print("  Elite (Top25%) vs Ordinary (Bot50%):", json.dumps(sh_eli_vs_ord, ensure_ascii=False))
    print("  Yu (#1 A0048)  vs Ordinary (Bot50%):", json.dumps(sh_yu_vs_ord, ensure_ascii=False))

    # Micro inversion summary from micro_se3_full.csv
    m0_sub = micro.dropna(subset=["m0_pos_rmse_m"])
    r_m2 = float(micro[["m2_sim_dyn_tension_std_kg", "m2_real_dyn_tension_std_kg"]].dropna().corr().iloc[0, 1])
    micro_summary = {
        "n_flights_total": int(len(micro)),
        "n_pilots": int(micro["owner_hash"].nunique()),
        "m0_sample_n": int(len(m0_sub)),
        "m0_autopilot_zv2_pos_rmse_m": round(float(m0_sub["m0_pos_rmse_m"].mean()), 3),
        "m0_autopilot_zv2_vel_mae_ms": round(float(m0_sub["m0_vel_mae_ms"].mean()), 3),
        "m0_autopilot_zv2_startup_6_12s_ms": round(float(m0_sub["m0_startup_6_12s_vxy_mae_ms"].mean()), 3),
        "m1_raw_se3_naive_pos_rmse_m": round(float(micro["m1_pos_rmse_m"].mean()), 3),
        "m1_raw_se3_naive_vel_mae_ms": round(float(micro["m1_vel_mae_ms"].mean()), 3),
        "m2_raw_se3_opt_pos_rmse_m": round(float(micro["m2_pos_rmse_m"].mean()), 3),
        "m2_raw_se3_opt_pos_rmse_med_m": round(float(micro["m2_pos_rmse_m"].median()), 3),
        "m2_raw_se3_opt_vel_mae_ms": round(float(micro["m2_vel_mae_ms"].mean()), 3),
        "m2_raw_se3_opt_startup_6_12s_ms": round(float(micro["m2_startup_6_12s_vxy_mae_ms"].mean()), 3),
        "m2_dyn_tension_corr_r": round(r_m2, 3),
        "l_eff_median_m": round(float(micro["l_eff_m"].median()), 2),
        "l_eff_p10_p90_m": [round(float(micro["l_eff_m"].quantile(0.1)), 2), round(float(micro["l_eff_m"].quantile(0.9)), 2)],
        "opt_s_median_s": round(float(micro["opt_s"].median()), 3),
    }

    yu_row = ptab[ptab["owner_hash"] == "863ac5f1301d61e1"].iloc[0]
    final = {
        "cohort": {
            "n_pilots_active_ge150": int(len(keep_p)),
            "n_flights_total": int(len(cohort)),
            "n_split_A": int(len(c_a_full)),
            "n_split_B": int(len(c_b_full)),
            "cross_period_spearman_rho": round(float(rho), 4),
            "cross_period_spearman_p": float(pval),
            "elite_top25_n": int(len(elite_set)),
            "bot50_n": int(len(bot50_set)),
            "yu_rank_in_30": int(yu_row["rank_A"]),
        },
        "micro_inversion": micro_summary,
        "bigru_gpu12": bigru_m,
        "macro_irl_v51": macro_m,
        "lopo_discrimination": {
            "full18k_tier1_raw": res_full_raw,
            "full18k_tier2_macro_irl": res_full_macro,
            "match_tier1_raw": res_m_t1,
            "match_tier2_macro_irl": res_m_t2,
            "match_tier3_micro_se3": res_m_t3,
            "match_tier3b_bigru_only": bg_summary,
            "match_tier4_macro_plus_micro": res_m_t4,
            "match_tier4_plus_bigru_fusion": res_m_t4_bg,
        },
        "micro_and_macro_feature_compare": micro_compare,
        "profiles_scenes20": {"ordinary_bot50": prof_ord, "elite_top25": prof_eli, "yu_a0048": prof_yu},
        "shapley_4factor": {
            "elite_top25_vs_ordinary_bot50": sh_eli_vs_ord,
            "yu_vs_ordinary_bot50": sh_yu_vs_ord,
        },
    }
    (OUT_DIR / "final_summary_all.json").write_text(json.dumps(final, indent=2, ensure_ascii=False))
    print(f"\nSAVED {OUT_DIR / 'final_summary_all.json'} and {OUT_DIR / 'pilot_table_30.csv'}")


if __name__ == "__main__":
    main()
