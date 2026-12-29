#!/usr/bin/env python3
"""Step 3: Macro V5.1 Latent-Class (K=3) & Empirical-Bayes Individual Structural IRL
vs V5.0 Homogeneous Baseline on 30 T100S pilots (chronological Split-A -> Split-B).
Parallelized across 16 CPU workers on gpu016 (<60s runtime).
"""
from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, "/data/bamboo_mujoco_sim")
sys.path.insert(0, "/data/bamboo_mujoco_sim/v5_irl")
from v5_irl import physics_layer as pl
from v5_irl import rust_irl as ri

OUT_DIR = Path("/data/pilot_inversion_v26_gpu016/out")
V5_RESULTS = Path("/data/bamboo_mujoco_sim/v5_irl/v5_results.json")


def _build_base_df(df: pd.DataFrame, phi: Dict[str, Any]) -> pd.DataFrame:
    w = df.dropna(subset=["d_m", "dh_m", "loaded_kg_p50_calc", "duration_s", "soc_start", "soc_end", "e_wh_obs", "n_laps_calc"]).copy()
    w = w[(w["n_laps_calc"] >= 1) & (w["soc_start"] > w["soc_end"]) & w["loaded_kg_p50_calc"].between(15.0, 135.0)].copy()
    w["range_m"] = w["d_m"].clip(10.0, 2000.0)
    w["slope_far"] = w["slope_est_deg"].clip(0.0, 65.0)
    w["elev_base"] = 580.0
    w["wind_ms"] = 1.13
    w["platform_laps"] = w["n_laps_calc"].clip(1, ri.MAX_LAPS)
    w["payload_per_lap_kg"] = w["loaded_kg_p50_calc"].clip(15.0, 135.0)
    w["flight_s"] = w["duration_s"].clip(60.0, 1800.0)
    w["battery_has_measurement"] = True
    w["battery_start_pct"] = w["soc_start"].clip(10.0, 100.0)
    w["battery_end_pct"] = w["soc_end"].clip(0.0, 99.0)
    w["model"] = "T100S"

    tau_p, e_p = pl.predict_lap_physics(
        w["range_m"].to_numpy(float),
        w["dh_m"].to_numpy(float),
        w["slope_far"].to_numpy(float),
        w["elev_base"].to_numpy(float),
        w["wind_ms"].to_numpy(float),
        w["payload_per_lap_kg"].to_numpy(float),
        phi,
    )
    q_arr = w["payload_per_lap_kg"].to_numpy(float)
    b0 = w["battery_start_pct"].to_numpy(float)
    b1 = w["battery_end_pct"].to_numpy(float)
    soc_mid = np.maximum(15.0, 0.5 * (b0 + b1))
    low_f = np.maximum(0.0, (55.0 - soc_mid) / 40.0)
    hq_ex = np.maximum(0.0, (q_arr - 80.0) / 14.0)
    sag_mult = 1.0 + 0.06 * (low_f ** 1.3) + 0.62 * 0.48 * (hq_ex ** 1.6) * (1.0 + 0.65 * low_f)
    w["tau_base_s"] = np.maximum(tau_p, 20.0)
    w["e_base_wh"] = np.maximum(e_p * sag_mult, 20.0)
    w["tau_obs_s"] = np.maximum((w["flight_s"].to_numpy(float) - 45.0) / w["platform_laps"].to_numpy(float), 20.0)
    w["e_obs_wh"] = np.maximum(w["e_wh_obs"].to_numpy(float) / w["platform_laps"].to_numpy(float), 20.0)
    return w


def _fit_stopping_subset(
    df_sub: pd.DataFrame,
    phi: Dict[str, Any],
    prior_theta: Dict[str, Any],
    reg_strength: float = 0.0,
    max_n: int = 600,
) -> Dict[str, Any]:
    work = df_sub.copy()
    if len(work) > max_n:
        work = work.sample(n=max_n, random_state=42)
    tau_s = work["tau_s"].to_numpy(float)
    e_wh = work["e_wh"].to_numpy(float)
    q_kg = work["payload_per_lap_kg"].to_numpy(float)
    b_start = work["battery_start_pct"].to_numpy(float)
    L_obs = np.clip(work["platform_laps"].to_numpy(int), 1, ri.MAX_LAPS) - 1
    b_end = work["battery_end_pct"].to_numpy(float)
    ar = np.arange(len(work))

    cache = ri._build_transition_cache(e_wh, b_start, 2.1525, sigma_e=ri.SIGMA_E_DEFAULT, build_T_det=False)
    G_obs = np.exp(-0.5 * ((b_end[:, None] - ri.SOC_GRID[None, :]) / ri.SIGMA_OBS_SOC) ** 2) / (
        math.sqrt(2.0 * math.pi) * ri.SIGMA_OBS_SOC
    ) * 2.0

    rev_p = float(prior_theta["rev_param"])
    w_t = float(prior_theta["w_time"])
    c_e = float(prior_theta["c_elec"])
    s_r = float(prior_theta["s_risk"])
    p_b = float(prior_theta["b_safe"])
    p_l = float(prior_theta["lambda_risk"])
    p_s = float(prior_theta["sigma_eps"])
    p_h = float(prior_theta["h_pile"])

    def nll(x):
        th = {
            "regime": "piece_ton",
            "c_swap": 18.66,
            "c_bat_yuan": ri.C_BAT_YUAN,
            "beta": 0.95,
            "rev_param": rev_p,
            "w_time": w_t,
            "c_elec": c_e,
            "lambda_risk": float(x[1]),
            "b_safe": float(x[0]),
            "s_risk": s_r,
            "sigma_eps": float(x[2]),
            "h_pile": float(x[3]),
            "p_site_end": float(x[3]),
            "tau_swap_s": ri.TAU_SWAP_S,
        }
        out = ri._solve_bellman_core(tau_s, e_wh, q_kg, cache, th, "piece_ton", 18.66, tol=1e-5)
        stop_L = out["stop_dists"][ar, L_obs, :]
        p_j = np.clip(np.sum(stop_L * G_obs, axis=1), 1e-12, 1.0)
        ll = float(np.sum(np.log(p_j)))
        pen = reg_strength * (
            ((x[0] - p_b) / 5.0) ** 2
            + ((x[1] - p_l) / 1.5) ** 2
            + ((x[2] - p_s) / 2.0) ** 2
            + ((x[3] - p_h) / 0.02) ** 2
        )
        return -ll + pen

    res = minimize(
        nll,
        x0=np.array([p_b, p_l, p_s, p_h]),
        method="L-BFGS-B",
        bounds=[(12.0, 46.0), (0.2, 18.0), (0.8, 12.0), (0.0005, 0.15)],
        options={"maxiter": 25, "ftol": 1e-5},
    )
    x = res.x
    return {
        "regime": "piece_ton",
        "c_swap": 18.66,
        "c_bat_yuan": ri.C_BAT_YUAN,
        "beta": 0.95,
        "rev_param": rev_p,
        "w_time": w_t,
        "c_elec": c_e,
        "b_safe": float(x[0]),
        "lambda_risk": float(x[1]),
        "s_risk": s_r,
        "sigma_eps": float(x[2]),
        "h_pile": float(x[3]),
        "p_site_end": float(x[3]),
        "tau_swap_s": ri.TAU_SWAP_S,
        "n_fit": int(len(work)),
    }


def _eval_predictions(df_b: pd.DataFrame, out: Dict[str, Any]) -> Dict[str, Any]:
    L_obs = np.clip(df_b["platform_laps"].to_numpy(int), 1, ri.MAX_LAPS)
    b_end = df_b["battery_end_pct"].to_numpy(float)
    ar = np.arange(len(df_b))
    G_obs = np.exp(-0.5 * ((b_end[:, None] - ri.SOC_GRID[None, :]) / ri.SIGMA_OBS_SOC) ** 2) / (
        math.sqrt(2.0 * math.pi) * ri.SIGMA_OBS_SOC
    ) * 2.0
    p_joint = np.clip(np.sum(out["stop_dists"][ar, L_obs - 1, :] * G_obs, axis=1), 1e-12, 1.0)
    p_laps = np.clip(out["lap_pmf"][ar, L_obs - 1], 1e-12, 1.0)
    exp_laps = out["expected_laps"]
    exp_soc = out["expected_soc_end"]
    tau_s = df_b["tau_s"].to_numpy(float)
    e_wh = df_b["e_wh"].to_numpy(float)
    exp_dur = 45.0 + exp_laps * tau_s
    obs_dur = df_b["flight_s"].to_numpy(float)
    exp_e = exp_laps * e_wh
    obs_e = df_b["e_wh_obs"].to_numpy(float)
    m_low = (L_obs >= 1) & (L_obs <= 2)
    m_mid = (L_obs >= 3) & (L_obs <= 5)
    m_hi = (L_obs >= 6) & (L_obs <= 10)
    return {
        "n": int(len(df_b)),
        "ll_joint_mean": float(np.mean(np.log(p_joint))),
        "ll_joint_sum": float(np.sum(np.log(p_joint))),
        "ll_laps_sum": float(np.sum(np.log(p_laps))),
        "laps_mae": float(np.mean(np.abs(exp_laps - L_obs))),
        "soc_mae_pp": float(np.mean(np.abs(exp_soc - b_end))),
        "dur_mae_s": float(np.mean(np.abs(exp_dur - obs_dur))),
        "energy_mae_wh": float(np.mean(np.abs(exp_e - obs_e))),
        "bias_1_2_laps": float(np.mean(exp_laps[m_low] - L_obs[m_low])) if m_low.any() else float("nan"),
        "bias_3_5_laps": float(np.mean(exp_laps[m_mid] - L_obs[m_mid])) if m_mid.any() else float("nan"),
        "bias_6_10_laps": float(np.mean(exp_laps[m_hi] - L_obs[m_hi])) if m_hi.any() else float("nan"),
        "ll_per_flight": np.log(p_joint),
    }


def _fit_one_pilot(args):
    p, ga, gb, g_at, g_ae, n0, phi, theta_homo = args
    ni = len(ga)
    shr = ni / (ni + n0)
    at_raw = float(np.nanmedian(ga["tau_obs_s"] / ga["tau_base_s"]))
    ae_raw = float(np.nanmedian(ga["e_obs_wh"] / ga["e_base_wh"]))
    if not np.isfinite(at_raw):
        at_raw = g_at
    if not np.isfinite(ae_raw):
        ae_raw = g_ae
    at_i = shr * float(np.clip(at_raw, 0.55, 1.85)) + (1.0 - shr) * g_at
    ae_i = shr * float(np.clip(ae_raw, 0.55, 1.75)) + (1.0 - shr) * g_ae
    ga = ga.copy()
    gb = gb.copy()
    ga["tau_s"] = ga["tau_base_s"] * at_i
    ga["e_wh"] = ga["e_base_wh"] * ae_i
    gb["tau_s"] = gb["tau_base_s"] * at_i
    gb["e_wh"] = gb["e_base_wh"] * ae_i

    th_i = _fit_stopping_subset(ga, phi, theta_homo, reg_strength=1.5, max_n=600)
    out_bi = ri.solve_bellman(gb, phi, th_i, sigma_e=ri.SIGMA_E_DEFAULT)
    ev_bi = _eval_predictions(gb, out_bi)

    def _ex(df_x):
        d3d = np.hypot(df_x["d_m"], df_x["dh_m"])
        ex_p = np.maximum(df_x["dh_m"] - 0.25 * df_x["d_m"], 0.0)
        ex_n = np.maximum(-df_x["dh_m"] - 0.25 * df_x["d_m"], 0.0)
        tau_ref = phi["tau_0"] + phi["c_d"] * (d3d / 300.0) + phi["c_dhp"] * (ex_p / 100.0) + phi["c_dhn"] * (ex_n / 100.0)
        e_ref = phi["e_0"] + phi["e_d"] * (d3d / 300.0) + phi["e_dhp"] * (np.maximum(df_x["dh_m"], 0.0) / 100.0) + phi["e_dhn"] * (np.maximum(-df_x["dh_m"], 0.0) / 100.0)
        laps_ref = np.clip(1480.0 / np.maximum(e_ref, 80.0), 1.5, 8.0)
        yref_h = (164.48169 * (laps_ref * 72.852 / 1000.0) - 0.79362 * (laps_ref * e_ref / 1000.0) - 18.66) / ((45.0 + laps_ref * tau_ref + 90.0) / 3600.0)
        return float(np.median(df_x["raw_yuan_per_h"] - yref_h - 35.0 * df_x["low_soc_viol"]))

    gb_rec = gb[["rid", "owner_hash", "platform_laps", "battery_end_pct", "flight_s", "e_wh_obs", "tau_s", "e_wh"]].copy()
    gb_rec["exp_laps"] = out_bi["expected_laps"]
    gb_rec["exp_soc"] = out_bi["expected_soc_end"]
    gb_rec["ll_joint"] = ev_bi["ll_per_flight"]

    prow = {
        "owner_hash": p,
        "prov": str(ga["prov"].iloc[0]),
        "city": str(ga["city"].iloc[0]),
        "n_A": ni,
        "n_B": len(gb),
        "excess_yuan_h_A": round(_ex(ga), 2),
        "excess_yuan_h_B": round(_ex(gb), 2),
        "alpha_tau_i": round(at_i, 4),
        "alpha_e_i": round(ae_i, 4),
        "b_safe_i": round(th_i["b_safe"], 2),
        "lambda_risk_i": round(th_i["lambda_risk"], 3),
        "sigma_eps_i": round(th_i["sigma_eps"], 3),
        "h_pile_i": round(th_i["h_pile"], 5),
        "q_pref_kg_A": round(float(ga["loaded_kg_p50_calc"].median()), 2),
        "hook_dwell_s_A": round(float(ga["hook_dwell_s_calc"].median()), 2),
        "drop_dwell_s_A": round(float(ga["drop_dwell_s_calc"].median()), 2),
        "loaded_vxy_A": round(float(ga["loaded_vxy_med"].median()), 3),
        "empty_vxy_A": round(float(ga["empty_vxy_med"].median()), 3),
        "soc_end_med_A": round(float(ga["battery_end_pct"].median()), 2),
        "low_soc_rate_A": round(float(ga["low_soc_viol"].mean()), 4),
        "overload_rate_A": round(float(ga["overload_110_viol"].mean()), 4),
        "splitB_ind_ll_mean": round(ev_bi["ll_joint_mean"], 4),
        "splitB_ind_laps_mae": round(ev_bi["laps_mae"], 4),
        "splitB_ind_soc_mae": round(ev_bi["soc_mae_pp"], 3),
    }
    return prow, gb_rec


def main():
    t0 = time.time()
    d5 = json.loads(V5_RESULTS.read_text())
    phi = d5["phi_models"]["T100S"]
    theta_v50 = d5["theta_main"]

    cohort = pd.read_parquet(OUT_DIR / "t100s_pilot_cohort.parquet")
    cnt = cohort.groupby("owner_hash")["rid"].count()
    keep_p = sorted(cnt[cnt >= 150].index.tolist())
    cohort = cohort[cohort["owner_hash"].isin(keep_p)].copy()
    w = _build_base_df(cohort, phi)
    wa = w[w["split"] == "A"].copy().reset_index(drop=True)
    wb = w[w["split"] == "B"].copy().reset_index(drop=True)
    g_at = float(np.nanmedian(wa["tau_obs_s"] / wa["tau_base_s"]))
    g_ae = float(np.nanmedian(wa["e_obs_wh"] / wa["e_base_wh"]))
    print(f"Loaded {len(keep_p)} pilots: Split-A={len(wa)}, Split-B={len(wb)} | global alpha_tau={g_at:.3f}, alpha_e={g_ae:.3f}", flush=True)

    # 1. V5.0 Raw & Homogeneous Refit
    wa["tau_s"] = wa["tau_base_s"]; wb["tau_s"] = wb["tau_base_s"]
    wa["e_wh"] = wa["e_base_wh"]; wb["e_wh"] = wb["e_base_wh"]
    out_v50_raw = ri.solve_bellman(wb, phi, theta_v50, sigma_e=ri.SIGMA_E_DEFAULT)
    ev_v50_raw = _eval_predictions(wb, out_v50_raw)
    print(f"[V5.0_Raw]  Laps MAE={ev_v50_raw['laps_mae']:.3f} | SOC={ev_v50_raw['soc_mae_pp']:.2f}pp | Dur={ev_v50_raw['dur_mae_s']:.1f}s | E={ev_v50_raw['energy_mae_wh']:.1f}Wh | LL={ev_v50_raw['ll_joint_mean']:.3f} ({time.time()-t0:.1f}s)", flush=True)

    wa_h = wa.copy(); wb_h = wb.copy()
    wa_h["tau_s"] = wa_h["tau_base_s"] * g_at; wa_h["e_wh"] = wa_h["e_base_wh"] * g_ae
    wb_h["tau_s"] = wb_h["tau_base_s"] * g_at; wb_h["e_wh"] = wb_h["e_base_wh"] * g_ae
    theta_homo = _fit_stopping_subset(wa_h, phi, theta_v50, reg_strength=0.0, max_n=2500)
    out_v50 = ri.solve_bellman(wb_h, phi, theta_homo, sigma_e=ri.SIGMA_E_DEFAULT)
    ev_v50 = _eval_predictions(wb_h, out_v50)
    print(f"[V5.0_Homo] Laps MAE={ev_v50['laps_mae']:.3f} | SOC={ev_v50['soc_mae_pp']:.2f}pp | Dur={ev_v50['dur_mae_s']:.1f}s | E={ev_v50['energy_mae_wh']:.1f}Wh | LL={ev_v50['ll_joint_mean']:.3f} | b_safe={theta_homo['b_safe']:.2f}% ({time.time()-t0:.1f}s)", flush=True)

    # 2. V5.1 Individual Empirical-Bayes IRL (16 workers parallel across 30 pilots!)
    tasks = [
        (p, wa[wa["owner_hash"] == p].copy(), wb[wb["owner_hash"] == p].copy(), g_at, g_ae, 25.0, phi, theta_homo)
        for p in keep_p
    ]
    pilot_rows, ind_parts = [], []
    with ProcessPoolExecutor(max_workers=16) as ex:
        for prow, gb_rec in ex.map(_fit_one_pilot, tasks):
            pilot_rows.append(prow)
            ind_parts.append(gb_rec)

    df_ind_b = pd.concat(ind_parts, ignore_index=True)
    L_obs = df_ind_b["platform_laps"].to_numpy(int)
    b_end = df_ind_b["battery_end_pct"].to_numpy(float)
    exp_l = df_ind_b["exp_laps"].to_numpy(float)
    exp_s = df_ind_b["exp_soc"].to_numpy(float)
    m_low = (L_obs >= 1) & (L_obs <= 2)
    m_mid = (L_obs >= 3) & (L_obs <= 5)
    m_hi = (L_obs >= 6) & (L_obs <= 10)
    ev_ind = {
        "n": int(len(df_ind_b)),
        "ll_joint_mean": float(df_ind_b["ll_joint"].mean()),
        "ll_joint_sum": float(df_ind_b["ll_joint"].sum()),
        "laps_mae": float(np.mean(np.abs(exp_l - L_obs))),
        "soc_mae_pp": float(np.mean(np.abs(exp_s - b_end))),
        "dur_mae_s": float(np.mean(np.abs(45.0 + exp_l * df_ind_b["tau_s"].to_numpy(float) - df_ind_b["flight_s"].to_numpy(float)))),
        "energy_mae_wh": float(np.mean(np.abs(exp_l * df_ind_b["e_wh"].to_numpy(float) - df_ind_b["e_wh_obs"].to_numpy(float)))),
        "bias_1_2_laps": float(np.mean(exp_l[m_low] - L_obs[m_low])),
        "bias_3_5_laps": float(np.mean(exp_l[m_mid] - L_obs[m_mid])),
        "bias_6_10_laps": float(np.mean(exp_l[m_hi] - L_obs[m_hi])),
    }
    print(f"[V5.1_Ind]  Laps MAE={ev_ind['laps_mae']:.3f} | SOC={ev_ind['soc_mae_pp']:.2f}pp | Dur={ev_ind['dur_mae_s']:.1f}s | E={ev_ind['energy_mae_wh']:.1f}Wh | LL={ev_ind['ll_joint_mean']:.3f} ({time.time()-t0:.1f}s)", flush=True)

    # 3. V5.1 Latent-3 Class IRL (Bayesian posterior from ONLY first 3 Split-B flights!)
    pdf = pd.DataFrame(pilot_rows).sort_values("excess_yuan_h_A", ascending=False).reset_index(drop=True)
    q75_ex = float(np.percentile(pdf["excess_yuan_h_A"], 75))
    q25_ex = float(np.percentile(pdf["excess_yuan_h_A"], 25))
    pdf["skill_tier_A"] = np.where(pdf["excess_yuan_h_A"] >= q75_ex, "Elite", np.where(pdf["excess_yuan_h_A"] >= q25_ex, "Skilled", "Ordinary"))

    class_models = {}
    for cls_name in ["Elite", "Skilled", "Ordinary"]:
        cpilots = set(pdf.loc[pdf["skill_tier_A"] == cls_name, "owner_hash"])
        ga_c = wa[wa["owner_hash"].isin(cpilots)].copy()
        at_c = float(np.nanmedian(ga_c["tau_obs_s"] / ga_c["tau_base_s"]))
        ae_c = float(np.nanmedian(ga_c["e_obs_wh"] / ga_c["e_base_wh"]))
        ga_c["tau_s"] = ga_c["tau_base_s"] * at_c
        ga_c["e_wh"] = ga_c["e_base_wh"] * ae_c
        th_c = _fit_stopping_subset(ga_c, phi, theta_homo, reg_strength=0.5, max_n=1200)
        class_models[cls_name] = {"alpha_tau": at_c, "alpha_e": ae_c, "theta": th_c, "n_pilots": len(cpilots)}

    lat_parts = []
    cls_names = ["Elite", "Skilled", "Ordinary"]
    correct_first3 = 0
    for r in pdf.itertuples():
        p = r.owner_hash
        gb = wb[wb["owner_hash"] == p].sort_values("start_ts_ms").reset_index(drop=True)
        gb_init3 = gb.head(3)
        log_post = np.zeros(3)
        for ci, cn in enumerate(cls_names):
            cm = class_models[cn]
            g3 = gb_init3.copy()
            g3["tau_s"] = g3["tau_base_s"] * cm["alpha_tau"]
            g3["e_wh"] = g3["e_base_wh"] * cm["alpha_e"]
            o3 = ri.solve_bellman(g3, phi, cm["theta"], sigma_e=ri.SIGMA_E_DEFAULT)
            e3 = _eval_predictions(g3, o3)
            t_err = (g3["tau_obs_s"].to_numpy(float) - g3["tau_s"].to_numpy(float)) / (0.22 * g3["tau_s"].to_numpy(float))
            e_err = (g3["e_obs_wh"].to_numpy(float) - g3["e_wh"].to_numpy(float)) / (0.22 * g3["e_wh"].to_numpy(float))
            log_post[ci] = e3["ll_joint_sum"] - 0.5 * float(np.sum(t_err ** 2 + e_err ** 2))
        log_post -= np.max(log_post)
        post = np.exp(log_post) / np.sum(np.exp(log_post))
        pred_cls = cls_names[int(np.argmax(post))]
        if pred_cls == r.skill_tier_A:
            correct_first3 += 1
        gb_eval = gb.iloc[3:].copy() if len(gb) > 10 else gb.copy()
        exp_l_w = np.zeros(len(gb_eval)); exp_s_w = np.zeros(len(gb_eval))
        tau_w = np.zeros(len(gb_eval)); e_w = np.zeros(len(gb_eval)); p_j_w = np.zeros(len(gb_eval))
        L_e = np.clip(gb_eval["platform_laps"].to_numpy(int), 1, ri.MAX_LAPS)
        b_e = gb_eval["battery_end_pct"].to_numpy(float)
        ar_e = np.arange(len(gb_eval))
        G_e = np.exp(-0.5 * ((b_e[:, None] - ri.SOC_GRID[None, :]) / ri.SIGMA_OBS_SOC) ** 2) / (math.sqrt(2.0 * math.pi) * ri.SIGMA_OBS_SOC) * 2.0
        for ci, cn in enumerate(cls_names):
            cm = class_models[cn]
            gc = gb_eval.copy()
            gc["tau_s"] = gc["tau_base_s"] * cm["alpha_tau"]
            gc["e_wh"] = gc["e_base_wh"] * cm["alpha_e"]
            oc = ri.solve_bellman(gc, phi, cm["theta"], sigma_e=ri.SIGMA_E_DEFAULT)
            exp_l_w += post[ci] * oc["expected_laps"]
            exp_s_w += post[ci] * oc["expected_soc_end"]
            tau_w += post[ci] * gc["tau_s"].to_numpy(float)
            e_w += post[ci] * gc["e_wh"].to_numpy(float)
            p_j_w += post[ci] * np.clip(np.sum(oc["stop_dists"][ar_e, L_e - 1, :] * G_e, axis=1), 1e-12, 1.0)
        lat_parts.append(pd.DataFrame({
            "rid": gb_eval["rid"], "owner_hash": p, "platform_laps": L_e, "battery_end_pct": b_e,
            "flight_s": gb_eval["flight_s"].to_numpy(float), "e_wh_obs": gb_eval["e_wh_obs"].to_numpy(float),
            "exp_laps": exp_l_w, "exp_soc": exp_s_w, "tau_s": tau_w, "e_wh": e_w,
            "ll_joint": np.log(np.clip(p_j_w, 1e-12, 1.0)),
            "pred_cls_3flights": pred_cls, "post_elite": float(post[0]),
        }))

    df_lat_b = pd.concat(lat_parts, ignore_index=True)
    Ll = df_lat_b["platform_laps"].to_numpy(int)
    bl = df_lat_b["battery_end_pct"].to_numpy(float)
    el = df_lat_b["exp_laps"].to_numpy(float)
    es = df_lat_b["exp_soc"].to_numpy(float)
    ml_low = (Ll >= 1) & (Ll <= 2); ml_mid = (Ll >= 3) & (Ll <= 5); ml_hi = (Ll >= 6) & (Ll <= 10)
    ev_lat = {
        "n": int(len(df_lat_b)),
        "ll_joint_mean": float(df_lat_b["ll_joint"].mean()),
        "ll_joint_sum": float(df_lat_b["ll_joint"].sum()),
        "laps_mae": float(np.mean(np.abs(el - Ll))),
        "soc_mae_pp": float(np.mean(np.abs(es - bl))),
        "dur_mae_s": float(np.mean(np.abs(45.0 + el * df_lat_b["tau_s"].to_numpy(float) - df_lat_b["flight_s"].to_numpy(float)))),
        "energy_mae_wh": float(np.mean(np.abs(el * df_lat_b["e_wh"].to_numpy(float) - df_lat_b["e_wh_obs"].to_numpy(float)))),
        "bias_1_2_laps": float(np.mean(el[ml_low] - Ll[ml_low])),
        "bias_3_5_laps": float(np.mean(el[ml_mid] - Ll[ml_mid])),
        "bias_6_10_laps": float(np.mean(el[ml_hi] - Ll[ml_hi])),
        "cls_3flight_exact_acc": float(correct_first3 / len(pdf)),
    }
    print(f"[V5.1_Lat3] Laps MAE={ev_lat['laps_mae']:.3f} | SOC={ev_lat['soc_mae_pp']:.2f}pp | Dur={ev_lat['dur_mae_s']:.1f}s | E={ev_lat['energy_mae_wh']:.1f}Wh | LL={ev_lat['ll_joint_mean']:.3f} | 3-flt tier acc={ev_lat['cls_3flight_exact_acc']:.3f} ({time.time()-t0:.1f}s)", flush=True)

    def _clean(d):
        return {k: round(float(v), 5) if isinstance(v, (float, np.floating)) else v for k, v in d.items() if k != "ll_per_flight"}

    metrics = {
        "n_pilots": len(keep_p), "n_split_A": int(len(wa)), "n_split_B": int(len(wb)),
        "global_alpha_tau": round(g_at, 4), "global_alpha_e": round(g_ae, 4),
        "V5_0_Raw": _clean(ev_v50_raw),
        "V5_0_Homogeneous_Refit": _clean(ev_v50),
        "V5_1_Latent3_IRL": _clean(ev_lat),
        "V5_1_Individual_EB_IRL": _clean(ev_ind),
        "theta_homo": {k: round(float(v), 5) if isinstance(v, (int, float)) else v for k, v in theta_homo.items()},
        "class_models": {
            cn: {
                "n_pilots": cm["n_pilots"],
                "alpha_tau": round(cm["alpha_tau"], 4),
                "alpha_e": round(cm["alpha_e"], 4),
                "b_safe": round(cm["theta"]["b_safe"], 2),
                "lambda_risk": round(cm["theta"]["lambda_risk"], 3),
                "sigma_eps": round(cm["theta"]["sigma_eps"], 3),
            }
            for cn, cm in class_models.items()
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "macro_irl_v51_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    pdf.to_csv(OUT_DIR / "pilot_irl_params_30.csv", index=False)
    print(f"DONE macro IRL in {time.time()-t0:.1f}s -> pilot_irl_params_30.csv & macro_irl_v51_metrics.json", flush=True)


if __name__ == "__main__":
    main()
