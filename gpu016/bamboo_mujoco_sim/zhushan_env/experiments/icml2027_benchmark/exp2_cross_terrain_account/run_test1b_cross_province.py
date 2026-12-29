"""ICML Test 1B: Cross-Province OOD (Train ONLY on Sichuan -> Zero-Shot Fujian, Jiangxi, Yunnan)."""
from __future__ import annotations

import json
import sqlite3
import sys
import time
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

LAPS_10HZ_PATH = EXP_DIR / "lift_laps_10hz.parquet"
FLIGHTS_10HZ_PATH = EXP_DIR / "lift_flights_10hz.parquet"
INDEX_PATH = Path("/data/zh_dji_pool/parquet_10hz/flights_index.parquet")
DB_PATH = Path("/data/zh_dji_pool/progress_pool.db")


def _qstats(s: pd.Series) -> Dict[str, float]:
    a = s.dropna().to_numpy(dtype=np.float64)
    if len(a) == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "p25": float("nan"), "p75": float("nan")}
    q25, q50, q75 = np.quantile(a, [0.25, 0.50, 0.75])
    return {
        "n": int(len(a)),
        "mean": round(float(np.mean(a)), 2),
        "median": round(float(q50), 2),
        "p25": round(float(q25), 2),
        "p75": round(float(q75), 2),
    }


def compute_domain_shift_10hz(df_laps: pd.DataFrame, df_fl: pd.DataFrame) -> Dict[str, Any]:
    idx = pd.read_parquet(INDEX_PATH)
    lift = idx[(idx["op_bucket"] == "lift") & (idx["gps_cross_qc_pass"] == True)].copy()
    con = sqlite3.connect(str(DB_PATH))
    pilots = pd.read_sql("SELECT owner, prov FROM pilots_pool", con)
    con.close()
    lift = lift.merge(pilots, on="owner", how="left")
    lift["prov"] = lift["prov"].fillna("未标注")

    out: Dict[str, Any] = {}
    for pr in ["四川", "福建", "江西", "云南"]:
        g_idx = lift[lift["prov"] == pr]
        g_fl = df_fl[df_fl["prov"] == pr]
        g_lp = df_laps[df_laps["prov"] == pr]
        af_counts = g_fl["drone_type"].value_counts().to_dict()
        af_shares = {k: round(v / max(len(g_fl), 1) * 100.0, 1) for k, v in af_counts.items()}
        out[pr] = {
            "n_flights_qc_index": int(len(g_idx)),
            "n_clean_flights": int(len(g_fl)),
            "n_clean_laps": int(len(g_lp)),
            "n_unique_owners": int(g_fl["owner"].nunique()),
            "airframe_counts": {str(k): int(v) for k, v in af_counts.items()},
            "airframe_shares_pct": af_shares,
            "d_m": _qstats(g_lp["d_m"]),
            "dh_m": _qstats(g_lp["dh_m"]),
            "load_kg": _qstats(g_lp["load_kg"]),
            "hook_dwell_s": _qstats(g_lp["hook_dwell_s"]),
            "drop_dwell_s": _qstats(g_lp["drop_dwell_s"]),
            "tau_s": _qstats(g_lp["tau_s"]),
            "soc_drop_pp": _qstats(g_lp["soc_drop_pp"]),
            "n_laps": _qstats(g_fl["n_laps"]),
            "soc_end": _qstats(g_fl["soc_end"]),
            "prod_t_h": _qstats(g_fl["prod_t_h"]),
        }
    return out


def make_lap_X_10hz(df: pd.DataFrame) -> np.ndarray:
    m = df["drone_type"].astype(str).to_numpy()
    return np.column_stack([
        df["d_m"].to_numpy(dtype=np.float64),
        df["dh_m"].to_numpy(dtype=np.float64),
        df["load_kg"].to_numpy(dtype=np.float64),
        df["soc_before"].to_numpy(dtype=np.float64),
        (m == "T100").astype(np.float64),
        (m == "T70").astype(np.float64),
        (m == "T70P").astype(np.float64),
        (m == "DJI FlyCart 200").astype(np.float64),
    ])


def make_flight_X_10hz(df: pd.DataFrame) -> np.ndarray:
    m = df["drone_type"].astype(str).to_numpy()
    return np.column_stack([
        df["med_d_m"].to_numpy(dtype=np.float64),
        df["med_dh_m"].to_numpy(dtype=np.float64),
        df["med_load_kg"].to_numpy(dtype=np.float64),
        df["soc_start"].to_numpy(dtype=np.float64),
        (m == "T100").astype(np.float64),
        (m == "T70").astype(np.float64),
        (m == "T70P").astype(np.float64),
        (m == "DJI FlyCart 200").astype(np.float64),
    ])


def make_stop_X_10hz(df: pd.DataFrame) -> np.ndarray:
    m = df["drone_type"].astype(str).to_numpy()
    return np.column_stack([
        df["soc_after"].to_numpy(dtype=np.float64),
        df["lap_idx"].to_numpy(dtype=np.float64),
        df["d_m"].to_numpy(dtype=np.float64),
        df["dh_m"].to_numpy(dtype=np.float64),
        df["load_kg"].to_numpy(dtype=np.float64),
        (m == "T100").astype(np.float64),
        (m == "T70").astype(np.float64),
        (m == "T70P").astype(np.float64),
        (m == "DJI FlyCart 200").astype(np.float64),
    ])


def run_10hz_cross_province() -> Dict[str, Any]:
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
    # Pure ex-ante single-lap throughput (t/h, zero n_laps leakage!)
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

    domain_shift = compute_domain_shift_10hz(laps, fl)
    print(f"[Test 1B-10Hz] Loaded clean laps={len(laps)}, flights={len(fl)}")

    # Train STRICTLY on Sichuan
    lp_tr = laps[laps["prov"] == "四川"].reset_index(drop=True)
    fl_tr = fl[fl["prov"] == "四川"].reset_index(drop=True)

    # 1. Fit Physics-Grounded 10Hz model strictly on Sichuan T100S laps
    phi_10hz = mm.fit_physics_10hz(lp_tr, group_col="owner")
    print(f"[Test 1B-10Hz] Fit Sichuan physics_10hz (n_t100s={phi_10hz['n_train_t100s']}): tau_0={phi_10hz['tau_0']:.1f}, c_d={phi_10hz['c_d']:.1f}, e_0={phi_10hz['e_0']:.1f}, e_d={phi_10hz['e_d']:.1f}")

    # 2. Fit Rust-IRL strictly on Sichuan T100S flights
    fl_tr_phys_in = pd.DataFrame({
        "d_m": fl_tr["med_d_m"], "dh_m": fl_tr["med_dh_m"],
        "load_kg": fl_tr["med_load_kg"], "soc_before": fl_tr["soc_start"],
        "drone_type": fl_tr["drone_type"],
    })
    tau_fl_tr, e_fl_tr, _ = mm.predict_physics_10hz(fl_tr_phys_in, phi_10hz)
    df_irl_tr = pd.DataFrame({
        "model": fl_tr["drone_type"].astype(str),
        "platform_laps": fl_tr["n_laps"].to_numpy(dtype=np.float64),
        "battery_has_measurement": True,
        "battery_start_pct": fl_tr["soc_start"].to_numpy(dtype=np.float64),
        "battery_end_pct": fl_tr["soc_end"].to_numpy(dtype=np.float64),
        "payload_per_lap_kg": fl_tr["med_load_kg"].to_numpy(dtype=np.float64),
        "tau_s": tau_fl_tr,
        "e_wh": e_fl_tr,
    })
    phi_irl_stub = {"model": "T100S", "nominal_kwh": 2.1525, "cap_kg": 93.4}
    irl_fit = ri.fit_rust_irl(df_irl_tr, phi_irl_stub, regime="piece_ton", c_swap=ri.C_SWAP_DEFAULT, max_sample=2500, seed=42)
    theta_sc = irl_fit["theta"]
    print(f"[Test 1B-10Hz] Fit Sichuan Rust-IRL: b_safe={theta_sc['b_safe']:.2f}, rev={theta_sc['rev_param']:.1f}")

    # 3. Fit Lap-Level Baselines strictly on Sichuan
    X_lp_tr = make_lap_X_10hz(lp_tr)
    rng = np.random.default_rng(42)
    sub_lp = rng.choice(len(lp_tr), size=min(80000, len(lp_tr)), replace=False)

    lap_models: Dict[str, Dict[str, Any]] = {}
    for tname in ("tau_s", "soc_drop_pp", "prod_t_h_pure"):
        y = lp_tr[tname].to_numpy(dtype=np.float64)
        lap_models[tname] = {
            "Mean": mm.MeanBaseline().fit(X_lp_tr, y),
            "Linear": mm.RidgeRegressor(alpha=10.0).fit(X_lp_tr, y),
            "GBDT": mm.FastHistGBDT("regression", n_estimators=120, learning_rate=0.08, max_depth=5, min_samples_leaf=30, l2_reg=5.0, seed=42).fit(X_lp_tr[sub_lp], y[sub_lp]),
            "MLP": mm.FastMLP("regression", hidden=(64, 32), lr=3e-3, weight_decay=1e-4, batch_size=512, epochs=35, seed=42).fit(X_lp_tr[sub_lp], y[sub_lp]),
        }

    # 4. Fit Flight-Level Baselines (prod_t_h, n_laps, soc_end) strictly on Sichuan
    X_fl_tr = make_flight_X_10hz(fl_tr)
    fl_models: Dict[str, Dict[str, Any]] = {}
    for tname in ("prod_t_h", "n_laps", "soc_end"):
        y = fl_tr[tname].to_numpy(dtype=np.float64)
        fl_models[tname] = {
            "Mean": mm.MeanBaseline().fit(X_fl_tr, y),
            "Linear": mm.RidgeRegressor(alpha=10.0).fit(X_fl_tr, y),
            "GBDT": mm.FastHistGBDT("regression", n_estimators=120, learning_rate=0.08, max_depth=5, min_samples_leaf=25, l2_reg=5.0, seed=42).fit(X_fl_tr, y),
            "MLP": mm.FastMLP("regression", hidden=(64, 32), lr=3e-3, weight_decay=1e-4, batch_size=512, epochs=35, seed=42).fit(X_fl_tr, y),
        }

    # 5. Fit Stopping Decision Baselines (continue vs swap) strictly on Sichuan
    Xs_tr = make_stop_X_10hz(lp_tr)
    ys_tr = lp_tr["continue_next"].to_numpy(dtype=np.float64)
    tau_tr_p, e_tr_p, _ = mm.predict_physics_10hz(lp_tr, phi_10hz)
    kw_tr = np.array([float(mm.EXTENDED_AIRFRAMES.get(m, mm.EXTENDED_AIRFRAMES["T100S"])["nominal_kwh"]) for m in lp_tr["drone_type"].astype(str)])
    ds_next_tr = pl.soc_drop(e_tr_p, lp_tr["soc_after"].to_numpy(dtype=np.float64), nominal_kwh=kw_tr)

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

    Xps_tr = _phys_stop_10hz(lp_tr, ds_next_tr, tau_tr_p)
    stop_models = {
        "Linear": mm.LogisticClassifier(l2=1.0).fit(Xs_tr, ys_tr),
        "GBDT": mm.FastHistGBDT("classification", n_estimators=120, learning_rate=0.08, max_depth=5, min_samples_leaf=30, l2_reg=5.0, seed=42).fit(Xs_tr[sub_lp], ys_tr[sub_lp]),
        "MLP": mm.FastMLP("classification", hidden=(64, 32), lr=3e-3, weight_decay=1e-4, batch_size=512, epochs=30, seed=42).fit(Xs_tr[sub_lp], ys_tr[sub_lp]),
        "Physics_StructLogit": mm.LogisticClassifier(l2=1.0).fit(Xps_tr, ys_tr),
    }

    # 6. Zero-Shot Evaluation across Target Provinces & Fujian Subsets
    eval_specs = [
        ("Fujian_All", laps[laps["prov"] == "福建"], fl[fl["prov"] == "福建"]),
        ("Fujian_Matched_T100S_T100", laps[(laps["prov"] == "福建") & (laps["drone_type"].isin(["T100S", "T100"]))], fl[(fl["prov"] == "福建") & (fl["drone_type"].isin(["T100S", "T100"]))]),
        ("Fujian_Unseen_T70_T70P", laps[(laps["prov"] == "福建") & (laps["drone_type"].isin(["T70", "T70P"]))], fl[(fl["prov"] == "福建") & (fl["drone_type"].isin(["T70", "T70P"]))]),
        ("Jiangxi_All", laps[laps["prov"] == "江西"], fl[fl["prov"] == "江西"]),
        ("Yunnan_All", laps[laps["prov"] == "云南"], fl[fl["prov"] == "云南"]),
    ]

    results_by_target: Dict[str, Any] = {}
    for name, lp_te, fl_te in eval_specs:
        lp_te = lp_te.reset_index(drop=True)
        fl_te = fl_te.reset_index(drop=True)
        X_lp_te = make_lap_X_10hz(lp_te)
        tau_p, e_p, dsoc_p = mm.predict_physics_10hz(lp_te, phi_10hz)
        prod_lp_p = (lp_te["load_kg"].to_numpy(dtype=np.float64) / 1000.0) / (tau_p / 3600.0)
        phys_lp = {"tau_s": tau_p, "soc_drop_pp": dsoc_p, "prod_t_h_pure": prod_lp_p}

        lap_res: Dict[str, Any] = {}
        for tname in ("tau_s", "soc_drop_pp", "prod_t_h_pure"):
            yt = lp_te[tname].to_numpy(dtype=np.float64)
            lap_res[tname] = {mname: mm.regression_metrics(yt, m.predict(X_lp_te)) for mname, m in lap_models[tname].items()}
            lap_res[tname]["Physics"] = mm.regression_metrics(yt, phys_lp[tname])

        # Flight-level predictions
        X_fl_te = make_flight_X_10hz(fl_te)
        fl_te_in = pd.DataFrame({
            "d_m": fl_te["med_d_m"], "dh_m": fl_te["med_dh_m"],
            "load_kg": fl_te["med_load_kg"], "soc_before": fl_te["soc_start"],
            "drone_type": fl_te["drone_type"],
        })
        tau_f_p, e_f_p, _ = mm.predict_physics_10hz(fl_te_in, phi_10hz)
        # Bellman rollout per airframe
        exp_laps = np.empty(len(fl_te), dtype=np.float64)
        exp_soc = np.empty(len(fl_te), dtype=np.float64)
        m_arr = fl_te["drone_type"].astype(str).to_numpy()
        for mn in np.unique(m_arr):
            idx = np.flatnonzero(m_arr == mn)
            spec = mm.EXTENDED_AIRFRAMES.get(mn, mm.EXTENDED_AIRFRAMES["T100S"])
            nom_kw = float(spec["nominal_kwh"])
            z_df = pd.DataFrame({
                "tau_s": tau_f_p[idx], "e_wh": e_f_p[idx],
                "payload_per_lap_kg": fl_te["med_load_kg"].to_numpy(dtype=np.float64)[idx],
                "battery_start_pct": fl_te["soc_start"].to_numpy(dtype=np.float64)[idx],
            })
            sol = ri.solve_bellman(z_df, {"nominal_kwh": nom_kw}, theta_sc, nominal_kwh=nom_kw)
            exp_laps[idx] = sol["expected_laps"]
            exp_soc[idx] = sol["expected_soc_end"]
        prod_f_p = (fl_te["med_load_kg"].to_numpy(dtype=np.float64) * exp_laps / 1000.0) / ((25.0 + exp_laps * tau_f_p + ri.TAU_SWAP_S) / 3600.0)
        phys_fl = {"prod_t_h": prod_f_p, "n_laps": exp_laps, "soc_end": exp_soc}

        fl_res: Dict[str, Any] = {}
        for tname in ("prod_t_h", "n_laps", "soc_end"):
            yt = fl_te[tname].to_numpy(dtype=np.float64)
            fl_res[tname] = {mname: mm.regression_metrics(yt, m.predict(X_fl_te)) for mname, m in fl_models[tname].items()}
            fl_res[tname]["Physics"] = mm.regression_metrics(yt, phys_fl[tname])

        # Direct 10Hz lap-boundary continue vs swap
        Xs_te = make_stop_X_10hz(lp_te)
        ys_te = lp_te["continue_next"].to_numpy(dtype=np.float64)
        kw_te = np.array([float(mm.EXTENDED_AIRFRAMES.get(m, mm.EXTENDED_AIRFRAMES["T100S"])["nominal_kwh"]) for m in lp_te["drone_type"].astype(str)])
        ds_next_te = pl.soc_drop(e_p, lp_te["soc_after"].to_numpy(dtype=np.float64), nominal_kwh=kw_te)
        Xps_te = _phys_stop_10hz(lp_te, ds_next_te, tau_p)
        p_bellman = mm.bellman_continue_probs_at_soc(
            tau_p, e_p, lp_te["load_kg"].to_numpy(dtype=np.float64),
            lp_te["soc_after"].to_numpy(dtype=np.float64),
            lp_te["drone_type"].astype(str).to_numpy(),
            theta_sc, phi_irl_stub,
        )
        stop_res = {
            "Linear": mm.classification_metrics(ys_te, stop_models["Linear"].predict_proba(Xs_te)),
            "GBDT": mm.classification_metrics(ys_te, stop_models["GBDT"].predict_proba(Xs_te)),
            "MLP": mm.classification_metrics(ys_te, stop_models["MLP"].predict_proba(Xs_te)),
            "Physics_RustIRL": mm.classification_metrics(ys_te, p_bellman),
            "Physics_StructLogit": mm.classification_metrics(ys_te, stop_models["Physics_StructLogit"].predict_proba(Xps_te)),
        }
        results_by_target[name] = {
            "n_laps": int(len(lp_te)),
            "n_flights": int(len(fl_te)),
            "lap_level_physics": lap_res,
            "flight_level_exante": fl_res,
            "stopping_continue_vs_swap": stop_res,
        }
        print(f"  [Test 1B-10Hz] Evaluated {name} (laps={len(lp_te)}, flights={len(fl_te)})")

    return {
        "train_sichuan_laps": int(len(lp_tr)),
        "train_sichuan_flights": int(len(fl_tr)),
        "domain_shift_by_province": domain_shift,
        "zero_shot_targets": results_by_target,
        "runtime_s": round(time.time() - t0, 2),
    }


def run_zhushan_cross_province() -> Dict[str, Any]:
    t0 = time.time()
    df_all = t1a.load_clean_zhushan(sichuan_only=False)
    df_sc = df_all[df_all["province_name"] == "四川省"].reset_index(drop=True)
    df_fj = df_all[df_all["province_name"] == "福建省"].reset_index(drop=True)
    df_jx = df_all[df_all["province_name"] == "江西省"].reset_index(drop=True)
    df_ot = df_all[df_all["province_name"].isin(["浙江省", "云南省"])].reset_index(drop=True)

    # Domain shift summary on 02_竹山架次.parquet
    ds_zh: Dict[str, Any] = {}
    for pname, g in [("四川省", df_sc), ("福建省", df_fj), ("江西省", df_jx), ("浙江+云南", df_ot)]:
        ds_zh[pname] = {
            "n_sorties": int(len(g)),
            "n_sites": int(g["site_id"].nunique()),
            "n_accounts": int(g["account_fe"].nunique()),
            "range_m": _qstats(g["range_m"]),
            "dh_m": _qstats(g["dh_m"]),
            "slope_far": _qstats(g["slope_far"]),
            "elev_base": _qstats(g["elev_base"]),
            "payload_per_lap_kg": _qstats(g["payload_per_lap_kg"]),
            "tau_s": _qstats(g["tau_s"]),
            "soc_drop_pp": _qstats(g["soc_drop_pp"]),
            "platform_laps": _qstats(g["platform_laps"]),
            "battery_end_pct": _qstats(g["battery_end_pct"]),
            "prod_t_h": _qstats(g["prod_t_h"]),
        }

    # Fit once on Sichuan, evaluate on Fujian, Jiangxi, Zhejiang+Yunnan
    df_non_sc = df_all[df_all["province_name"] != "四川省"].reset_index(drop=True)
    res_all = t1a.run_single_split(df_sc, df_non_sc, "zhushan_sc_to_other_provs", seed=77)
    # Slice predictions per target province
    provs_te = df_non_sc["province_name"].to_numpy()
    dec_non_sc = mm.expand_sorties_to_lap_decisions(df_non_sc)
    provs_dec = dec_non_sc["province_name"].to_numpy()

    out_targets: Dict[str, Any] = {}
    for name, plist in [("Fujian", ["福建省"]), ("Jiangxi", ["江西省"]), ("Zhejiang_Yunnan", ["浙江省", "云南省"]), ("All_NonSichuan", ["福建省", "江西省", "浙江省", "云南省"])]:
        m_s = np.isin(provs_te, plist)
        m_d = np.isin(provs_dec, plist)
        sub_reg = {tn: {k: v[m_s] for k, v in d.items()} for tn, d in res_all["preds_reg"].items()}
        sub_cls = {k: v[m_d] for k, v in res_all["preds_cls"].items()}
        out_targets[name] = {
            "n_sorties": int(np.sum(m_s)),
            "n_decisions": int(np.sum(m_d)),
            "metrics": t1a.summarize_predictions(sub_reg, sub_cls),
        }

    return {
        "train_sichuan_sorties": int(len(df_sc)),
        "domain_shift_zhushan": ds_zh,
        "zero_shot_targets": out_targets,
        "runtime_s": round(time.time() - t0, 2),
    }


def main() -> None:
    t0 = time.time()
    res_10hz = run_10hz_cross_province()
    res_zh = run_zhushan_cross_province()
    out = {
        "meta": {"runtime_s": round(time.time() - t0, 2)},
        "parquet_10hz_cross_province": res_10hz,
        "zhushan_dem_cross_province": res_zh,
    }
    out_path = EXP_DIR / "test1b_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[Test 1B] Saved {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
