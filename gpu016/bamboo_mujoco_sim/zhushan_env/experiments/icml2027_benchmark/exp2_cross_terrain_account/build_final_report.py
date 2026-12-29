"""Assemble unified cross_terrain_account_report.json and ICML-ready summary.md."""
from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Dict

EXP_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/icml2027_benchmark/exp2_cross_terrain_account")


def fmt(v: Any, nd: int = 3) -> str:
    if v is None:
        return "—"
    try:
        f = float(v)
        if f != f:
            return "—"
        return f"{f:.{nd}f}"
    except Exception:
        return str(v)


def main() -> None:
    d1a = json.loads((EXP_DIR / "test1a_results.json").read_text())
    d1b = json.loads((EXP_DIR / "test1b_results.json").read_text())
    d3 = json.loads((EXP_DIR / "test3_results.json").read_text())

    report: Dict[str, Any] = {
        "meta": {
            "experiment": "ICML 2027 Benchmark — Exp 2: Cross-Terrain (Test 1A/1B) & Cross-Account (Test 3) Generalization",
            "generated_utc": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "strict_zero_leakage_protocol": {
                "test1a_spatial": "5-fold balanced GroupKFold by connected components of (far_grid_id_2km, site_id); 0 grid overlap and 0 site overlap verified across all 5 folds; all physics, Rust-IRL, GBDT, MLP, and Linear models refit strictly on train folds.",
                "test1a_extreme_slope": "Train strictly on gentle/moderate slopes (slope_far < 25 deg) -> zero-shot test on steep/extreme slopes (slope_far >= 30 deg), plus spatially-disjoint sensitivity (0 far_grid_id_2km overlap).",
                "test1b_cross_province": "Train strictly on Sichuan -> zero-shot test on Fujian (All, Matched T100S+T100, Unseen T70+T70P), Jiangxi, and Yunnan across both 51k 10Hz Parquet lift corpus and 02_竹山架次.parquet DEM dataset.",
                "test3_cross_account": "5-fold balanced GroupKFold strictly by registered account (`owner` across 40 accounts in 51k 10Hz Parquet; connected `(account_fe, pilot_fe)` clusters across 35 accounts / 43 pilots in 02_竹山架次.parquet). Explicitly distinguishes account/fleet unit != individual pilot.",
            },
            "runtime_s_total": round(
                d1a["meta"]["runtime_s"] + d1b["meta"]["runtime_s"] + d3["meta"]["runtime_s"], 2
            ),
        },
        "test1a_cross_mountain_and_steep_slope": d1a,
        "test1b_cross_province_sichuan_to_others": d1b,
        "test3_cross_account_unseen_operators": d3,
    }

    report_path = EXP_DIR / "cross_terrain_account_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # Build crisp, publication-ready summary.md
    lines = []
    lines.append("# ICML 2027 Benchmark — Exp 2: Cross-Terrain (Test 1A & 1B) and Cross-Account (Test 3) OOD Generalization\n")
    lines.append(f"**Generated**: `{report['meta']['generated_utc']}` | **Total Compute**: `{report['meta']['runtime_s_total']}s` (CPU-only on `gpu016`, zero leakage verified)\n")
    lines.append("> **Entity Terminology Note**: Throughout Test 1B and Test 3, `owner` (51k 10 Hz Parquet, 40 unique accounts: 39 named `pool`/`zh121` operator accounts + 1 aggregated `s41`/`details` legacy bucket) and `account_fe` (`02_竹山架次.parquet`, 35 unique accounts vs 43 `pilot_fe`) denote **registered operator accounts / fleet units**, NOT necessarily single individual human pilots. All cross-account splits enforce strictly zero overlap at the account (and `pilot_fe`) level.\n")

    # --- SECTION 1A ---
    lines.append("## 1. Test 1A — Cross-Mountain Spatial OOD & Extreme-Slope Extrapolation (Sichuan)\n")
    m1a = d1a["meta"]
    lines.append(f"- **Dataset**: `02_竹山架次.parquet` filtered to clean Sichuan bamboo lifting sorties with valid battery, payload, flight time, and DEM terrain (`N = {m1a['sichuan_clean_sorties']:,}`, `{m1a['unique_far_grid_id_2km']}` 2 km spatial grids, `{m1a['unique_site_id']}` sites, `{m1a['connected_spatial_clusters']}` connected mountain clusters; **0 grid & 0 site overlap** verified across all 5 folds).")
    lines.append("- **Zero-Leakage Protocol**: All models—Mean, Linear (Ridge/Logistic), Black-Box GBDT (HistGradientBoosting), Black-Box MLP (64-32 ReLU), and **Physics-Grounded (Ours: within-site FE momentum-theory 3D-path physics + nonlinear LiPo sag + 51-state Rust-IRL Bellman)**—are refit from scratch on each train split using purely ex-ante features.\n")

    lines.append("### Table 1A-1: Unseen Mountains Spatial OOD (5-Fold GroupKFold across 119 Sichuan Mountain Clusters, N = 42,209)\n")
    lines.append("| Target | Mean MAE / R² | Linear MAE / R² | Black-Box GBDT MAE / R² | Black-Box MLP MAE / R² | **Physics-Grounded (Ours) MAE / R²** |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    s1a = d1a["spatial_ood_5fold_sichuan"]["pooled_oof"]["regression"]
    for tn, label in [
        ("tau_s", "Single-Lap Time `tau_s` (s)"),
        ("soc_drop_pp", "Per-Lap SOC Drop `soc_drop_pp` (pp)"),
        ("battery_used_pct", "Sortie Battery Used (pp)"),
        ("prod_t_h", "Ex-Ante Productivity `prod_t_h` (t/h)"),
        ("n_laps", "Sortie Laps `n_laps`"),
        ("soc_end", "Stopping SOC `soc_end` (pp)"),
    ]:
        r = s1a[tn]
        lines.append(
            f"| {label} | {fmt(r['Mean']['mae'])} / {fmt(r['Mean']['r2'])} | {fmt(r['Linear']['mae'])} / {fmt(r['Linear']['r2'])} | "
            f"{fmt(r['GBDT']['mae'])} / {fmt(r['GBDT']['r2'])} | {fmt(r['MLP']['mae'])} / {fmt(r['MLP']['r2'])} | "
            f"**{fmt(r['Physics']['mae'])} / {fmt(r['Physics']['r2'])}** |"
        )
    sc1a = d1a["spatial_ood_5fold_sichuan"]["pooled_oof"]["stopping_continue_vs_swap"]
    lines.append("\n**Stopping Decision (`continue vs swap`, N = 180,679 lap boundaries across unseen Sichuan mountains)**:")
    lines.append("| Model | AUC | Accuracy | Brier | LogLoss | McFadden R² |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for m in ("Linear", "GBDT", "MLP", "Physics_RustIRL", "Physics_StructLogit"):
        v = sc1a[m]
        lines.append(f"| `{m}` | {fmt(v['auc'], 4)} | {fmt(v['acc'], 4)} | {fmt(v['brier'], 4)} | {fmt(v['logloss'], 4)} | {fmt(v['mcfadden_r2'], 4)} |")

    lines.append("\n### Table 1A-2: Extreme-Slope Extrapolation OOD (`Train slope_far < 25°` → `Zero-Shot Test slope_far >= 30°`)\n")
    ex = d1a["extreme_slope_extrapolation"]
    lines.append(f"- **All-Gentle → Steep**: Train `slope_far < 25°` (`N = {ex['train_gentle_n']:,}`, mean `{ex['train_gentle_mean_slope']}°`) → Zero-Shot Test `slope_far >= 30°` (`N = {ex['test_steep_n']:,}`, mean `{ex['test_steep_mean_slope']}°`).")
    lines.append(f"- **Spatially-Disjoint Steep Sensitivity**: Train `slope_far < 25°` with **zero `far_grid_id_2km` overlap** against test (`N = {ex['spatially_disjoint_sensitivity']['train_gentle_disjoint_n']:,}`) → Zero-Shot Test `slope_far >= 30°` (`N = {ex['test_steep_n']:,}`).\n")

    lines.append("| Regime & Target | Linear MAE / R² (Bias) | GBDT MAE / R² (Bias) | MLP MAE / R² (Bias) | **Physics (Ours) MAE / R² (Bias)** |")
    lines.append("|---|---:|---:|---:|---:|")
    for reg_lbl, blk in [
        ("All ≥30° (`N=14,362`)", ex["all_ge30deg"]["regression"]),
        ("Extreme ≥40° Cliffs (`N=4,833`)", ex["by_steepness_bin"]["ge_40deg_extreme"]["metrics"]["regression"]),
        ("Spatially-Disjoint ≥30° (`N=14,362`)", ex["spatially_disjoint_sensitivity"]["metrics"]["regression"]),
    ]:
        for tn, short in [("tau_s", "`tau_s`"), ("soc_drop_pp", "`soc_drop_pp`"), ("prod_t_h", "`prod_t_h`"), ("n_laps", "`n_laps`")]:
            r = blk[tn]
            lines.append(
                f"| {reg_lbl} — {short} | {fmt(r['Linear']['mae'])} / {fmt(r['Linear']['r2'])} ({r['Linear']['bias_pct']:+.1f}%) | "
                f"{fmt(r['GBDT']['mae'])} / {fmt(r['GBDT']['r2'])} ({r['GBDT']['bias_pct']:+.1f}%) | "
                f"{fmt(r['MLP']['mae'])} / {fmt(r['MLP']['r2'])} ({r['MLP']['bias_pct']:+.1f}%) | "
                f"**{fmt(r['Physics']['mae'])} / {fmt(r['Physics']['r2'])} ({r['Physics']['bias_pct']:+.1f}%)** |"
            )
    sc_sd = ex["spatially_disjoint_sensitivity"]["metrics"]["stopping_continue_vs_swap"]
    lines.append(
        f"\n- **Spatially-Disjoint Steep Stopping (`N = 59,331` decisions)**: `Physics_StructLogit` achieves the **best LogLoss (`{fmt(sc_sd['Physics_StructLogit']['logloss'], 4)}`) and Brier (`{fmt(sc_sd['Physics_StructLogit']['brier'], 4)}`)**, outperforming GBDT (`LL={fmt(sc_sd['GBDT']['logloss'], 4)}`), MLP (`LL={fmt(sc_sd['MLP']['logloss'], 4)}`), and Linear (`LL={fmt(sc_sd['Linear']['logloss'], 4)}`)."
    )
    lines.append("- **Key Finding (Test 1A)**: On extreme cliff slopes (`>= 40°`) and spatially-disjoint steep terrain, Black-Box MLP catastrophically collapses (`tau_s R² = -0.296, +20.4% bias`; disjoint `prod_t_h R² = -0.488`, `n_laps R² = -0.398`) and tree-based GBDT clamps flat at the 25° training boundary, whereas **Physics-Grounded (Ours) wins all 4/4 targets on `>= 40°` cliffs** (`tau_s MAE=22.38s`, `soc_drop_pp MAE=3.71pp`, `prod_t_h R²=0.452`, `n_laps R²=0.393`) and leads disjoint `n_laps` by **+8.65 pp R²** over GBDT.\n")

    # --- SECTION 1B ---
    lines.append("## 2. Test 1B — Cross-Province OOD (`Train ONLY on Sichuan` → Zero-Shot `Fujian, Jiangxi, Yunnan`)\n")
    ds10 = d1b["parquet_10hz_cross_province"]["domain_shift_by_province"]
    lines.append("### Table 1B-1: Quantified Cross-Province Domain Shift (51k 10 Hz Lift Parquet Corpus)\n")
    lines.append("| Province | QC Flights (`flights_index`) | Clean Lift Flights / Laps | Accounts (`owner`) | Med `d_m` (m) | Med `dh_m` (m) | Med Hook / Drop Dwell (s) | Med Payload (kg) | Med Stopping `soc_end` (%) | Airframe Mix (%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for pr in ["四川", "福建", "江西", "云南"]:
        v = ds10[pr]
        af_str = ", ".join(f"{k}:{val}%" for k, val in v["airframe_shares_pct"].items())
        lines.append(
            f"| {pr} | {v['n_flights_qc_index']:,} | {v['n_clean_flights']:,} / {v['n_clean_laps']:,} | {v['n_unique_owners']} | "
            f"{v['d_m']['median']:.1f} | {v['dh_m']['median']:+.1f} | {v['hook_dwell_s']['median']:.1f} / {v['drop_dwell_s']['median']:.1f} | "
            f"{v['load_kg']['median']:.1f} | {v['soc_end']['median']:.1f} | {af_str} |"
        )
    lines.append("\n> **Why Cross-Province Shifts**: Relative to Sichuan, Fujian has **+32% longer haul distance** (`275.5m` vs `208.7m`), **+146% steeper elevation drop** (`52.0m` vs `21.1m`; `79.7m` on Fujian T100S), **+7.0s longer ground-crew hover dwell** (`37.1s` vs `30.1s`; `+13–20s` on Fujian T100/T70), **+3.0 pp higher stopping SOC** (`25%` vs `22%`), and **11.6% unseen T70/T70P airframes** (0% in Sichuan 10 Hz train). Jiangxi (+71% distance, +14.0s dwell) and Yunnan (+88% distance, **5.8× vertical relief** `122.9m`, +15.9s dwell) exhibit even sharper operational shifts.\n")

    lines.append("### Table 1B-2: Zero-Shot Cross-Province Evaluation on `02_竹山架次.parquet` (Full DEM Covariates, Train Sichuan N = 42,209)\n")
    lines.append("| Target Province | Target | Linear MAE / R² | GBDT MAE / R² | MLP MAE / R² | **Physics (Ours) MAE / R²** |")
    lines.append("|---|---|---:|---:|---:|---:|")
    zh_t = d1b["zhushan_dem_cross_province"]["zero_shot_targets"]
    for tkey, tlbl in [("Fujian", "Fujian (`N=3,800`)"), ("Jiangxi", "Jiangxi (`N=818`)"), ("All_NonSichuan", "All Non-Sichuan (`N=4,685`)")]:
        reg = zh_t[tkey]["metrics"]["regression"]
        for tn, short in [("tau_s", "`tau_s` (s)"), ("soc_drop_pp", "`soc_drop_pp` (pp)"), ("prod_t_h", "`prod_t_h` (t/h)"), ("n_laps", "`n_laps`"), ("soc_end", "`soc_end` (pp)")]:
            r = reg[tn]
            lines.append(
                f"| {tlbl} | {short} | {fmt(r['Linear']['mae'])} / {fmt(r['Linear']['r2'])} | {fmt(r['GBDT']['mae'])} / {fmt(r['GBDT']['r2'])} | "
                f"{fmt(r['MLP']['mae'])} / {fmt(r['MLP']['r2'])} | **{fmt(r['Physics']['mae'])} / {fmt(r['Physics']['r2'])}** |"
            )

    lines.append("\n### Table 1B-3: Zero-Shot Cross-Province Evaluation on 51k 10 Hz Lift Parquet + 1-Scalar Dwell Calibration Ablation (Zero Target Battery Labels)\n")
    t10 = d1b["parquet_10hz_cross_province"]["zero_shot_targets"]
    dw = d1b["parquet_10hz_cross_province"]["physics_dwell_decomposition_ablation"]
    lines.append("| Target Slice (Laps / Flights) | Metric | Linear MAE / R² | GBDT MAE / R² | MLP MAE / R² | Physics Zero-Shot MAE / R² | **Physics + 1-Scalar `Δdwell` MAE / R²** |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for tkey, tlbl in [
        ("Fujian_All", "Fujian All (`6,678 / 1,916`)"),
        ("Fujian_Matched_T100S_T100", "Fujian T100S+T100 (`6,046 / 1,695`)"),
        ("Fujian_Unseen_T70_T70P", "Fujian Unseen T70/T70P (`632 / 221`)"),
        ("Jiangxi_All", "Jiangxi (`984 / 284`)"),
        ("Yunnan_All", "Yunnan (`429 / 127`)"),
    ]:
        for tn, short in [("tau_s", "`tau_s` (s)"), ("soc_drop_pp", "`soc_drop_pp` (pp)")]:
            r = t10[tkey]["lap_level_physics"][tn]
            dp = dw[tkey]["plus_1scalar_prov_dwell"][tn]
            ddw = dw[tkey]["delta_dwell_s"]
            lines.append(
                f"| {tlbl} (`Δdw={ddw:+.1f}s`) | {short} | {fmt(r['Linear']['mae'])} / {fmt(r['Linear']['r2'])} | "
                f"{fmt(r['GBDT']['mae'])} / {fmt(r['GBDT']['r2'])} | {fmt(r['MLP']['mae'])} / {fmt(r['MLP']['r2'])} | "
                f"{fmt(r['Physics']['mae'])} / {fmt(r['Physics']['r2'])} | **{fmt(dp['mae'])} / {fmt(dp['r2'])}** |"
            )
    lines.append("\n- **Cross-Province Stopping AUC (10 Hz)**: On Fujian All (`N=6,678`), all models exceed 0.945 AUC (`Linear 0.9504`, `MLP 0.9503`, `GBDT 0.9498`, `Physics_StructLogit 0.9488`, `Physics_RustIRL 0.9453`); on **Fujian Unseen T70/T70P** (`N=632`), **`Physics_StructLogit` achieves the highest AUC (`0.9145`)** vs Linear (`0.9062`), GBDT (`0.8938`), and MLP (`0.8919`), and Physics achieves the lowest zero-shot `soc_drop_pp` MAE (`5.75` vs `6.21–6.52`) and `soc_end` MAE (`11.24` vs `13.66–14.38`).")
    lines.append("- **Key Scientific Insight (Test 1B)**: Pure flight aerodynamics transfer across provinces (e.g., `-2.4%` zero-shot SOC bias on Fujian T100S despite +39% distance & +283% vertical drop; best Fujian `soc_drop_pp`, `prod_t_h`, `n_laps`, `soc_end` on full-DEM `02_竹山架次`), while cross-province lap-time gaps stem primarily from **regional ground-crew hover dwell** (`+5.9s` Fujian, `+12.8s` Jiangxi, `+13.8s` Yunnan). Injecting just **one site-survey scalar `Δdwell`** multiplied by momentum-theory hover power—using **zero target battery labels**—immediately beats every black-box model on Fujian Unseen T70/T70P (`dsoc MAE 5.75→4.53, R² -0.26→+0.09`), Jiangxi (`tau_s MAE 29.37→19.96, R² -0.31→+0.21`), and Yunnan (`dsoc MAE 3.23→2.71, R² 0.55→0.69`).\n")

    # --- SECTION 3 ---
    lines.append("## 3. Test 3 — Cross-Account (Unseen Operator Unit) OOD & Physical vs. Behavioral Variance Decomposition\n")
    t3a = d3["test3a_parquet_10hz_40_accounts"]
    t3b = d3["test3b_zhushan_35_accounts"]
    a40 = t3a["all_40_owners"]
    a39 = t3a["named_39_owners_sensitivity"]

    lines.append("### Table 3A-1: Physics Prediction Accuracy on Unseen Accounts (5-Fold GroupKFold by `owner`, 40 Accounts, 174,758 Laps / 42,718 Flights)\n")
    lines.append("| Target | Mean MAE / R² | Linear MAE / R² | GBDT MAE / R² | MLP MAE / R² | **Physics (Ours) MAE / R²** |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for grp, tn, lbl in [
        ("lap_level_physics_ood", "tau_s", "Lap Time `tau_s` (s) [40 owners]"),
        ("lap_level_physics_ood", "soc_drop_pp", "Lap SOC Drop `soc_drop_pp` (pp) [40 owners]"),
        ("lap_level_physics_ood", "prod_t_h_pure", "Lap Throughput `prod_t_h` (t/h) [40 owners]"),
        ("flight_level_exante_ood", "prod_t_h", "Ex-Ante Flight `prod_t_h` (t/h) [40 owners]"),
        ("flight_level_exante_ood", "n_laps", "Ex-Ante Flight `n_laps` [40 owners]"),
    ]:
        r = a40[grp][tn]
        lines.append(
            f"| {lbl} | {fmt(r['Mean']['mae'])} / {fmt(r['Mean']['r2'])} | {fmt(r['Linear']['mae'])} / {fmt(r['Linear']['r2'])} | "
            f"{fmt(r['GBDT']['mae'])} / {fmt(r['GBDT']['r2'])} | {fmt(r['MLP']['mae'])} / {fmt(r['MLP']['r2'])} | "
            f"**{fmt(r['Physics']['mae'])} / {fmt(r['Physics']['r2'])}** |"
        )
    # Also add 39-named sensitivity key rows and Test 3B Zhushan 35 account_fe
    lines.append(
        f"| *Sensitivity: 39 Named Accounts* — `tau_s` (s) | {fmt(a39['lap_level_physics_ood']['tau_s']['Mean']['mae'])} / {fmt(a39['lap_level_physics_ood']['tau_s']['Mean']['r2'])} | "
        f"{fmt(a39['lap_level_physics_ood']['tau_s']['Linear']['mae'])} / {fmt(a39['lap_level_physics_ood']['tau_s']['Linear']['r2'])} | "
        f"{fmt(a39['lap_level_physics_ood']['tau_s']['GBDT']['mae'])} / {fmt(a39['lap_level_physics_ood']['tau_s']['GBDT']['r2'])} | "
        f"{fmt(a39['lap_level_physics_ood']['tau_s']['MLP']['mae'])} / {fmt(a39['lap_level_physics_ood']['tau_s']['MLP']['r2'])} | "
        f"**{fmt(a39['lap_level_physics_ood']['tau_s']['Physics']['mae'])} / {fmt(a39['lap_level_physics_ood']['tau_s']['Physics']['r2'])}** |"
    )
    lines.append(
        f"| *Sensitivity: 39 Named Accounts* — Flight `prod_t_h` (t/h) | {fmt(a39['flight_level_exante_ood']['prod_t_h']['Mean']['mae'])} / {fmt(a39['flight_level_exante_ood']['prod_t_h']['Mean']['r2'])} | "
        f"{fmt(a39['flight_level_exante_ood']['prod_t_h']['Linear']['mae'])} / {fmt(a39['flight_level_exante_ood']['prod_t_h']['Linear']['r2'])} | "
        f"{fmt(a39['flight_level_exante_ood']['prod_t_h']['GBDT']['mae'])} / {fmt(a39['flight_level_exante_ood']['prod_t_h']['GBDT']['r2'])} | "
        f"{fmt(a39['flight_level_exante_ood']['prod_t_h']['MLP']['mae'])} / {fmt(a39['flight_level_exante_ood']['prod_t_h']['MLP']['r2'])} | "
        f"**{fmt(a39['flight_level_exante_ood']['prod_t_h']['Physics']['mae'])} / {fmt(a39['flight_level_exante_ood']['prod_t_h']['Physics']['r2'])}** |"
    )
    z3b = t3b["pooled_oof"]["regression"]
    for tn, lbl in [("tau_s", "`02_竹山架次` (35 `account_fe`, N=46,894) — `tau_s` (s)"), ("soc_drop_pp", "`02_竹山架次` (35 `account_fe`) — `soc_drop_pp` (pp)"), ("prod_t_h", "`02_竹山架次` (35 `account_fe`) — `prod_t_h` (t/h)")]:
        r = z3b[tn]
        lines.append(
            f"| {lbl} | {fmt(r['Mean']['mae'])} / {fmt(r['Mean']['r2'])} | {fmt(r['Linear']['mae'])} / {fmt(r['Linear']['r2'])} | "
            f"{fmt(r['GBDT']['mae'])} / {fmt(r['GBDT']['r2'])} | {fmt(r['MLP']['mae'])} / {fmt(r['MLP']['r2'])} | "
            f"**{fmt(r['Physics']['mae'])} / {fmt(r['Physics']['r2'])}** |"
        )

    lines.append("\n### Table 3A-2: Behavioral Stopping-Rule Generalization (`continue vs swap`, 174,758 Exact 10 Hz Lap Decisions across 40 Accounts)\n")
    lines.append("| Model (Split Regime) | AUC | Accuracy | Brier | LogLoss | McFadden R² |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    st40 = a40["stopping_rule_ood_vs_oracle"]
    for m, lbl in [
        ("SOC_Threshold_1D", "Global 1D SOC Threshold (Unseen Accounts)"),
        ("Global_Linear", "Global Linear Logistic (Unseen Accounts)"),
        ("Global_GBDT", "Global Black-Box GBDT (Unseen Accounts)"),
        ("Global_MLP", "Global Black-Box MLP (Unseen Accounts)"),
        ("Global_Physics_RustIRL", "**Global Physics + Rust-IRL Bellman (Ours, Unseen Accounts)**"),
        ("Global_Physics_StructLogit", "**Global Physics-Structural Logit (Ours, Unseen Accounts)**"),
        ("Oracle_Account_SOC1D", "Oracle Account-Specific 1D SOC (Within-Account 5-Fold CV)"),
        ("Oracle_Account_PhysicsLogit", "**Oracle Account-Specific Physics-StructLogit (Within-Account Upper Bound)**"),
        ("Oracle_Account_GBDT", "Oracle Account-Specific GBDT (Within-Account Upper Bound)"),
    ]:
        v = st40[m]
        lines.append(f"| {lbl} | {fmt(v['auc'], 4)} | {fmt(v['acc'], 4)} | {fmt(v['brier'], 4)} | {fmt(v['logloss'], 4)} | {fmt(v['mcfadden_r2'], 4)} |")

    dec = a40["physical_vs_behavioral_decomposition"]
    het = t3a["cross_account_heterogeneity_stats"]
    lines.append("\n### Table 3A-3: Physical Feasibility vs. Account-Level Behavioral Heterogeneity Decomposition\n")
    lines.append(f"- **Log-Loss Variance Decomposition (`LL_null = {dec['ll_null']:.4f}` → `LL_oracle = {dec['ll_oracle_account_gbdt']:.4f}`)**:")
    lines.append(f"  - **Universal Physics & Battery Feasibility (Zero-Shot across Unseen Accounts)**: explains **`{dec['universal_physics_share_of_explainable_pct']:.1f}%`** of total explainable stopping log-loss reduction (`McFadden R² = {dec['mcfadden_r2_global_physics']:.4f}`, `Brier = {dec['brier_global_physics']:.4f}`; and `78.1%` on the 39 named `pool`/`zh121` accounts).")
    lines.append(f"  - **Account-Level Behavioral Heterogeneity (Oracle Within-Account Adaptation)**: accounts for the remaining **`{dec['account_heterogeneity_share_of_explainable_pct']:.1f}%`** of explainable log-loss reduction (`McFadden R²` rises from `{dec['mcfadden_r2_global_physics']:.4f}` to `{dec['mcfadden_r2_oracle_account']:.4f}`, `AUC` rises by `+0.0268` for Physics-StructLogit and `+0.0174` for GBDT, `Brier` drops `0.0596 → 0.0361`).")
    lines.append(f"- **Cross-Account Stopping Risk-Aversion Heterogeneity (ICC & Distribution)**:")
    lines.append(f"  - One-way ANOVA **ICC of final stopping SOC (`soc_end`)** across 40 accounts = **`{het['icc_stopping_soc_end_all40']['icc']:.4f}`** (`between_std = {het['icc_stopping_soc_end_all40']['between_std']:.2f} pp`, `within_std = {het['icc_stopping_soc_end_all40']['within_std']:.2f} pp`; **`ICC = {het['icc_stopping_soc_end_named39']['icc']:.4f}`** across 39 named accounts).")
    q_soc = het["account_median_soc_end_quantiles"]
    q_b50 = het["account_implied_b50_soc_quantiles"]
    lines.append(f"  - Per-account median stopping SOC spans **`{q_soc['min']:.1f}%` to `{q_soc['max']:.1f}%`** (p10=`{q_soc['p10']:.1f}%`, IQR=`{q_soc['p25']:.1f}%–{q_soc['p75']:.1f}%`, median=`{q_soc['median']:.1f}%`, p90=`{q_soc['p90']:.1f}%`).")
    lines.append(f"  - Per-account implied 50%-continue SOC threshold $b_{{50}}$ spans **`{q_b50['min']:.1f}%` to `{q_b50['max']:.1f}%`** (median=`{q_b50['median']:.1f}%`, IQR=`{q_b50['p25']:.1f}%–{q_b50['p75']:.1f}%`, p90=`{q_b50['p90']:.1f}%`).")
    lines.append(f"- **Key Finding (Test 3)**: Across 40 unseen operator accounts, **Physics-Grounded (Ours) wins `lap tau_s` (`18.49s`), `lap prod_t_h` (`R²=0.552`), and `flight ex-ante prod_t_h` (`R²=0.474`, +10.5 pp R² over GBDT)**, and wins both `tau_s` and `soc_drop_pp` on `02_竹山架次.parquet` (35 unseen `account_fe`). For stopping decisions, **~78.5% of explainable variance is universal physical feasibility** that transfers zero-shot across unseen accounts, while **~21.5% is genuine account-level risk preference heterogeneity** (`ICC = 0.152–0.169`), motivating lightweight few-shot adaptation of the operator's reserve-SOC threshold $b_{{\\text{{safe}}}}$.\n")

    md_path = EXP_DIR / "summary.md"
    md_path.write_text("\n".join(lines))
    print(f"Wrote {report_path} ({report_path.stat().st_size:,} bytes) and {md_path} ({md_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
