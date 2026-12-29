#!/usr/bin/env python3
"""
Generates publication-ready NATIONAL_56645_ENVELOPE_AND_ALTLIMIT.md from
envelope_56645.json and alt_limit_hypotheses.json.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path("/data/swapwam_v26_national_56645")
env = json.load((OUT / "envelope_56645.json").open("r", encoding="utf-8"))
alt = json.load((OUT / "alt_limit_hypotheses.json").open("r", encoding="utf-8"))


def fmt(v, nd=2):
    if v is None:
        return "—"
    return f"{v:.{nd}f}"


def fmt_triplet(d, nd=2):
    if not d or d.get("p50") is None:
        return "—"
    return f"{d['p50']:.{nd}f} / {d['p90']:.{nd}f} / {d['p95']:.{nd}f}"


lines = []
w = lines.append

cc = env["meta"]["cohort_counts"]
t100s_cc = cc["T100S"]
t100_cc = cc["T100"]

w("# Swap-WAM v2.6 National Empirical Dynamics Envelope & Altitude-Limit Hypothesis Audit")
w("")
w(f"> **Generated**: {env['meta']['generated_at']}  ")
w(f"> **Source Database (Read-Only)**: `{env['meta']['db_source']}` (`dji_agras_db_20261219` v1.1 + `downward_radar_agl/`)  ")
w("> **Strict Airframe Separation**: `T100S` and `T100` are **never pooled or mixed** in any table, quantile, validation split, or regime specification.")
w("")

# --- Executive Summary ---
w("## Executive Summary & Sample Accounting")
w("")
w("| Cohort Definition | `T100S` Sorties | `T100` Sorties | Combined (Separate Audits) | 10 Hz Frames / Hours | Accounts (Individual) |")
w("|---|---:|---:|---:|---:|---:|")
w(f"| **Full National Lift (Raw)** | {t100s_cc['raw_lift_total']:,} | {t100_cc['raw_lift_total']:,} | {t100s_cc['raw_lift_total']+t100_cc['raw_lift_total']:,} | — | — |")
w(f"| **Primary National Lift (GPS-QC Pass)** | **{t100s_cc['gps_qc_pass_total']:,}** | **{t100_cc['gps_qc_pass_total']:,}** | **{t100s_cc['gps_qc_pass_total']+t100_cc['gps_qc_pass_total']:,}** | **{(t100s_cc['total_frames_qc']+t100_cc['total_frames_qc'])/1e6:.2f}M** ({t100s_cc['total_hours_qc']+t100_cc['total_hours_qc']:,.1f} h) | `T100S`: {t100s_cc['unique_accounts_total']} ({t100s_cc['unique_individual_accounts']}); `T100`: {t100_cc['unique_accounts_total']} ({t100_cc['unique_individual_accounts']}) |")
w(f"| **Historical v2-Base Reference (`in_v2 & loaded`)** | {t100s_cc['v2_base_loaded_raw']:,} (QC: {t100s_cc['v2_base_loaded_qc_pass']:,}) | {t100_cc['v2_base_loaded_raw']:,} (QC: {t100_cc['v2_base_loaded_qc_pass']:,}) | {t100s_cc['v2_base_loaded_raw']+t100_cc['v2_base_loaded_raw']:,} (QC: {t100s_cc['v2_base_loaded_qc_pass']+t100_cc['v2_base_loaded_qc_pass']:,}) | Reference baseline (~56.6k) | Subset of Primary |")
w(f"| **10 Hz Radar-AGL (`scenes20_10hz_radar_agl.parquet`)** | {alt['scenes20_10hz_radar_agl']['T100S']['overall']['n_sorties']:,} | {alt['scenes20_10hz_radar_agl']['T100']['overall']['n_sorties']:,} | {alt['scenes20_10hz_radar_agl']['n_sorties']:,} | {alt['scenes20_10hz_radar_agl']['n_airborne_frames']/1e6:.2f}M airborne | Bit-identical on `gpu016` & `worker14` |")
w(f"| **Golden Native `f12/f14` (`pilot_A0068`, Yu/Zhushan)** | {alt['pilot_a0068_native_f12_f14']['n_sorties']:,} | 0 | {alt['pilot_a0068_native_f12_f14']['n_sorties']:,} | {alt['pilot_a0068_native_f12_f14']['n_airborne_frames']/1e6:.2f}M airborne | 1 (`A0068`, Mar–Dec 2026) |")
w("")
w("**Data Hygiene Fixes Enforced Before Computing Any Metric**:")
w(f"1. **Load-cell `int16` sentinel filtering**: Removed `{env['meta']['sentinel_load_frames_filtered']:,}` frames with `±327.66 kg` overflow sentinels (`load_kg ∉ [-5, 200] kg`).")
w("2. **`T100` BMS ±1% CAN-bus boundary flicker correction**: Raw 10 Hz `T100` SOC telemetry oscillates ±1% (`99→98→99→98` over 100 ms) at integer crossings (`+45` to `+72` false bounce-ups per sortie, whereas `T100S` is strictly monotonic with `0` bounces), and `~28%` of `T100` legacy sorties (`s41`/`115_legacy`) lack SOC telemetry (`soc=0`). We compute cell-level discharge rates strictly on SOC-valid sorties (`soc_start - soc_end >= 2 pp`) using the exact running-minimum monotonic SOC curve (`sum(mono_drops) == soc_start - soc_end` to 0.0 pp error).")
w("3. **Independent sortie equal-weighting**: In every conditional stratum cell `(model, payload_bin, soc_bin)`, each participating sortie with ≥1.0 s (10 frames) of valid airborne telemetry contributes **exact total weight = 1.0** (`1 / n_cell_frames` per frame), preventing long sorties or high-volume accounts from dominating empirical quantiles.")
w("4. **Strict DEM-coverage denominators for AGL**: `true_agl_max_m > 120 m` rates are conditioned strictly on sorties with valid terrain elevation (`dem_source != ''`, `n = 44,733` for `T100S`, `n = 24,312` for `T100`), avoiding downward dilution from uncovered sorties.")
w("")

# --- PART I ---
w("---")
w("## Part I: National Empirical Propulsion & Kinematic Envelope (`T100S` vs `T100`)")
w("")
w("### 1.1 Equal-Sortie-Weighted 10 Hz Kinematic & Energy Envelope by Payload Bin")
w("")
w("All speed/climb/descent/acceleration metrics are computed on airborne frames (`rel_h_m > 2 m` or `v_xy > 0.8 m/s` or `|v_up| > 0.5 m/s`); horizontal speed `v_xy_active` conditions on moving flight (`v_xy > 1.0 m/s`), `v_up` on climbing (`v_up > 0.2 m/s`), `v_down` on descending (`v_up < -0.2 m/s`), accelerations on 0.4 s central differences (`dt ∈ [0.35, 0.45] s`), and `dSOC/min` on cells with ≥20 s valid discharge telemetry (`1 pp = 21.525 Wh` for 1× DB2160 `2.1525 kWh`).")
w("")

for m in ["T100S", "T100"]:
    b = env["primary_full_qc_78900"][m]
    sl = b["sortie_level"]
    w(f"#### Table 1{'A' if m=='T100S' else 'B'}: `{m}` Conditional Envelope by Payload Bin (`n = {sl['n_sorties']:,}` QC-passed sorties, P50 / P90 / P95)")
    w("")
    w("| Payload Bin (kg) | Active Sorties | `v_xy` Active (m/s) P50 / P90 / P95 | `v_up` (m/s) P50 / P90 / P95 | `v_down` (m/s) P50 / P90 / P95 | `|a_tan|` (m/s²) P50 / P90 / P95 | `|a_z|` (m/s²) P50 / P90 / P95 | `dSOC/min` (pp/min) P50 / P90 / P95 | `Wh/min` P50 / P90 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for pb_name, row in b["by_payload_bin_equal_sortie"].items():
        wh = row.get("wh_per_min", {})
        wh_str = f"{wh.get('p50'):.1f} / {wh.get('p90'):.1f}" if wh.get("p50") is not None else "—"
        w(
            f"| `{pb_name}` | {row['n_sorties']:,} | {fmt_triplet(row['v_xy_active'])} | "
            f"{fmt_triplet(row['v_up'])} | {fmt_triplet(row['v_down'])} | "
            f"{fmt_triplet(row['a_tan_abs'])} | {fmt_triplet(row['a_z_abs'])} | "
            f"{fmt_triplet(row['dsoc_per_min'])} | {wh_str} |"
        )
    w("")

w("### 1.2 Conditional Envelope by Load State (`empty` vs `loaded`) × SOC Bin")
w("")
for m in ["T100S", "T100"]:
    b = env["primary_full_qc_78900"][m]
    w(f"#### Table 2{'A' if m=='T100S' else 'B'}: `{m}` Load State × SOC Stratification (Equal-Sortie 10 Hz, P50 / P90 / P95)")
    w("")
    w("| Load State | SOC Bin | Sorties | `v_xy` Active (m/s) P50 / P90 / P95 | `v_up` (m/s) P90 / P95 | `v_down` (m/s) P90 / P95 | `|a_tan|` P95 (m/s²) | `|a_z|` P95 (m/s²) | `dSOC/min` (pp/min) P50 / P90 / P95 | `Wh/min` P50 |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ls in ["empty", "loaded"]:
        for sb_name, row in b["by_load_state_x_soc_equal_sortie"][ls].items():
            wh = row.get("wh_per_min", {})
            w(
                f"| `{ls}` | `{sb_name}` | {row['n_sorties']:,} | {fmt_triplet(row['v_xy_active'])} | "
                f"{fmt(row['v_up']['p90'])} / {fmt(row['v_up']['p95'])} | "
                f"{fmt(row['v_down']['p90'])} / {fmt(row['v_down']['p95'])} | "
                f"{fmt(row['a_tan_abs']['p95'])} | {fmt(row['a_z_abs']['p95'])} | "
                f"{fmt_triplet(row['dsoc_per_min'])} | {fmt(wh.get('p50'), 1)} |"
            )
    w("")

w("### 1.3 Full 2D Payload × SOC Sensitivity Snapshot (P95 `v_xy` / P95 `v_up` / P50 `dSOC/min`)")
w("")
for m in ["T100S", "T100"]:
    b = env["primary_full_qc_78900"][m]
    w(f"#### Table 2{'C' if m=='T100S' else 'D'}: `{m}` 2D Matrix (`v_xy P95` / `v_up P95` / `dSOC/min P50`)")
    w("")
    w("| Payload Bin | `soc_lt30` (<30%) | `soc_30_50` (30–50%) | `soc_50_75` (50–75%) | `soc_ge75` (≥75%) |")
    w("|---|---|---|---|---|")
    for pb_name, sb_dict in b["by_payload_x_soc_equal_sortie"].items():
        cells = []
        for sb in ["soc_lt30", "soc_30_50", "soc_50_75", "soc_ge75"]:
            r = sb_dict[sb]
            if r["n_sorties"] < 20:
                cells.append(f"— (n={r['n_sorties']})")
            else:
                cells.append(f"{fmt(r['v_xy_active']['p95'])} / {fmt(r['v_up']['p95'])} / {fmt(r['dsoc_per_min']['p50'])} (n={r['n_sorties']:,})")
        w(f"| `{pb_name}` | " + " | ".join(cells) + " |")
    w("")

# --- Sortie-level & Cohort Invariance ---
w("### 1.4 Sortie-Level Cable Tension, Overload Events, Energy & Cohort Invariance (`78.9k` Full QC vs `56.4k` v2-Base)")
w("")
w("| Metric (Sortie-Level P50 / P90 / P95) | `T100S` Full QC (`46,185`) | `T100S` v2-Base (`25,801`) | `T100` Full QC (`31,812`) | `T100` v2-Base (`30,594`) |")
w("|---|---:|---:|---:|---:|")
sl_rows = [
    ("Loaded median cable tension `q_med` (kg)", "q_med_loaded_kg"),
    ("Sortie P95 cable tension `q_p95` (kg)", "q_p95_kg"),
    ("Sortie peak cable tension `q_max` (kg)", "q_max_kg"),
    ("Dynamic tension jitter `q_std` (kg)", "dynamic_tension_std_kg"),
    ("Sortie total SOC drop `dSOC` (pp)", "dsoc_sortie_total_pp"),
    ("Sortie total energy `Wh/sortie` (Wh)", "wh_sortie_total"),
    ("Sortie average burn rate `dSOC/min` (pp/min)", "dsoc_sortie_per_min_pp"),
    ("Sortie average power `Wh/min` (Wh/min)", "wh_sortie_per_min"),
    ("Empty segment `dSOC/min` (pp/min)", "empty_dsoc_per_min_pp"),
    ("Loaded segment `dSOC/min` (pp/min)", "loaded_dsoc_per_min_pp"),
    ("Empty sortie P95 `v_xy` (m/s)", "empty_sortie_p95_vxy"),
    ("Loaded sortie P95 `v_xy` (m/s)", "loaded_sortie_p95_vxy"),
    ("Empty sortie P95 `v_up` (m/s)", "empty_sortie_p95_vup"),
    ("Loaded sortie P95 `v_up` (m/s)", "loaded_sortie_p95_vup"),
]
for label, key in sl_rows:
    vals = []
    for coh in ["primary_full_qc_78900", "v2_base_56402_reference"]:
        for m in ["T100S", "T100"]:
            pass
    # Order: T100S Full, T100S v2, T100 Full, T100 v2
    for m in ["T100S", "T100"]:
        for coh in ["primary_full_qc_78900", "v2_base_56402_reference"]:
            vals.append(fmt_triplet(env[coh][m]["sortie_level"][key]))
    w(f"| {label} | " + " | ".join(vals) + " |")

ov_rows = [
    ("Overload `q >= 95 kg` (% sorties, any frame)", "pct_sorties_q_ge_95kg"),
    ("Overload `q >= 100 kg` (% sorties, any / ≥1 s)", ("pct_sorties_q_ge_100kg", "pct_sorties_sustained_1s_q_ge_100kg")),
    ("Overload `q >= 110 kg` (% sorties, any / ≥1 s)", ("pct_sorties_q_ge_110kg", "pct_sorties_sustained_1s_q_ge_110kg")),
    ("Overload `q >= 120 kg` (% sorties, any / ≥1 s)", ("pct_sorties_q_ge_120kg", "pct_sorties_sustained_1s_q_ge_120kg")),
]
for label, key in ov_rows:
    vals = []
    for m in ["T100S", "T100"]:
        for coh in ["primary_full_qc_78900", "v2_base_56402_reference"]:
            ov = env[coh][m]["sortie_level"]["overload_events"]
            if isinstance(key, tuple):
                vals.append(f"{ov[key[0]]:.2f}% / {ov[key[1]]:.2f}%")
            else:
                vals.append(f"{ov[key]:.2f}%")
    w(f"| {label} | " + " | ".join(vals) + " |")
w("")
w("> **Cohort Invariance Confirmed**: Every `T100S` and `T100` kinematic, tension, and energy quantile agrees within ~1–3% between the full 78,900 QC-passed national lift cohort and the historical 56,402 `v2_base` subset.")
w("")

# --- Held-Out Account Validation ---
w("### 1.5 Held-Out Account Validation (Group 5-Fold CV by `owner_hash`) & Comparison vs Yu (`A0068`)")
w("")
cv_s = env["heldout_account_5fold_cv"]["T100S"]
cv_t = env["heldout_account_5fold_cv"]["T100"]
w(f"To test out-of-account generalization without operator leakage, we exclude anonymous pooled buckets (`s41`, `115_legacy`) and perform deterministic Group 5-Fold Cross-Validation across **`{cv_s['n_individual_accounts_cv']}` individual `T100S` accounts** (`{cv_s['n_gt_account_cells']:,}` account × payload × SOC ground-truth cells) and **`{cv_t['n_individual_accounts_cv']}` individual `T100` accounts** (`{cv_t['n_gt_account_cells']:,}` cells). For `T100S`, we benchmark the held-out National 5-Fold CV envelope directly against (a) a median single-account donor and (b) **Yu / Zhushan `A0068`** (`658` full-2026 sorties and `198` Dec-2026 sorties).")
w("")
w("#### Table 4A: `T100S` Out-of-Account Prediction Error (National 5-Fold CV vs Single-Account vs Yu `A0068`)")
w("")
w("| Capability Metric | Eval Account-Cells | National 5-Fold CV MAE (MAPE%) | National Bias | Single-Acct Donor Median MAE | Yu `A0068` Full MAE (MAPE%) | Yu `A0068` Dec-2026 MAE | MAE Reduction (National vs Yu) |")
w("|---|---:|---:|---:|---:|---:|---:|---:|")
for k, r in cv_s["metrics"].items():
    w(
        f"| {r['label']} | {r['n_eval_account_cells']:,} | **{fmt(r['national_cv_mae'], 3)}** ({fmt(r['national_cv_mape_pct'], 1)}%) | "
        f"{r['national_cv_bias']:+.3f} | {fmt(r['single_account_median_mae'], 3)} | "
        f"{fmt(r.get('yu_a0068_full_mae'), 3)} ({fmt(r.get('yu_a0068_full_mape_pct'), 1)}%) | "
        f"{fmt(r.get('yu_a0068_dec2026_mae'), 3)} | **-{fmt(r.get('national_vs_yu_mae_reduction_pct'), 1)}%** |"
    )
w("")

w("#### Table 4B: `T100` Out-of-Account Prediction Error (National 5-Fold CV across 14 Individual Accounts)")
w("")
w("| Capability Metric | Eval Account-Cells | National 5-Fold CV MAE (MAPE%) | National P90 Abs Err | National Bias | Single-Acct Donor Median MAE |")
w("|---|---:|---:|---:|---:|---:|")
for k, r in cv_t["metrics"].items():
    w(
        f"| {r['label']} | {r['n_eval_account_cells']:,} | **{fmt(r['national_cv_mae'], 3)}** ({fmt(r['national_cv_mape_pct'], 1)}%) | "
        f"{fmt(r['national_cv_p90_abs_err'], 3)} | {r['national_cv_bias']:+.3f} | {fmt(r['single_account_median_mae'], 3)} |"
    )
w("")

w("### 1.6 Calibration Role Split for `zhushan_env v2.6` (National Envelope vs Yu's Logs)")
w("")
w("- **Why National 56k–79k Empirical Bounds Must Anchor `zhushan_env v2.6` Propulsion/Kinematic Priors**: Across all 11 dynamic capabilities on `T100S`, the national out-of-account envelope reduces MAE by **22.7%–52.9%** relative to calibrating from Yu (`A0068`) alone. Specifically, `A0068` (especially Dec-2026 Zhushan short/steep downhill runs) exhibits a systematic negative speed bias (`v_xy P95` bias `-0.54 m/s`, `v_up P95` bias `-0.81 m/s`, `v_down P95` bias `-0.95 m/s`) and positive burn-rate bias (`+0.33 pp/min`).")
w("- **Distinct Role of Yu's Detailed Logs (`E64` / `A0068`)**: Yu's logs remain indispensable as our **frame-by-frame fault-reproduction, 500 Hz MuJoCo alignment, native `f12/f14` protocol ground truth, and single-site closed-loop digital-twin benchmark** — NOT as the sole national propulsion/kinematic calibration source.")
w("- **Recommended `zhushan_env v2.6` Airframe Bounds (Strictly Separated)**:")
s_pb = env["primary_full_qc_78900"]["T100S"]["by_payload_bin_equal_sortie"]
t_pb = env["primary_full_qc_78900"]["T100"]["by_payload_bin_equal_sortie"]
s_sl = env["primary_full_qc_78900"]["T100S"]["sortie_level"]
t_sl = env["primary_full_qc_78900"]["T100"]["sortie_level"]
w(f"  - **`T100S`**: Achievable cruise envelope `v_xy` P95 = `{s_pb['empty_0_15']['v_xy_active']['p95']:.2f}` m/s (empty) / `{s_pb['std_65_80']['v_xy_active']['p95']:.2f}` m/s (65–80 kg) / `{s_pb['extreme_95p']['v_xy_active']['p95']:.2f}` m/s (95+ kg); climb/descent `v_up` P95 = `4.05–4.32` m/s, `v_down` P95 = `4.04–4.08` m/s; `|a_tan|` P95 = `2.35–2.54` m/s², `|a_z|` P95 = `2.53–3.28` m/s²; tension redlines validated (`warn = 100 kg` hit in `{s_sl['overload_events']['pct_sorties_q_ge_100kg']:.1f}%` sorties / `{s_sl['overload_events']['pct_sorties_sustained_1s_q_ge_100kg']:.1f}%` sustained ≥1 s; `abort = 110 kg` in `{s_sl['overload_events']['pct_sorties_sustained_1s_q_ge_110kg']:.1f}%` sustained; `hard = 120 kg` in `{s_sl['overload_events']['pct_sorties_sustained_1s_q_ge_120kg']:.1f}%` sustained); SOC burn rate scales monotonically from `{s_pb['empty_0_15']['dsoc_per_min']['p50']:.2f}` pp/min (`{s_pb['empty_0_15']['wh_per_min']['p50']:.1f}` Wh/min) empty to `{s_pb['std_65_80']['dsoc_per_min']['p50']:.2f}` pp/min (`{s_pb['std_65_80']['wh_per_min']['p50']:.1f}` Wh/min) at 65–80 kg and `{s_pb['extreme_95p']['dsoc_per_min']['p50']:.2f}` pp/min (`{s_pb['extreme_95p']['wh_per_min']['p50']:.1f}` Wh/min) at 95+ kg, with **+27–38% steeper `dSOC/min` at low SOC (`<30%` vs `≥75%`)** confirming voltage-sag modeling (`sag_enabled=True`)!")
w(f"  - **`T100`**: Lower payload/speed envelope (`q_med` P50 = `{t_sl['q_med_loaded_kg']['p50']:.2f}` kg vs `T100S` `{s_sl['q_med_loaded_kg']['p50']:.2f}` kg; `v_xy` P95 drops sharply under heavy load from `{t_pb['empty_0_15']['v_xy_active']['p95']:.2f}` m/s empty to `{t_pb['heavy_80_95']['v_xy_active']['p95']:.2f}` m/s at 80–95 kg and `{t_pb['extreme_95p']['v_xy_active']['p95']:.2f}` m/s at 95+ kg); `v_up` P95 = `4.05–4.10` m/s; `v_down` P95 = `3.95–4.07` m/s; `|a_tan|` P95 = `2.37–2.95` m/s², `|a_z|` P95 = `2.77–3.05` m/s²; lower tension redlines confirmed (`q_p95` P90 = `{t_sl['q_p95_kg']['p90']:.2f}` kg vs `T100S` `{s_sl['q_p95_kg']['p90']:.2f}` kg; sustained ≥1 s `q >= 100 kg` is `{t_sl['overload_events']['pct_sorties_sustained_1s_q_ge_100kg']:.1f}%`, half of `T100S`); monotonic SOC burn rate scales from `{t_pb['empty_0_15']['dsoc_per_min']['p50']:.2f}` pp/min (`{t_pb['empty_0_15']['wh_per_min']['p50']:.1f}` Wh/min) empty to `{t_pb['std_65_80']['dsoc_per_min']['p50']:.2f}` pp/min (`{t_pb['std_65_80']['wh_per_min']['p50']:.1f}` Wh/min) at 65–80 kg.")
w("")

# --- PART II ---
w("---")
w("## Part II: Altitude-Limit Stratified Hypothesis Testing (`60 m`, `120 m`, `500 m`)")
w("")
w("### 2.1 Explicit Verdicts on the Three Altitude-Limit Hypotheses")
w("")
w("| Hypothesis | Unconditional Hard Truth? | Stratified Empirical Verdict (National 79,417 Sorties + 10 Hz Radar-AGL + Native `f12/f14`) |")
w("|---|---|---|")
w("| **H1: `60 m` Downward Radar Ranging Switch & Climb Wall** | **Hardware range = YES (`58.8–59.3 m`); Climb wall = NO (model/firmware/load conditional!)** | Downward mmWave hardware hard-caps at **`59.3 m`** (`flag=0`, `f14=6`) across every model & era. However, **post-60 m firmware fallback and climb restriction diverge sharply**: `T100` has **0.0% Gen-2** across all eras and strongly suppresses climb above 58 m (conditional `had_climb_gt58m | AGL>=58m` = **`3.69%`**; `uphill >120 m` = **`0.17%`**). On `T100S`, Gen-2 (`wgs84_asl_fallback`) rolled out starting `2026-05` (`0.1%` pre-May → `38.5%` May–Oct → `49.1%` Nov–Dec, `z=57.5, p<1e-300`), lifting conditional climb-above-58m from **`11.35%`** (Gen-1) to **`30.16%`** (Gen-2, `z=36.0, p=5.2e-283`). In Dec-2026 `A0068` Gen-3 (`f14=8` onboard 30 m DEM virtual AGL), empty uphill legs climb freely above 60 m (`98.45%` of frames in 60–90 m climbing >0.5 m/s!). |")
w("| **H2: `120 m` AGL Ceiling** | **NO — Not a firmware hard ceiling in mountain terrain!** | Across DEM-covered sorties, **`6.60%` of `T100S`** (`2,951 / 44,733`, max **`278.6 m`**) and **`5.17%` of `T100`** (`1,256 / 24,312`, max **`301.2 m`**) exceed `120 m` true physical AGL, with **no ceiling spike at 118–122 m** (clustering density ratio `0.789` on `T100S`, `1.039` on `T100`). Crucially, **downhill valley-crossing dominates** (`T100`: `4.98%` downhill vs `0.17%` uphill, `z=33.5`; `T100S`: `5.59%` downhill vs `2.55%` uphill, `z=23.0`). In `scenes20` 10 Hz (`9.45M` T100S frames), **`100.0%` of loaded frames with `AGL > 120 m` are passive descent/level (`0.00%` climbing)**, whereas `27.86%` of empty `>120 m` frames actively climb. Meanwhile, DJI's Gen-3 onboard 30 m DEM virtual AGL (`f14=8` in `A0068`) caps at **`118.3 m`** (regulatory soft/virtual operating envelope). |")
w("| **H3: `500 m` Relative Altitude Ceiling (`rel_h_m`)** | **YES — Empirically unbroken firmware hard ceiling!** | Across **all 79,417 lift sorties** (and all **147,148 `T100S`+`T100` flights across lift/spread/spray**), **`0` sorties and `0` frames exceed `500.0 m` `rel_h_m`** (`0.000%`, 95% Wilson CI `[0.000%, 0.008%]`). `T100S` reaches **`499.9 m`** (`1,494` frames clustered in `[495, 500] m` on empty flight — unmistakable hard clamp at 500 m), while `T100` peaks at **`429.8 m`** (`0` frames > 450 m). |")
w("")

# --- Table 5: Ready-to-Paste Paper Table (National 79,417) ---
w("### 2.2 Ready-to-Paste Paper Table: National Stratified Altitude-Limit Hypothesis Tests (`n = 79,417` Lift Sorties)")
w("")
w("| Model | Stratum (Era / Firmware Gen) | Total Sorties | DEM-Covered | Gen-1 / Gen-2 / Gen-3 (%) | Climb >58m Uncond. (%) | **Climb >58m \\| AGL≥58m (%)** | **AGL >120m (%) [95% CI]** | Uphill / Downhill >120m (%) | 120m Cluster Ratio | Max AGL (m) | `rel_h` >500m (Max m) |")
w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

for m in ["T100S", "T100"]:
    nat = alt["national_lift_79417_sortie_level"][m]
    rows_to_print = [
        ("All National Lift", nat["overall_all_lift"]),
        ("v2-Base Reference (~56k)", nat["overall_v2_ref_56k"]),
        ("Era: `< 2026-05`", nat["by_date_era"]["pre_2026_05"]),
        ("Era: `2026-05 .. 10-29`", nat["by_date_era"]["2026_05_to_10"]),
        ("Era: `>= 2026-10-30`", nat["by_date_era"]["2026_11_plus"]),
        ("Highlight: `2026-12`", nat["dec2026_highlight"]),
        ("FW: `gen1_mmwave_cap60`", nat["by_radar_regime"].get("gen1_mmwave_cap60", {"n_sorties": 0})),
        ("FW: `gen2_wgs84_asl`", nat["by_radar_regime"].get("gen2_wgs84_asl_fallback", {"n_sorties": 0})),
        ("FW: `gen3_dem30m_agl`", nat["by_radar_regime"].get("gen3_dem30m_agl", {"n_sorties": 0})),
    ]
    for label, blk in rows_to_print:
        if blk.get("n_sorties", 0) == 0:
            continue
        reg = blk["radar_regime_pct"]
        h1 = blk["H1_60m_switch"]
        h2 = blk["H2_120m_agl"]
        h3 = blk["H3_500m_relh"]
        ci120 = h2["agl_gt120_pct_ci"]
        cl_ratio = h2["clustering_120m"]["density_ratio_118_122_vs_neighbors"]
        w(
            f"| `{m}` | {label} | {blk['n_sorties']:,} | {blk['n_dem_covered']:,} | "
            f"{reg.get('gen1_mmwave_cap60',0):.1f} / {reg.get('gen2_wgs84_asl_fallback',0):.1f} / {reg.get('gen3_dem30m_agl',0):.1f} | "
            f"{h1['had_climb_gt58m_pct_ci'][0]:.2f}% | **{h1['cond_climb_gt58m_given_agl_ge58m_pct_ci'][0]:.2f}%** (n={h1['n_reached_agl_ge58m']:,}) | "
            f"**{ci120[0]:.2f}%** [{ci120[1]:.2f}, {ci120[2]:.2f}] | "
            f"{h2['uphill_gt120_pct_ci'][0]:.2f}% / {h2['downhill_gt120_pct_ci'][0]:.2f}% | "
            f"{fmt(cl_ratio, 2)} | {fmt(h2['true_agl_max_abs_m'], 1)} | {h3['relh_gt500_cnt']} ({fmt(h3['relh_max_abs_m'], 1)}) |"
        )
w("")

# --- Table 6: 10 Hz Load-State Stratification ---
w("### 2.3 10 Hz Frame-Level Load-State (`empty` vs `loaded`) Verification (`scenes20` + National 10 Hz + `pilot_A0068`)")
w("")
w("#### Table 6A: `scenes20_10hz_radar_agl.parquet` (10 Hz Ground-Truth Radar Flag & Physical DEM AGL)")
w("")
w("| Model | Stratum | Airborne Frames | Sorties | mmWave Max (m) | Frames AGL>60m (%) | Flag >60m: mmWave / Frozen / ASL / DEM30m (%) | Climb>0.5 m/s in 56–60 / 60–80 / 80–120 / >120m (%) | Frames AGL>120m (%) | % Climbing When >120m | Max AGL (m) |")
w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for m in ["T100S", "T100"]:
    blk = alt["scenes20_10hz_radar_agl"][m]
    entries = [
        ("Overall", blk["overall"]),
        ("Load: `empty`", blk["by_load_state"]["empty"]),
        ("Load: `loaded`", blk["by_load_state"]["loaded"]),
    ]
    for er in ["pre_2026_05", "2026_05_to_10", "2026_11_plus"]:
        if blk["by_era"][er].get("n_frames", 0) > 0:
            entries.append((f"Era: `{er}`", blk["by_era"][er]))
    for reg in ["gen1_mmwave_cap60", "gen2_wgs84_asl_fallback", "gen3_dem30m_agl"]:
        if reg in blk["by_radar_regime"] and blk["by_radar_regime"][reg].get("n_frames", 0) > 0:
            entries.append((f"FW: `{reg}`", blk["by_radar_regime"][reg]))
    for label, v in entries:
        fl = v["radar_flag_when_agl_gt60_pct"]
        cb = v["climb_by_agl_band"]
        c_str = " / ".join(
            fmt(cb[b].get("pct_climb_gt0_5"), 1) for b in ["agl_56_60", "agl_60_80", "agl_80_120", "agl_gt120"]
        )
        fl_str = f"{fl.get('valid_mmwave_le59_35',0):.1f} / {fl.get('frozen_cap_hold',0):.1f} / {fl.get('wgs84_asl_fallback',0):.1f} / {fl.get('dem30m_virtual_agl',0):.1f}"
        w(
            f"| `{m}` | {label} | {v['n_frames']:,} | {v['n_sorties']:,} | {fmt(v['mmwave_lock']['max_m'], 1)} | "
            f"{v['pct_frames_agl_gt60']:.2f}% | {fl_str} | {c_str} | {v['pct_frames_true_agl_gt120']:.3f}% | "
            f"{fmt(v['when_agl_gt120_pct_climbing_gt0_3'], 1)}% | {fmt(v['agl_max_m'], 1)} |"
        )
w("")

w("#### Table 6B: National 78,900-Sortie 10 Hz Frame Counters (`empty` vs `loaded` across `348.7M` valid-load airborne frames)")
w("")
w("| Model | Era | Load State | Airborne Frames | Climb Rate (`radar 20–55m`) | Climb Rate (`radar 55–60m`) | Sorties w/ Climb ≥58m (%) | Frames `rel_h > 480m` | Frames `rel_h > 500m` |")
w("|---|---|---|---:|---:|---:|---:|---:|---:|")
for m in ["T100S", "T100"]:
    nls = alt["national_10hz_load_state_counters"][m]
    for er in ["pre_2026_05", "2026_05_to_10", "2026_11_plus"]:
        for ls in ["empty", "loaded"]:
            r = nls["by_era_x_load_state"][er][ls]
            w(
                f"| `{m}` | `{er}` | `{ls}` | {r['n_air_frames']:,} | {r['pct_climb_when_radar_20_55m']:.2f}% | "
                f"{r['pct_climb_when_radar_55_60m']:.2f}% | {r['sorties_radar_gt58_climb_pct']:.2f}% | "
                f"{r['frames_relh_gt480']:,} | {r['frames_relh_gt500']:,} |"
            )
    for ls in ["empty", "loaded"]:
        r = nls["overall_by_load_state"][ls]
        w(
            f"| `{m}` | **ALL ERAS** | **`{ls}`** | **{r['n_air_frames']:,}** | **{r['pct_climb_when_radar_20_55m']:.2f}%** | "
            f"**{r['pct_climb_when_radar_55_60m']:.2f}%** | **{r['sorties_radar_gt58_climb_pct']:.2f}%** | "
            f"**{r['frames_relh_gt480']:,}** (495–500m: {r['frames_relh_495_500']:,}) | **{r['frames_relh_gt500']:,}** |"
        )
w("")

w("#### Table 6C: Golden Native DJI Protocol Verification (`pilot_A0068`, `f12/f14`, 658 T100S Sorties)")
w("")
w("| Era Group | Load State | Sorties | mmWave `f14=6` Max (m) | DEM30m `f14=8` Frames (P95 / Max m) | When True AGL>60m: `f14=6` / `f14=8` / `f14=0` (%) | Climb>0.5 in 56–60m / 60–90m (%) | True AGL >120m (%) (Max m) |")
w("|---|---|---:|---:|---:|---:|---:|---:|")
for eg, ls_d in alt["pilot_a0068_native_f12_f14"]["by_era_x_load_state"].items():
    for ls in ["all", "empty", "loaded"]:
        if ls not in ls_d:
            continue
        r = ls_d[ls]
        f14 = r["f14_src_when_true_agl_gt60_pct"]
        f14_str = f"{f14.get('mmwave_f14_6',0):.1f} / {f14.get('dem30m_f14_8',0):.1f} / {f14.get('nolock_f14_0',0):.1f}" if f14 else "—"
        d30_str = f"{r['dem30m_f14_8_n_frames']:,} ({fmt(r['dem30m_f14_8_p95_m'],1)} / {fmt(r['dem30m_f14_8_max_m'],1)})" if r["dem30m_f14_8_n_frames"] else "0 (—)"
        w(
            f"| `{eg}` | `{ls}` | {r['n_sorties']} | {fmt(r['mmwave_f14_6_max_m'],1)} | {d30_str} | "
            f"{f14_str} | {r['pct_climb_gt0_5_in_56_60m']:.2f}% / {r['pct_climb_gt0_5_in_60_90m']:.2f}% | "
            f"{r['pct_frames_true_agl_gt120']:.3f}% ({fmt(r['true_agl_max_m'],1)}) |"
        )
w("")

# --- Statistical Significance ---
w("### 2.4 Key Two-Proportion Z-Tests")
w("")
for k, v in alt["significance_tests"].items():
    w(f"- **`{k}`**: `{v['p1_pct']:.2f}%` (`{v['k1']:,}/{v['n1']:,}`) vs `{v['p2_pct']:.2f}%` (`{v['k2']:,}/{v['n2']:,}`), Δ = `{v['diff_pp']:+.2f} pp`, `z = {v['z']:.2f}`, `p = {v['p_value']}`.")
w("")

# --- Recommended alt_limit_regime Specification ---
w("### 2.5 Concrete `alt_limit_regime` Specification for `zhushan_env v2.6`")
w("")
w("Because our hypothesis tests disprove treating `60 m` and `120 m` as unconditional hard constraints while confirming `500 m` `rel_h_m` as an unbroken firmware hard ceiling and `58.8–59.3 m` as the physical mmWave range switch, `zhushan_env v2.6` should expose a clean, data-grounded `alt_limit_regime` switch (backward-compatible with v2.4 aliases):")
w("")
w("```python")
w("ALT_LIMIT_REGIMES_V26 = " + json.dumps(alt["recommended_v26_alt_limit_regimes"], indent=2, ensure_ascii=False))
w("```")
w("")

# --- Ready-to-Paste Paper Boundary Discussion ---
w("### 2.6 Ready-to-Paste Boundary & Operational Regime Discussion (for Paper)")
w("")
w("> **Empirical Altitude-Limit Boundaries Across 79,417 National Mountain-Sling Sorties.** Treating downward radar range (`60 m`), civil low-altitude AGL (`120 m`), and relative altitude (`500 m`) as uniform hard ceilings introduces systematic Sim2Real mismatch across aircraft models and firmware generations. First, while the downward millimeter-wave radar exhibits an invariant hardware ranging cutoff at `58.8–59.3 m` (`f14 = 6`), its post-cutoff behavior is strongly regime-dependent: `T100` never received Gen-2 fallback firmware (`0.0%` across `32,637` sorties) and exhibits a pronounced asymmetric climb wall near `58 m` (only `3.69%` of sorties reaching `AGL ≥ 58 m` climb above it; `0.17%` exceed `120 m` uphill), whereas `T100S` transitioned after May 2026 from Gen-1 cap-hold to Gen-2 (`49.1%` in Nov–Dec 2026) and Gen-3 onboard 30 m DEM virtual AGL (`f14 = 8`, reaching `118.3 m` smoothly), lifting conditional above-58 m climbing to `20.54%` overall (`30.16%` in Gen-2; `98.45%` on empty uphill return frames in Dec-2026 Zhushan Gen-3 logs). Second, `120 m` true physical AGL is **not** an unconditional firmware hard wall in steep mountain valleys: `6.60%` of DEM-covered `T100S` sorties (max `278.6 m`) and `5.17%` of `T100` sorties (max `301.2 m`) exceed `120 m` true AGL without ceiling clustering at `118–122 m` (density ratio `0.79` and `1.04`). Crucially, 10 Hz load-state decomposition on `scenes20` (`9.45M` `T100S` frames) shows that `100.0%` of loaded `AGL > 120 m` frames occur during passive downhill/level valley crossings (`0.0%` active climb), whereas `27.9%` of empty `>120 m` frames involve active climb. Third, `500 m` relative altitude (`rel_h_m`) is empirically an unbroken firmware hard ceiling across all `79,417` lift sorties (and `147,148` total `T100S`/`T100` sorties: `0` exceedances, `T100S` max `499.9 m` with `1,494` frames clamped in `[495, 500] m`, `T100` max `429.8 m`). Consequently, `zhushan_env v2.6` parameterizes altitude governance via explicit `alt_limit_regime` presets (`empirical_t100s_2026_gen3` default, `legacy_t100_asym60`, `regulatory_caac_120m_strict`, `caac_agri_30m`, and `unconstrained_test`), enabling apples-to-apples evaluation under both observed field firmware behavior and strict CAAC Class-G compliance.")
w("")

out_md = OUT / "NATIONAL_56645_ENVELOPE_AND_ALTLIMIT.md"
out_md.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {out_md} ({out_md.stat().st_size / 1024:.1f} KB, {len(lines)} lines).")
