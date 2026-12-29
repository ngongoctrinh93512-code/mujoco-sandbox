"""Consolidated 7-level V4.5 acceptance auditor aligned with gates.md and V4.3 protocol."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ("T100", "T100S")


def _safe_csv(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _f(v):
    if v is None:
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _fmt(v, n=2):
    x = _f(v)
    return "—" if x is None else f"{x:.{n}f}"


def _pick_geo_row(df: pd.DataFrame, model: str, prefer_terrain=("DSM", "linear")):
    if df is None or df.empty:
        return None
    sub = df[df["model"] == model]
    if sub.empty:
        return None
    if "terrain" in sub.columns:
        for t in prefer_terrain:
            m = sub[sub["terrain"] == t]
            if not m.empty:
                return m.iloc[0].to_dict()
    return sub.iloc[0].to_dict()


def _pick_replay_row(df: pd.DataFrame, model: str, subset="later"):
    if df is None or df.empty:
        return None
    sub = df[(df["model"] == model) & (df["subset"] == subset)]
    if sub.empty:
        return None
    r = sub.iloc[0].to_dict()
    return r if _f(r.get("n")) and _f(r.get("n")) > 0 else None


def _pick_check_row(df: pd.DataFrame, model: str, target: str, method: str, subset="all"):
    if df is None or df.empty:
        return None
    sub = df[
        (df["model"] == model)
        & (df["subset"] == subset)
        & (df["target"] == target)
        & (df["method"] == method)
    ]
    if sub.empty:
        return None
    return sub.iloc[0].to_dict()


def _pick_diag_row(df: pd.DataFrame, model: str):
    if df is None or df.empty:
        return None
    sub = df[df["model"] == model]
    return None if sub.empty else sub.iloc[0].to_dict()


def _wh_stats(df: pd.DataFrame, model: str):
    if df is None or df.empty:
        return None
    if "model" in df.columns:
        sub = df[df["model"] == model]
    else:
        sub = df if model == "T100S" else df.iloc[0:0]
    if sub.empty:
        return None
    out = dict(n=int(len(sub)))
    for leg in ("first", "second"):
        y = sub[f"{leg}_Wh"].astype(float)
        p = sub[f"{leg}_est"].astype(float)
        s_obs = sub[f"{leg}_s"].astype(float)
        s_pred = sub[f"{leg}_time"].astype(float)
        st = sub["student"].astype(float)
        out[f"{leg}_wh_mdape"] = float(100.0 * (p / y - 1.0).abs().median())
        out[f"{leg}_wh_mae"] = float((p - y).abs().mean())
        out[f"{leg}_wh_bias_pct"] = float(100.0 * (p.sum() / y.sum() - 1.0))
        out[f"{leg}_student_wh_mdape"] = float(100.0 * (st / y - 1.0).abs().median())
        out[f"{leg}_time_mdape"] = float(100.0 * (s_pred / s_obs - 1.0).abs().median())
    both_y = pd.concat([sub["first_Wh"], sub["second_Wh"]]).astype(float)
    both_p = pd.concat([sub["first_est"], sub["second_est"]]).astype(float)
    out["combined_wh_mdape"] = float(100.0 * (both_p / both_y - 1.0).abs().median())
    if "Ah_gap_pct" in sub.columns:
        out["ah_gap_median_pct"] = float(sub["Ah_gap_pct"].astype(float).median())
    return out


def _parse_tests_log(path: Path):
    if not path.exists():
        return dict(status="MISSING", ran=0, ok=False, detail="tests.log not found")
    txt = path.read_text(encoding="utf-8", errors="replace")
    m = re.findall(r"Ran\s+(\d+)\s+test", txt)
    ran = sum(int(x) for x in m) if m else 0
    has_ok = bool(re.search(r"(?m)^OK\b", txt))
    has_fail = bool(re.search(r"(?m)^(FAIL|ERROR)\b|FAILED\s*\(", txt))
    ok = ran > 0 and has_ok and not has_fail
    return dict(
        status="PASS" if ok else "FAIL",
        ran=ran,
        ok=ok,
        detail=f"Ran {ran} tests; {'OK' if ok else 'FAILED/INCOMPLETE'}",
    )


def _v44_ref(v45_check, v44_check, model, target, subset="all"):
    r = _pick_check_row(v45_check, model, target, "v44", subset)
    if r is not None:
        return r
    return _pick_check_row(v44_check, model, target, "pred", subset)


def audit_model(model: str, data: dict, v44: dict):
    levels = {}

    # --- L1: Route shape ---
    g281 = _pick_geo_row(data["geo_281"], model)
    g24 = _pick_geo_row(data["geo"], model)
    r281 = _pick_replay_row(data["replay_281"], model, "later")
    r24 = _pick_replay_row(data["replay"], model, "later")
    g_prim = g281 or g24
    r_prim = r281 or r24
    l1_checks = {}
    if g_prim is None or r_prim is None:
        l1_status = "INSUFFICIENT_DATA"
    else:
        for tag, g in [("geo_281", g281), ("geo_24", g24)]:
            if g is None:
                continue
            cross = _f(g.get("mean_cross_m", g.get("cross_m")))
            path_ape = _f(g.get("path_ape_pct"))
            z_mae = _f(g.get("mean_shape_z_m", g.get("shape_z_m")))
            l1_checks[f"{tag}_first_cross_m<=5"] = cross is not None and cross <= 5.0
            l1_checks[f"{tag}_path_ape<=10"] = path_ape is not None and path_ape <= 10.0
            l1_checks[f"{tag}_shape_z_mae<=10"] = z_mae is not None and z_mae <= 10.0
        for tag, r in [("replay_281", r281), ("replay_24", r24)]:
            if r is None:
                continue
            rcross = _f(r.get("cross_m"))
            l1_checks[f"{tag}_later_cross_m<=2"] = rcross is not None and rcross <= 2.0
        l1_status = "PASS" if all(l1_checks.values()) else "FAIL"
    levels["L1_route_shape"] = dict(
        status=l1_status,
        checks=l1_checks,
        metrics=dict(
            geo_281=g281,
            geo_24=g24,
            replay_281=r281,
            replay_24=r24,
            true_agl_clearance="UNKNOWN (dem/reference altitude unverified)",
        ),
    )

    # --- L2: Second-by-second kinematics ---
    l2_checks = {}
    phase_cols = [c for c in ("phase_mdape_pct", "phase_duration_mdape") if g_prim and c in g_prim]
    if g_prim is None:
        l2_status = "INSUFFICIENT_DATA"
    else:
        for tag, g in [("geo_281", g281), ("geo_24", g24)]:
            if g is None:
                continue
            vxy = _f(g.get("mean_speed_ms", g.get("clock_speed_ms")))
            vz = _f(g.get("mean_vz_ms", g.get("clock_vz_ms")))
            l2_checks[f"{tag}_horiz_speed_mae<=2"] = vxy is not None and vxy <= 2.0
            l2_checks[f"{tag}_vert_speed_mae<=1"] = vz is not None and vz <= 1.0
            if phase_cols:
                pm = _f(g.get(phase_cols[0]))
                l2_checks[f"{tag}_phase_mdape<=20"] = pm is not None and pm <= 20.0
        if not all(l2_checks.values()):
            l2_status = "FAIL"
        elif not phase_cols:
            l2_status = "INSUFFICIENT_DATA"
        else:
            l2_status = "PASS"
    levels["L2_kinematics"] = dict(
        status=l2_status,
        checks=l2_checks,
        phase_timestamps_verified=bool(phase_cols),
        metrics=dict(geo_281=g281, geo_24=g24),
    )

    # --- L3: Single lap (time, Wh, bundle mass) ---
    wh = _wh_stats(data["wh_pairs"], model)
    diag = _pick_diag_row(data["diag"], model)
    l3_checks = {}
    if wh is not None:
        l3_checks["first_wh_mdape<=12"] = wh["first_wh_mdape"] <= 12.0
        l3_checks["second_wh_mdape<=12"] = wh["second_wh_mdape"] <= 12.0
        l3_checks["first_time_mdape<=10"] = wh["first_time_mdape"] <= 10.0
        l3_checks["second_time_mdape<=10"] = wh["second_time_mdape"] <= 10.0
    if g281 is not None and _f(g281.get("return_ape_pct")) is not None:
        l3_checks["geo_281_return_time_mdape<=10"] = _f(g281["return_ape_pct"]) <= 10.0
    if g24 is not None and _f(g24.get("return_ape_pct")) is not None:
        l3_checks["geo_24_return_time_mdape<=10"] = _f(g24["return_ape_pct"]) <= 10.0
    if diag is not None and _f(diag.get("kg_per_lap_bias_pct")) is not None:
        l3_checks["daily_mean_kg_bias_abs<=5"] = abs(_f(diag["kg_per_lap_bias_pct"])) <= 5.0
    if l3_checks and not all(l3_checks.values()):
        l3_status = "FAIL"
    elif wh is None:
        l3_status = "INSUFFICIENT_DATA"
    else:
        l3_status = "PASS"
    levels["L3_single_lap"] = dict(
        status=l3_status,
        checks=l3_checks,
        wh_pairs=wh,
        wh_evidence=("PRESENT" if wh is not None else "INSUFFICIENT_DATA (no V*I Wh pairs)"),
        per_lap_scale_truth="INSUFFICIENT_DATA (daily-mean proxy only)",
    )

    # --- L4: Single battery ---
    l4_checks = {}
    if diag is None or _f(diag.get("laps_per_sortie_mae")) is None:
        l4_status = "INSUFFICIENT_DATA"
    else:
        l4_checks["sortie_proxy_laps_mae<=0.5"] = _f(diag["laps_per_sortie_mae"]) <= 0.5
        l4_status = "FAIL" if not all(l4_checks.values()) else "INSUFFICIENT_DATA"
    levels["L4_single_battery"] = dict(
        status=l4_status,
        checks=l4_checks,
        metrics=dict(
            laps_per_sortie_mae=_f(diag.get("laps_per_sortie_mae")) if diag else None,
            obs_45_pct=_f(diag.get("obs_45_pct")) if diag else None,
            pred_45_pct=_f(diag.get("pred_45_pct")) if diag else None,
            battery_id_truth="INSUFFICIENT_DATA (missing battery serial IDs & continuous discharge Wh)",
        ),
    )

    # --- L5: Single machine-day ---
    c_laps = _pick_check_row(data["check"], model, "laps", "pred")
    c_s = _pick_check_row(data["check"], model, "s", "pred")
    c_pp = _pick_check_row(data["check"], model, "pp", "pred")
    c_sort = _pick_check_row(data["check"], model, "sorties", "pred")
    l5_checks = {}
    if not (c_laps and c_s and c_pp):
        l5_status = "INSUFFICIENT_DATA"
    else:
        l5_checks["laps_mdape<=10"] = _f(c_laps["mdape_pct"]) <= 10.0
        l5_checks["s_mdape<=10"] = _f(c_s["mdape_pct"]) <= 10.0
        l5_checks["pp_proxy_mdape<=10"] = _f(c_pp["mdape_pct"]) <= 10.0
        soc_accts = int(_f(c_pp["accounts"]) or 0)
        if not all(l5_checks.values()):
            l5_status = "FAIL"
        elif soc_accts < 10:
            l5_status = "INSUFFICIENT_DATA"
        else:
            l5_status = "PASS"
    levels["L5_machine_day"] = dict(
        status=l5_status,
        checks=l5_checks,
        daily_wh_verified=False,
        note="SOC drop sum is a proxy diagnostic; whole-day V*I Wh meters absent.",
        metrics=dict(
            laps=c_laps,
            sorties=c_sort,
            s=c_s,
            pp=c_pp,
            over_budget_days=int(_f(diag.get("over_budget_days")) or 0) if diag else None,
        ),
    )

    # --- L6: Cross-site, buffer, and temporal transfer ---
    b_pp = _pick_check_row(data["buf_check"], model, "pp", "pred")
    f_pp = _pick_check_row(data["fwd_check"], model, "pp", "pred")
    l6_checks = {}
    holdouts = [("main", c_pp), ("buffer", b_pp), ("forward", f_pp)]
    for tag, row in holdouts:
        if row is None or _f(row.get("n")) == 0:
            continue
        l6_checks[f"{tag}_pp_mdape<=15"] = _f(row["mdape_pct"]) <= 15.0
        l6_checks[f"{tag}_pp_abs_sum_bias<=5"] = abs(_f(row["sum_bias_pct"])) <= 5.0
    soc_accts_main = int(_f(c_pp["accounts"]) or 0) if c_pp else 0
    if not l6_checks:
        l6_status = "INSUFFICIENT_DATA"
    elif not all(l6_checks.values()):
        l6_status = "FAIL"
    elif f_pp is None or soc_accts_main < 10:
        l6_status = "INSUFFICIENT_DATA"
    else:
        l6_status = "PASS"
    levels["L6_cross_transfer"] = dict(
        status=l6_status,
        checks=l6_checks,
        metrics=dict(main_pp=c_pp, buffer_pp=b_pp, forward_pp=f_pp),
    )

    # --- L7: Uncertainty and gain vs student ---
    l7_checks = {}
    if diag is None or c_pp is None:
        l7_status = "INSUFFICIENT_DATA"
    else:
        for k in ("laps", "sorties", "s", "pp"):
            cov = _f(diag.get(f"{k}_coverage"))
            l7_checks[f"{k}_coverage_85_95"] = cov is not None and 85.0 <= cov <= 95.0
        soc_accts = int(_f(c_pp.get("accounts")) or 0)
        imp = _f(c_pp.get("improvement_pct"))
        ci_hi = _f(c_pp.get("delta_ci_hi"))
        if soc_accts >= 10:
            l7_checks["pp_mae_improvement>=10pct"] = imp is not None and imp >= 10.0
            l7_checks["pp_delta_ci_hi<0"] = ci_hi is not None and ci_hi < 0.0
        if not all(l7_checks.values()):
            l7_status = "FAIL"
        elif soc_accts < 10:
            l7_status = "INSUFFICIENT_DATA"
        else:
            l7_status = "PASS"
    levels["L7_uncertainty_and_gain"] = dict(
        status=l7_status,
        checks=l7_checks,
        metrics=dict(
            diag=diag,
            pp=c_pp,
            buffer_diag=_pick_diag_row(data["buf_diag"], model),
            forward_diag=_pick_diag_row(data["fwd_diag"], model),
        ),
    )

    statuses = [v["status"] for v in levels.values()]
    if "FAIL" in statuses:
        model_verdict = "FAIL"
    elif "INSUFFICIENT_DATA" in statuses:
        model_verdict = "INSUFFICIENT_DATA"
    else:
        model_verdict = "PASS"
    return model_verdict, levels


def build_report(base: Path, v44_dir: Path):
    data = dict(
        geo=_safe_csv(base / "geo_summary.csv"),
        geo_281=_safe_csv(base / "geo_281_summary.csv"),
        replay=_safe_csv(base / "replay_summary.csv"),
        replay_281=_safe_csv(base / "replay_281_summary.csv"),
        wh_pairs=_safe_csv(base / "wh_pairs.csv"),
        energy_split=_safe_csv(base / "energy_split.csv"),
        diag=_safe_csv(base / "diagnostics.csv"),
        buf_diag=_safe_csv(base / "buffer" / "diagnostics.csv"),
        fwd_diag=_safe_csv(base / "forward" / "diagnostics.csv"),
        check=_safe_csv(base / "check_summary.csv"),
        buf_check=_safe_csv(base / "buffer" / "check_summary.csv"),
        fwd_check=_safe_csv(base / "forward" / "check_summary.csv"),
        accounts=_safe_csv(base / "accounts.csv"),
        daily=_safe_csv(base / "daily.csv"),
        wh_extra=_safe_csv(base / "wh_extra_audit.csv"),
    )
    v44 = dict(
        geo=_safe_csv(v44_dir / "geo_summary.csv"),
        replay=_safe_csv(v44_dir / "replay_summary.csv"),
        wh_pairs=_safe_csv(v44_dir / "wh_pairs.csv"),
        energy_split=_safe_csv(v44_dir / "energy_split.csv"),
        diag=_safe_csv(v44_dir / "diagnostics.csv"),
        check=_safe_csv(v44_dir / "check_summary.csv"),
        buf_check=_safe_csv(v44_dir / "buffer" / "check_summary.csv"),
        fwd_check=_safe_csv(v44_dir / "forward" / "check_summary.csv"),
    )
    tests_info = _parse_tests_log(base / "tests.log")

    # Accounts coverage audit (fixing V4.3/V4.4 omission)
    acc_audit = {}
    if data["accounts"] is not None:
        for m in MODELS:
            sub = data["accounts"][data["accounts"]["model"] == m]
            acc_audit[m] = dict(
                accounts=int(sub["account"].nunique()),
                soc_accounts=int((sub["n_soc"] > 0).sum()) if "n_soc" in sub.columns else int(sub["mae_pp"].notna().sum()),
            )
    else:
        acc_audit = {m: dict(accounts=0, soc_accounts=0) for m in MODELS}

    model_verdicts = {}
    model_levels = {}
    for m in MODELS:
        mv, lv = audit_model(m, data, v44)
        model_verdicts[m] = mv
        model_levels[m] = lv

    # Safety & conservation audit across daily CSVs
    forbidden_cols = {"margin_above_reserve_pp", "predicted_remaining_unclipped"}
    safety_issues = []
    for name in ("daily.csv", "buffer/daily.csv", "forward/daily.csv"):
        df_d = _safe_csv(base / name)
        if df_d is None:
            continue
        bad_cols = sorted(forbidden_cols & set(df_d.columns))
        if bad_cols:
            safety_issues.append(f"{name} contains forbidden columns {bad_cols}")
        if {"pred_kg", "target_kg"}.issubset(df_d.columns):
            max_err = float((df_d["pred_kg"] - df_d["target_kg"]).abs().max())
            if max_err > 0.001 + 1e-9:
                safety_issues.append(f"{name} mass conservation violation {max_err:.6f} kg")
    safety_status = "FAIL" if safety_issues else "PASS"

    # NEVER pass overall if T100 fails!
    if "FAIL" in (model_verdicts["T100"], model_verdicts["T100S"]) or tests_info["status"] == "FAIL" or safety_status == "FAIL":
        overall = "FAIL"
    elif "INSUFFICIENT_DATA" in (model_verdicts["T100"], model_verdicts["T100S"]) or tests_info["status"] != "PASS":
        overall = "INSUFFICIENT_DATA"
    else:
        overall = "PASS"

    # Build fixed70 ablation summary if daily.csv has fixed70_*
    fixed70_summary = {}
    if data["daily"] is not None and all(f"fixed70_{k}" in data["daily"].columns for k in ("laps", "sorties", "s", "pp")):
        for m, g in data["daily"].groupby("model"):
            soc_g = g.dropna(subset=["obs_pp"])
            fixed70_summary[str(m)] = dict(
                laps_mdape_pct=float(100 * (g.fixed70_laps / g.obs_laps - 1).abs().median()),
                s_mdape_pct=float(100 * (g.fixed70_s / g.obs_s - 1).abs().median()),
                pp_mdape_pct=float(100 * (soc_g.fixed70_pp / soc_g.obs_pp - 1).abs().median()) if len(soc_g) else None,
                pp_mae=float((soc_g.fixed70_pp - soc_g.obs_pp).abs().mean()) if len(soc_g) else None,
            )

    audit_obj = dict(
        overall_verdict=overall,
        model_verdicts=model_verdicts,
        tests=tests_info,
        accounts_audit=acc_audit,
        levels=model_levels,
        safety_audit=dict(status=safety_status, issues=safety_issues),
        fixed70_ablation=fixed70_summary,
    )
    (base / "v45_audit.json").write_text(json.dumps(audit_obj, indent=2, default=str), encoding="utf-8")

    # Render V45_ACCEPTANCE_REPORT.md
    lines = [
        "# V4.5 七级验收审计报告",
        "",
        f"- **综合结论 (`OVERALL`)**：`{overall}`",
        f"- **T100 结论**：`{model_verdicts['T100']}`",
        f"- **T100S 结论**：`{model_verdicts['T100S']}`",
        f"- **单元测试 (`tests.log`)**：`{tests_info['status']}`（{tests_info['detail']}）",
        f"- **合规与质量守恒 (`safety_audit`)**：`{safety_status}`（禁含安全裕度输出；克级质量守恒）",
        f"- **账号全覆盖审计 (`accounts.csv`)**：T100 `{acc_audit['T100']['accounts']}` 个账号（含电量 `{acc_audit['T100']['soc_accounts']}` 个），"
        f"T100S `{acc_audit['T100S']['accounts']}` 个账号（含电量 `{acc_audit['T100S']['soc_accounts']}` 个）",
        "",
        "> 规则说明：按 `gates.md` 冻结阈值分机型（`T100` / `T100S`）独立审计 L1–L7；任一可核子门未达标即判 `FAIL`，缺失真实仪器观测（如 T100 实测 V×I Wh、独立电池编号、整日实测 Wh 表计、分阶段独立事件时标）记为 `INSUFFICIENT_DATA`；**`T100` 未通过时综合结论绝不放行通过**。",
        "",
        "## 1. 分机型七级验收矩阵（L1–L7）",
        "",
        "| 层级 | 冻结门槛 | T100 结论 | T100 关键实测/细节 | T100S 结论 | T100S 关键实测/细节 |",
        "|---|---|---|---|---|---|",
    ]

    level_specs = [
        ("L1_route_shape", "L1 航线形状", "首趟横偏≤5m，复飞≤2m，航程MdAPE≤10%，相对高MAE≤10m"),
        ("L2_kinematics", "L2 逐秒运动", "水平≤2m/s，垂向≤1m/s，分阶段时长MdAPE≤20%"),
        ("L3_single_lap", "L3 单趟", "时长MdAPE≤10%，单趟Wh MdAPE≤12%，|均重偏差|≤5%"),
        ("L4_single_battery", "L4 一块电池", "完整放电趟数MAE≤0.5，运量/Wh MdAPE≤10%（需电池编号）"),
        ("L5_machine_day", "L5 单机单日", "趟数/时长/SOC代理(日Wh) MdAPE≤10%"),
        ("L6_cross_transfer", "L6 跨场迁移", "新山场/Buffer/前瞻 Wh(SOC代理) MdAPE≤15%，|累计偏差|≤5%"),
        ("L7_uncertainty_and_gain", "L7 不确定性与增益", "90%区间覆盖85%–95%，日SOC MAE降幅≥10%且95%CI上界<0"),
    ]

    def _level_brief(m, key):
        lv = model_levels[m][key]
        if key == "L1_route_shape":
            g = lv["metrics"]["geo_281"] or lv["metrics"]["geo_24"]
            r = lv["metrics"]["replay_281"] or lv["metrics"]["replay_24"]
            if not g or not r:
                return "缺航线/复飞汇总"
            return (
                f"首趟横偏 {_fmt(g.get('mean_cross_m', g.get('cross_m')))}m, "
                f"高MAE {_fmt(g.get('mean_shape_z_m', g.get('shape_z_m')))}m, "
                f"航程 {_fmt(g.get('path_ape_pct'))}%, 复飞横偏 {_fmt(r.get('cross_m'))}m"
            )
        if key == "L2_kinematics":
            g = lv["metrics"]["geo_281"] or lv["metrics"]["geo_24"]
            if not g:
                return "缺逐秒汇总"
            return (
                f"Vxy {_fmt(g.get('mean_speed_ms', g.get('clock_speed_ms')))}m/s, "
                f"Vz {_fmt(g.get('mean_vz_ms', g.get('clock_vz_ms')))}m/s, "
                f"覆盖 {_fmt(g.get('pooled_coverage_pct'))}%（缺分阶段事件时标）"
            )
        if key == "L3_single_lap":
            wh = lv["wh_pairs"]
            g = (model_levels[m]["L1_route_shape"]["metrics"]["geo_281"]
                 or model_levels[m]["L1_route_shape"]["metrics"]["geo_24"])
            ret = _fmt(g.get("return_ape_pct")) if g else "—"
            if not wh:
                return f"无实测V×I Wh（T100缺表计）；首趟返回时长MdAPE {ret}%"
            return f"首/次趟Wh {_fmt(wh['first_wh_mdape'])}% / {_fmt(wh['second_wh_mdape'])}%，时长 {_fmt(wh['first_time_mdape'])}% / {_fmt(wh['second_time_mdape'])}%"
        if key == "L4_single_battery":
            mt = lv["metrics"]
            return f"架次proxy趟数MAE {_fmt(mt['laps_per_sortie_mae'])}，4-5趟比例 {_fmt(mt['pred_45_pct'])}% vs 实测 {_fmt(mt['obs_45_pct'])}%（缺电池编号）"
        if key == "L5_machine_day":
            mt = lv["metrics"]
            if not (mt["laps"] and mt["s"] and mt["pp"]):
                return "缺日汇总"
            return (
                f"趟 {_fmt(mt['laps']['mdape_pct'])}%, 时长 {_fmt(mt['s']['mdape_pct'])}%, "
                f"SOC {_fmt(mt['pp']['mdape_pct'])}%（{int(mt['pp']['accounts'])}账号）"
            )
        if key == "L6_cross_transfer":
            mt = lv["metrics"]
            parts = []
            for tag, label in [("main_pp", "留出"), ("buffer_pp", "1km"), ("forward_pp", "前瞻")]:
                row = mt[tag]
                parts.append(f"{label} {_fmt(row['mdape_pct'])}%/{_fmt(row['sum_bias_pct'])}%" if row else f"{label} 无支撑")
            return "; ".join(parts)
        if key == "L7_uncertainty_and_gain":
            dg, pp = lv["metrics"]["diag"], lv["metrics"]["pp"]
            if not dg or not pp:
                return "缺区间/检验汇总"
            return (
                f"覆盖(趟/架/时/电) {_fmt(dg.get('laps_coverage'),1)}/{_fmt(dg.get('sorties_coverage'),1)}/"
                f"{_fmt(dg.get('s_coverage'),1)}/{_fmt(dg.get('pp_coverage'),1)}%；"
                f"降幅 {_fmt(pp.get('improvement_pct'))}%，CI上界 {_fmt(pp.get('delta_ci_hi'))}"
            )
        return "—"

    for key, title, gate in level_specs:
        lines.append(
            f"| {title} | {gate} | `{model_levels['T100'][key]['status']}` | {_level_brief('T100', key)} | "
            f"`{model_levels['T100S'][key]['status']}` | {_level_brief('T100S', key)} |"
        )

    # --- Side-by-side V4.5 vs V4.4 vs Student: Main, Buffer, Forward ---
    lines += [
        "",
        "## 2. 日尺度主指标横向对比（V4.5 vs V4.4 vs 学生基准，all 全体机日）",
        "",
        "| 留出方案 | 机型 | 指标 | n / 账号 | V4.5 MAE | V4.4 MAE | 学生 MAE | V4.5 MdAPE% | V4.4 MdAPE% | 学生 MdAPE% | V4.5 累计偏差% | V4.5 vs 学生 MAE差 [95%CI] | V4.5 vs V4.4 MAE差 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scheme, df_cur, df_v44_ref in [
        ("主留出(账号)", data["check"], v44["check"]),
        ("1km空间隔离", data["buf_check"], v44["buf_check"]),
        ("80/20时间前瞻", data["fwd_check"], v44["fwd_check"]),
    ]:
        for m in MODELS:
            for tgt in ("laps", "sorties", "s", "pp"):
                r_p = _pick_check_row(df_cur, m, tgt, "pred")
                if r_p is None:
                    continue
                r_s = _pick_check_row(df_cur, m, tgt, "student")
                r_v = _v44_ref(df_cur, df_v44_ref, m, tgt)
                ci = f"{_fmt(r_p['delta_mae'])} [{_fmt(r_p['delta_ci_lo'])}, {_fmt(r_p['delta_ci_hi'])}]"
                dv = _fmt(r_v["delta_mae"]) if (r_v and _f(r_v.get("delta_mae")) is not None) else (
                    _fmt(_f(r_p["mae"]) - _f(r_v["mae"])) if r_v else "—"
                )
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            scheme,
                            m,
                            tgt,
                            f"{int(r_p['n'])} / {int(r_p['accounts'])}",
                            _fmt(r_p["mae"]),
                            _fmt(r_v["mae"]) if r_v else "—",
                            _fmt(r_s["mae"]) if r_s else "—",
                            _fmt(r_p["mdape_pct"]),
                            _fmt(r_v["mdape_pct"]) if r_v else "—",
                            _fmt(r_s["mdape_pct"]) if r_s else "—",
                            _fmt(r_p["sum_bias_pct"]),
                            ci,
                            dv,
                        ]
                    )
                    + " |"
                )

    # --- Fixed-70 Ablation ---
    if fixed70_summary:
        lines += [
            "",
            "## 3. Fixed-70 kg/趟 消融对照（无事后泄漏）",
            "",
            "| 机型 | V4.5 趟数 MdAPE% | Fixed70 趟数 MdAPE% | V4.5 时长 MdAPE% | Fixed70 时长 MdAPE% | V4.5 SOC MdAPE% | Fixed70 SOC MdAPE% |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for m in MODELS:
            if m not in fixed70_summary:
                continue
            r_laps = _pick_check_row(data["check"], m, "laps", "pred")
            r_s = _pick_check_row(data["check"], m, "s", "pred")
            r_pp = _pick_check_row(data["check"], m, "pp", "pred")
            f70 = fixed70_summary[m]
            lines.append(
                f"| {m} | {_fmt(r_laps['mdape_pct'] if r_laps else None)} | {_fmt(f70['laps_mdape_pct'])} | "
                f"{_fmt(r_s['mdape_pct'] if r_s else None)} | {_fmt(f70['s_mdape_pct'])} | "
                f"{_fmt(r_pp['mdape_pct'] if r_pp else None)} | {_fmt(f70['pp_mdape_pct'])} |"
            )

    # --- Uncertainty & PI Coverage: V4.5 vs V4.4 ---
    lines += [
        "",
        "## 4. 90% 预测区间覆盖与结构诊断（V4.5 vs V4.4）",
        "",
        "| 机型 | 指标 | V4.5 覆盖% (宽度) | V4.4 覆盖% (宽度) | 4-5趟比例 V4.5 / V4.4 / 实测 (%) | 每架次趟数MAE V4.5 / V4.4 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for m in MODELS:
        d45 = _pick_diag_row(data["diag"], m)
        d44 = _pick_diag_row(v44["diag"], m)
        for k in ("laps", "sorties", "s", "pp"):
            v45_s = f"{_fmt(d45.get(k+'_coverage'))}% ({_fmt(d45.get(k+'_width'))})" if d45 else "—"
            v44_s = f"{_fmt(d44.get(k+'_coverage'))}% ({_fmt(d44.get(k+'_width'))})" if d44 else "—"
            r45 = (
                f"{_fmt(d45.get('pred_45_pct'))} / {_fmt(d44.get('pred_45_pct') if d44 else None)} / {_fmt(d45.get('obs_45_pct'))}"
                if (k == "laps" and d45)
                else "—"
            )
            lps = (
                f"{_fmt(d45.get('laps_per_sortie_mae'))} / {_fmt(d44.get('laps_per_sortie_mae') if d44 else None)}"
                if (k == "laps" and d45)
                else "—"
            )
            lines.append(f"| {m} | {k} | {v45_s} | {v44_s} | {r45} | {lps} |")

    # --- Geometry, Kinematics, Replay & Single-Lap Wh ---
    lines += [
        "",
        "## 5. 航线几何、复飞与单趟实测 Wh 对照（V4.5 vs V4.4 vs 学生）",
        "",
        "| 数据集 | 机型 | 指标口径 | V4.5 | V4.4 | 学生基准 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for m in MODELS:
        g45_281 = _pick_geo_row(data["geo_281"], m)
        g45_24 = _pick_geo_row(data["geo"], m)
        g44_24 = _pick_geo_row(v44["geo"], m)
        r45_281 = _pick_replay_row(data["replay_281"], m, "later")
        r45_24 = _pick_replay_row(data["replay"], m, "later")
        r44_24 = _pick_replay_row(v44["replay"], m, "later")
        if g45_24 or g45_281:
            gshow = g45_281 or g45_24
            tag = "281日志首趟" if g45_281 else "24开发首趟"
            lines.append(
                f"| {tag} | {m} | 横偏 / 相对高MAE / Vxy / Vz / 航程% | "
                f"{_fmt(gshow.get('mean_cross_m', gshow.get('cross_m')))}m / {_fmt(gshow.get('mean_shape_z_m'))}m / "
                f"{_fmt(gshow.get('mean_speed_ms'))} / {_fmt(gshow.get('mean_vz_ms'))} / {_fmt(gshow.get('path_ape_pct'))}% | "
                f"{_fmt(g44_24.get('mean_cross_m') if g44_24 else None)}m / {_fmt(g44_24.get('mean_shape_z_m') if g44_24 else None)}m / "
                f"{_fmt(g44_24.get('mean_speed_ms') if g44_24 else None)} / {_fmt(g44_24.get('mean_vz_ms') if g44_24 else None)} / {_fmt(g44_24.get('path_ape_pct') if g44_24 else None)}% | — |"
            )
        if g45_281 and g45_24:
            lines.append(
                f"| 24开发首趟 | {m} | 横偏 / 相对高MAE / Vxy / Vz / 返回时差% | "
                f"{_fmt(g45_24.get('mean_cross_m'))}m / {_fmt(g45_24.get('mean_shape_z_m'))}m / "
                f"{_fmt(g45_24.get('mean_speed_ms'))} / {_fmt(g45_24.get('mean_vz_ms'))} / {_fmt(g45_24.get('return_ape_pct'))}% | "
                f"{_fmt(g44_24.get('mean_cross_m') if g44_24 else None)}m / {_fmt(g44_24.get('mean_shape_z_m') if g44_24 else None)}m / "
                f"{_fmt(g44_24.get('mean_speed_ms') if g44_24 else None)} / {_fmt(g44_24.get('mean_vz_ms') if g44_24 else None)} / {_fmt(g44_24.get('return_ape_pct') if g44_24 else None)}% | — |"
            )
        if r45_24 or r45_281:
            rshow = r45_281 or r45_24
            tag = "281复飞(later)" if r45_281 else "24复飞(later)"
            lines.append(
                f"| {tag} | {m} | 横偏 / 高度MAE / 时差% | "
                f"{_fmt(rshow.get('cross_m'))}m / {_fmt(rshow.get('height_m'))}m / {_fmt(rshow.get('time_mdape'))}% | "
                f"{_fmt(r44_24.get('cross_m') if r44_24 else None)}m / {_fmt(r44_24.get('height_m') if r44_24 else None)}m / {_fmt(r44_24.get('time_mdape') if r44_24 else None)}% | — |"
            )
        w45 = _wh_stats(data["wh_pairs"], m)
        w44 = _wh_stats(v44["wh_pairs"], m)
        if w45:
            lines.append(
                f"| 单趟V×I积分(n={w45['n']}) | {m} | 首趟/次趟 Wh MdAPE% | "
                f"{_fmt(w45['first_wh_mdape'])}% / {_fmt(w45['second_wh_mdape'])}% | "
                f"{_fmt(w44['first_wh_mdape'] if w44 else None)}% / {_fmt(w44['second_wh_mdape'] if w44 else None)}% | "
                f"{_fmt(w45['first_student_wh_mdape'])}% / {_fmt(w45['second_student_wh_mdape'])}% |"
            )
        else:
            lines.append(f"| 单趟V×I积分 | {m} | 首趟/次趟 Wh MdAPE% | INSUFFICIENT_DATA | INSUFFICIENT_DATA | — |")

    if data["energy_split"] is not None and not data["energy_split"].empty:
        lines += [
            "",
            "## 6. 单趟 Wh 误差分解 (`energy_split.csv`)",
            "",
            "| 趟次 | n | V4.5 Wh MdAPE% | 真实时长诊断 MdAPE% | 平均误差 Wh | 时长贡献 Wh | 功率贡献 Wh |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for _, row in data["energy_split"].iterrows():
            lines.append(
                f"| {row['leg']} | {int(row['n'])} | {_fmt(row['pred_mdape'])} | "
                f"{_fmt(row['diagnostic_true_time_mdape'])} | {_fmt(row['mean_error_wh'])} | "
                f"{_fmt(row['clock_wh'])} | {_fmt(row['rate_wh'])} |"
            )

    (base / "V45_ACCEPTANCE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"V4.5 audit complete: OVERALL={overall} (T100={model_verdicts['T100']}, T100S={model_verdicts['T100S']})", flush=True)
    return audit_obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("."))
    parser.add_argument("--v44-dir", type=Path, default=None)
    args = parser.parse_args()
    base = args.dir.resolve()
    v44_dir = args.v44_dir.resolve() if args.v44_dir else (base.parent / "dayplan")
    build_report(base, v44_dir)
