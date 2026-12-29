#!/usr/bin/env python3
"""Paper 2-Table + Lane 4 Empirical Evidence Unified Report Generator for Swap-WAM v2.6.

Produces `/data/swapwam_v26_coarse_dem/out/report/PAPER_TABLES_V26.md` & `.json`:
  - Table 1 (Main Table): 3 Regimes x ALL 4 Comparison Classes
      (Real Pilot Ref / Hist Replay prev-1 & last-5 / Coarse-30m-DEM Blind Onboard Rule / BC & Model-Free RL /
       Swap-WAM shared / Swap-WAM direct full / God-View Oracle)
      with ALL 4 Unified Accounting Metrics (Cargo kg & laps, Safety pass % all-in-denominator,
      Total Time s, Total Energy Wh & SOC drop %, plus Net Yield yuan/h).
  - Table 2 (Visual Causality Ablation Table):
      No-Vision / Single-Frame RGB / 17-Frame Causal Full / Masked Vision / Shuffled Vision
      with Pairwise Ranking %, deploy59 LCB (passed), Safety Pass %, Net Return (yuan/h), and Drop (Δ).
  - Reserved Sections for Lane 4 (`gpu016` 56,645-sortie capability envelope & 60/120/500m altitude-limit
    stratified hypothesis tests), auto-populated when `lane4_national_56645_summary.json` is present.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from eval_tables_v26 import aggregate_records_strict
from v26_env_bridge import ENV_GYM_PATH, compute_file_sha256

ROOT = Path("/data/swapwam_v26_coarse_dem") if Path("/data/swapwam_v26_coarse_dem").is_dir() else Path(__file__).resolve().parent.parent
OUT_REPORT = ROOT / "out/report"

TABLE1_ROWS = [
    ("real_pilot_ref", "① 真实飞手（实飞参照）"),
    ("hist_replay_prev1", "② 历史轨迹回放（上一趟 prev-1）"),
    ("hist_replay_last5", "② 历史轨迹回放（近五架 last-5）"),
    ("blind_onboard_rule", "③ 简单规则：Coarse-30m-DEM Blind Onboard Rule (`god_view=False`)"),
    ("bc_mfrl", "④ 强化学习：BC & Model-Free RL"),
    ("shared", "④ 世界模型：Swap-WAM (`shared` ablation)"),
    ("direct", "④ **世界模型：Swap-WAM (`direct full`, 17f Pure-Future)**"),
    ("god_view_oracle", "③ 简单规则上限：God-View Oracle (`god_view=True`)"),
]

TABLE2_ROWS = [
    ("no_vision", "纯仪表无图 (`No-Vision`, GPU 9)", "C2_novision", "C2_novision", "pred320"),
    ("single_frame_rgb", "单帧 RGB (`Single-Frame`, GPU 10)", "C3_rgb1f", "C3_rgb1f", "pred320"),
    ("direct", "**17 帧因果多帧 (`17f Causal Full`, GPU 8)**", "C1_full17f", "C1_full17f", "pred320"),
    ("masked_vision", "测试时遮图 (`Masked Vision`, 零额外训练)", "C1_full17f", "C1_full17f_masked_vision", "masked_vision320"),
    ("shuffled_vision", "测试时打乱帧 (`Shuffled Vision`, 零额外训练)", "C1_full17f", "C1_full17f_shuffled_vision", "shuffled_vision320"),
]

REGIMES = [
    ("seen_site", "① 熟线（Seen-Site）"),
    ("unseen_mountain", "② 陌生山场首飞（Unseen-Mountain Zero-Map，核心主战场）"),
    ("dynamic_drift", "③ 动态漂移（Dynamic Drift：挂点 +25m/+20m + 强阵风 + σ=7kg）"),
]


def load_all_closed_loop_results() -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """Return nested dict: data[regime][policy] -> list of episode records."""
    data: Dict[str, Dict[str, List[Dict[str, Any]]]] = {r: {} for r, _ in REGIMES}
    cl_root = ROOT / "out/closed_loop"
    if not cl_root.is_dir():
        return data
    for fp in sorted(cl_root.rglob("results/*.json")):
        try:
            rec = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        reg = rec.get("regime")
        pol = rec.get("policy")
        if reg in data and pol:
            data[reg].setdefault(pol, []).append(rec)
    return data


def load_real_pilot_ref() -> Dict[str, Any]:
    fp = ROOT / "out/closed_loop/baselines/real_pilot_reference.json"
    if fp.is_file():
        return json.loads(fp.read_text(encoding="utf-8"))
    return {}


def load_stage23_metrics(arm: str, audit_tag: str, setting_key: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"rank_40m": "—", "rank_60m": "—", "lcb_40m": "—", "lcb_60m": "—", "passed_40m": "—", "passed_60m": "—"}
    int_csv = ROOT / "out/report" / f"intervene_{arm}.csv"
    if int_csv.is_file():
        with int_csv.open("r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("setting") == setting_key and int(r["cap"]) in (40, 60):
                    out[f"rank_{r['cap']}m"] = f"{100.0 * float(r.get('concordance_auc', r['correct'])):.1f}%"
    aud_csv = ROOT / "out/policy" / arm / "decision.csv"
    if aud_csv.is_file():
        with aud_csv.open("r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("tag") == audit_tag and int(r["cap"]) in (40, 60):
                    out[f"lcb_{r['cap']}m"] = f"{float(r['lcb']):+.6f}" if r.get("lcb") not in (None, "", "None") else "—"
                    out[f"passed_{r['cap']}m"] = str(r.get("passed", "—"))
    return out


def generate_report() -> Dict[str, Any]:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    cl = load_all_closed_loop_results()
    pilot_ref = load_real_pilot_ref()
    env_sha = compute_file_sha256(ENV_GYM_PATH) if ENV_GYM_PATH.is_file() else "N/A"

    lines = [
        "# Swap-WAM `zhushan_env v2.6` 论文实证总报告（两张核心大表 + 四类对照 + 四项统一口径）",
        "",
        f"- **生成时间**：`{now}`",
        f"- **物理仿真底座**：`zhushan_env v2.6_onboard`（`god_view_lookahead=False` + `anti_swing_mode='zv2_active'` + `t100s_v25_real` + 5 Hz 雷达跳变抑制 + 4.5 m 竹捆触地检测）",
        f"- **`env_gym.py` SHA-256**：`{env_sha}`",
        "- **统一核算口径（Req #4 强约束）**：货量（物理交付 kg / 趟，与实飞对称；全部失败局及违例与惩罚严格计入安全通过率、总时间与净产率分母）· 安全要求（全部失败与违例计入分母，零剔除）· 总时间（含重载、空返、悬停、卸货、换电 120 s 与过载放回重试）· 总能耗（同步报告 Wh 与 SOC 掉电 %）。",
        "",
        "---",
        "",
        "## 表 1：主实验大表（3 档泛化 × 四类对照 × 四项统一口径）",
        "",
    ]

    table1_json: Dict[str, Any] = {}
    for reg_key, reg_title in REGIMES:
        lines.extend([
            f"### {reg_title}",
            "",
            "| 对照类别与策略 | 样本 `n` | 安全通过率 (全分母) | 有效货量 (kg / 趟) | 总时间 (s) | 总能耗 (Wh / SOC↓%) | 净产率 (全分母, 元/h) | 吊索 `q_std` (kg) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        reg_summary: Dict[str, Any] = {}
        for pol_key, pol_label in TABLE1_ROWS:
            if pol_key == "real_pilot_ref":
                pr = pilot_ref.get(reg_key)
                if pr:
                    reg_summary[pol_key] = pr
                    safe_s = (
                        f"{pr['safety_pass_rate_pct']:.1f}%*"
                        if pr.get('safety_pass_rate_pct') is not None
                        else (
                            f"N/A* (全国≥110kg过载{pr['national_t100s_overload_110kg_pct']}%)"
                            if pr.get('national_t100s_overload_110kg_pct') is not None
                            else "N/A (无合成漂移实飞)"
                        )
                    )
                    cargo_s = (
                        f"{pr['mean_valid_cargo_kg']:.1f} kg / {pr['mean_valid_laps']:.2f}趟"
                        if pr.get('mean_valid_cargo_kg') is not None else "N/A"
                    )
                    time_s = f"{pr['mean_total_time_s']:.1f}s" if pr.get('mean_total_time_s') is not None else "N/A"
                    ener_s = (
                        f"{pr['mean_total_energy_wh']:.0f} Wh / {pr['mean_soc_drop_pct']:.1f}%"
                        if pr.get('mean_total_energy_wh') is not None else "N/A"
                    )
                    net_s = (
                        f"{pr['net_yuan_per_h_all_denom']:.2f}* (实飞参照)"
                        if pr.get('net_yuan_per_h_all_denom') is not None else "N/A (无漂移实飞)"
                    )
                    lines.append(
                        f"| {pol_label} | {pr.get('n_empirical_sorties', 0)}架 | {safe_s} | "
                        f"{cargo_s} | {time_s} | {ener_s} | {net_s} | — |"
                    )
                else:
                    lines.append(f"| {pol_label} | PENDING | — | — | — | — | — | — |")
                continue

            recs = cl[reg_key].get(pol_key, [])
            if not recs:
                lines.append(f"| {pol_label} | PENDING | — | — | — | — | — | — |")
                continue
            ag = aggregate_records_strict(recs)
            reg_summary[pol_key] = ag
            lines.append(
                f"| {pol_label} | {ag['safe_ok']}/{ag['n']} | **{ag['safety_pass_rate_pct']:.1f}%** | "
                f"{ag['mean_valid_cargo_kg']:.1f} kg / {ag['mean_valid_laps']:.2f}趟 | {ag['mean_total_time_s']:.1f}s | "
                f"{ag['mean_total_energy_wh']:.0f} Wh / {ag['mean_soc_drop_pct']:.1f}% | **{ag['net_yuan_per_h_all_denom']:.2f}** | "
                f"{ag['mean_q_std_kg']:.3f} |"
            )
        table1_json[reg_key] = reg_summary
        lines.append("")

    # Table 2: Visual Causality Ablation Table
    lines.extend([
        "---",
        "",
        "## 表 2：视觉因果消融大表（同数据同算力，证明 17 帧视频世界模型真实因果贡献）",
        "",
        "| 视觉模态消融 | 排序率 (40m / 60m) | `deploy59 LCB` (40m / 60m) | 审核通过 (`passed`) | 陌生山场安全通过率 | 陌生山场净收益 (全分母, 元/h) | 相对 17f 掉点 (`Δ 元/h`) |",
        "|---|---:|---:|---|---:|---:|---:|",
    ])
    full17_unseen = aggregate_records_strict(cl["unseen_mountain"].get("direct", []))
    full17_pph = full17_unseen.get("net_yuan_per_h_all_denom") if full17_unseen.get("n", 0) > 0 else None

    table2_json: List[Dict[str, Any]] = []
    for pol_key, label, arm, aud_tag, s_key in TABLE2_ROWS:
        m23 = load_stage23_metrics(arm, aud_tag, s_key)
        ag_u = aggregate_records_strict(cl["unseen_mountain"].get(pol_key, []))
        if ag_u.get("n", 0) > 0:
            pph = ag_u["net_yuan_per_h_all_denom"]
            drop_s = f"{pph - full17_pph:+.2f}" if full17_pph is not None else "—"
            safe_s = f"{ag_u['safety_pass_rate_pct']:.1f}% ({ag_u['safe_ok']}/{ag_u['n']})"
            pph_s = f"{pph:.2f}"
        else:
            drop_s, safe_s, pph_s = "—", "PENDING", "PENDING"
        lines.append(
            f"| {label} | {m23['rank_40m']} / {m23['rank_60m']} | {m23['lcb_40m']} / {m23['lcb_60m']} | "
            f"{m23['passed_40m']} / {m23['passed_60m']} | {safe_s} | {pph_s} | `{drop_s}` |"
        )
        table2_json.append({"policy": pol_key, "label": label, "stage23": m23, "unseen_closed_loop": ag_u})

    # Reserved slots for Lane 4 (56,645-sortie capability envelope & 60/120/500m altitude limit hypothesis tests)
    lane4_path = OUT_REPORT / "lane4_national_56645_summary.json"
    lines.extend([
        "",
        "---",
        "",
        "## 表 3（预留槽位 · 路 4 联动）：全国 56,645 架动力系统经验能力包络（`T100S` 25,979 架 vs `T100` 30,666 架）",
        "",
    ])
    if lane4_path.is_file():
        l4 = json.loads(lane4_path.read_text(encoding="utf-8"))
        lines.append(l4.get("capability_envelope_markdown", "> 已载入 `lane4_national_56645_summary.json`。"))
    else:
        lines.append("> `[SLOT RESERVED FOR LANE 4]` 待路 4 在 `gpu016` 完成全国 56,645 架库分层统计后，写入 `out/report/lane4_national_56645_summary.json` 即可自动嵌入（分机型 `T100S`/`T100` × 载重分档 × SOC 分档 × 空重载 P50/P90/P95 包络）。")

    lines.extend([
        "",
        "## 表 4（预留槽位 · 路 4 联动）：限高规则分层假设检验（`60 m` 测距切换 / `120 m` 真高 / `500 m` 相对高度）",
        "",
    ])
    if lane4_path.is_file():
        l4 = json.loads(lane4_path.read_text(encoding="utf-8"))
        lines.append(l4.get("altitude_limit_markdown", "> 已载入限高分层假设检验表。"))
    else:
        lines.append("> `[SLOT RESERVED FOR LANE 4]` 按机型 (`T100S` vs `T100`) × 固件/日期阶段 × 空/重载显式检验三项限高假设触发与例外分布；`v2.6` 已通过 `--alt-limit-regime` 作为可配置模型假设暴露。")

    OUT_REPORT.mkdir(parents=True, exist_ok=True)
    md = "\n".join(lines) + "\n"
    (OUT_REPORT / "PAPER_TABLES_V26.md").write_text(md, encoding="utf-8")
    payload = {"timestamp_utc": now, "env_gym_sha256": env_sha, "table1": table1_json, "table2": table2_json}
    (OUT_REPORT / "PAPER_TABLES_V26.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(md)
    return payload


if __name__ == "__main__":
    generate_report()
