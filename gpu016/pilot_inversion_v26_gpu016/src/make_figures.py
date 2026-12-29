#!/usr/bin/env python3
"""Generate archived 300 DPI PNG figures in /data/pilot_inversion_v26_gpu016/out/figures/."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["AR PL KaitiM GB", "AR PL UMing CN", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path("/data/pilot_inversion_v26_gpu016/out")
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main():
    fin = json.loads((OUT_DIR / "final_summary_all.json").read_text())
    ptab = pd.read_csv(OUT_DIR / "pilot_table_30.csv")
    wf = json.loads((OUT_DIR / "showcase_waveforms.json").read_text())["traces"]

    # Fig 1: Micro inversion error reduction & Yu vs Ordinary waveform
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    mi = fin["micro_inversion"]
    bg = fin["bigru_gpu12"]
    methods = ["M0 旧版自动ZV2\n(n=120)", "M1 Raw-SE3朴素\n(n=2100)", "M2 Raw-SE3伴随\n(n=2100)", "M3 BiGRU实时\n(6飞手零样本)"]
    pos_vals = [mi["m0_autopilot_zv2_pos_rmse_m"], mi["m1_raw_se3_naive_pos_rmse_m"], mi["m2_raw_se3_opt_pos_rmse_m"], bg["m3_bigru_pos_rmse_m"]]
    vel_vals = [mi["m0_autopilot_zv2_vel_mae_ms"], mi["m1_raw_se3_naive_vel_mae_ms"], mi["m2_raw_se3_opt_vel_mae_ms"], bg["m3_bigru_vel_mae_ms"]]
    x = np.arange(len(methods))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, pos_vals, w, color="#2563eb", label="3D 位置 RMSE (m)")
    b2 = axes[0].bar(x + w / 2, vel_vals, w, color="#0d9488", label="三维速度 MAE (m/s)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(methods, fontsize=8.5)
    axes[0].set_ylabel("闭环回放误差")
    axes[0].set_title("10 Hz 逆打杆闭环回放误差对比 (50 Hz 物理验证)", fontweight="bold")
    axes[0].legend(frameon=False)
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    axes[0].grid(axis="y", alpha=0.25)

    yu = wf[0]
    od = wf[1]
    axes[1].plot(yu["t_s"], yu["vxy_obs"], color="#111827", lw=1.6, label=f"Yu obs ({yu['rid']})")
    axes[1].plot(yu["t_s"], yu["vxy_m2_se3"], color="#2563eb", ls="--", lw=1.3, label=f"M2 SE3 (RMSE={yu['m2_pos_rmse_m']:.2f}m)")
    axes[1].plot(yu["t_s"], yu["vxy_m0_zv2"], color="#dc2626", alpha=0.75, lw=1.1, label="M0 ZV2 (lag/overshoot)")
    axes[1].set_xlabel("重载起步窗口时间 (s)")
    axes[1].set_ylabel("水平速度 (m/s)")
    axes[1].set_title("余总实飞 vs M0/M2 闭环速度追踪对比 (80 s 窗口)", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_micro_inversion_waveform.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: 30 Pilots cross-period skill + LOPO AUC ladder
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=300)
    is_el = ptab["is_elite_top25"] == 1
    axes[0].scatter(ptab.loc[~is_el, "excess_yuan_h_A"], ptab.loc[~is_el, "excess_yuan_h_B"], s=45, color="#64748b", alpha=0.75, label="其他飞手 (n=22)")
    axes[0].scatter(ptab.loc[is_el, "excess_yuan_h_A"], ptab.loc[is_el, "excess_yuan_h_B"], s=65, color="#0d9488", label="一流飞手 Top 25% (n=8)")
    yur = ptab[ptab["owner_hash"] == "863ac5f1301d61e1"].iloc[0]
    axes[0].scatter([yur["excess_yuan_h_A"]], [yur["excess_yuan_h_B"]], s=140, color="#dc2626", marker="*", zorder=5, label="余总 A0048 (#1/30)")
    lo = min(ptab["excess_yuan_h_A"].min(), ptab["excess_yuan_h_B"].min()) - 15
    hi = max(ptab["excess_yuan_h_A"].max(), ptab["excess_yuan_h_B"].max()) + 15
    axes[0].plot([lo, hi], [lo, hi], "--", color="#94a3b8", lw=1.0)
    axes[0].set_xlabel("Split-A 地形控制后超额净产值 (元/h)")
    axes[0].set_ylabel("Split-B 未来期超额净产值 (元/h)")
    axes[0].set_title(f"30名 T100S 飞手跨期稳定性 (Spearman ρ={fin['cohort']['cross_period_spearman_rho']:.3f})", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(alpha=0.25)

    ld = fin["lopo_discrimination"]
    ks = ["1 架次\n(~8 min)", "3 架次\n(~1 块电池)", "10 架次\n(~半天)"]
    kx = np.arange(3)
    series = [
        ("裸指标 (未控地形)", "match_tier1_raw", "#94a3b8", "s--"),
        ("仅宏观 IRL (8D)", "match_tier2_macro_irl", "#2563eb", "o-"),
        ("仅微观 SE3 逆打杆 (8D)", "match_tier3_micro_se3", "#f59e0b", "^-"),
        ("仅 BiGRU 12.8s 序列", "match_tier3b_bigru_only", "#8b5cf6", "d:"),
        ("全融合 (宏+微+BiGRU)", "match_tier4_plus_bigru_fusion", "#dc2626", "*-"),
    ]
    for lb, key, col, sty in series:
        vals = [ld[key]["k1"]["auc_top25_vs_bot50"], ld[key]["k3"]["auc_top25_vs_bot50"], ld[key]["k10"]["auc_top25_vs_bot50"]]
        axes[1].plot(kx, vals, sty, color=col, lw=2.0, ms=7, label=lb)
    axes[1].set_xticks(kx)
    axes[1].set_xticklabels(ks)
    axes[1].set_ylim(0.55, 0.94)
    axes[1].set_ylabel("Leave-One-Pilot-Out ROC-AUC")
    axes[1].set_title("未见飞手未来盲测区分 AUC (一流 Top25% vs 普通 Bot50%)", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_pilot_stability_and_auc.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Shapley 4-factor value decomposition
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=300)
    sh_e = fin["shapley_4factor"]["elite_top25_vs_ordinary_bot50"]["shapley_yuan_h"]
    sh_y = fin["shapley_4factor"]["yu_vs_ordinary_bot50"]["shapley_yuan_h"]
    cats = ["1. Dwell\n(Hook+Drop)", "2. Cruise & Stick\n(Smoothness)", "3. Payload\n(Sizing)", "4. IRL SOC Stop\n(Risk Mgmt)"]
    keys = ["dwell", "cruise_smooth", "payload", "irl_soc_stop"]
    cx = np.arange(4)
    bw = 0.34
    r1 = ax.bar(cx - bw / 2, [sh_e[k] for k in keys], bw, color="#0d9488", label="一流 Top25% vs 普通 (+60.7 元/h)")
    r2 = ax.bar(cx + bw / 2, [sh_y[k] for k in keys], bw, color="#dc2626", label="余总 A0048 vs 普通 (+112.1 元/h)")
    ax.axhline(0, color="#334155", lw=0.8)
    for b in list(r1) + list(r2):
        h = b.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 1.2 if h >= 0 else -1.2
        ax.text(b.get_x() + b.get_width() / 2, h + off, f"{h:+.1f}", ha="center", va=va, fontsize=8.5)
    ax.set_xticks(cx)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Shapley 净产值贡献 (元/小时)")
    ax.set_title("zhushan_env v2.6 标准山场 (scenes_20) 四维产值差距精确拆解", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_shapley_value_decomposition.png", bbox_inches="tight")
    plt.close(fig)
    print("FIGURES_SAVED:", sorted(p.name for p in FIG_DIR.glob("*.png")))


if __name__ == "__main__":
    main()
