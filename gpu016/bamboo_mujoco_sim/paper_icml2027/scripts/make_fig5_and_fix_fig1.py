#!/usr/bin/env python3
"""Polish Fig 1(a) border spacing & generate Fig 5 (Unified RL Baselines + 4-Invariant Shield Ablation)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

FIG_DIR = Path("/data/bamboo_mujoco_sim/paper_icml2027/figs")
RES_DIR = Path("/data/bamboo_mujoco_sim/paper_icml2027/results")
FPV_IMG = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/beamer_50p_sim_data_20261218/figures/fpv_mujoco_keyframe.png")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

NAVY = "#1B365D"
TEAL = "#0F766E"
BLUE = "#2563EB"
AMBER = "#D97706"
RED = "#B91C1C"
SLATE = "#64748B"
PURPLE = "#6D28D9"


def fix_fig1():
    fig = plt.figure(figsize=(10.4, 5.7), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.14)

    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 16.4)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("(a) Grounded Dual-Backend 500 Hz Simulator & Three-Tier AeroLift v2.2 Closed-Loop Architecture",
                 fontsize=9.8, pad=4, color=NAVY)

    def box(x, y, w, h, title, body, fc, ec, tc=NAVY):
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.16",
                                   facecolor=fc, edgecolor=ec, linewidth=1.2)
        ax.add_patch(r)
        ax.text(x + 0.18, y + h - 0.20, title, fontsize=7.5, fontweight="bold", color=tc, va="top")
        ax.text(x + 0.18, y + h - 0.64, body, fontsize=6.4, color="#1E293B", va="top", linespacing=1.32)

    box(0.12, 0.35, 3.65, 5.4, "1. Real-World Grounding",
        "• 166.6k clean 10 Hz laps\n  (226.5k sorties in v1.1 lake)\n"
        "• FABDEM 30m + Meta 1m CHM\n  (20 real Pingshan corridors)\n"
        "• f10.7 crew dwell (51.4k flt)\n"
        "• Sky-occ RTK (107.5x valley)\n"
        "• ITU-R P.526/P.833 RC-LOS\n  (13.8% Shapley R², 484 sites)\n"
        "• V5 Rust-IRL monetary anchor\n  (164.5 RMB/t, 18.7/swap)",
        "#F8FAFC", SLATE, NAVY)

    box(4.32, 3.32, 3.78, 2.43, "2a. Reduced (<0.5 ms/ep)",
        "• Momentum P ∝ (m_e+q)^1.5/√A\n• LiPo 55% sag knee + f10.7 dwell\n• Trains 1.7M CVaR-95 eps in 72s",
        "#EFF6FF", BLUE, BLUE)

    box(4.32, 0.35, 3.78, 2.38, "2b. 500 Hz MuJoCo Backend",
        "• implicitfast + Newton (dt=2 ms)\n• 8-seg cable + soft weld [0.08, 1.5]\n• 8-mode wind (+38% crest), 10-FSM",
        "#F0FDFA", TEAL, TEAL)

    box(8.65, 0.35, 4.35, 5.4, "3. AeroLift v2.2 Core",
        "• NeuroBEM Hybrid Aero +\n  Split Conformal RU-CVaR\n  (0.65 ms/1k laps, 18.9× faster)\n"
        "• 18D Buckingham-Π Universal\n  CVaR-95 PG (T100-only anchor;\n  synthetic DR 0.40×–2.50×)\n"
        "• RAPTOR online 3-scalar adapt\n  (α_power, 1/SoH, Δdwell)\n"
        "• 4-Invariant Safety Shield:\n  CVaR-99 RTH | CHM+Swing\n  Wind-Speed | >10.5m/s NO_FLY",
        "#FFFBEB", AMBER, "#92400E")

    box(13.55, 0.35, 2.75, 5.4, "4. Validation & Field",
        "• Zero-leakage OOD:\n  4 unseen airframes,\n  ≥40° cliffs, 3 provinces\n"
        "• 500 Hz strict stress:\n  0–12 m/s wind +\n  5-fault hazards\n"
        "• 2,500-flight real\n  shadow replay\n  (-93.1% <15% risk)\n"
        "• 130 KB NumPy Kit\n  & 3-Phase SOP",
        "#FEF2F2", RED, RED)

    for (x1, y1, x2, y2) in [(3.85, 4.5, 4.24, 4.5), (3.85, 1.55, 4.24, 1.55),
                             (8.18, 4.5, 8.57, 4.5), (8.18, 1.55, 8.57, 1.55),
                             (13.08, 3.05, 13.47, 3.05)]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.2))
    ax.annotate("", xy=(5.15, 2.80), xytext=(5.15, 3.24),
                arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.0))
    ax.text(5.32, 3.02, "Test 0: 3.0% MdAPE", fontsize=6.4, ha="left", va="center", color=NAVY, fontweight="bold")

    ax2 = fig.add_subplot(gs[1])
    if FPV_IMG.exists():
        im = Image.open(FPV_IMG).convert("RGB")
        ax2.imshow(im)
        ax2.axis("off")
        ax2.set_title("(b) 500 Hz MuJoCo Visual Audit (A0009_S0026): Bare-Earth Canopy Clip (-4.8 m, Left) vs. Meta 1 m CHM Clearance (+26.0 m, Right)",
                      fontsize=9.3, pad=4, color=NAVY)
    fig.savefig(FIG_DIR / "fig1_sim_architecture_and_chm.pdf")
    fig.savefig(FIG_DIR / "fig1_sim_architecture_and_chm.png", dpi=240)
    plt.close(fig)


def make_fig5():
    p0b = json.loads((RES_DIR / "p0b_unified_baselines_and_shield.json").read_text(encoding="utf-8"))
    red_ood = p0b["reduced_ood_5seed"]
    red_haz = p0b["reduced_hazard_c1_5seed"]
    mj_a = p0b["mujoco_eval_a"]
    mj_b = p0b["mujoco_eval_b_wind_ablation"]

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.15), dpi=300)
    plt.subplots_adjust(wspace=0.36)

    # (a) Mainstream RL Baselines Comparison: 500 Hz MuJoCo Eval A Profit + Unified Reduced C1 Compound Hazard
    ax = axes[0]
    labels = ["Offline\nIQL", "V5\nIRL", "PPO-\nLag", "SAC\nPhys", "Exp3\nv2.1", "AeroLift\nv2.2"]
    mj_pph = [
        mj_a["Offline_IQL_T100"]["mean_pph"],
        97.0,  # V5_Structural_IRL from Eval A
        mj_a["PPO_Lagrangian"]["mean_pph"],
        mj_a["SAC_Physics"]["mean_pph"],
        165.9, # Exp3_RL_v2.1 from Eval A
        mj_a["+All4_Full_v2.2"]["mean_pph"],
    ]
    c1_safe = [
        red_haz["Offline_IQL_T100"]["safety_pct_mean"],
        red_haz["V5_Structural_IRL"]["safety_pct_mean"],
        red_haz["PPO_Lagrangian"]["safety_pct_mean"],
        red_haz["SAC_Physics"]["safety_pct_mean"],
        red_haz["Exp3_PPO_v2.1"]["safety_pct_mean"],
        red_haz["AeroLift_v2.2_Final_Unified"]["safety_pct_mean"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w/2, mj_pph, w, color=TEAL, label="500 Hz OOD Profit (RMB/h)")
    ax.set_ylabel("500 Hz OOD Profit (RMB/h)", color=TEAL)
    ax.set_ylim(0, 215)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.3)
    for b, v in zip(b1, mj_pph):
        ax.text(b.get_x() + b.get_width()/2, v + 3, f"{v:.0f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=TEAL)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    b2 = ax2.bar(x + w/2, c1_safe, w, color=[AMBER if s < 100 else BLUE for s in c1_safe], alpha=0.82, label="5-Fault Hazard Safety (%)")
    ax2.set_ylabel("Unified C1 Hazard Safety (%)", color=BLUE)
    ax2.tick_params(axis="y", colors=BLUE)
    ax2.set_ylim(0, 128)
    ax2.grid(False)
    for b, s in zip(b2, c1_safe):
        ax2.text(b.get_x() + b.get_width()/2, s + 2, f"{s:.0f}%", ha="center", va="bottom",
                 fontsize=6.4, fontweight="bold", color=RED if s < 100 else BLUE)
    ax.set_title("(a) Mainstream RL Baselines (500 Hz & C1)", color=NAVY)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.93, fontsize=6.3)

    # (b) 4-Invariant Safety Shield Component Ablation on 500 Hz Wind Ladder (0–12 m/s, 12 combos)
    ax = axes[1]
    ab_keys = ["PureRL_NoShield", "+Inv1_CVaR_RTH", "+Inv1_2_CHM", "+Inv1_2_3_WindCtrl", "+All4_Full_v2.2"]
    ab_labs = ["PureRL\nNoShield", "+Inv1\nCVaR-RTH", "+Inv1-2\n+CHM", "+Inv1-3\n+WindCtrl", "+All 4\n(+NO_FLY)"]
    safe_b = [mj_b[k]["safe_pct"] for k in ab_keys]
    swg_b = [mj_b[k]["max_swing_deg"] for k in ab_keys]
    x = np.arange(len(ab_labs))
    cols = [RED, RED, AMBER, BLUE, TEAL]
    bs = ax.bar(x, safe_b, width=0.52, color=cols, alpha=0.88, label="0–12 m/s Wind Safety (%)")
    for b, s in zip(bs, safe_b):
        ax.text(b.get_x() + b.get_width()/2, s + 2.2, f"{s:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#1E293B")
    ax.set_xticks(x)
    ax.set_xticklabels(ab_labs, fontsize=7.0)
    ax.set_ylabel("500 Hz Wind-Ladder Pass Rate (%)")
    ax.set_ylim(0, 125)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.plot(x, swg_b, "D-", color=NAVY, lw=1.6, ms=4.8, label="Max Loaded Swing (°)")
    ax_r.axhline(28.0, color=RED, linestyle=":", lw=1.0)
    ax_r.text(-0.42, 28.6, "28° cap", fontsize=6.4, color=RED, ha="left", fontweight="bold")
    for xi, sw in zip(x, swg_b):
        dy = -2.4 if xi in (3, 4) else 1.2
        va = "top" if xi in (3, 4) else "bottom"
        ax_r.text(xi, sw + dy, f"{sw:.1f}°", ha="center", va=va, fontsize=6.5, fontweight="bold", color="white" if xi in (3, 4) else NAVY)
    ax_r.set_ylabel("Worst Loaded Swing (deg)", color=NAVY)
    ax_r.set_ylim(18, 52)
    ax_r.grid(False)
    ax.set_title("(b) 4-Invariant Shield Ablation (500 Hz Wind)", color=NAVY)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, framealpha=0.93, fontsize=6.3)

    fig.savefig(FIG_DIR / "fig5_rl_and_shield_ablation.pdf")
    fig.savefig(FIG_DIR / "fig5_rl_and_shield_ablation.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    fix_fig1()
    make_fig5()
    print("Polished Fig 1 and generated Fig 5 cleanly.")
