#!/usr/bin/env python3
"""Generate publication-grade, zero-overlap ICML 2027 Figures 1–4."""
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
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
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


def make_fig1():
    """Fig 1: Cleanly stacked vertical Hero Figure — (a) Dual-Backend Simulator & AeroLift Stack, (b) Real 500 Hz MuJoCo CHM FPV."""
    fig = plt.figure(figsize=(10.2, 5.6), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.14)

    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("(a) Grounded Dual-Backend 500 Hz Simulator & Three-Tier AeroLift v2.2 Closed-Loop Architecture",
                 fontsize=9.6, pad=4, color=NAVY)

    def box(x, y, w, h, title, body, fc, ec, tc=NAVY):
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.18",
                                   facecolor=fc, edgecolor=ec, linewidth=1.2)
        ax.add_patch(r)
        ax.text(x + 0.22, y + h - 0.22, title, fontsize=7.6, fontweight="bold", color=tc, va="top")
        ax.text(x + 0.22, y + h - 0.68, body, fontsize=6.4, color="#1E293B", va="top", linespacing=1.32)

    # Row 1: Grounding -> Dual Backend -> AeroLift -> Deployment (left-to-right 4 columns!)
    box(0.15, 0.35, 3.55, 5.4, "1. Real-World Grounding",
        "• 166.6k clean 10 Hz laps\n  (226.5k sorties in v1.1 lake)\n"
        "• FABDEM 30m + Meta 1m CHM\n  (20 real Pingshan corridors)\n"
        "• f10.7 crew dwell (51.4k flt)\n"
        "• Sky-occ RTK (107.5x valley)\n"
        "• ITU-R P.526/P.833 RC-LOS\n  (13.8% Shapley R², 484 sites)\n"
        "• V5 Rust-IRL monetary anchor\n  (164.5 RMB/t, 18.7/swap)",
        "#F8FAFC", SLATE, NAVY)

    box(4.25, 3.25, 3.65, 2.50, "2a. Reduced Backend (<0.5ms)",
        "• Momentum P ∝ (m_e+q)^1.5/√A\n• LiPo 55% sag knee + f10.7 dwell\n• Trains 1.7M CVaR-95 RL eps in 72s",
        "#EFF6FF", BLUE, BLUE)

    box(4.25, 0.35, 3.65, 2.45, "2b. 500 Hz MuJoCo Backend",
        "• implicitfast + Newton (dt=2 ms)\n• 8-seg cable + soft weld [0.08, 1.5]\n• 8-mode wind (+38% crest), 10-FSM",
        "#F0FDFA", TEAL, TEAL)

    box(8.45, 0.35, 4.10, 5.4, "3. AeroLift v2.2 Core",
        "• NeuroBEM Hybrid Aero +\n  Split Conformal RU-CVaR\n  (0.65 ms/1k laps, 18.9x faster)\n"
        "• 18D Buckingham-Π Universal\n  CVaR-95 PG (T100-only anchor;\n  synthetic DR 0.40×–2.50×)\n"
        "• RAPTOR online 3-scalar adapt\n  (α_power, 1/SoH, Δdwell)\n"
        "• 4-Invariant Safety Shield:\n  CVaR-99 RTH | CHM+Swing\n  Wind-Speed | >10.5m/s NO_FLY",
        "#FFFBEB", AMBER, "#92400E")

    box(13.10, 0.35, 2.75, 5.4, "4. Validation & Field",
        "• Zero-leakage OOD:\n  4 unseen airframes,\n  ≥40° cliffs, 3 provinces\n"
        "• 500 Hz strict stress:\n  0–12 m/s wind +\n  5-fault hazards\n"
        "• 2,500-flight real\n  shadow replay\n  (-93.1% <15% risk)\n"
        "• 130 KB NumPy Kit\n  & 3-Phase SOP",
        "#FEF2F2", RED, RED)

    # Arrows
    for (x1, y1, x2, y2) in [(3.78, 4.5, 4.18, 4.5), (3.78, 1.6, 4.18, 1.6),
                             (7.98, 4.5, 8.38, 4.5), (7.98, 1.6, 8.38, 1.6),
                             (12.63, 3.05, 13.03, 3.05)]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.2))
    ax.annotate("", xy=(6.08, 2.86), xytext=(6.08, 3.20),
                arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.0))
    ax.text(6.85, 3.01, "Test 0: 3.0% MdAPE", fontsize=6.4, ha="center", va="center", color=NAVY, fontweight="bold")

    # Bottom: Real MuJoCo bare-earth vs Meta 1 m CHM side-by-side
    ax2 = fig.add_subplot(gs[1])
    if FPV_IMG.exists():
        im = Image.open(FPV_IMG).convert("RGB")
        ax2.imshow(im)
        ax2.axis("off")
        ax2.set_title("(b) 500 Hz MuJoCo Visual Audit (A0009_S0026): Bare-Earth Canopy Clip (-4.8 m, Left) vs. Meta 1 m CHM Clearance (+26.0 m, Right)",
                      fontsize=9.2, pad=4, color=NAVY)
    fig.savefig(FIG_DIR / "fig1_sim_architecture_and_chm.pdf")
    fig.savefig(FIG_DIR / "fig1_sim_architecture_and_chm.png", dpi=240)
    plt.close(fig)


def make_fig2():
    """Fig 2: (a) 5-Stage Sim Calibration, (b) Wind Right-Censoring Cliff, (c) 20-Site RC-LOS."""
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.85), dpi=300)
    plt.subplots_adjust(wspace=0.38)

    # (a) 5-stage ablation
    ax = axes[0]
    stages = ["S0\nBare", "S1\n+CHM", "S2\n+Dwell", "S3\n+Cable", "S4c\n+RL+4G"]
    hp21 = [8.67, 15.21, 15.24, 2.33, 2.42]
    x = np.arange(len(stages))
    colors = [RED, AMBER, AMBER, TEAL, BLUE]
    bars = ax.bar(x, hp21, width=0.56, color=colors, edgecolor="white", lw=0.6)
    ax.axhline(0.567, color=NAVY, linestyle=":", lw=1.3, label="Real DJI (0.57 kg)")
    for i, (b, v) in enumerate(zip(bars, hp21)):
        lbl = f"{v:.1f}\n(8/10 clip)" if i == 0 else f"{v:.1f}"
        ax.text(b.get_x() + b.get_width()/2, v + 0.35, lbl, ha="center", va="bottom",
                fontsize=6.8, fontweight="bold", color=RED if i == 0 else "#1E293B")
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=7.3)
    ax.set_ylabel("10 Hz HP21 Tension Std (kg)")
    ax.set_ylim(0, 19.8)
    ax.set_title("(a) 5-Stage Sim Calibration", color=NAVY)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)
    ax.annotate("6.5× drop\n(0 QACC NaN)", xy=(3, 2.8), xytext=(2.85, 9.5),
                fontsize=6.9, color=TEAL, fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0))

    # (b) Wind Right-Censoring Paradox
    ax = axes[1]
    w_grid = np.array([0, 2, 4, 6, 8, 10, 12], dtype=float)
    v5_mean = [17.15, 18.48, 20.19, 29.27, 30.65, 36.77, 40.71]
    v5_max = [19.09, 23.39, 24.32, 41.45, 34.12, 40.15, 44.41]
    rl_mean = [16.86, 18.89, 19.01, 29.65, 30.77, 37.30, 42.22]
    ax.axvspan(0, 4.0, color="#DBEAFE", alpha=0.55, label="99.8% Real Sorties\n(ERA5 med 1.05 m/s)")
    ax.plot(w_grid, v5_max, "o--", color=RED, lw=1.3, ms=4.0, label="500 Hz Peak Swing")
    ax.plot(w_grid, v5_mean, "s-", color=AMBER, lw=1.5, ms=3.8, label="500 Hz V5 Mean")
    ax.plot(w_grid, rl_mean, "^-", color=TEAL, lw=1.5, ms=3.8, label="500 Hz RL Mean")
    ax.axhline(25.0, color=RED, linestyle=":", lw=1.0)
    ax.text(12.1, 25.8, "25° limit", fontsize=6.6, color=RED, ha="right")
    ax.annotate("6 m/s Cliff\n(0% obs ≥8m/s)", xy=(6.0, 41.45), xytext=(4.8, 49.0),
                fontsize=6.8, color=RED, fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.9))
    ax.set_xlabel("Steady Wind Speed (m/s)")
    ax.set_ylabel("Loaded Swing Angle (deg)")
    ax.set_ylim(10, 58)
    ax.set_xlim(-0.4, 12.4)
    ax.set_title("(b) Wind Right-Censoring Cliff", color=NAVY)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.3)

    # (c) RC-LOS 20-Site Link Taxonomy
    ax = axes[2]
    modes = ["Direct\nRC", "Ridge\nRelay", "4G\nDongle", "Dual\nRC A+B"]
    pass_rates = [55.0, 70.0, 100.0, 100.0]
    margins = [-4.9, 9.1, 15.9, 28.1]
    x = np.arange(len(modes))
    cols = [RED, AMBER, BLUE, TEAL]
    bs = ax.bar(x, pass_rates, width=0.54, color=cols, edgecolor="white")
    for b, pr, mg in zip(bs, pass_rates, margins):
        ax.text(b.get_x() + b.get_width()/2, pr + 2.5, f"{pr:.0f}%\n({mg:+.0f} dB)",
                ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#1E293B")
    ax.set_xticks(x)
    ax.set_xticklabels(modes, fontsize=7.3)
    ax.set_ylabel("20-Site RC Pass Rate (%)")
    ax.set_ylim(0, 142)
    ax.set_title("(c) 20-Site Mountain RC-LOS", color=NAVY)
    ax.text(0.03, 0.94, "6/20 double-ridge sites\nstill fail single relay", transform=ax.transAxes,
            va="top", fontsize=6.7, color=RED, bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=RED, lw=0.7))

    fig.savefig(FIG_DIR / "fig2_sim_ablation_and_wind_cliff.pdf")
    fig.savefig(FIG_DIR / "fig2_sim_ablation_and_wind_cliff.png", dpi=240)
    plt.close(fig)


def make_fig3():
    """Fig 3: Zero-Shot Cross-Machine, Extreme-Slope >=40 deg, and Cross-Province + 1 Scalar."""
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.85), dpi=300)
    plt.subplots_adjust(wspace=0.38)

    # (a) Exp 1
    ax = axes[0]
    models = ["Ridge", "MLP", "GBDT", "Linear", "Ours"]
    mae_all = [4.55, 4.72, 4.68, 5.12, 3.37]
    x = np.arange(len(models))
    cols = [SLATE, SLATE, RED, SLATE, TEAL]
    bars = ax.bar(x, mae_all, width=0.56, color=cols)
    for b, v in zip(bars, mae_all):
        ax.text(b.get_x() + b.get_width()/2, v + 0.14, f"{v:.2f}", ha="center", va="bottom",
                fontsize=7.0, fontweight="bold", color=TEAL if v < 3.5 else "#1E293B")
    ax.annotate("FC200 GBDT\nR²=0.042", xy=(2, 5.15), xytext=(0.7, 6.15),
                fontsize=6.8, color=RED, fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.9))
    ax.text(0.98, 0.96, "Ours: -26% to -34% MAE\n95% Oracle on T100S", transform=ax.transAxes,
            ha="right", va="top", fontsize=6.5, color=TEAL, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.24", fc="#F0FDFA", ec=TEAL, lw=0.7))
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=7.3)
    ax.set_ylabel("Weighted ΔSOC MAE (pp)")
    ax.set_ylim(0, 7.9)
    ax.set_title("(a) Zero-Shot Airframes (141k)", color=NAVY)

    # (b) Exp 2 Test 1A
    ax = axes[1]
    cats = ["≥40°\nτ R²", "≥40°\nProd R²", "Disj.≥30°\nProd R²", "Disj.≥30°\nLaps R²"]
    gbdt = [0.207, 0.406, 0.374, 0.331]
    mlp = [-0.296, 0.153, -0.487, -0.398]
    phys = [0.231, 0.452, 0.385, 0.417]
    x = np.arange(len(cats))
    w = 0.25
    ax.bar(x - w, gbdt, w, label="GBDT", color=SLATE)
    ax.bar(x, mlp, w, label="MLP", color=RED)
    ax.bar(x + w, phys, w, label="Physics (Ours)", color=TEAL)
    ax.axhline(0, color="#334155", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.0)
    ax.set_ylabel("Zero-Shot OOD R²")
    ax.set_ylim(-0.62, 0.65)
    ax.set_title("(b) Extreme-Slope (<25°→≥40°)", color=NAVY)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.6)

    # (c) Exp 2 Test 1B
    ax = axes[2]
    cats = ["Jiangxi\nτ MAE (s)", "Yunnan\nτ MAE (s)", "Fujian T70/P\nΔSOC (×5)"]
    bb = [24.29, 22.31, 6.21 * 5]
    p0 = [29.37, 35.85, 5.75 * 5]
    p1 = [19.96, 22.67, 4.53 * 5]
    x = np.arange(len(cats))
    w = 0.25
    ax.bar(x - w, bb, w, label="Best Black-Box", color=SLATE)
    ax.bar(x, p0, w, label="Physics Zero-Shot", color=AMBER)
    ax.bar(x + w, p1, w, label="Physics + Δdwell", color=TEAL)
    for i in range(len(cats)):
        val_txt = f"{p1[i]:.1f}" if i < 2 else f"{p1[i]/5:.2f}"
        ax.text(x[i] + w, p1[i] + 0.8, val_txt, ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.0)
    ax.set_ylabel("OOD MAE (Lower is Better)")
    ax.set_ylim(0, 48.5)
    ax.set_title("(c) Cross-Province + 1 Scalar", color=NAVY)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.5)

    fig.savefig(FIG_DIR / "fig3_cross_machine_terrain_ood.pdf")
    fig.savefig(FIG_DIR / "fig3_cross_machine_terrain_ood.png", dpi=240)
    plt.close(fig)


def make_fig4():
    """Fig 4: (a) Tail-Risk Scaling Law & (b) 2,500-Flight Real Shadow Replay Pareto Frontier."""
    pareto = json.loads((RES_DIR / "p0a_shadow_pareto.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.15), dpi=300)
    plt.subplots_adjust(wspace=0.44)

    # (a) Scaling law
    ax = axes[0]
    Ns = np.array([200, 300, 1000, 5000, 20000, 50000, 130000], dtype=float)
    nb_mae = np.array([3.130, 3.031, 2.994, 2.974, 2.959, 2.953, 2.953])
    nb_mae_s = np.array([0.145, 0.051, 0.031, 0.028, 0.016, 0.011, 0.005])
    bb_mae = np.array([4.113, 3.911, 3.449, 3.171, 2.998, 2.952, 2.939])
    bb_mae_s = np.array([0.261, 0.232, 0.100, 0.027, 0.012, 0.018, 0.007])
    nb_esce = np.array([6.00, 11.85, 2.43, 1.74, 1.04, 1.03, 1.18])

    ax.set_xscale("log")
    ax.plot(Ns, bb_mae, "s--", color=SLATE, lw=1.4, ms=4.0, label="HistGBDT MAE (b = -0.052)")
    ax.fill_between(Ns, bb_mae - bb_mae_s, bb_mae + bb_mae_s, color=SLATE, alpha=0.14)
    ax.plot(Ns, nb_mae, "o-", color=TEAL, lw=1.7, ms=4.2, label="NeuroBEM MAE (b = -0.007)")
    ax.fill_between(Ns, nb_mae - nb_mae_s, nb_mae + nb_mae_s, color=TEAL, alpha=0.18)
    ax.set_xlabel("Training Laps N (Log Scale, 5 Seeds)")
    ax.set_ylabel("OOD ΔSOC MAE (pp)", color=TEAL)
    ax.set_ylim(2.5, 4.75)
    ax.set_title("(a) Physics-First Tail-Risk Scaling Law", color=NAVY)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.plot(Ns, nb_esce, "^-", color=RED, lw=1.5, ms=4.2, label="NeuroBEM ESCE@99 (b = -0.334)")
    ax_r.set_ylabel("Tail Calibration Error ESCE@99 (pp)", color=RED)
    ax_r.tick_params(axis="y", colors=RED)
    ax_r.set_ylim(0, 14.5)
    ax_r.grid(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.94, fontsize=6.6)

    # (b) Pareto Frontier
    ax = axes[1]
    def xy(rows):
        return [r["lt15_pct"] for r in rows], [r["mean_kg_per_sortie"] for r in rows]

    sx, sy = xy(pareto["static_raw_soc"])
    ex, ey = xy(pareto["exante_physics_margin"])
    rx, ry = xy(pareto["raptor_physics_margin"])
    cx, cy = xy(pareto["neurobem_conformal_raptor_floor15"])

    ax.plot(sx, sy, "x--", color=SLATE, lw=1.3, ms=4.2, label="Static Raw SOC Threshold")
    ax.plot(ex, ey, "d--", color=AMBER, lw=1.3, ms=3.8, label="Ex-Ante Physics + Margin")
    ax.plot(rx, ry, "s-", color=BLUE, lw=1.4, ms=3.8, label="RAPTOR Physics + Margin")
    ax.plot(cx, cy, "o-", color=TEAL, lw=1.7, ms=4.2, label="NeuroBEM Conformal + RAPTOR")

    hum = pareto["human_actual"]
    ax.scatter([hum["lt15_pct"]], [hum["mean_kg_per_sortie"]], marker="*", s=110, color=RED, zorder=6,
               label="Human Actual (9.84% risk)")
    ax.scatter([0.68], [280.0], marker="*", s=135, color=PURPLE, edgecolor="white", lw=0.7, zorder=7,
               label="AeroLift v2.2 + Tail-Shed (0.68%)")

    ax.annotate("+40.0 kg/battery (+16.7%)\n& 21.8% vs. 69.5% waste\nat matched ~0.7% risk",
                xy=(0.68, 280.0), xytext=(3.6, 272.0),
                fontsize=6.7, fontweight="bold", color=PURPLE,
                bbox=dict(boxstyle="round,pad=0.25", fc="#F5F3FF", ec=PURPLE, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.1))

    ax.set_xlabel("Sortie Low-SOC Hazard Rate (<15% SOC, %)")
    ax.set_ylabel("Mean Payload Delivered (kg / Battery)")
    ax.set_xlim(-0.2, 10.6)
    ax.set_ylim(210, 324)
    ax.set_title("(b) 2,500-Flight Real Shadow Pareto Frontier", color=NAVY)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.3)

    fig.savefig(FIG_DIR / "fig4_scaling_and_pareto.pdf")
    fig.savefig(FIG_DIR / "fig4_scaling_and_pareto.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Polished Figures 1–4 cleanly.")
