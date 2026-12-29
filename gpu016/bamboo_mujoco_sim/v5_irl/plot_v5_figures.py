"""Generate 4 high-DPI Chinese analytical figures from v5_results.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

V5_DIR = Path("/data/bamboo_mujoco_sim/v5_irl")
RESULTS_JSON = V5_DIR / "v5_results.json"
FIG_DIR = V5_DIR / "figures"
WQY_FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"


def _setup_style() -> font_manager.FontProperties:
    if Path(WQY_FONT).exists():
        font_manager.fontManager.addfont(WQY_FONT)
        fp = font_manager.FontProperties(fname=WQY_FONT)
        plt.rcParams["font.family"] = fp.get_name()
        plt.rcParams["font.sans-serif"] = [fp.get_name(), "DejaVu Sans"]
    else:
        fp = font_manager.FontProperties()
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.9
    plt.rcParams["grid.color"] = "#E2E8F0"
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.alpha"] = 0.7
    return fp


def plot_test1_tail_bias(data: Dict[str, Any], out_path: Path, fp: font_manager.FontProperties) -> None:
    t1 = data["test1_tail_bias"]
    models = ["V5_IRL", "BlackBox_GBDT", "Physics_90DOD", "Student"]
    labels = ["V5 结构IRL", "黑箱 GBDT", "物理 90%DoD", "工程静态基线"]
    colors = ["#0EA5E9", "#8B5CF6", "#F59E0B", "#EF4444"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: Signed tail bias across realized lap bins (1-2, 3-5, 6-10)
    bins = ["bin_1_2", "bin_3_5", "bin_6_10"]
    bin_names = ["短程/尾单 (1-2趟)", "常规主区 (3-5趟)", "长续高趟 (6-10趟)"]
    x = np.arange(len(bins))
    w = 0.19
    for i, (mk, lbl, col) in enumerate(zip(models, labels, colors)):
        vals = [t1[mk][b]["laps_bias"] for b in bins]
        bars = ax1.bar(x + (i - 1.5) * w, vals, width=w, color=col, alpha=0.90, label=lbl)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + (0.04 if v >= 0 else -0.10), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8, color="#1E293B")

    ax1.axhline(0.0, color="#334155", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(bin_names, fontproperties=fp, fontsize=10)
    ax1.set_ylabel("预测趟数有向偏误 (预测 - 实测, 趟)", fontproperties=fp, fontsize=10.5)
    ax1.set_title("A. 留出山场分箱趟数偏误对比", fontproperties=fp, fontsize=12, fontweight="bold", pad=10)
    ax1.grid(axis="y")
    ax1.legend(prop=fp, frameon=True, facecolor="#F8FAFC", fontsize=9)

    # Panel B: Overall MAE & Wasserstein W1 + Lap PMF alignment
    k_laps = np.arange(1, 11)
    obs_pmf = np.asarray(t1["V5_IRL"]["lap_pmf_obs"][:10], dtype=float)
    v5_pmf = np.asarray(t1["V5_IRL"]["lap_pmf_pred"][:10], dtype=float)
    gb_pmf = np.asarray(t1["BlackBox_GBDT"]["lap_pmf_pred"][:10], dtype=float)
    st_pmf = np.asarray(t1["Student"]["lap_pmf_pred"][:10], dtype=float)

    ax2.bar(k_laps, obs_pmf, width=0.62, color="#94A3B8", alpha=0.38, label=f"真实观测分布 (N={t1['n_test']:,})")
    ax2.plot(k_laps, v5_pmf, marker="o", linewidth=2.4, color="#0EA5E9", label=f"V5 IRL (SOC MAE={t1['V5_IRL']['soc_mae']:.2f}pp, W1={t1['V5_IRL']['wasserstein_laps']:.3f})")
    ax2.plot(k_laps, gb_pmf, marker="s", linewidth=1.8, linestyle="--", color="#8B5CF6", label=f"黑箱 GBDT (SOC MAE={t1['BlackBox_GBDT']['soc_mae']:.2f}pp, W1={t1['BlackBox_GBDT']['wasserstein_laps']:.3f})")
    ax2.plot(k_laps, st_pmf, marker="^", linewidth=1.6, linestyle=":", color="#EF4444", label=f"工程基线 (SOC MAE={t1['Student']['soc_mae']:.2f}pp, W1={t1['Student']['wasserstein_laps']:.3f})")

    ax2.set_xticks(k_laps)
    ax2.set_xlabel("架次完成趟数 (趟)", fontproperties=fp, fontsize=10.5)
    ax2.set_ylabel("概率质量 (PMF)", fontproperties=fp, fontsize=10.5)
    ax2.set_title("B. 留出山场趟数分布校准 (Wasserstein 距离)", fontproperties=fp, fontsize=12, fontweight="bold", pad=10)
    ax2.grid(True)
    ax2.legend(prop=fp, frameon=True, facecolor="#F8FAFC", fontsize=8.5, loc="upper right")

    fig.suptitle("检验 1：T100S 留出山场趟数、SOC 与尾部分布校准", fontproperties=fp, fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def plot_test2_zeroshot(data: Dict[str, Any], out_path: Path, fp: font_manager.FontProperties) -> None:
    t2 = data["test2_zeroshot_transfer"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: T100 Zero-Shot PMF
    t100 = t2["T100"]
    k = np.arange(1, 10)
    obs = np.asarray(t100["Observed"]["lap_pmf"][:9], dtype=float)
    v5 = np.asarray(t100["V5_IRL_physics_swap"]["lap_pmf_pred"][:9], dtype=float)
    gb = np.asarray(t100["BlackBox_GBDT_T100S"]["lap_pmf_pred"][:9], dtype=float)
    st = np.asarray(t100["Student"]["lap_pmf_pred"][:9], dtype=float)

    ax1.bar(k, obs, width=0.62, color="#64748B", alpha=0.35, label=f"T100 实测 (n={t100['n_laps']:,}, 均值={t100['Observed']['mean_laps']:.2f}趟)")
    ax1.plot(k, v5, marker="o", linewidth=2.5, color="#0EA5E9", label=f"V5 IRL 零样本 (均值={t100['V5_IRL_physics_swap']['mean_laps']:.2f}, W1={t100['V5_IRL_physics_swap']['wasserstein_laps']:.3f})")
    ax1.plot(k, gb, marker="s", linewidth=2.0, linestyle="--", color="#8B5CF6", label=f"GBDT 跨机型失效 (均值={t100['BlackBox_GBDT_T100S']['mean_laps']:.2f}, W1={t100['BlackBox_GBDT_T100S']['wasserstein_laps']:.3f})")
    ax1.plot(k, st, marker="^", linewidth=1.7, linestyle=":", color="#EF4444", label=f"工程基线 (均值={t100['Student']['mean_laps']:.2f}, W1={t100['Student']['wasserstein_laps']:.3f})")
    ax1.set_xticks(k)
    ax1.set_xlabel("T100 架次完成趟数 (趟)", fontproperties=fp, fontsize=10.5)
    ax1.set_ylabel("概率质量 (PMF)", fontproperties=fp, fontsize=10.5)
    ax1.set_title("A. T100 零样本迁移趟数分布 (仅换物理层, 零重训)", fontproperties=fp, fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_ylim(0.0, 0.50)
    ax1.grid(True)
    ax1.legend(prop=fp, frameon=True, facecolor="#F8FAFC", fontsize=8.3, loc="upper right")

    # Panel B: T100 & T70 Laps MAE & W1 comparison
    cats = ["T100\nLaps MAE", "T100\nWasserstein W1", "T70\nLaps MAE", "T70\nWasserstein W1"]
    m_keys = ["V5_IRL_physics_swap", "BlackBox_GBDT_T100S", "Physics_90DOD", "Student"]
    m_lbls = ["V5 IRL (零样本物理迁移)", "黑箱 GBDT (T100S直接迁移)", "物理 90%DoD", "工程静态基线"]
    cols = ["#0EA5E9", "#8B5CF6", "#F59E0B", "#EF4444"]
    x = np.arange(len(cats))
    w = 0.19
    for i, (mk, lbl, col) in enumerate(zip(m_keys, m_lbls, cols)):
        vals = [
            t2["T100"][mk]["laps_mae"],
            t2["T100"][mk]["wasserstein_laps"],
            t2["T70"][mk]["laps_mae"],
            t2["T70"][mk]["wasserstein_laps"],
        ]
        bars = ax2.bar(x + (i - 1.5) * w, vals, width=w, color=col, alpha=0.90, label=lbl)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, color="#1E293B")

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontproperties=fp, fontsize=9.8)
    ax2.set_ylabel("误差指标 (越小越优)", fontproperties=fp, fontsize=10.5)
    ax2.set_title("B. T100 与 T70 跨机型零样本预测误差对照", fontproperties=fp, fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="y")
    ax2.legend(prop=fp, frameon=True, facecolor="#F8FAFC", fontsize=8.5)

    fig.suptitle("检验 2：冻结偏好参数 theta 下的跨机型零样本迁移 (T100S → T100 / T70)", fontproperties=fp, fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def plot_test3_rain_shock(data: Dict[str, Any], out_path: Path, fp: font_manager.FontProperties) -> None:
    t3 = data["test3_rain_shock"]
    regs = t3["regimes"]
    names = [r["name"] for r in regs]
    obs_within = [r["obs_within_site_ratio"] for r in regs]
    obs_daily = [r["obs_daily"] for r in regs]
    pred_daily = [r["pred_daily"] for r in regs]
    obs_rng = [r["obs_med_range_m"] for r in regs]
    pred_rng = [r["pred_expected_range_m"] for r in regs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")

    x = np.arange(len(names))
    w = 0.26
    b1 = ax1.bar(x - w, obs_within, width=w, color="#0284C7", alpha=0.88, label="实测同山场日架次倍率 (相对前干今晴)")
    b2 = ax1.bar(x, obs_daily, width=w, color="#64748B", alpha=0.75, label="实测全网日均架次倍率 (含活跃天数)")
    b3 = ax1.bar(x + w, pred_daily, width=w, color="#F97316", alpha=0.90, label="Layer 3 晴训零样本预测倍率")

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}x", ha="center", va="bottom", fontsize=8.0, color="#1E293B")

    ax1.axhline(1.0, color="#475569", linestyle="--", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontproperties=fp, fontsize=10.2)
    ax1.set_ylabel("相对晴干基准作业倍率", fontproperties=fp, fontsize=10.5)
    ax1.set_title(f"A. 停雨脉冲与泥泞冲击 (实测 {t3['pulse_obs_ratio']:.2f}x vs 预测 {t3['pulse_pred_ratio']:.2f}x)", fontproperties=fp, fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_ylim(0.0, 2.32)
    ax1.grid(axis="y")
    ax1.legend(prop=fp, frameon=True, facecolor="#F8FAFC", fontsize=8.3, loc="upper right")

    # Panel B: Distance shift & Cost breakdown
    ax2_twin = ax2.twinx()
    l1 = ax2.plot(x, obs_rng, marker="o", linewidth=2.3, color="#0EA5E9", label="实测中位作业距 range_m (左轴)")
    l2 = ax2.plot(x, pred_rng, marker="s", linewidth=2.3, linestyle="--", color="#10B981", label="Layer 3 预测期望作业距 (左轴)")
    c_gnd = [r["pred_c_ground_yuan_t"] for r in regs]
    c_uav = [r["pred_c_uav_yuan_t"] for r in regs]
    b_cg = ax2_twin.bar(x - 0.14, c_gnd, width=0.25, color="#EF4444", alpha=0.25, label="地面泥泞替代成本 (右轴, 元/t)")
    b_cu = ax2_twin.bar(x + 0.14, c_uav, width=0.25, color="#F59E0B", alpha=0.28, label="无人机全成本 (右轴, 元/t)")

    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontproperties=fp, fontsize=10.2)
    ax2.set_ylabel("作业距 (m)", fontproperties=fp, fontsize=10.5)
    ax2_twin.set_ylabel("单位搬运成本 (元/吨)", fontproperties=fp, fontsize=10.5)
    ax2.set_title("B. 雨后泥泞期外推作业距偏移与成本反转", fontproperties=fp, fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(True)

    ax2.set_ylim(255.0, 535.0)
    ax2_twin.set_ylim(0.0, 315.0)
    handles = l1 + l2 + [b_cg, b_cu]
    lbls = [h.get_label() for h in handles]
    ax2.legend(handles, lbls, prop=fp, frameon=True, facecolor="#F8FAFC", fontsize=8.0, loc="upper center", ncol=2)

    fig.suptitle("检验 3：外生降雨与林道泥泞冲击反事实 (严格仅用前干今晴样本校准)", fontproperties=fp, fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def plot_test4_distance_and_120kg(data: Dict[str, Any], out_path: Path, fp: font_manager.FontProperties) -> None:
    t4 = data["test4_distance_band_and_120kg"]
    bands = t4["slope_bands"]
    cf = t4["counterfactual_120kg"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: Slope strata [d_min, d_max] vs observed [P05, P50, P95]
    y = np.arange(len(bands))
    lbls = [b["label"] for b in bands]
    for i, b in enumerate(bands):
        dmin = b["d_min"] if b["d_min"] is not None else 0.0
        dmax = b["d_max"] if b["d_max"] is not None else 0.0
        if dmax > dmin:
            ax1.barh(i, dmax - dmin, left=dmin, height=0.38, color="#0EA5E9", alpha=0.35, edgecolor="#0284C7", linewidth=1.6, label="模型内生服务带 [d_min, d_max]" if i == 0 else None)
            ax1.text(dmax + 12, i + 0.14, f"[{dmin:.0f}, {dmax:.0f}]m", va="center", fontsize=8.5, color="#0369A1")
        p05, p50, p95 = b["obs_p05"], b["obs_p50"], b["obs_p95"]
        ax1.plot([p05, p95], [i - 0.16, i - 0.16], color="#334155", linewidth=2.6, label="实测 [P05, P95] 区间" if i == 0 else None)
        ax1.scatter([p50], [i - 0.16], color="#F97316", s=55, zorder=5, label="实测 P50 中位距" if i == 0 else None)

    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontproperties=fp, fontsize=10.2)
    ax1.invert_yaxis()
    ax1.set_xlabel("作业水平距 range_m (m)", fontproperties=fp, fontsize=10.5)
    ax1.set_title("A. 分坡度内生服务带 [d_min, d_max] vs 11.4万架次实测", fontproperties=fp, fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlim(0, 1580)
    ax1.grid(axis="x")
    ax1.legend(prop=fp, frameon=True, facecolor="#F8FAFC", fontsize=8.8, loc="upper right")

    # Panel B: Future120 (120 kg) Counterfactual Comparison
    keys = ["T100S_baseline_72kg", "T100S", "Future120_same_batt_215kwh", "Future120"]
    k_lbls = ["T100S 实飞均值\n(72.7kg, 2.15kWh)", "T100S 最优载重\n(86-90kg, 2.15kWh)", "Future120 同电池\n(110-120kg, 2.15kWh)", "Future120 升级电池\n(110-120kg, 2.80kWh)"]
    cols = ["#64748B", "#0EA5E9", "#F59E0B", "#10B981"]

    c_uavs = [cf[k]["c_uav_yuan_t"] for k in keys]
    d_maxs = [cf[k]["d_max"] if cf[k]["d_max"] is not None else 0.0 for k in keys]
    utils = [cf[k]["utilization_t_hr"] for k in keys]
    laps_v = [cf[k]["expected_laps"] for k in keys]

    xk = np.arange(len(keys))
    bars = ax2.bar(xk, c_uavs, width=0.46, color=cols, alpha=0.90)
    for bar, k_i in zip(bars, range(len(keys))):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2.0,
            f"{c_uavs[k_i]:.1f} 元/t\n{laps_v[k_i]:.2f}趟 | {utils[k_i]:.2f}t/h\nd_max={d_maxs[k_i]:.0f}m",
            ha="center", va="bottom", fontproperties=fp, fontsize=8.2, color="#0F172A",
        )

    ax2.set_xticks(xk)
    ax2.set_xticklabels(k_lbls, fontproperties=fp, fontsize=9.0)
    ax2.set_ylim(0, max(c_uavs) * 1.38)
    ax2.set_ylabel("内生单位作业成本 (元/吨)", fontproperties=fp, fontsize=10.5)
    ax2.set_title("B. 120 kg 级机型 (Future120) 内生再优化与成本跃迁", fontproperties=fp, fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="y")

    fig.suptitle("检验 4：地形-距路内生服务距离带与 120 kg 机型反事实演化", fontproperties=fp, fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def main() -> None:
    if not RESULTS_JSON.exists():
        raise FileNotFoundError(f"Missing {RESULTS_JSON}. Run run_4tests.py first.")
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fp = _setup_style()

    plot_test1_tail_bias(data, FIG_DIR / "fig_v5_test1_tail_bias.png", fp)
    plot_test2_zeroshot(data, FIG_DIR / "fig_v5_test2_zeroshot_transfer.png", fp)
    plot_test3_rain_shock(data, FIG_DIR / "fig_v5_test3_rain_shock.png", fp)
    plot_test4_distance_and_120kg(data, FIG_DIR / "fig_v5_test4_distance_band_120kg.png", fp)
    print(f"[V5] Generated 4 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
