import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Styling & CJK fonts
plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8

NAVY = "#1B365D"
TEAL = "#2A7B88"
AMBER = "#C97A2B"
RED = "#B8433E"
SLATE = "#6E7B8B"
LIGHT_BG = "#F8FAFC"
GRID = "#E2E8F0"

OUT = Path("/data/bamboo_mujoco_sim/v4/beamer_report/figs")
OUT.mkdir(parents=True, exist_ok=True)

def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)

# ---------------------------------------------------------
# Fig 1: Data Funnel / Multi-source Observation Structure
# ---------------------------------------------------------
def make_fig1():
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    stages = [
        ("基础作业底库\n(全量平台台账)", 120288, "覆盖多山场与多飞手历史运输记录", NAVY),
        ("T100 / T100S 有效作业\n(有距离、趟数、时长)", 84960, "T100S: 56,756 | T100: 28,204", "#264B7A"),
        ("完整起止电量架次\n(V4.3 留出验证主样本)", 47121, "T100S: 45,394 (595场/33账号) | T100: 1,727 (33场/5账号)", TEAL),
        ("锁定动力学验收池\n(MuJoCo 正式评测)", 600, "T100 与 T100S 各 300 条，覆盖多作业点", AMBER),
        ("逐秒对照与细粒度样本\n(10Hz 回放 / 电压电流)", 70, "70 条跨场复测 + 24 条 10Hz 回放 + 5 条完整电压电流", SLATE),
    ]
    y_pos = np.arange(len(stages))[::-1]
    # Use log-scaled visual bar lengths for readability while printing exact counts
    widths = [np.log10(s[1]) for s in stages]
    max_w = max(widths)

    for i, (label, cnt, note, col) in enumerate(stages):
        y = y_pos[i]
        w = widths[i]
        ax.barh(y, w, height=0.60, color=col, alpha=0.92, edgecolor="none")
        ax.text(w + 0.08, y + 0.10, f"{cnt:,} 条", va="center", ha="left",
                fontsize=11, fontweight="bold", color=col)
        ax.text(w + 0.08, y - 0.16, note, va="center", ha="left",
                fontsize=8.5, color="#475569")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([s[0] for s in stages], fontsize=9.5, color="#1E293B")
    ax.set_xlim(0, max_w + 3.4)
    ax.set_xticks([])
    for sp in ["top", "right", "bottom"]:
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.set_title("多层级真实观测数据体系（柱长按对数尺度示意，右侧为真实样本量）",
                 fontsize=10.5, fontweight="bold", color=NAVY, loc="left", pad=10)
    plt.tight_layout()
    fig.savefig(OUT / "fig1_data_funnel.pdf", bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------
# Fig 2: Real Flight vs Simulation Second-by-Second Profile (F032)
# ---------------------------------------------------------
def make_fig2():
    v = json.load(open("/data/bamboo_mujoco_sim/v4/logstudy/viewer.json"))
    case = v["F032"]
    pts = case["points"]
    t = np.arange(len(pts), dtype=float)
    def col(idx):
        return np.array([np.nan if p[idx] is None else float(p[idx]) for p in pts])

    h_obs, h_sim = col(0), col(1)
    d_obs, d_sim = col(6), col(7)
    soc_obs, soc_sim = col(8), col(9)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 4.6), sharex=True,
                                   gridspec_kw={"height_ratios": [1.15, 1.0]})

    # Top panel: horizontal distance & relative height
    ax1.plot(t, d_obs, color=NAVY, lw=1.7, label="实飞离基地水平距离 (m)")
    ax1.plot(t, d_sim, color=AMBER, lw=1.5, ls="--", label="仿真离基地水平距离 (m)")
    ax1.set_ylabel("离基地距离 (m)", fontsize=9.5, color=NAVY)
    clean_ax(ax1)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.5)
    ax1.set_title("典型 4 趟作业逐秒对照（T100S，均重 71.8 kg：实飞 607 秒 vs 仿真 430 秒）",
                  fontsize=10.5, fontweight="bold", color=NAVY, loc="left", pad=8)

    # Annotate lap peaks on real flight
    ax1.annotate("4 趟往返波峰\n(去程空载→挂货→返程重载)", xy=(165, np.nanmax(d_obs)*0.94),
                 xytext=(245, np.nanmax(d_obs)*0.98),
                 arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.9),
                 fontsize=8.2, color="#334155")

    # Bottom panel: SOC comparison
    ax2.plot(t, soc_obs, color=NAVY, lw=1.8, label="实飞剩余电量 SOC (%)")
    ax2.plot(t, soc_sim, color=TEAL, lw=1.8, ls="--", label="物理仿真剩余电量 SOC (%)")
    ax2.axvline(case["sim"], color=TEAL, ls=":", lw=1.2)
    ax2.axvline(case["obs"], color=NAVY, ls=":", lw=1.2)
    ax2.annotate("仿真提前结束\n(430 s)", xy=(case["sim"], 40), xytext=(case["sim"]-115, 32),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0),
                 fontsize=8.3, color=TEAL, fontweight="bold")
    ax2.annotate("实飞结束\n(607 s)", xy=(case["obs"], 20), xytext=(case["obs"]-105, 16),
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0),
                 fontsize=8.3, color=NAVY, fontweight="bold")
    ax2.set_xlabel("作业时间 (秒)", fontsize=9.5, color="#1E293B")
    ax2.set_ylabel("剩余电量 SOC (%)", fontsize=9.5, color="#1E293B")
    ax2.set_ylim(5, 105)
    clean_ax(ax2)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(OUT / "fig2_real_vs_sim_profile.pdf", bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------
# Fig 3: First-round 70-sortie benchmark (Student vs V4.1 vs V4.2)
# ---------------------------------------------------------
def make_fig3():
    s = pd.read_csv("/data/bamboo_mujoco_sim/v4/logstudy/energy/summary.csv")
    subsets = [("all", "全部 70 架次\n(39 山场)"), ("T100S", "T100S\n(61 架次)"), ("T100", "T100\n(9 架次)")]
    methods = [
        ("student", "学生原始公式", TEAL),
        ("strata_orig", "学生分机型公式", "#5FA3AD"),
        ("v41", "物理仿真 V4.1", AMBER),
        ("v42", "物理仿真 V4.2", RED),
    ]
    fig, ax = plt.subplots(figsize=(7.8, 4.1))
    x = np.arange(len(subsets))
    w = 0.19
    for idx, (m_key, m_lbl, col) in enumerate(methods):
        vals = [float(s[(s.subset == sub) & (s.method == m_key)]["mae_pp"].iloc[0]) for sub, _ in subsets]
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=m_lbl, alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 0.45, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=8.3, color="#1E293B", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in subsets], fontsize=9.5, color="#1E293B")
    ax.set_ylabel("耗电量平均绝对误差 MAE（电量百分点）", fontsize=9.5, color="#1E293B")
    ax.set_ylim(0, 30)
    clean_ax(ax)
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.8)
    ax.set_title("70 架次无重叠山场复测：精细参数版 V4.2 端到端误差反超学生基准（越低越好）",
                 fontsize=10.2, fontweight="bold", color=NAVY, loc="left", pad=10)
    plt.tight_layout()
    fig.savefig(OUT / "fig3_v42_benchmark.pdf", bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------
# Fig 4: Controlled-Duration Diagnostic & Bias Decomposition
# ---------------------------------------------------------
def make_fig4():
    dec = pd.read_csv("/data/bamboo_mujoco_sim/v4/logstudy/energy/decomposition.csv")
    a = dec[dec.subset == "all"].set_index("method")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.9), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: 2x2 controlled duration test
    groups = ["自己预测飞行时间\n(端到端)", "给定真实飞行时间\n(只考耗电速率)"]
    stu_vals = [a.loc["student", "mae_pp"], a.loc["observed_time_student_rate", "mae_pp"]]
    v42_vals = [a.loc["v42", "mae_pp"], a.loc["observed_time_v42_rate", "mae_pp"]]
    x = np.arange(2)
    w = 0.30
    b1 = ax1.bar(x - w/2, stu_vals, width=w, color=TEAL, label="学生原始公式")
    b2 = ax1.bar(x + w/2, v42_vals, width=w, color=NAVY, label="物理模型 V4.2")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width()/2, h + 0.5, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#1E293B")
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=9.2, color="#1E293B")
    ax1.set_ylabel("耗电 MAE（百分点）", fontsize=9.5)
    ax1.set_ylim(0, 26)
    clean_ax(ax1)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.8)
    ax1.set_title("控制变量实验：喂入真实时长后格局逆转", fontsize=10, fontweight="bold", color=NAVY, loc="left", pad=8)

    # Right: Bias decomposition of V4.2 (+16.48 = +16.71 - 0.23)
    comps = ["总平均偏差\n(V4.2 减实测)", "时长高估贡献\n(等待+升降)", "耗电速率偏差\n(功率计算)"]
    cvals = [a.loc["v42", "bias_pp"], a.loc["v42", "time_bias_pp"], a.loc["v42", "rate_bias_pp"]]
    cols = [RED, AMBER, TEAL]
    bars = ax2.bar(np.arange(3), cvals, width=0.52, color=cols, alpha=0.92)
    ax2.axhline(0, color="#475569", lw=0.9)
    for b, v in zip(bars, cvals):
        y_txt = v + 0.6 if v >= 0 else v - 1.5
        ax2.text(b.get_x() + b.get_width()/2, y_txt, f"{v:+.2f} pp",
                 ha="center", va="bottom" if v >= 0 else "top",
                 fontsize=9.2, fontweight="bold", color="#1E293B")
    ax2.set_xticks(np.arange(3))
    ax2.set_xticklabels(comps, fontsize=8.8, color="#1E293B")
    ax2.set_ylabel("平均偏差（电量百分点）", fontsize=9.5)
    ax2.set_ylim(-4, 21)
    clean_ax(ax2)
    ax2.set_title("V4.2 平均高估偏差拆解（70 架次）", fontsize=10, fontweight="bold", color=NAVY, loc="left", pad=8)

    plt.tight_layout()
    fig.savefig(OUT / "fig4_error_decomposition.pdf", bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------
# Fig 5: V4.3 Large-scale OOF Validation (47,121 sorties)
# ---------------------------------------------------------
def make_fig5():
    df = pd.read_csv("/data/bamboo_mujoco_sim/v4/logstudy/v43/predictions.csv")
    splits = [("account", "跨账号\n(零重叠)"), ("site", "跨山场 5 折\n(剔除 150m)"), ("forward", "未来日期\n(后 20%)")]
    models_plot = [
        ("student_pp", "学生主公式", SLATE),
        ("student_strata_pp", "学生分机型", "#94A3B8"),
        ("pred_pp", "V4.3 (实际载重)", NAVY),
        ("fixed_pp", "V4.3 (统一 70 kg)", TEAL),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
    for ax, ac, subtitle in zip(axes, ["T100S", "T100"],
                                ["T100S 主力机型 (45,394 架次 / 33 账号)", "T100 机型 (1,727 架次 / 5 账号)"]):
        x = np.arange(len(splits))
        w = 0.19
        for idx, (col_pp, lbl, col) in enumerate(models_plot):
            vals = []
            for sp, _ in splits:
                g = df[(df.model == ac) & (df.split == sp)]
                vals.append((g[col_pp] - g["obs_pp"]).abs().mean())
            bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=lbl, alpha=0.93)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width()/2, v + 0.35, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1E293B")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in splits], fontsize=8.8, color="#1E293B")
        ax.set_title(subtitle, fontsize=9.8, fontweight="bold", color=NAVY, loc="left", pad=8)
        clean_ax(ax)

    axes[0].set_ylabel("耗电量平均绝对误差 MAE（百分点）", fontsize=9.5)
    axes[0].set_ylim(0, 27)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True,
               facecolor="white", edgecolor=GRID, fontsize=8.8, bbox_to_anchor=(0.5, 1.03))
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT / "fig5_v43_oof_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------
# Fig 6: Laps Breakdown + Binned Calibration Curve (T100S account)
# ---------------------------------------------------------
def make_fig6():
    df = pd.read_csv("/data/bamboo_mujoco_sim/v4/logstudy/v43/predictions.csv")
    g = df[(df.model == "T100S") & (df.split == "account")].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.9))

    # Left: MAE by trip count bucket
    buckets = [("1-2 趟", g.laps <= 2), ("3 趟", g.laps == 3),
               ("4-5 趟", g.laps.isin([4, 5])), ("6+ 趟", g.laps >= 6)]
    x = np.arange(len(buckets))
    w = 0.25
    stu = [(g[m].student_pp - g[m].obs_pp).abs().mean() for _, m in buckets]
    v43 = [(g[m].pred_pp - g[m].obs_pp).abs().mean() for _, m in buckets]
    fix = [(g[m].fixed_pp - g[m].obs_pp).abs().mean() for _, m in buckets]
    b1 = ax1.bar(x - w, stu, width=w, color=SLATE, label="学生主公式")
    b2 = ax1.bar(x, v43, width=w, color=NAVY, label="V4.3 (实际载重)")
    b3 = ax1.bar(x + w, fix, width=w, color=TEAL, label="V4.3 (统一 70 kg)")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width()/2, h + 0.4, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.6, color="#1E293B")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{lbl}\n(n={int(m.sum()):,})" for lbl, m in buckets], fontsize=8.3)
    ax1.set_ylabel("耗电 MAE（百分点）", fontsize=9.3)
    ax1.set_ylim(0, 26)
    clean_ax(ax1)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.2)
    ax1.set_title("分趟数表现：短趟与长趟误差收窄最明显", fontsize=9.8, fontweight="bold", color=NAVY, loc="left", pad=8)

    # Right: Binned calibration curve (Predicted vs Observed SOC drain)
    bins = np.linspace(15, 95, 17)
    g["bin"] = pd.cut(g["pred_pp"], bins)
    cal = g.groupby("bin", observed=True)["obs_pp"].agg(
        med="median", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75), n="size"
    ).reset_index()
    cal["mid"] = cal["bin"].apply(lambda iv: 0.5 * (iv.left + iv.right)).astype(float)
    cal = cal[cal["n"] >= 30]

    # Also student calibration
    g["sbin"] = pd.cut(g["student_pp"], bins)
    scal = g.groupby("sbin", observed=True)["obs_pp"].agg(med="median", n="size").reset_index()
    scal["mid"] = scal["sbin"].apply(lambda iv: 0.5 * (iv.left + iv.right)).astype(float)
    scal = scal[scal["n"] >= 30]

    ax2.plot([10, 98], [10, 98], color="#94A3B8", ls="--", lw=1.1, label="理想 45° 对角线")
    ax2.fill_between(cal["mid"], cal["q25"], cal["q75"], color=NAVY, alpha=0.16, label="V4.3 实测四分位带 (P25-P75)")
    ax2.plot(cal["mid"], cal["med"], color=NAVY, lw=2.0, marker="o", ms=4, label="V4.3 预测对应实测中位数")
    ax2.plot(scal["mid"], scal["med"], color=AMBER, lw=1.6, ls="-.", marker="s", ms=3.5, label="学生公式对应实测中位数")
    ax2.set_xlabel("模型预测耗电量（百分点）", fontsize=9.3)
    ax2.set_ylabel("实测耗电量（百分点）", fontsize=9.3)
    ax2.set_xlim(12, 98)
    ax2.set_ylim(12, 98)
    clean_ax(ax2)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.8)
    ax2.set_title("跨账号校准曲线（T100S，N = 45,394）", fontsize=9.8, fontweight="bold", color=NAVY, loc="left", pad=8)

    plt.tight_layout()
    fig.savefig(OUT / "fig6_v43_laps_and_scatter.pdf", bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------
# Fig 7: Ablation Waterfall (Time vs Rate contribution in V4.3)
# ---------------------------------------------------------
def make_fig7():
    df = pd.read_csv("/data/bamboo_mujoco_sim/v4/logstudy/v43/predictions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8), sharey=True)

    for ax, ac, title in zip(axes, ["T100S", "T100"],
                             ["T100S 跨账号消融（N = 45,394）", "T100 跨账号消融（N = 1,727）"]):
        g = df[(df.model == ac) & (df.split == "account")]
        m0 = (g.student_pp - g.obs_pp).abs().mean()
        m1 = (g.clock_only_pp - g.obs_pp).abs().mean()
        m2 = (g.pred_pp - g.obs_pp).abs().mean()
        d_time = m0 - m1
        d_rate = m1 - m2
        tot = m0 - m2
        pct_time = d_time / tot * 100
        pct_rate = d_rate / tot * 100

        labels = ["学生主公式\n(旧时长+11kW)", "仅升级时长\n(V4.3时长+11kW)", "完整 V4.3\n(新时长+新速率)"]
        vals = [m0, m1, m2]
        cols = [SLATE, AMBER, NAVY]
        bars = ax.bar(np.arange(3), vals, width=0.52, color=cols, alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 0.45, f"{v:.2f} pp",
                    ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#1E293B")

        # Annotate step drops
        ax.annotate(f"−{d_time:.2f} pp\n(占改进 {pct_time:.0f}%)",
                    xy=(1, m1 + 1.8), xytext=(0.48, (m0 + m1)/2 + 1.8),
                    arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2),
                    ha="center", fontsize=8.3, color="#92400E", fontweight="bold")
        ax.annotate(f"−{d_rate:.2f} pp\n(占改进 {pct_rate:.0f}%)",
                    xy=(2, m2 + 1.8), xytext=(1.55, (m1 + m2)/2 + 2.5),
                    arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2),
                    ha="center", fontsize=8.3, color=NAVY, fontweight="bold")

        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(labels, fontsize=8.5, color="#1E293B")
        ax.set_title(title, fontsize=9.8, fontweight="bold", color=NAVY, loc="left", pad=8)
        clean_ax(ax)

    axes[0].set_ylabel("跨账号耗电 MAE（百分点）", fontsize=9.5)
    axes[0].set_ylim(0, 23)
    plt.tight_layout()
    fig.savefig(OUT / "fig7_v43_ablation.pdf", bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    print("ALL 7 FIGURES GENERATED SUCCESSFULLY:", sorted(p.name for p in OUT.glob("*.pdf")))
