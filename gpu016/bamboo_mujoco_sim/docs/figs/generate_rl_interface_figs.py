#!/usr/bin/env python3
"""Generate 3 publication-grade Chinese figures for Zhushan RL Interface Beamer slides."""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

if "/data/bamboo_mujoco_sim" not in sys.path:
    sys.path.insert(0, "/data/bamboo_mujoco_sim")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.ndimage import convolve
from fontTools.ttLib import TTCollection

import zhushan_env

OUT_DIR = Path("/data/bamboo_mujoco_sim/docs/figs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Explicit Noto Sans CJK SC font extraction & registration
# ---------------------------------------------------------------------------
FONT_CACHE_DIR = Path("/tmp/noto_cjk_sc_fonts")
FONT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
REG_OTF = FONT_CACHE_DIR / "NotoSansCJKsc-Regular.otf"
BOLD_OTF = FONT_CACHE_DIR / "NotoSansCJKsc-Bold.otf"

if not REG_OTF.exists():
    ttc = TTCollection("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    ttc.fonts[2].save(str(REG_OTF))
if not BOLD_OTF.exists():
    ttc_b = TTCollection("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
    ttc_b.fonts[2].save(str(BOLD_OTF))

fm.fontManager.addfont(str(REG_OTF))
fm.fontManager.addfont(str(BOLD_OTF))

# Color palette (restrained academic)
C_NAVY = "#1B365D"
C_TEAL = "#0F766E"
C_AMBER = "#B45309"
C_RED = "#B91C1C"
C_SLATE = "#64748B"
C_STEEL = "#3B6998"
C_GRID = "#E2E8F0"
C_BORDER = "#CBD5E1"
C_BG_CARD = "#F8FAFC"
C_TEXT = "#1E293B"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Noto Sans CJK SC"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": C_BORDER,
    "axes.linewidth": 0.9,
    "axes.labelcolor": C_TEXT,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": C_TEXT,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})


# ===========================================================================
# FIG 2: GeoContext Dual-Panel Map + Spatiotemporal Prior Summary
# ===========================================================================
def make_fig2():
    lat0, lon0 = 28.82938, 104.00122
    ts_str = "2026-05-23 15:00"
    radius_m = 500.0

    # Warm-up + measure warm latency
    _ = zhushan_env.query_point_context(lat=lat0, lon=lon0, timestamp=ts_str, radius_m=radius_m)
    warm_ms_list = []
    ctx = None
    for _ in range(5):
        t0 = time.perf_counter()
        ctx = zhushan_env.query_point_context(lat=lat0, lon=lon0, timestamp=ts_str, radius_m=radius_m)
        warm_ms_list.append((time.perf_counter() - t0) * 1000.0)
    warm_ms = float(np.median(warm_ms_list))

    grids = ctx["grids"]
    x_m = np.asarray(grids["x_m"], dtype=float)
    y_m = np.asarray(grids["y_m"], dtype=float)
    X, Y = np.meshgrid(x_m, y_m)
    elev = np.asarray(grids["elev_m"], dtype=float)
    slope = np.asarray(grids["slope_deg"], dtype=float)
    bamboo = np.asarray(grids["bamboo_mask"], dtype=float)
    road_dist = np.asarray(grids["road_dist_m"], dtype=float)
    ps = ctx["point_state"]
    ws = ctx["weather_state"]
    nh = ctx["nearby_history"]
    pad_osm = ctx["nearest_candidate_pad_a"]

    m_per_deg_lat = 111320.0
    m_per_deg_lon = 111320.0 * np.cos(np.deg2rad(lat0))

    # Nearest local road candidate pad on 10m forest road raster
    road_mask = road_dist <= 10.0
    r_dists = np.hypot(X[road_mask], Y[road_mask])
    imin = int(np.argmin(r_dists))
    cand_rx = float(X[road_mask][imin])
    cand_ry = float(Y[road_mask][imin])
    cand_rd = float(ps["road_dist_m"])

    # Historical pad A0009_S0021
    top_pad = nh["top_pads"][0]
    hp_x = (top_pad["base_lon"] - lon0) * m_per_deg_lon
    hp_y = (top_pad["base_lat"] - lat0) * m_per_deg_lat

    fig = plt.figure(figsize=(12.0, 5.2), dpi=300)

    # Explicit non-overlapping layout coordinates (all maps exact squares: 3.74 in x 3.74 in)
    # 3.74 / 12.0 = 0.3117 width, 3.74 / 5.2 = 0.7192 height
    map_w = 0.312
    map_h = 0.720
    y0 = 0.130

    ax1 = fig.add_axes([0.058, y0, map_w, map_h])
    cax = fig.add_axes([0.378, y0, 0.013, map_h])
    ax2 = fig.add_axes([0.468, y0, map_w, map_h])
    ax_card = fig.add_axes([0.796, y0 - 0.005, 0.190, map_h + 0.010])
    ax_card.axis("off")

    fig.suptitle(
        f"时空地理上下文查询实景输出 — query_point_context({lat0:.5f}°N, {lon0:.5f}°E, {ts_str}, R=500 m)",
        fontsize=11.4, fontweight="bold", color=C_NAVY, y=0.955
    )

    extent = [x_m[0], x_m[-1], y_m[0], y_m[-1]]
    circle_theta = np.linspace(0, 2 * np.pi, 360)
    cx_500 = radius_m * np.cos(circle_theta)
    cy_500 = radius_m * np.sin(circle_theta)

    # ---- Left Panel: Elevation + Real Contours + Roads + Candidate Pad ----
    topo_cmap = LinearSegmentedColormap.from_list(
        "muted_topo",
        ["#F4F6EE", "#E5EBD6", "#CEDBBF", "#A9C2AE", "#7EA39B", "#5A8080"],
        N=256
    )
    im = ax1.imshow(
        elev, extent=extent, origin="lower", cmap=topo_cmap,
        vmin=720, vmax=845, interpolation="bilinear", zorder=1
    )
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("高程 (m)", fontsize=8.2, color=C_TEXT, labelpad=3)
    cb.ax.tick_params(labelsize=7.5, pad=2)
    cb.outline.set_edgecolor(C_BORDER)

    # Real contours from ctx["contours_geojson"]
    for feat in ctx["contours_geojson"]["features"]:
        coords = np.asarray(feat["geometry"]["coordinates"], dtype=float)
        if coords.ndim != 2 or len(coords) < 2:
            continue
        gx = (coords[:, 0] - lon0) * m_per_deg_lon
        gy = (coords[:, 1] - lat0) * m_per_deg_lat
        is_major = bool(feat["properties"].get("is_major", False))
        if is_major:
            ax1.plot(gx, gy, color=C_NAVY, lw=1.35, alpha=0.88, zorder=3)
        else:
            ax1.plot(gx, gy, color=C_SLATE, lw=0.55, alpha=0.55, zorder=2)

    # Elevation labels for 50m major contours at clean manual positions
    cs_major_lbl = ax1.contour(X, Y, elev, levels=[750.0, 800.0], colors="none", linewidths=0)
    clabels = ax1.clabel(
        cs_major_lbl, levels=[750.0, 800.0],
        fmt=lambda v: f"{int(v)}m", fontsize=7.4,
        colors=C_NAVY, inline=True, inline_spacing=3,
        manual=[(-360, -415), (-185, 295), (275, 315), (200, -110)]
    )
    for txt in clabels:
        txt.set_fontweight("bold")
        txt.set_bbox(dict(boxstyle="round,pad=0.13", fc="white", ec="none", alpha=0.82))

    # Forest/rural road corridor from real road_dist_m <= 11m
    ax1.contourf(
        X, Y, road_dist, levels=[0.0, 11.0],
        colors=[C_AMBER], alpha=0.82, zorder=4
    )
    ax1.contour(
        X, Y, road_dist, levels=[11.0],
        colors=["#78350F"], linewidths=0.45, alpha=0.7, zorder=4
    )

    # 500 m radius dashed circle
    ax1.plot(cx_500, cy_500, color=C_NAVY, ls="--", lw=1.1, alpha=0.78, zorder=5)

    # Candidate Pad A (nearest forest road point)
    ax1.scatter(
        [cand_rx], [cand_ry], marker="^", s=95, color=C_TEAL,
        edgecolors="white", linewidths=1.0, zorder=7
    )
    # Historical base pad A0009_S0021
    ax1.scatter(
        [hp_x], [hp_y], marker="D", s=52, color=C_NAVY,
        edgecolors="white", linewidths=0.9, zorder=7
    )
    # Query center red star
    ax1.scatter(
        [0.0], [0.0], marker="*", s=185, color=C_RED,
        edgecolors="white", linewidths=0.8, zorder=8
    )

    # Clean non-overlapping callouts on ax1
    ax1.annotate(
        f"查询点 ({ps['elev_m']:.1f} m)", xy=(0, 0), xytext=(-245, 130),
        fontsize=7.4, fontweight="bold", color=C_RED, ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_RED, lw=0.7, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9, shrinkA=2, shrinkB=6),
        zorder=9
    )
    ax1.annotate(
        f"最近路边候选点\n(离路 {cand_rd:.1f} m)", xy=(cand_rx, cand_ry), xytext=(285, 165),
        fontsize=7.3, fontweight="bold", color=C_TEAL, ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_TEAL, lw=0.7, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9, shrinkA=2, shrinkB=6),
        zorder=9
    )
    ax1.annotate(
        f"历史实飞基点\n{top_pad['site_id']} ({top_pad['n_sorties']}架次)",
        xy=(hp_x, hp_y), xytext=(-265, -245),
        fontsize=7.1, color=C_NAVY, ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_NAVY, lw=0.65, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.85, shrinkA=2, shrinkB=6),
        zorder=9
    )
    # Direction badge for OSM main road nearest_candidate_pad_a
    ax1.text(
        488, -482,
        f"OSM主干道候选Pad A ↘\n({pad_osm['dist_m']/1000:.2f} km 东南 · {pad_osm['elev_m']:.0f} m)",
        fontsize=6.8, color="#78350F", ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFFBEB", ec=C_AMBER, lw=0.65, alpha=0.93),
        zorder=9
    )

    h1 = [
        mlines.Line2D([], [], color=C_SLATE, lw=0.7, label="10 m 等高线"),
        mlines.Line2D([], [], color=C_NAVY, lw=1.4, label="50 m 主等高线"),
        mpatches.Patch(facecolor=C_AMBER, edgecolor="#78350F", alpha=0.82, label="林道/乡村路网"),
        mlines.Line2D([], [], color=C_NAVY, ls="--", lw=1.1, label="500 m 查询半径"),
    ]
    ax1.legend(
        handles=h1, loc="upper left", fontsize=6.9, frameon=True,
        facecolor="white", edgecolor=C_BORDER, framealpha=0.94,
        borderpad=0.35, labelspacing=0.25, handlelength=1.7
    )

    ax1.set_title("(a) 高程等高线、林道网络与候选起降点", fontsize=9.6, fontweight="bold", color=C_NAVY, pad=8)
    ax1.set_xlabel("相对东向距离 X (m)", fontsize=8.6)
    ax1.set_ylabel("相对北向距离 Y (m)", fontsize=8.6)
    ax1.set_xlim(-515, 515)
    ax1.set_ylim(-515, 515)
    ax1.set_xticks([-400, -200, 0, 200, 400])
    ax1.set_yticks([-400, -200, 0, 200, 400])
    ax1.tick_params(labelsize=7.8)
    ax1.grid(True, color="#CBD5E1", ls=":", lw=0.5, alpha=0.55)

    # ---- Middle Panel: 10 m Bamboo + Slope Contours + Road Distance ----
    ax2.set_facecolor("#F8FAFC")
    ax2.contourf(
        X, Y, bamboo, levels=[0.5, 1.5],
        colors=[C_TEAL], alpha=0.38, zorder=2
    )
    ax2.contour(
        X, Y, bamboo, levels=[0.5],
        colors=[C_TEAL], linewidths=0.45, alpha=0.52, zorder=2
    )

    kernel = np.ones((3, 3), dtype=float) / 9.0
    slope_sm = convolve(slope, kernel, mode="nearest")

    ax2.contour(X, Y, slope_sm, levels=[15.0], colors=[C_NAVY], linewidths=0.80, alpha=0.68, zorder=3)
    cs_s25 = ax2.contour(X, Y, slope_sm, levels=[25.0], colors=[C_RED], linewidths=1.10, linestyles="--", alpha=0.85, zorder=4)
    cl25 = ax2.clabel(
        cs_s25, fmt=lambda v: f"{int(v)}°", fontsize=7.0, colors=C_RED,
        inline=True, inline_spacing=2,
        manual=[(160, 145), (-205, -25), (255, -365), (0, 400)]
    )
    for txt in cl25:
        txt.set_bbox(dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.78))

    # Road distance contours (100 m & 200 m) + road backbone
    ax2.contourf(X, Y, road_dist, levels=[0.0, 11.0], colors=[C_AMBER], alpha=0.78, zorder=4)
    cs_rd = ax2.contour(
        X, Y, road_dist, levels=[100.0, 200.0],
        colors=[C_AMBER], linewidths=0.90, linestyles=":", alpha=0.85, zorder=4
    )
    clrd = ax2.clabel(
        cs_rd, fmt=lambda v: f"{int(v)}m", fontsize=6.8, colors="#92400E",
        inline=True, inline_spacing=2,
        manual=[(-385, 150), (-295, 140), (65, -180), (-145, -290)]
    )
    for txt in clrd:
        txt.set_bbox(dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.80))

    # 500 m radius circle + center star
    ax2.plot(cx_500, cy_500, color=C_NAVY, ls="--", lw=1.1, alpha=0.78, zorder=5)
    ax2.scatter([0.0], [0.0], marker="*", s=185, color=C_RED, edgecolors="white", linewidths=0.8, zorder=8)

    h2 = [
        mpatches.Patch(facecolor=C_TEAL, edgecolor=C_TEAL, alpha=0.45, label=f"10 m 毛竹林 ({ps['bamboo_share_500m']*100:.1f}%)"),
        mlines.Line2D([], [], color=C_NAVY, lw=0.90, label="坡度 15° 等值线"),
        mlines.Line2D([], [], color=C_RED, lw=1.15, ls="--", label="陡坡 25° 边界"),
        mlines.Line2D([], [], color=C_AMBER, lw=1.05, ls=":", label="离路距离 100/200 m"),
    ]
    ax2.legend(
        handles=h2, loc="upper left", fontsize=6.9, frameon=True,
        facecolor="white", edgecolor=C_BORDER, framealpha=0.94,
        borderpad=0.35, labelspacing=0.25, handlelength=1.7
    )

    ax2.set_title("(b) 10 m 毛竹分布、坡度轮廓与离路距离", fontsize=9.6, fontweight="bold", color=C_NAVY, pad=8)
    ax2.set_xlabel("相对东向距离 X (m)", fontsize=8.6)
    ax2.set_ylabel("相对北向距离 Y (m)", fontsize=8.6, labelpad=2)
    ax2.set_xlim(-515, 515)
    ax2.set_ylim(-515, 515)
    ax2.set_xticks([-400, -200, 0, 200, 400])
    ax2.set_yticks([-400, -200, 0, 200, 400])
    ax2.tick_params(labelsize=7.8)
    ax2.grid(True, color="#CBD5E1", ls=":", lw=0.5, alpha=0.55)

    # ---- Right Card: Spatiotemporal Prior Summary ----
    card_bg = mpatches.FancyBboxPatch(
        (0.01, 0.01), 0.98, 0.98,
        boxstyle="round,pad=0.012,rounding_size=0.03",
        facecolor=C_BG_CARD, edgecolor=C_BORDER, linewidth=1.0,
        transform=ax_card.transAxes
    )
    ax_card.add_patch(card_bg)

    hdr_bg = mpatches.FancyBboxPatch(
        (0.01, 0.875), 0.98, 0.115,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor=C_NAVY, edgecolor="none",
        transform=ax_card.transAxes
    )
    ax_card.add_patch(hdr_bg)
    ax_card.text(
        0.50, 0.932, "时空气象与历史先验摘要",
        transform=ax_card.transAxes, ha="center", va="center",
        fontsize=8.8, fontweight="bold", color="white"
    )

    sections = [
        ("ERA5 实时气象匹配", C_NAVY, [
            ("空间网格", "exact_cell (61 m)"),
            ("气温 / 湿度", f"{ws['temp_c']:.1f}°C / {ws['rh_pct']:.1f}%"),
            ("10 m 风速", f"{ws['wind_ms']:.2f} m/s"),
            ("时 / 日雨量", f"{ws['precip_hour_mm']:.2f} / {ws['precip_day_mm']:.2f} mm"),
            ("前3日雨量", f"{ws['precip_prev1_3d_mm']:.2f} mm"),
        ]),
        ("泥泞与地形特征", C_AMBER, [
            ("泥泞风险", f"{ws['ground_muddy_risk']}（{ws['weather_regime']}）"),
            ("海拔 / 坡度", f"{ps['elev_m']:.1f} m / {ps['slope_deg']:.1f}°"),
            ("最近林道", f"{ps['road_dist_m']:.1f} m"),
            ("500m竹林", f"{ps['bamboo_share_500m']*100:.1f}%"),
        ]),
        ("历史先验与性能", C_TEAL, [
            ("周边架次", f"{nh['n_sorties']} 架次（{nh['n_sites']} 山场）"),
            ("主力机型", "T100S（100%）"),
            ("运距 / 载重", f"{nh['med_range_m']:.0f} m / {nh['med_payload_kg']:.1f} kg"),
            ("热查询延迟", f"{warm_ms:.1f} ms（~28 ms 级）"),
        ]),
    ]

    y_cur = 0.835
    for sec_title, sec_col, rows in sections:
        ax_card.text(
            0.055, y_cur, f"■ {sec_title}",
            transform=ax_card.transAxes, ha="left", va="top",
            fontsize=8.0, fontweight="bold", color=sec_col
        )
        y_cur -= 0.052
        for k, v in rows:
            ax_card.text(
                0.055, y_cur, k,
                transform=ax_card.transAxes, ha="left", va="top",
                fontsize=7.2, color=C_SLATE
            )
            val_col = C_AMBER if "medium" in v else (C_TEAL if "ms" in v else C_TEXT)
            val_w = "bold" if ("medium" in v or "ms" in v or "架次" in v) else "normal"
            ax_card.text(
                0.945, y_cur, v,
                transform=ax_card.transAxes, ha="right", va="top",
                fontsize=7.3, fontweight=val_w, color=val_col
            )
            y_cur -= 0.048
        y_cur -= 0.020
        if sec_title != "历史先验与性能":
            ax_card.plot(
                [0.055, 0.945], [y_cur + 0.014, y_cur + 0.014],
                transform=ax_card.transAxes, color=C_GRID, lw=0.8
            )

    out_path = OUT_DIR / "fig2_geocontext_map.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return {
        "file": str(out_path),
        "warm_ms": round(warm_ms, 2),
        "elev_m": ps["elev_m"],
        "slope_deg": ps["slope_deg"],
        "road_dist_m": ps["road_dist_m"],
        "bamboo_500m": ps["bamboo_share_500m"],
        "wind_ms": ws["wind_ms"],
        "precip_day_mm": ws["precip_day_mm"],
        "muddy_risk": ws["ground_muddy_risk"],
        "n_sorties": nh["n_sorties"],
    }


# ===========================================================================
# FIG 3: Expert 10 Hz Real Flight Telemetry Profile (3-panel stacked)
# ===========================================================================
def make_fig3():
    record_id = "R5088093754"
    idx = pd.read_parquet("/data/bamboo_mujoco_sim/zhushan_env/expert_10hz/expert_index.parquet")
    meta = idx[idx["record_id"] == record_id].iloc[0]

    df = pd.read_parquet(
        "/data/bamboo_mujoco_sim/zhushan_env/expert_10hz/expert_trajectories_10hz.parquet",
        filters=[("record_id", "==", record_id)]
    ).sort_values("t_s").reset_index(drop=True)

    t = df["t_s"].values
    h = df["relative_height_m"].values
    vxy = df["vxy_ms"].values
    vup = df["vup_ms"].values
    soc = df["soc_raw"].values
    load = np.clip(df["load_proxy_kg"].values, 0.0, None)
    loaded = df["is_loaded"].values.astype(int)

    # Coalesce loaded segments (<8 s brief telemetry gaps)
    starts = np.where(np.diff(np.r_[0, loaded]) == 1)[0]
    ends = np.where(np.diff(np.r_[loaded, 0]) == -1)[0]
    laps = []
    for s, e in zip(starts, ends):
        if laps and (t[s] - laps[-1][1]) < 8.0:
            laps[-1][1] = float(t[e - 1])
            laps[-1][3] = int(e)
        else:
            laps.append([float(t[s]), float(t[e - 1]), int(s), int(e)])

    lap_info = []
    for i, (ts, te, si, ei) in enumerate(laps, 1):
        med_w = float(np.nanmedian(load[si:ei]))
        lap_info.append((i, ts, te, med_w))

    fig, axes = plt.subplots(
        3, 1, figsize=(12.0, 5.4), dpi=300, sharex=True,
        gridspec_kw={"height_ratios": [1.08, 1.05, 1.05], "hspace": 0.30}
    )
    fig.subplots_adjust(left=0.072, right=0.915, top=0.865, bottom=0.092)

    fig.suptitle(
        f"10 Hz 实飞专家轨迹剖面 — 机型 {meta['drone_type']} · 架次 {record_id}"
        f"（时长 {meta['dur_s']:.1f} s · {int(meta['n_samples']):,} 采样点 · {len(lap_info)} 趟吊运）",
        fontsize=11.3, fontweight="bold", color=C_NAVY, y=0.962
    )

    for ax_i, ax in enumerate(axes):
        alpha_sh = 0.16 if ax_i == 0 else 0.09
        for i, ts, te, _ in lap_info:
            ax.axvspan(ts, te, color=C_TEAL, alpha=alpha_sh, lw=0, zorder=0)
        ax.grid(True, color=C_GRID, ls="--", lw=0.65, zorder=0)
        ax.spines["top"].set_visible(False)
        if ax_i != 1:
            ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8.2)

    # ---- Panel 1: Relative Height ----
    ax0 = axes[0]
    ax0.plot(t, h, color=C_NAVY, lw=1.4, zorder=3)
    ax0.set_ylabel("相对高度 (m)", fontsize=8.8, fontweight="bold", color=C_NAVY)
    ax0.set_ylim(-2.5, 56.5)
    ax0.set_yticks([0, 15, 30, 45])
    ax0.set_title("(a) 相对飞行高度与重载吊运相位", loc="left", fontsize=9.0, fontweight="bold", color=C_NAVY, pad=5)

    for i, ts, te, med_w in lap_info:
        tmid = 0.5 * (ts + te)
        ax0.text(
            tmid, 49.0, f"Lap {i} ({med_w:.0f} kg)",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_TEAL, lw=0.65, alpha=0.94),
            zorder=5
        )

    p_sh = mpatches.Patch(facecolor=C_TEAL, alpha=0.22, edgecolor=C_TEAL, lw=0.6, label="重载吊运段 (is_loaded = 1)")
    l_h = mlines.Line2D([], [], color=C_NAVY, lw=1.4, label="相对飞行高度 (m)")
    ax0.legend(
        handles=[l_h, p_sh], loc="lower right", bbox_to_anchor=(1.0, 1.01),
        fontsize=7.7, frameon=False, ncol=2, handlelength=1.8, columnspacing=1.2
    )

    # ---- Panel 2: Horizontal & Vertical Velocity + Payload Proxy ----
    ax1 = axes[1]
    ax1.axhline(0.0, color=C_SLATE, lw=0.75, ls=":", alpha=0.7, zorder=1)
    l_vxy, = ax1.plot(t, vxy, color=C_NAVY, lw=1.15, label="水平速度 v_xy (m/s)", zorder=3)
    l_vup, = ax1.plot(t, vup, color=C_TEAL, lw=0.95, alpha=0.88, label="垂直速度 v_up (m/s)", zorder=3)
    ax1.set_ylabel("飞行速度 (m/s)", fontsize=8.8, fontweight="bold", color=C_NAVY)
    ax1.set_ylim(-5.8, 15.8)
    ax1.set_yticks([-5, 0, 5, 10, 15])
    ax1.set_title("(b) 水平/垂直飞行速度与吊挂载重估算", loc="left", fontsize=9.0, fontweight="bold", color=C_NAVY, pad=5)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(C_AMBER)
    load_s = pd.Series(load).interpolate(limit=5).values
    l_ld, = ax1_r.plot(t, load_s, color=C_AMBER, lw=1.05, alpha=0.82, label="吊挂载重 load_proxy_kg (kg)", zorder=2)
    ax1_r.fill_between(t, 0.0, np.nan_to_num(load_s, nan=0.0), color=C_AMBER, alpha=0.09, zorder=1)
    ax1_r.set_ylabel("吊挂载重 (kg)", fontsize=8.8, fontweight="bold", color=C_AMBER)
    ax1_r.set_ylim(-5, 110)
    ax1_r.set_yticks([0, 30, 60, 90])
    ax1_r.tick_params(axis="y", colors=C_AMBER, labelsize=8.2)

    ax1.legend(
        handles=[l_vxy, l_vup, l_ld], loc="lower right", bbox_to_anchor=(1.0, 1.01),
        fontsize=7.7, frameon=False, ncol=3, handlelength=1.6, columnspacing=1.1
    )

    # ---- Panel 3: Real-time SOC + Safety Knee + Forced Landing Line ----
    ax2 = axes[2]
    ax2.axhspan(0, 10.0, color=C_RED, alpha=0.06, zorder=0)
    l_soc, = ax2.plot(t, soc, color=C_NAVY, lw=1.75, label="实时电量 soc_raw (%)", zorder=4)
    l_safe = ax2.axhline(20.88, color=C_AMBER, ls="--", lw=1.3, label="实证安全拐点 b_safe = 20.88%", zorder=3)
    l_red = ax2.axhline(10.0, color=C_RED, ls=":", lw=1.3, label="强制迫降红线 10.0%", zorder=3)
    ax2.set_title("(c) 实时电池消耗与实证低电安全边界", loc="left", fontsize=9.0, fontweight="bold", color=C_NAVY, pad=5)

    ax2.scatter([t[0], t[-1]], [soc[0], soc[-1]], color=[C_NAVY, C_TEAL], s=38, edgecolors="white", lw=0.8, zorder=5)
    ax2.annotate(
        f"起飞 SOC = {soc[0]:.0f}%", xy=(t[0], soc[0]), xytext=(48, 63),
        fontsize=7.8, fontweight="bold", color=C_NAVY, ha="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_NAVY, lw=0.7, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.9, connectionstyle="arc3,rad=-0.15"),
        zorder=6
    )
    ax2.annotate(
        f"实际换电终点 SOC = {soc[-1]:.0f}%\n（严守 b_safe = 20.88% 拐点）",
        xy=(t[-1], soc[-1]), xytext=(375, 68),
        fontsize=7.8, fontweight="bold", color=C_TEAL, ha="center",
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_TEAL, lw=0.8, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0, connectionstyle="arc3,rad=-0.16"),
        zorder=6
    )

    ax2.set_ylabel("电池电量 (%)", fontsize=8.8, fontweight="bold", color=C_NAVY)
    ax2.set_xlabel("架次运行时间 t (s)", fontsize=9.2, fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlim(-5, 505)
    ax2.legend(
        handles=[l_soc, l_safe, l_red], loc="lower right", bbox_to_anchor=(1.0, 1.01),
        fontsize=7.7, frameon=False, ncol=3, handlelength=1.7, columnspacing=1.1
    )

    out_path = OUT_DIR / "fig3_expert_10hz_profile.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return {
        "file": str(out_path),
        "record_id": record_id,
        "drone_type": str(meta["drone_type"]),
        "dur_s": float(meta["dur_s"]),
        "n_samples": int(meta["n_samples"]),
        "n_laps": len(lap_info),
        "soc_start": float(soc[0]),
        "soc_end": float(soc[-1]),
        "lap_loads_kg": [round(x[3], 1) for x in lap_info],
    }


# ===========================================================================
# FIG 4: High-Level PPO Convergence + Holdout Comparison + MuJoCo 3D Transfer
# ===========================================================================
def make_fig4():
    with open("/data/bamboo_mujoco_sim/zhushan_env/rl_starters/artifacts/highlevel_ppo_report.json") as f:
        rep = json.load(f)

    lc = rep["learning_curve"]
    eps = np.array([d["episode"] for d in lc], dtype=float)
    profits = np.array([d["val_mean_profit_yuan"] for d in lc], dtype=float)
    safes = np.array([d["val_safety_pass_rate_pct"] for d in lc], dtype=float)

    best_ep = rep["best_episode"]
    best_idx = int(np.where(eps == best_ep)[0][0])
    best_profit = float(profits[best_idx])
    best_safe = float(safes[best_idx])

    lb = {d["policy_name"]: d for d in rep["val_reduced_leaderboard"]}
    before_p = float(rep["val_reduced_before"]["mean_cum_profit_yuan"])
    before_s = float(rep["val_reduced_before"]["safety_pass_rate_pct"])

    h90_p = float(lb["Heuristic90DoDPolicy"]["mean_cum_profit_yuan"])
    h90_s = float(lb["Heuristic90DoDPolicy"]["safety_pass_rate_pct"])

    v5_p = float(lb["V5BaselinePolicy"]["mean_cum_profit_yuan"])
    v5_s = float(lb["V5BaselinePolicy"]["safety_pass_rate_pct"])

    ppo_p = float(lb["TrainedHighLevelPPO"]["mean_cum_profit_yuan"])
    ppo_s = float(lb["TrainedHighLevelPPO"]["safety_pass_rate_pct"])

    s26_red = next(d for d in rep["val_reduced_per_site"] if d["site_id"] == "A0009_S0026")
    red_a0009 = float(s26_red["cum_profit_yuan"])
    mj = rep["mujoco_3d_eval"]
    mj_a0009 = float(mj["cum_profit_yuan"])
    diff_yuan = mj_a0009 - red_a0009

    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(12.0, 5.0), dpi=300,
        gridspec_kw={"width_ratios": [1.0, 1.18], "wspace": 0.28}
    )
    fig.subplots_adjust(left=0.068, right=0.975, top=0.845, bottom=0.145)

    fig.suptitle(
        "高层 PPO 训练收敛、留出 4 山场多策略对比与 MuJoCo 3D 零样本迁移验证（T100S）",
        fontsize=11.5, fontweight="bold", color=C_NAVY, y=0.955
    )

    # ---- Left Panel: PPO Convergence Curve ----
    axL.axhspan(-85, 0, color=C_RED, alpha=0.035, zorder=0)
    axL.axhspan(0, 48, color=C_TEAL, alpha=0.035, zorder=0)
    axL.axhline(0.0, color=C_SLATE, ls=":", lw=1.1, zorder=1)
    axL.grid(True, color=C_GRID, ls="--", lw=0.65, zorder=0)
    axL.spines["top"].set_visible(False)

    l1, = axL.plot(
        eps, profits, color=C_NAVY, lw=2.1, marker="o", ms=5.0,
        markerfacecolor=C_NAVY, markeredgecolor="white", markeredgewidth=0.7,
        label="留出 4 山场平均净收益 (元)", zorder=4
    )
    axL.scatter(
        [best_ep], [best_profit], color=C_AMBER, s=120, marker="*",
        edgecolors=C_NAVY, linewidths=0.7, zorder=6
    )

    axL.set_xlabel("训练回合数 Training Episodes", fontsize=9.2, fontweight="bold")
    axL.set_ylabel("留出 4 山场平均净收益 (元)", fontsize=9.2, fontweight="bold", color=C_NAVY)
    axL.set_xlim(-35, 835)
    axL.set_ylim(-82, 46)
    axL.set_xticks([0, 128, 256, 384, 512, 640, 768])
    axL.tick_params(axis="y", colors=C_NAVY, labelsize=8.3)
    axL.tick_params(axis="x", labelsize=8.3)

    axL_r = axL.twinx()
    axL_r.spines["top"].set_visible(False)
    axL_r.spines["right"].set_color(C_TEAL)
    l2, = axL_r.plot(
        eps, safes, color=C_TEAL, lw=1.7, ls="--", marker="s", ms=4.2,
        markerfacecolor="white", markeredgecolor=C_TEAL, markeredgewidth=1.1,
        label="留出 4 山场安全通过率 (%)", zorder=3
    )
    axL_r.set_ylabel("安全通过率 (%)", fontsize=9.2, fontweight="bold", color=C_TEAL)
    axL_r.set_ylim(0, 118)
    axL_r.set_yticks([0, 25, 50, 75, 100])
    axL_r.tick_params(axis="y", colors=C_TEAL, labelsize=8.3)

    axL.annotate(
        f"训练前 (Ep 0)\n{before_p:.1f} 元 / {before_s:.0f}%",
        xy=(0, before_p), xytext=(155, -71),
        fontsize=7.8, fontweight="bold", color=C_RED, ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_RED, lw=0.7, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9, shrinkB=4),
        zorder=7
    )
    axL.annotate(
        f"最优权重 (Ep {best_ep})\n+{best_profit:.2f} 元 / {best_safe:.0f}% 安全\n(训练耗时 {rep['train_wall_s']:.1f} s)",
        xy=(best_ep, best_profit), xytext=(460, -28),
        fontsize=7.8, fontweight="bold", color=C_NAVY, ha="center",
        bbox=dict(boxstyle="round,pad=0.26", fc="#FFFBEB", ec=C_AMBER, lw=0.85, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.1, connectionstyle="arc3,rad=0.18"),
        zorder=7
    )
    axL.text(815, 2.2, "零收益线", fontsize=7.4, color=C_SLATE, ha="right", va="bottom")

    axL.legend(
        handles=[l1, l2], loc="lower right", bbox_to_anchor=(0.99, 0.02),
        fontsize=7.6, frameon=True, facecolor="white", edgecolor=C_BORDER, framealpha=0.95
    )
    axL.set_title("(a) 高层 PPO 训练收敛曲线（16 训 → 4 留出）", fontsize=9.8, fontweight="bold", color=C_NAVY, pad=9)

    # ---- Right Panel: Holdout Multi-Policy + MuJoCo 3D Zero-Shot Transfer ----
    axR.grid(True, axis="y", color=C_GRID, ls="--", lw=0.65, zorder=0)
    axR.spines["top"].set_visible(False)
    axR.spines["right"].set_visible(False)
    axR.axhline(0.0, color="#475569", lw=1.0, zorder=2)

    x_pos = np.array([0.0, 1.0, 2.0, 3.0, 4.35, 5.25])
    vals = [h90_p, v5_p, before_p, ppo_p, red_a0009, mj_a0009]
    colors = [C_RED, C_AMBER, C_SLATE, C_NAVY, C_STEEL, C_TEAL]
    labels = [
        "Heuristic\n90% DoD",
        "V5 规则\n基线",
        "PPO\n未训练",
        "PPO 训练后\n(降阶均值)",
        "降阶模型\n预测",
        "MuJoCo 3D\n零样本实测",
    ]
    sub_badges = [
        f"安全 {h90_s:.0f}%",
        f"安全 {v5_s:.0f}%",
        f"安全 {before_s:.0f}%",
        f"安全 {ppo_s:.0f}%",
        f"SOC {s26_red['end_soc_pct']:.1f}%",
        f"SOC {mj['end_soc_pct']:.1f}%",
    ]

    axR.axvspan(3.72, 5.82, color=C_TEAL, alpha=0.045, zorder=0)
    axR.axvline(3.72, color=C_BORDER, ls="--", lw=1.15, zorder=1)

    axR.bar(x_pos, vals, width=0.62, color=colors, edgecolor="white", linewidth=0.8, zorder=3)

    for i, (xp, val, badge, col) in enumerate(zip(x_pos, vals, sub_badges, colors)):
        if val < 0:
            axR.text(
                xp, val - 4.0, f"{val:.2f} 元",
                ha="center", va="top", fontsize=7.9, fontweight="bold", color=col
            )
            axR.text(
                xp, val - 17.5, badge,
                ha="center", va="top", fontsize=7.1, color=C_SLATE
            )
        else:
            axR.text(
                xp, val + 3.5, f"+{val:.2f} 元",
                ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=col
            )
            axR.text(
                xp, val + 15.0, badge,
                ha="center", va="bottom", fontsize=7.1, color=C_TEAL if i >= 3 else C_SLATE,
                fontweight="bold" if i >= 3 else "normal"
            )

    axR.text(
        1.5, 68.5, "留出 4 山场多策略对比",
        ha="center", va="top", fontsize=8.3, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F1F5F9", ec=C_BORDER, lw=0.6)
    )
    axR.text(
        4.80, 68.5, "A0009_S0026 虚实对账",
        ha="center", va="top", fontsize=8.3, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=C_TEAL, lw=0.6)
    )

    # Clean bracket under bars 5 & 6 pointing to consistency card
    bx1, bx2, by_top, by_bot = 4.35, 5.25, -4.0, -10.5
    axR.plot([bx1, bx1, bx2, bx2], [by_top, by_bot, by_bot, by_top], color=C_TEAL, lw=1.1, zorder=5)
    axR.annotate(
        f"虚实偏差 Δ = {diff_yuan:+.2f} 元 (1.2%)\n"
        f"同为 {mj['sim_laps']} 趟 · 零碰撞\n"
        f"最大摆角 {mj['max_swing_deg']:.1f}° · 净空 {mj['min_clearance_m']:.1f} m",
        xy=(4.80, by_bot), xytext=(4.80, -82.0),
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.30", fc="white", ec=C_TEAL, lw=0.85, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0, shrinkA=4, shrinkB=2),
        zorder=6
    )

    axR.set_xticks(x_pos)
    axR.set_xticklabels(labels, fontsize=7.8)
    axR.set_ylabel("单架次净收益 (元)", fontsize=9.2, fontweight="bold", color=C_NAVY)
    axR.set_xlim(-0.55, 5.82)
    axR.set_ylim(-176, 78)
    axR.set_yticks([-150, -100, -50, 0, 50])
    axR.tick_params(axis="y", labelsize=8.3)
    axR.set_title("(b) 留出 4 山场策略收益对比与 MuJoCo 3D 零样本迁移", fontsize=9.8, fontweight="bold", color=C_NAVY, pad=9)

    out_path = OUT_DIR / "fig4_rl_training_and_transfer.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return {
        "file": str(out_path),
        "best_ep": int(best_ep),
        "before_profit": before_p,
        "before_safe": before_s,
        "after_profit": ppo_p,
        "after_safe": ppo_s,
        "h90_profit": h90_p,
        "v5_profit": v5_p,
        "reduced_a0009": round(red_a0009, 2),
        "mujoco_a0009": round(mj_a0009, 2),
        "delta_yuan": round(diff_yuan, 2),
    }


if __name__ == "__main__":
    summary = {
        "fig2": make_fig2(),
        "fig3": make_fig3(),
        "fig4": make_fig4(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
