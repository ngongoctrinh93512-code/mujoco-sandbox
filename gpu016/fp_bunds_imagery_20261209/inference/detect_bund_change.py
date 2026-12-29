#!/usr/bin/env python3
"""Step 4: Bund change detection (2022 vs 2025) + consolidated_flag + side-by-side QA PNGs."""
import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_cells import ORIGIN, TILE_EXTENT_MERC, Z18_PIXEL, scan_label_tiles, scan_raw_tiles

ROOT = Path("/data/fp_bunds_imagery_20261209")
UTM_TO_MERC = Transformer.from_crs("EPSG:32650", "EPSG:3857", always_xy=True)


def render_cell_patch(cell_id: int, raw_map: dict, lbl_map: dict, out_px: int = 384, raw_zoom: int = 18):
    """Render an EPSG:32650 200m cell (with 30m context -> 260m x 260m) as RGB & Label arrays."""
    gx = cell_id // 100000
    gy = cell_id % 100000
    cx0, cy0 = gx * 200.0, gy * 200.0
    pad_m = 30.0
    ux0, uy0, ux1, uy1 = cx0 - pad_m, cy0 - pad_m, cx0 + 200.0 + pad_m, cy0 + 200.0 + pad_m

    xs, ys = UTM_TO_MERC.transform([ux0, ux1, ux1, ux0], [uy0, uy0, uy1, uy1])
    mx0, my0, mx1, my1 = min(xs), min(ys), max(xs), max(ys)
    tx0 = math.floor((mx0 + ORIGIN) / TILE_EXTENT_MERC)
    tx1 = math.floor((mx1 + ORIGIN) / TILE_EXTENT_MERC)
    ty0 = math.floor((ORIGIN - my1) / TILE_EXTENT_MERC)
    ty1 = math.floor((ORIGIN - my0) / TILE_EXTENT_MERC)

    w_tiles = tx1 - tx0 + 1
    h_tiles = ty1 - ty0 + 1
    lbl_merc = np.full((h_tiles * 256, w_tiles * 256), 255, dtype=np.uint8)

    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            ox = (tx - tx0) * 256
            oy = (ty - ty0) * 256
            lp = lbl_map.get((tx, ty))
            if lp is not None:
                with rasterio.open(lp) as ds:
                    lbl_merc[oy : oy + 256, ox : ox + 256] = ds.read(1)

    if raw_zoom == 17:
        tx17_0 = (tx0 // 2) - 1
        tx17_1 = (tx1 // 2) + 1
        ty17_0 = (ty0 // 2) - 1
        ty17_1 = (ty1 // 2) + 1
        w17 = (tx17_1 - tx17_0 + 1) * 256
        h17 = (ty17_1 - ty17_0 + 1) * 256
        rgb17 = np.zeros((h17, w17, 3), dtype=np.uint8)
        for tx17 in range(tx17_0, tx17_1 + 1):
            for ty17 in range(ty17_0, ty17_1 + 1):
                rp = raw_map.get((tx17, ty17))
                if rp is not None:
                    with Image.open(rp) as im:
                        rgb17[(ty17 - ty17_0) * 256 : (ty17 - ty17_0 + 1) * 256, (tx17 - tx17_0) * 256 : (tx17 - tx17_0 + 1) * 256] = np.asarray(im.convert("RGB"), dtype=np.uint8)
        rgb18 = np.asarray(Image.fromarray(rgb17).resize((2 * w17, 2 * h17), Image.Resampling.LANCZOS), dtype=np.uint8)
        ox_rel = (tx0 - 2 * tx17_0) * 256
        oy_rel = (ty0 - 2 * ty17_0) * 256
        rgb_merc = rgb18[oy_rel : oy_rel + h_tiles * 256, ox_rel : ox_rel + w_tiles * 256]
    else:
        rgb_merc = np.zeros((h_tiles * 256, w_tiles * 256, 3), dtype=np.uint8)
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                ox = (tx - tx0) * 256
                oy = (ty - ty0) * 256
                rp = raw_map.get((tx, ty))
                if rp is not None:
                    with Image.open(rp) as im:
                        rgb_merc[oy : oy + 256, ox : ox + 256] = np.asarray(im.convert("RGB"), dtype=np.uint8)

    src_tf = Affine(
        Z18_PIXEL, 0.0, -ORIGIN + tx0 * TILE_EXTENT_MERC,
        0.0, -Z18_PIXEL, ORIGIN - ty0 * TILE_EXTENT_MERC,
    )
    res_m = (200.0 + 2 * pad_m) / out_px
    dst_tf = Affine(res_m, 0.0, ux0, 0.0, -res_m, uy1)

    rgb_utm = np.zeros((3, out_px, out_px), dtype=np.uint8)
    lbl_utm = np.full((out_px, out_px), 255, dtype=np.uint8)
    reproject(
        source=np.moveaxis(rgb_merc, 2, 0),
        destination=rgb_utm,
        src_transform=src_tf,
        src_crs="EPSG:3857",
        dst_transform=dst_tf,
        dst_crs="EPSG:32650",
        resampling=Resampling.bilinear,
    )
    reproject(
        source=lbl_merc,
        destination=lbl_utm,
        src_transform=src_tf,
        src_crs="EPSG:3857",
        dst_transform=dst_tf,
        dst_crs="EPSG:32650",
        src_nodata=255,
        dst_nodata=255,
        resampling=Resampling.nearest,
    )
    return np.moveaxis(rgb_utm, 0, 2), lbl_utm


def overlay_cell(rgb: np.ndarray, lbl: np.ndarray, cell_px_box: tuple[int, int, int, int]) -> np.ndarray:
    out = rgb.copy().astype(np.float32)
    out[lbl == 1] = 0.45 * out[lbl == 1] + 0.55 * np.array([255.0, 40.0, 40.0])
    out[lbl == 2] = 0.45 * out[lbl == 2] + 0.55 * np.array([255.0, 210.0, 0.0])
    im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(im)
    draw.rectangle(cell_px_box, outline=(0, 255, 255), width=2)
    return np.asarray(im)


def save_change_card(row, raw22, lbl22_map, raw25, lbl25_map, out_path: Path, tag: str, raw_zoom: int = 18):
    out_px = 384
    pad_px = round(30.0 / (260.0 / out_px))
    cbox = (pad_px, pad_px, out_px - pad_px, out_px - pad_px)

    rgb22, l22 = render_cell_patch(int(row["cell200_id"]), raw22, lbl22_map, out_px=out_px, raw_zoom=raw_zoom)
    rgb25, l25 = render_cell_patch(int(row["cell200_id"]), raw25, lbl25_map, out_px=out_px, raw_zoom=raw_zoom)

    ov22 = overlay_cell(rgb22, l22, cbox)
    ov25 = overlay_cell(rgb25, l25, cbox)
    rgb22_box = Image.fromarray(rgb22.copy())
    ImageDraw.Draw(rgb22_box).rectangle(cbox, outline=(0, 255, 255), width=2)
    rgb25_box = Image.fromarray(rgb25.copy())
    ImageDraw.Draw(rgb25_box).rectangle(cbox, outline=(0, 255, 255), width=2)

    diff = np.full((out_px, out_px, 3), 24, dtype=np.uint8)
    r22 = l22 == 1
    r25 = l25 == 1
    diff[r22 & r25] = [255, 255, 255]
    diff[r22 & ~r25] = [60, 230, 120]
    diff[~r22 & r25] = [240, 80, 220]
    diff[(l22 == 2) | (l25 == 2)] = [255, 200, 40]
    diff_im = Image.fromarray(diff)
    ImageDraw.Draw(diff_im).rectangle(cbox, outline=(0, 255, 255), width=2)

    panels = [np.asarray(rgb22_box), ov22, np.asarray(rgb25_box), ov25, np.asarray(diff_im)]
    pad = 8
    w = 5 * out_px + 6 * pad
    h = out_px + 54
    canvas = Image.new("RGB", (w, h), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    exg22 = row.get("farmland_exg_mean_2022", row.get("exg_mean_2022", np.nan))
    if np.isnan(exg22):
        exg22 = row.get("exg_mean_2022", np.nan)
    exg25 = row.get("farmland_exg_mean_2025", row.get("exg_mean_2025", np.nan))
    if np.isnan(exg25):
        exg25 = row.get("exg_mean_2025", np.nan)
    g22 = row.get("farmland_grad_mean_2022", row.get("grad_mean_2022", np.nan))
    if np.isnan(g22):
        g22 = row.get("grad_mean_2022", np.nan)
    g25 = row.get("farmland_grad_mean_2025", row.get("grad_mean_2025", np.nan))
    if np.isnan(g25):
        g25 = row.get("grad_mean_2025", np.nan)
    title = (
        f"[{tag}] cell={int(row['cell200_id'])} | "
        f"lam: {row['lam_ridge_farmland_2022']:.3f}->{row['lam_ridge_farmland_2025']:.3f} "
        f"(d={row['d_lam_ridge']:+.3f},{row['d_lam_ridge_rel']:+.0%}) | "
        f"pad: {int(row['n_paddies_2022'])}->{int(row['n_paddies_2025'])} ({int(row['d_n_paddies']):+d}) | "
        f"FarmExG: {exg22:.1f}->{exg25:.1f} | FarmGrad: {g22:.2f}->{g25:.2f}"
    )
    draw.text((pad, 6), title, fill=(240, 240, 240), font=font)
    headers = ["2022 RGB", "2022 Bunds (R=ridge Y=road)", "2025 RGB", "2025 Bunds (R=ridge Y=road)", "Change (G=removed M=added W=kept)"]
    for ci, ht in enumerate(headers):
        draw.text((pad + ci * (out_px + pad), 22), ht, fill=(170, 200, 230), font=font)
    for ci, p in enumerate(panels):
        canvas.paste(Image.fromarray(p), (pad + ci * (out_px + pad), 38))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", type=str, default="cell", help="cell or pilot_cell")
    ap.add_argument("--out-name", type=str, default=None, help="Output parquet filename")
    ap.add_argument("--raw22-dir", type=Path, default=None)
    ap.add_argument("--raw25-dir", type=Path, default=None)
    ap.add_argument("--raw-zoom", type=int, choices=[17, 18], default=18)
    ap.add_argument("--lbl22-dir", type=Path, default=None)
    ap.add_argument("--lbl25-dir", type=Path, default=None)
    ap.add_argument("--qa-dir", type=Path, default=None)
    ap.add_argument("--n-pos", type=int, default=10)
    ap.add_argument("--n-neg", type=int, default=10)
    ap.add_argument("--ridge-drop-thr", type=float, default=-0.03)
    ap.add_argument("--ridge-rel-thr", type=float, default=-0.20)
    ap.add_argument("--paddy-drop-thr", type=int, default=-2)
    ap.add_argument("--paddy-rel-thr", type=float, default=-0.20)
    ap.add_argument("--min-valid-frac", type=float, default=0.80)
    ap.add_argument("--min-farmland-mu", type=float, default=10.0)
    args = ap.parse_args()

    cm_dir = ROOT / "cell_metrics"
    df22 = pd.read_parquet(cm_dir / f"{args.prefix}200_bunds_2022.parquet")
    df25 = pd.read_parquet(cm_dir / f"{args.prefix}200_bunds_2025.parquet")

    m = df22.merge(df25, on="cell200_id", suffixes=("_2022", "_2025"), how="inner")
    m["gx"] = m["gx_2025"]
    m["gy"] = m["gy_2025"]
    m["d_lam_ridge"] = m["lam_ridge_farmland_2025"] - m["lam_ridge_farmland_2022"]
    m["delta_lam_22_25"] = m["d_lam_ridge"]
    m["d_lam_ridge_rel"] = m["d_lam_ridge"] / np.maximum(m["lam_ridge_farmland_2022"], 1e-4)
    m["d_lam_ridge_allvalid"] = m["lam_ridge_allvalid_2025"] - m["lam_ridge_allvalid_2022"]
    m["d_n_paddies"] = (m["n_paddies_2025"] - m["n_paddies_2022"]).astype(int)
    m["d_n_paddies_rel"] = m["d_n_paddies"] / np.maximum(m["n_paddies_2022"], 1)
    m["d_paddy_density_mu"] = m["paddy_density_mu_2025"] - m["paddy_density_mu_2022"]
    m["d_farmland_area_mu"] = m["farmland_area_mu_2025"] - m["farmland_area_mu_2022"]
    m["farmland_retention"] = m["farmland_area_mu_2025"] / np.maximum(m["farmland_area_mu_2022"], 1e-4)

    # Cell-wide image quality features
    if "exg_mean_2022" in m.columns and "exg_mean_2025" in m.columns:
        m["d_exg"] = m["exg_mean_2025"] - m["exg_mean_2022"]
    else:
        m["d_exg"] = np.nan
    if "grad_mean_2022" in m.columns and "grad_mean_2025" in m.columns:
        m["grad_ratio"] = m["grad_mean_2025"] / np.maximum(m["grad_mean_2022"], 1e-4)
    else:
        m["grad_ratio"] = np.nan
    if "lum_mean_2022" in m.columns and "lum_mean_2025" in m.columns:
        m["d_lum"] = m["lum_mean_2025"] - m["lum_mean_2022"]
    else:
        m["d_lum"] = np.nan

    # Pure-farmland image quality features (preferred for QC to avoid forest canopy bias)
    if "farmland_exg_mean_2022" in m.columns and "farmland_exg_mean_2025" in m.columns:
        m["d_farmland_exg"] = m["farmland_exg_mean_2025"] - m["farmland_exg_mean_2022"]
        exg25_qc = m["farmland_exg_mean_2025"].where(m["farmland_exg_mean_2025"].notna(), m.get("exg_mean_2025", np.nan))
        dexg_qc = m["d_farmland_exg"].where(m["d_farmland_exg"].notna(), m["d_exg"])
        qc_source_exg = "farmland_exg_mean"
    else:
        m["d_farmland_exg"] = np.nan
        exg25_qc = m.get("exg_mean_2025", pd.Series(np.nan, index=m.index))
        dexg_qc = m["d_exg"]
        qc_source_exg = "exg_mean"

    if "farmland_grad_mean_2022" in m.columns and "farmland_grad_mean_2025" in m.columns:
        m["farmland_grad_ratio"] = m["farmland_grad_mean_2025"] / np.maximum(m["farmland_grad_mean_2022"], 1e-4)
        gr_qc = m["farmland_grad_ratio"].where(m["farmland_grad_ratio"].notna(), m["grad_ratio"])
        qc_source_grad = "farmland_grad_mean"
    else:
        m["farmland_grad_ratio"] = np.nan
        gr_qc = m["grad_ratio"]
        qc_source_grad = "grad_mean"

    if "farmland_lum_mean_2022" in m.columns and "farmland_lum_mean_2025" in m.columns:
        m["d_farmland_lum"] = m["farmland_lum_mean_2025"] - m["farmland_lum_mean_2022"]
    else:
        m["d_farmland_lum"] = np.nan

    m["pseudo_overgreen_flag"] = ((dexg_qc > 25.0) & (exg25_qc > 65.0)).fillna(False).astype(int)
    m["pseudo_blur_flag"] = (gr_qc < 0.60).fillna(False).astype(int)
    m["pseudo_change_flag"] = ((m["pseudo_overgreen_flag"] == 1) | (m["pseudo_blur_flag"] == 1)).astype(int)

    m["valid_pair_flag"] = (
        (m["valid_frac_2022"] >= args.min_valid_frac)
        & (m["valid_frac_2025"] >= args.min_valid_frac)
        & (m["farmland_area_mu_2022"] >= args.min_farmland_mu)
        & (m["farmland_area_mu_2025"] >= args.min_farmland_mu)
        & m["lam_ridge_farmland_2022"].notna()
        & m["lam_ridge_farmland_2025"].notna()
    ).astype(int)

    vp = m[m["valid_pair_flag"] == 1].copy()
    diag = {
        "n_joined_cells": int(len(m)),
        "n_valid_farmland_pairs": int(len(vp)),
        "qc_feature_source": {"exg": qc_source_exg, "grad": qc_source_grad},
        "thresholds_used": {
            "ridge_drop_thr": args.ridge_drop_thr,
            "ridge_rel_thr": args.ridge_rel_thr,
            "paddy_drop_thr": args.paddy_drop_thr,
            "paddy_rel_thr": args.paddy_rel_thr,
            "min_valid_frac": args.min_valid_frac,
            "min_farmland_mu": args.min_farmland_mu,
            "min_paddies_2022": 2,
            "min_farmland_retention": 0.5,
            "exclude_overgreen": "d_exg > 25 and exg_2025 > 65",
            "exclude_blur": "grad_2025 / grad_2022 < 0.60",
        },
    }
    if len(vp):
        for col in ["d_lam_ridge", "d_lam_ridge_rel", "d_n_paddies", "d_n_paddies_rel", "d_exg", "grad_ratio", "d_farmland_exg", "farmland_grad_ratio"]:
            if col in vp.columns and vp[col].notna().any():
                s = vp[col].dropna()
                diag[f"{col}_quantiles"] = {
                    q: round(float(s.quantile(q_val)), 6)
                    for q, q_val in [("p01", 0.01), ("p05", 0.05), ("p10", 0.10), ("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p90", 0.90), ("p95", 0.95)]
                }

    cond_raw = (
        (m["valid_pair_flag"] == 1)
        & (m["n_paddies_2022"] >= 2)
        & (m["farmland_retention"] >= 0.5)
        & (m["d_lam_ridge"] <= args.ridge_drop_thr)
        & (m["d_lam_ridge_rel"] <= args.ridge_rel_thr)
        & (m["d_n_paddies"] <= args.paddy_drop_thr)
        & (m["d_n_paddies_rel"] <= args.paddy_rel_thr)
    )
    m["consolidated_raw_flag"] = cond_raw.astype(int)
    m["consolidated_flag"] = (cond_raw & (m["pseudo_change_flag"] == 0)).astype(int)
    diag["n_consolidated_raw"] = int(m["consolidated_raw_flag"].sum())
    diag["n_rejected_overgreen"] = int((cond_raw & (m["pseudo_overgreen_flag"] == 1)).sum())
    diag["n_rejected_blur"] = int((cond_raw & (m["pseudo_blur_flag"] == 1)).sum())
    diag["n_consolidated"] = int(m["consolidated_flag"].sum())
    diag["consolidated_rate_among_valid"] = round(float(m.loc[m["valid_pair_flag"] == 1, "consolidated_flag"].mean()), 6) if len(vp) else 0.0

    out_name = args.out_name or f"{args.prefix}200_bund_change.parquet"
    out_pq = cm_dir / out_name
    tmp_pq = out_pq.with_suffix(".parquet.tmp")
    m.to_parquet(tmp_pq, index=False)
    os.replace(tmp_pq, out_pq)

    qa_dir = args.qa_dir or (ROOT / "inference" / "qa" / ("pilot" if "pilot" in args.prefix else "change"))
    qa_dir.mkdir(parents=True, exist_ok=True)
    (qa_dir / f"{args.prefix}_change_summary.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print(json.dumps(diag, indent=2), flush=True)

    if args.n_pos > 0 or args.n_neg > 0:
        raw22_dir = args.raw22_dir or (ROOT / "tiles" / ("jl1_2022_z17/17" if args.raw_zoom == 17 else "jl1_2022/18"))
        raw25_dir = args.raw25_dir or (ROOT / "tiles" / ("jl1_2025_z17/17" if args.raw_zoom == 17 else "jl1_2025/18"))
        lbl22_dir = args.lbl22_dir or (ROOT / ("bund_labels_z17" if args.raw_zoom == 17 else "bund_labels") / "2022" / "18")
        lbl25_dir = args.lbl25_dir or (ROOT / ("bund_labels_z17" if args.raw_zoom == 17 else "bund_labels") / "2025" / "18")

        raw22 = scan_raw_tiles(raw22_dir)
        raw25 = scan_raw_tiles(raw25_dir)
        lbl22_map = scan_label_tiles(lbl22_dir)
        lbl25_map = scan_label_tiles(lbl25_dir)

        pos_df = m[m["consolidated_flag"] == 1].sort_values(["d_lam_ridge", "d_n_paddies"]).head(args.n_pos)
        neg_pool = m[(m["valid_pair_flag"] == 1) & (m["consolidated_flag"] == 0) & (m["n_paddies_2022"] >= 2)]
        if len(neg_pool) > args.n_neg:
            neg_pool = neg_pool.sort_values("d_lam_ridge")
            step = max(1, len(neg_pool) // args.n_neg)
            neg_df = neg_pool.iloc[::step].head(args.n_neg)
        else:
            neg_df = neg_pool.head(args.n_neg)

        top_qa = ROOT / "inference" / "qa"
        for rank, (_, row) in enumerate(pos_df.iterrows(), 1):
            out_f = qa_dir / f"pos_{rank:03d}_cell_{int(row['cell200_id'])}.png"
            save_change_card(row, raw22, lbl22_map, raw25, lbl25_map, out_f, "POS_CONSOLIDATED", raw_zoom=args.raw_zoom)
            if rank <= 5 and qa_dir != top_qa:
                shutil.copy2(out_f, top_qa / f"{args.prefix}_change_pos_{rank:02d}_cell_{int(row['cell200_id'])}.png")
        for rank, (_, row) in enumerate(neg_df.iterrows(), 1):
            out_f = qa_dir / f"neg_{rank:03d}_cell_{int(row['cell200_id'])}.png"
            save_change_card(row, raw22, lbl22_map, raw25, lbl25_map, out_f, "NEG_STABLE", raw_zoom=args.raw_zoom)
            if rank <= 5 and qa_dir != top_qa:
                shutil.copy2(out_f, top_qa / f"{args.prefix}_change_neg_{rank:02d}_cell_{int(row['cell200_id'])}.png")
        print(f"Saved {len(pos_df)} pos and {len(neg_df)} neg QA cards to {qa_dir}", flush=True)


if __name__ == "__main__":
    main()
