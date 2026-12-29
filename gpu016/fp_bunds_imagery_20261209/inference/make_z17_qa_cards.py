#!/usr/bin/env python3
"""Render side-by-side z18 (thr=0.40) vs z17 (locked thr) QA PNG cards."""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/data/fp_bunds_imagery_20261209/inference")
from aggregate_cells import scan_label_tiles, scan_raw_tiles
from detect_bund_change import overlay_cell, render_cell_patch
from stepA_z17_calibrate import aggregate_label_dir

ROOT = Path("/data/fp_bunds_imagery_20261209")


def save_z17_card(row, raw18, lbl18_map, raw17, lbl17_map, out_path: Path, thr17: float):
    out_px = 384
    pad_px = round(30.0 / (260.0 / out_px))
    cbox = (pad_px, pad_px, out_px - pad_px, out_px - pad_px)
    cid = int(row["cell200_id"])
    rgb18, l18 = render_cell_patch(cid, raw18, lbl18_map, out_px=out_px, raw_zoom=18)
    rgb17, l17 = render_cell_patch(cid, raw17, lbl17_map, out_px=out_px, raw_zoom=17)

    ov18 = overlay_cell(rgb18, l18, cbox)
    ov17 = overlay_cell(rgb17, l17, cbox)
    rgb18_box = Image.fromarray(rgb18.copy())
    ImageDraw.Draw(rgb18_box).rectangle(cbox, outline=(0, 255, 255), width=2)
    rgb17_box = Image.fromarray(rgb17.copy())
    ImageDraw.Draw(rgb17_box).rectangle(cbox, outline=(0, 255, 255), width=2)

    diff = np.full((out_px, out_px, 3), 24, dtype=np.uint8)
    r18 = l18 == 1
    r17 = l17 == 1
    diff[r18 & r17] = [255, 255, 255]
    diff[r18 & ~r17] = [60, 230, 120]
    diff[~r18 & r17] = [240, 80, 220]
    diff[(l18 == 2) | (l17 == 2)] = [255, 200, 40]
    diff_im = Image.fromarray(diff)
    ImageDraw.Draw(diff_im).rectangle(cbox, outline=(0, 255, 255), width=2)

    panels = [np.asarray(rgb18_box), ov18, np.asarray(rgb17_box), ov17, np.asarray(diff_im)]
    pad = 8
    w = 5 * out_px + 6 * pad
    h = out_px + 54
    canvas = Image.new("RGB", (w, h), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    wid = str(row.get("window_id", ""))
    yr = int(row.get("year_img", 2025))
    title = (
        f"[z17_calib yr={yr} {wid}] cell={cid} | "
        f"lam_farm: z18={row['lam_ridge_farmland_z18']:.4f} vs z17({thr17:.3f})={row['lam_ridge_farmland_z17']:.4f} "
        f"(d={row['lam_ridge_farmland_z17']-row['lam_ridge_farmland_z18']:+.4f}) | "
        f"mu: {row['farmland_area_mu_z18']:.1f}->{row['farmland_area_mu_z17']:.1f} | "
        f"pad: {int(row['n_paddies_z18'])}->{int(row['n_paddies_z17'])}"
    )
    draw.text((pad, 6), title, fill=(240, 240, 240), font=font)
    headers = [f"{yr} z18 RGB", "z18 Bunds (t=0.40)", f"{yr} z17 2x RGB", f"z17 Bunds (t={thr17:.3f})", "Diff (W=both G=z18 M=z17)"]
    for ci, ht in enumerate(headers):
        draw.text((pad + ci * (out_px + pad), 22), ht, fill=(170, 200, 230), font=font)
    for ci, p in enumerate(panels):
        canvas.paste(Image.fromarray(p), (pad + ci * (out_px + pad), 38))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, required=True)
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--cells", type=int, nargs="+", required=True)
    args = ap.parse_args()

    comp = pd.read_parquet(ROOT / "cell_metrics/pilot_z17_vs_z18_cell200_comparison.parquet")
    comp = comp[comp["year_img"] == args.year].copy()
    pcells = pd.read_parquet(ROOT / "pilot/pilot_cells.parquet")[["cell200_id", "window_id"]]
    lbl18_dir = ROOT / f"bund_labels/{args.year}/18"
    lbl17_dir = ROOT / f"inference/_calib_tmp/labels/{args.year}/thr_{args.thr:.3f}/18"
    raw18 = scan_raw_tiles(ROOT / f"tiles/jl1_{args.year}/18")
    lbl18 = scan_label_tiles(lbl18_dir)
    raw17 = scan_raw_tiles(ROOT / f"tiles/jl1_{args.year}_z17/17")
    lbl17 = scan_label_tiles(lbl17_dir)

    missing = [c for c in args.cells if comp[comp["cell200_id"] == c].empty]
    extra_rows = {}
    if missing:
        rtif = str(ROOT / "rice_maps/rice_cropland_union_10m_fjjx.tif")
        d18_ex = aggregate_label_dir(args.year, lbl18_dir, None, 18, missing, 4, 35000.0, 45.0, rtif, 0.35, True)
        d17_ex = aggregate_label_dir(args.year, lbl17_dir, None, 17, missing, 4, 35000.0, 45.0, rtif, 0.35, True)
        m_ex = d18_ex.merge(d17_ex, on="cell200_id", suffixes=("_z18", "_z17")).merge(pcells, on="cell200_id", how="left")
        m_ex["year_img"] = args.year
        for _, r in m_ex.iterrows():
            extra_rows[int(r["cell200_id"])] = r

    qa_dir = ROOT / "inference/qa"
    for cid in args.cells:
        sub = comp[comp["cell200_id"] == cid]
        row = sub.iloc[0] if not sub.empty else extra_rows.get(cid)
        if row is None:
            print(f"SKIP cell={cid} not found")
            continue
        wid = str(row.get("window_id", "win"))
        out = qa_dir / f"z17_calib_{args.year}_{wid}_{cid}.png"
        save_z17_card(row, raw18, lbl18, raw17, lbl17, out, args.thr)
        print(f"WROTE {out}", flush=True)


if __name__ == "__main__":
    main()
