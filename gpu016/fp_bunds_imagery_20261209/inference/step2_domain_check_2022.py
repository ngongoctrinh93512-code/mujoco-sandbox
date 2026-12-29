#!/usr/bin/env python3
"""Step 2: 2022 vs 2025 domain check on 200 co-located z18 tiles + QA comparison PNGs."""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from batch_infer_bunds import scan_tiles
from ridge_infer import (
    HALO_PIXELS,
    infer_ridge_probabilities,
    load_ridge_new_model,
    probs_to_labels,
)

ROOT = Path("/data/fp_bunds_imagery_20261209")
FALLBACK_2025 = Path("/data/jl1_nanping_jiangxi_z18_20261022/tiles")


def image_domain_stats(rgb: np.ndarray) -> dict:
    f = rgb.astype(np.float32)
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    exg = 2.0 * g - r - b
    gx = np.abs(np.diff(lum, axis=1)).mean()
    gy = np.abs(np.diff(lum, axis=0)).mean()
    lap = cv2.Laplacian(lum, cv2.CV_32F)
    lap_var = float(lap.var())
    return {
        "lum_mean": float(lum.mean()),
        "lum_std": float(lum.std()),
        "r_mean": float(r.mean()),
        "g_mean": float(g.mean()),
        "b_mean": float(b.mean()),
        "exg_mean": float(exg.mean()),
        "green_dom_frac": float(((g > r) & (g > b)).mean()),
        "grad_mean": float(0.5 * (gx + gy)),
        "lap_var": lap_var,
    }


def build_halo_canvas(tx: int, ty: int, tmap: dict[tuple[int, int], Path]):
    """Build 640x640 canvas (256 core + 192px halo). Uses neighbor tiles if present, else reflect-pads core."""
    with Image.open(tmap[(tx, ty)]) as im:
        core_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    has_all_neighbors = all((tx + dx, ty + dy) in tmap for dy in (-1, 0, 1) for dx in (-1, 0, 1))
    if has_all_neighbors:
        canvas = np.zeros((768, 768, 3), dtype=np.uint8)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                with Image.open(tmap[(tx + dx, ty + dy)]) as im:
                    canvas[(dy + 1) * 256 : (dy + 2) * 256, (dx + 1) * 256 : (dx + 2) * 256] = np.asarray(im.convert("RGB"), dtype=np.uint8)
        m = 256 - HALO_PIXELS
        return canvas[m:-m, m:-m], core_rgb, True
    else:
        padded = np.pad(core_rgb, ((HALO_PIXELS, HALO_PIXELS), (HALO_PIXELS, HALO_PIXELS), (0, 0)), mode="reflect")
        return padded, core_rgb, False


def overlay_labels(rgb: np.ndarray, lbl: np.ndarray) -> np.ndarray:
    out = rgb.copy().astype(np.float32)
    m_ridge = lbl == 1
    m_road = lbl == 2
    # Bright red for ridge, bright yellow/orange for road
    out[m_ridge] = 0.45 * out[m_ridge] + 0.55 * np.array([255.0, 40.0, 40.0])
    out[m_road] = 0.45 * out[m_road] + 0.55 * np.array([255.0, 210.0, 0.0])
    return np.clip(out, 0, 255).astype(np.uint8)


def diff_panel(lbl22: np.ndarray, lbl25: np.ndarray) -> np.ndarray:
    canvas = np.full((256, 256, 3), 24, dtype=np.uint8)
    r22 = lbl22 == 1
    r25 = lbl25 == 1
    canvas[r22 & r25] = [255, 255, 255]      # white: both ridge
    canvas[r22 & ~r25] = [60, 230, 120]      # green: 2022 only ridge
    canvas[~r22 & r25] = [240, 80, 220]      # magenta: 2025 only ridge
    canvas[(lbl22 == 2) | (lbl25 == 2)] = [255, 200, 40]  # yellow: road in either
    return canvas


def save_qa_row_card(cases: list[dict], out_path: Path, title: str):
    if not cases:
        return
    pad = 8
    header_h = 34
    row_h = 256 + 28
    w = 5 * 256 + 6 * pad
    h = header_h + len(cases) * row_h + pad
    img = Image.new("RGB", (w, h), (18, 20, 24))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.text((pad, 8), title, fill=(240, 240, 240), font=font)
    headers = ["2022 RGB", "2022 Pred (R=ridge Y=road)", "2025 RGB", "2025 Pred (R=ridge Y=road)", "Diff (W=both G=22only M=25only)"]
    for ci, htxt in enumerate(headers):
        draw.text((pad + ci * (256 + pad), 22), htxt, fill=(180, 200, 220), font=font)

    for ri, c in enumerate(cases):
        y0 = header_h + ri * row_h
        panels = [
            c["rgb22"],
            overlay_labels(c["rgb22"], c["lbl22"]),
            c["rgb25"],
            overlay_labels(c["rgb25"], c["lbl25"]),
            diff_panel(c["lbl22"], c["lbl25"]),
        ]
        for ci, p in enumerate(panels):
            x0 = pad + ci * (256 + pad)
            img.paste(Image.fromarray(p), (x0, y0))
        info = (
            f"({c['x']},{c['y']}) halo={int(c['full_halo'])} | "
            f"ridge22={c['ridge_frac_22']*100:.1f}% ridge25={c['ridge_frac_25']*100:.1f}% "
            f"diff={c['diff_ridge_frac']*100:+.1f}% IoU={c['ridge_iou']:.3f} | "
            f"grad22={c['stats22']['grad_mean']:.1f}/25={c['stats25']['grad_mean']:.1f} "
            f"exg22={c['stats22']['exg_mean']:.1f}/25={c['stats25']['exg_mean']:.1f}"
        )
        draw.text((pad, y0 + 258), info, fill=(220, 225, 230), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=200)
    ap.add_argument("--dir-2022", type=Path, default=ROOT / "tiles" / "jl1_2022" / "18")
    ap.add_argument("--dir-2025", type=Path, default=ROOT / "tiles" / "jl1_2025" / "18")
    ap.add_argument("--fallback-2025", type=Path, default=FALLBACK_2025)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "inference" / "qa")
    ap.add_argument("--out-json", type=Path, default=ROOT / "inference" / "step2_domain_report.json")
    ap.add_argument("--require-n", type=int, default=200)
    args = ap.parse_args()

    map22 = scan_tiles(args.dir_2022)
    map25 = scan_tiles(args.dir_2025)
    if args.fallback_2025 and args.fallback_2025.is_dir():
        # Fallback for existing spreading tiles stored as tiles/{x}/{y}.tile
        with os.scandir(args.fallback_2025) as xe:
            for xd in xe:
                if not xd.is_dir():
                    continue
                try:
                    tx = int(xd.name)
                except ValueError:
                    continue
                with os.scandir(xd.path) as ye:
                    for yf in ye:
                        if yf.name.endswith(".tile"):
                            try:
                                ty = int(yf.name[:-5])
                            except ValueError:
                                continue
                            if (tx, ty) not in map25:
                                map25[(tx, ty)] = Path(yf.path)

    common = sorted(set(map22.keys()) & set(map25.keys()))
    print(f"Found {len(map22)} 2022 tiles, {len(map25)} 2025 tiles, {len(common)} co-located pairs.", flush=True)
    if len(common) < args.require_n:
        raise RuntimeError(f"Only {len(common)} co-located pairs available, need >= {args.require_n}")

    # Prefer pairs with full 3x3 halo in both years
    full_halo_pairs = [
        c for c in common
        if all((c[0] + dx, c[1] + dy) in map22 and (c[0] + dx, c[1] + dy) in map25 for dy in (-1, 0, 1) for dx in (-1, 0, 1))
    ]
    pool = full_halo_pairs if len(full_halo_pairs) >= args.n_samples else common
    step = max(1, len(pool) // args.n_samples)
    selected = pool[::step][: args.n_samples]
    print(f"Selected {len(selected)} pairs (full_halo_pool={len(full_halo_pairs)}).", flush=True)

    model = load_ridge_new_model(device="cuda", verify_sha=True)
    rows = []
    vis_pool = []

    for idx, (tx, ty) in enumerate(selected):
        can22, rgb22, fh22 = build_halo_canvas(tx, ty, map22)
        can25, rgb25, fh25 = build_halo_canvas(tx, ty, map25)
        full_halo = fh22 and fh25

        prob22 = infer_ridge_probabilities(can22, model, device="cuda", batch=9)
        prob25 = infer_ridge_probabilities(can25, model, device="cuda", batch=9)
        p22 = prob22[:, HALO_PIXELS : HALO_PIXELS + 256, HALO_PIXELS : HALO_PIXELS + 256]
        p25 = prob25[:, HALO_PIXELS : HALO_PIXELS + 256, HALO_PIXELS : HALO_PIXELS + 256]

        v_true = np.ones((256, 256), dtype=bool)
        lbl22 = probs_to_labels(p22, v_true, ridge_thr=0.4, road_thr=0.5)
        lbl25 = probs_to_labels(p25, v_true, ridge_thr=0.4, road_thr=0.5)

        r22 = lbl22 == 1
        r25 = lbl25 == 1
        tp = int((r22 & r25).sum())
        union = int((r22 | r25).sum())
        iou = tp / max(1, union)
        agree = float((lbl22 == lbl25).mean())

        st22 = image_domain_stats(rgb22)
        st25 = image_domain_stats(rgb25)
        rec = {
            "x": tx,
            "y": ty,
            "full_halo": full_halo,
            "ridge_frac_22": float(r22.mean()),
            "ridge_frac_25": float(r25.mean()),
            "diff_ridge_frac": float(r22.mean() - r25.mean()),
            "road_frac_22": float((lbl22 == 2).mean()),
            "road_frac_25": float((lbl25 == 2).mean()),
            "mean_ridge_prob_22": float(p22[0].mean()),
            "mean_ridge_prob_25": float(p25[0].mean()),
            "pixel_agreement": agree,
            "ridge_iou": float(iou),
            "stats22": st22,
            "stats25": st25,
        }
        rows.append(rec)
        vis_pool.append({**rec, "rgb22": rgb22, "rgb25": rgb25, "lbl22": lbl22, "lbl25": lbl25})
        if (idx + 1) % 50 == 0:
            print(f"  processed {idx+1}/{len(selected)}", flush=True)

    # Aggregate statistics
    rf22 = np.array([r['ridge_frac_22'] for r in rows])
    rf25 = np.array([r['ridge_frac_25'] for r in rows])
    drf = rf22 - rf25
    ious = np.array([r['ridge_iou'] for r in rows])
    agrees = np.array([r["pixel_agreement"] for r in rows])
    grad22 = np.array([r['stats22']['grad_mean'] for r in rows])
    grad25 = np.array([r['stats25']['grad_mean'] for r in rows])
    lap22 = np.array([r['stats22']["lap_var"] for r in rows])
    lap25 = np.array([r['stats25']["lap_var"] for r in rows])
    exg22 = np.array([r['stats22']['exg_mean'] for r in rows])
    exg25 = np.array([r['stats25']['exg_mean'] for r in rows])
    lum22 = np.array([r['stats22']["lum_mean"] for r in rows])
    lum25 = np.array([r['stats25']["lum_mean"] for r in rows])

    # Conditional on non-zero farmland tiles (ridge_frac_25 >= 0.03)
    farm = rf25 >= 0.03
    summary = {
        "n_pairs": len(rows),
        "n_full_halo": int(sum(1 for r in rows if r['full_halo'])),
        "ridge_frac_2022_mean": float(rf22.mean()),
        "ridge_frac_2022_median": float(np.median(rf22)),
        "ridge_frac_2025_mean": float(rf25.mean()),
        "ridge_frac_2025_median": float(np.median(rf25)),
        "diff_ridge_22_minus_25_mean": float(drf.mean()),
        "diff_ridge_22_minus_25_median": float(np.median(drf)),
        "diff_ridge_22_minus_25_p10": float(np.percentile(drf, 10)),
        "diff_ridge_22_minus_25_p90": float(np.percentile(drf, 90)),
        "frac_2022_higher_than_2025": float((drf > 0).mean()),
        "ratio_mean_ridge22_over_ridge25": float(rf22.mean() / max(1e-9, rf25.mean())),
        "farmland_sub_n": int(farm.sum()),
        "farmland_sub_ridge22_mean": float(rf22[farm].mean()) if farm.any() else None,
        "farmland_sub_ridge25_mean": float(rf25[farm].mean()) if farm.any() else None,
        "farmland_sub_ratio_22_over_25": float(rf22[farm].mean() / max(1e-9, rf25[farm].mean())) if farm.any() else None,
        "pixel_agreement_mean": float(agrees.mean()),
        "ridge_iou_mean": float(ious.mean()),
        "farmland_sub_ridge_iou_mean": float(ious[farm].mean()) if farm.any() else None,
        "road_frac_2022_mean": float(np.mean([r["road_frac_22"] for r in rows])),
        "road_frac_2025_mean": float(np.mean([r["road_frac_25"] for r in rows])),
        "mean_ridge_prob_2022": float(np.mean([r["mean_ridge_prob_22"] for r in rows])),
        "mean_ridge_prob_2025": float(np.mean([r["mean_ridge_prob_25"] for r in rows])),
        "image_stats": {
            "lum_2022_mean": float(lum22.mean()),
            "lum_2025_mean": float(lum25.mean()),
            "grad_2022_mean": float(grad22.mean()),
            "grad_2025_mean": float(grad25.mean()),
            "lap_var_2022_median": float(np.median(lap22)),
            "lap_var_2025_median": float(np.median(lap25)),
            "exg_2022_mean": float(exg22.mean()),
            "exg_2025_mean": float(exg25.mean()),
        },
        "corr_diff_ridge_with_diff_grad": float(np.corrcoef(drf, grad22 - grad25)[0, 1]) if len(rows) > 2 else None,
        "corr_diff_ridge_with_diff_exg": float(np.corrcoef(drf, exg22 - exg25)[0, 1]) if len(rows) > 2 else None,
    }

    # Save QA montage PNGs (24 tiles: 8 highest positive diff, 8 highest negative diff, 8 representative farmland median)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    by_diff = sorted(vis_pool, key=lambda r: r['diff_ridge_frac'])
    neg_top = by_diff[:8]
    pos_top = by_diff[-8:][::-1]
    farm_sorted = sorted([r for r in vis_pool if r['ridge_frac_25'] >= 0.05], key=lambda r: abs(r['diff_ridge_frac']))
    mid_top = farm_sorted[:8]

    save_qa_row_card(neg_top[:4], args.out_dir / "qa_2022_vs_2025_neg_diff_1.png", "2022 << 2025 Ridge (Possible 2022 under-detection / change) #1")
    save_qa_row_card(neg_top[4:8], args.out_dir / "qa_2022_vs_2025_neg_diff_2.png", "2022 << 2025 Ridge (Possible 2022 under-detection / change) #2")
    save_qa_row_card(pos_top[:4], args.out_dir / "qa_2022_vs_2025_pos_diff_1.png", "2022 >> 2025 Ridge (Possible consolidation / 2022 false pos) #1")
    save_qa_row_card(pos_top[4:8], args.out_dir / "qa_2022_vs_2025_pos_diff_2.png", "2022 >> 2025 Ridge (Possible consolidation / 2022 false pos) #2")
    save_qa_row_card(mid_top[:4], args.out_dir / "qa_2022_vs_2025_consistent_1.png", "2022 vs 2025 Consistent Farmland Tiles #1")
    save_qa_row_card(mid_top[4:8], args.out_dir / "qa_2022_vs_2025_consistent_2.png", "2022 vs 2025 Consistent Farmland Tiles #2")

    out_payload = {"summary": summary, "tiles": rows}
    args.out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
