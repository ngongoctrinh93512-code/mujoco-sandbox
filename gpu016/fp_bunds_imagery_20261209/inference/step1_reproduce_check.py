#!/usr/bin/env python3
"""Step 1: Reproduce original ridge_new_labels_t040 inference over >=300 tiles and compare pixel-by-pixel."""
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
import rasterio
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ridge_infer import (
    CORE_PIXELS,
    CORE_TILES,
    HALO_PIXELS,
    infer_ridge_probabilities,
    load_ridge_new_model,
    probs_to_labels,
)

ORIG_DIR = Path("/data/jl1_nanping_jiangxi_spreading_z18_20261022")
OUT_JSON = Path("/data/fp_bunds_imagery_20261209/inference/step1_reproduce_report.json")


def read_block_canvas(block, allowed_set):
    x0, y0 = block['x'] - 1, block['y'] - 1
    size = (CORE_TILES + 2) * 256
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    valid = np.zeros((size, size), dtype=bool)
    for dy in range(CORE_TILES + 2):
        for dx in range(CORE_TILES + 2):
            tx, ty = x0 + dx, y0 + dy
            if (tx, ty) not in allowed_set:
                continue
            p = ORIG_DIR / "tiles" / str(tx) / f"{ty}.tile"
            with Image.open(p) as im:
                canvas[dy * 256 : (dy + 1) * 256, dx * 256 : (dx + 1) * 256] = np.asarray(im.convert("RGB"))
            valid[dy * 256 : (dy + 1) * 256, dx * 256 : (dx + 1) * 256] = True
    margin = 256 - HALO_PIXELS
    return canvas[margin:-margin, margin:-margin], valid[margin:-margin, margin:-margin]


def read_tile_halo_canvas(tx, ty, allowed_set):
    size = 3 * 256
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    valid = np.zeros((size, size), dtype=bool)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            nx, ny = tx + dx, ty + dy
            if (nx, ny) not in allowed_set:
                continue
            p = ORIG_DIR / "tiles" / str(nx) / f"{ny}.tile"
            with Image.open(p) as im:
                canvas[(dy + 1) * 256 : (dy + 2) * 256, (dx + 1) * 256 : (dx + 2) * 256] = np.asarray(im.convert("RGB"))
            valid[(dy + 1) * 256 : (dy + 2) * 256, (dx + 1) * 256 : (dx + 2) * 256] = True
    margin = 256 - HALO_PIXELS
    return canvas[margin:-margin, margin:-margin], valid[margin:-margin, margin:-margin]


def compute_metrics(pred, ref, valid):
    assert pred.shape == ref.shape == valid.shape
    p = pred[valid]
    r = ref[valid]
    agree = float((p == r).mean())
    n_valid = int(valid.sum())
    # Ridge (class 1)
    p1 = p == 1
    r1 = r == 1
    tp1 = int((p1 & r1).sum())
    fp1 = int((p1 & ~r1).sum())
    fn1 = int((~p1 & r1).sum())
    iou1 = tp1 / max(1, tp1 + fp1 + fn1)
    # Road (class 2)
    p2 = p == 2
    r2 = r == 2
    tp2 = int((p2 & r2).sum())
    fp2 = int((p2 & ~r2).sum())
    fn2 = int((~p2 & r2).sum())
    iou2 = tp2 / max(1, tp2 + fp2 + fn2)
    return {
        "n_valid_px": n_valid,
        "pixel_agreement": agree,
        "ridge_tp": tp1,
        "ridge_fp": fp1,
        "ridge_fn": fn1,
        "ridge_iou": float(iou1),
        "ridge_pred_frac": float(p1.mean()),
        "ridge_ref_frac": float(r1.mean()),
        "road_tp": tp2,
        "road_fp": fp2,
        "road_fn": fn2,
        "road_iou": float(iou2),
        "road_pred_frac": float(p2.mean()),
        "road_ref_frac": float(r2.mean()),
    }


def main():
    plan = json.loads((ORIG_DIR / "manifest.json").read_text())
    blocks = json.loads((ORIG_DIR / "blocks.json").read_text())
    allowed_set = set(map(tuple, plan["coords"]))

    # Select blocks with >=20 tiles evenly spaced across the list until we reach >= 300 tiles
    candidates = [b for b in blocks if len(b["coords"]) >= 20]
    step = max(1, len(candidates) // 16)
    chosen_blocks = []
    total_tiles = 0
    for b in candidates[::step]:
        chosen_blocks.append(b)
        total_tiles += len(b["coords"])
        if total_tiles >= 300:
            break
    print(f"Selected {len(chosen_blocks)} blocks covering {total_tiles} tiles (target >= 300).", flush=True)

    model = load_ridge_new_model(device="cuda", verify_sha=True)
    # Warmup
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    _ = infer_ridge_probabilities(dummy, model, device="cuda", batch=8)
    torch.cuda.synchronize()

    # --- Mode A: Exact 6x6 block inference (batch=8, matching original) ---
    agg_a = dict(n_valid=0, agree=0, tp1=0, fp1=0, fn1=0, p1=0, r1=0, tp2=0, fp2=0, fn2=0, p2=0, r2=0)
    prob_diffs = []
    crop = np.s_[HALO_PIXELS : HALO_PIXELS + CORE_PIXELS, HALO_PIXELS : HALO_PIXELS + CORE_PIXELS]

    t0 = time.perf_counter()
    for b in chosen_blocks:
        rgb, valid = read_block_canvas(b, allowed_set)
        valid_core = valid[crop]
        prob = infer_ridge_probabilities(rgb, model, device="cuda", batch=8)
        p_core = prob[:, HALO_PIXELS : HALO_PIXELS + CORE_PIXELS, HALO_PIXELS : HALO_PIXELS + CORE_PIXELS]
        pred_lbl = probs_to_labels(p_core, valid_core, ridge_thr=0.4, road_thr=0.5)

        bdir = ORIG_DIR / "predictions" / b['id']
        with rasterio.open(bdir / "ridge_new_labels_t040.tif") as ds:
            ref_lbl = ds.read(1)
        with rasterio.open(bdir / "valid_mask.tif") as ds:
            ref_val = ds.read(1) == 1
        assert np.array_equal(valid_core, ref_val), f"valid_mask mismatch in {b['id']}"
        assert np.array_equal(pred_lbl == 255, ref_lbl == 255), f"nodata mismatch in {b['id']}"

        with rasterio.open(bdir / "ridge_new_ridge_probability_0_10000.tif") as ds:
            ref_p0 = ds.read(1)
        pred_p0 = np.rint(p_core[0] * 10000).clip(0, 10000).astype(np.uint16)
        prob_diffs.append(float(np.abs(pred_p0[valid_core].astype(np.int32) - ref_p0[valid_core].astype(np.int32)).mean()))

        m = compute_metrics(pred_lbl, ref_lbl, valid_core)
        agg_a["n_valid"] += m["n_valid_px"]
        agg_a["agree"] += int((pred_lbl[valid_core] == ref_lbl[valid_core]).sum())
        agg_a["tp1"] += m["ridge_tp"]
        agg_a["fp1"] += m["ridge_fp"]
        agg_a["fn1"] += m["ridge_fn"]
        agg_a["p1"] += int((pred_lbl[valid_core] == 1).sum())
        agg_a["r1"] += int((ref_lbl[valid_core] == 1).sum())
        agg_a["tp2"] += m["road_tp"]
        agg_a["fp2"] += m["road_fp"]
        agg_a["fn2"] += m["road_fn"]
        agg_a["p2"] += int((pred_lbl[valid_core] == 2).sum())
        agg_a["r2"] += int((ref_lbl[valid_core] == 2).sum())

    torch.cuda.synchronize()
    t_a_b8 = time.perf_counter() - t0

    # Also benchmark Mode A with batch=25 (100 patches = 4 batches per block)
    t0 = time.perf_counter()
    for b in chosen_blocks:
        rgb, valid = read_block_canvas(b, allowed_set)
        _ = infer_ridge_probabilities(rgb, model, device="cuda", batch=25)
    torch.cuda.synchronize()
    t_a_b25 = time.perf_counter() - t0

    # --- Mode B: Per-tile 192px halo mode on exact 300 tiles ---
    tile_list = []
    for b in chosen_blocks:
        for tx, ty in b["coords"]:
            tile_list.append((b, tx, ty))
    tile_list = tile_list[:300]

    # Cache ref block arrays
    ref_cache = {}
    for b in chosen_blocks:
        bdir = ORIG_DIR / "predictions" / b['id']
        with rasterio.open(bdir / "ridge_new_labels_t040.tif") as ds:
            ref_lbl = ds.read(1)
        with rasterio.open(bdir / "valid_mask.tif") as ds:
            ref_val = ds.read(1) == 1
        ref_cache[b['id']] = (ref_lbl, ref_val)

    agg_b = dict(n_valid=0, agree=0, tp1=0, fp1=0, fn1=0, p1=0, r1=0, tp2=0, fp2=0, fn2=0, p2=0, r2=0)
    t0 = time.perf_counter()
    for b, tx, ty in tile_list:
        rgb, valid = read_tile_halo_canvas(tx, ty, allowed_set)
        prob = infer_ridge_probabilities(rgb, model, device="cuda", batch=9)
        p_tile = prob[:, HALO_PIXELS : HALO_PIXELS + 256, HALO_PIXELS : HALO_PIXELS + 256]
        v_tile = valid[HALO_PIXELS : HALO_PIXELS + 256, HALO_PIXELS : HALO_PIXELS + 256]
        pred_lbl = probs_to_labels(p_tile, v_tile, ridge_thr=0.4, road_thr=0.5)

        ref_blk, ref_val_blk = ref_cache[b['id']]
        ox = (tx - b['x']) * 256
        oy = (ty - b['y']) * 256
        ref_tile = ref_blk[oy : oy + 256, ox : ox + 256]
        ref_v = ref_val_blk[oy : oy + 256, ox : ox + 256]
        assert np.array_equal(v_tile, ref_v)

        m = compute_metrics(pred_lbl, ref_tile, v_tile)
        agg_b["n_valid"] += m["n_valid_px"]
        agg_b["agree"] += int((pred_lbl[v_tile] == ref_tile[v_tile]).sum())
        agg_b["tp1"] += m["ridge_tp"]
        agg_b["fp1"] += m["ridge_fp"]
        agg_b["fn1"] += m["ridge_fn"]
        agg_b["p1"] += int((pred_lbl[v_tile] == 1).sum())
        agg_b["r1"] += int((ref_tile[v_tile] == 1).sum())
        agg_b["tp2"] += m["road_tp"]
        agg_b["fp2"] += m["road_fp"]
        agg_b["fn2"] += m["road_fn"]
        agg_b["p2"] += int((pred_lbl[v_tile] == 2).sum())
        agg_b["r2"] += int((ref_tile[v_tile] == 2).sum())

    torch.cuda.synchronize()
    t_b = time.perf_counter() - t0

    def summarize(agg, elapsed, n_tiles):
        return {
            "n_tiles": n_tiles,
            "n_valid_px": agg["n_valid"],
            "pixel_agreement": agg["agree"] / agg["n_valid"],
            "ridge_iou": agg["tp1"] / max(1, agg["tp1"] + agg["fp1"] + agg["fn1"]),
            "ridge_precision": agg["tp1"] / max(1, agg["p1"]),
            "ridge_recall": agg["tp1"] / max(1, agg["r1"]),
            "ridge_pred_frac": agg["p1"] / agg["n_valid"],
            "ridge_ref_frac": agg["r1"] / agg["n_valid"],
            "road_iou": agg["tp2"] / max(1, agg["tp2"] + agg["fp2"] + agg["fn2"]),
            "road_pred_frac": agg["p2"] / agg["n_valid"],
            "road_ref_frac": agg["r2"] / agg["n_valid"],
            "elapsed_sec": round(elapsed, 3),
            "tiles_per_sec": round(n_tiles / elapsed, 2),
        }

    report = {
        "blocks_tested": [b['id'] for b in chosen_blocks],
        "mode_A_block6x6_batch8": summarize(agg_a, t_a_b8, total_tiles),
        "mode_A_block6x6_batch25_speed": {
            "n_tiles": total_tiles,
            "elapsed_sec": round(t_a_b25, 3),
            "tiles_per_sec": round(total_tiles / t_a_b25, 2),
        },
        "mode_A_mean_prob_abs_diff_0_10000": float(np.mean(prob_diffs)),
        "mode_B_pertile_halo192": summarize(agg_b, t_b, len(tile_list)),
        "gpu_peak_mem_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
