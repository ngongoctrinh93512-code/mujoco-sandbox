#!/usr/bin/env python3
"""Step A: Zero-mean bias threshold calibration for z17 (2x Lanczos + UnsharpMask) vs native z18 across all 5 pilot windows.

Phases:
  --phase plan : (bund_cpu) Select stratified cells across all available pilot windows -> _calib_tmp/plan.json
  --phase gpu  : (test1 CUDA) Run infer_ridge_probabilities once per block (resumable), cache float16 probs
  --phase eval : (bund_cpu) Evaluate grid thresholds {0.30..0.40} + fine 0.002 sweep + 2022 OOS + ablation on paddy caps
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path("/data/fp_bunds_imagery_20261209")
CALIB_TMP = ROOT / "inference/_calib_tmp"
GRID_THRS = [0.30, 0.32, 0.34, 0.35, 0.36, 0.38, 0.40]
ORIGIN = 20037508.342789244
TILE_SPAN_Z17 = 2.0 * ORIGIN / (2**17)
Z17_CORE_TILES = 3


def scan_z17_tiles(tile_zoom_dir: Path) -> dict[tuple[int, int], Path]:
    valid_exts = {".tile", ".webp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    tiles = {}
    if not tile_zoom_dir.is_dir():
        return tiles
    with os.scandir(tile_zoom_dir) as xe:
        for xd in xe:
            if not xd.is_dir():
                continue
            try:
                tx = int(xd.name)
            except ValueError:
                continue
            with os.scandir(xd.path) as ye:
                for yf in ye:
                    if not yf.is_file():
                        continue
                    name = yf.name
                    if name.startswith(".") or ".tmp" in name or ".part" in name:
                        continue
                    p = Path(yf.path)
                    if p.suffix.lower() not in valid_exts:
                        continue
                    try:
                        ty = int(p.stem)
                    except ValueError:
                        continue
                    tiles[(tx, ty)] = p
    return tiles


def select_ready_cells(year: int, per_window: int = 80):
    import geopandas as gpd
    from pyproj import Transformer
    from shapely.geometry import Point
    from shapely.ops import unary_union

    to_merc = Transformer.from_crs("EPSG:32650", "EPSG:3857", always_xy=True)
    tile_dir = ROOT / "tiles" / f"jl1_{year}_z17" / "17"
    tile_map = scan_z17_tiles(tile_dir)
    tset = set(tile_map.keys())

    pcells = pd.read_parquet(ROOT / "pilot/pilot_cells.parquet")[["cell200_id", "window_id"]]
    wgdf = gpd.read_file(ROOT / "pilot/pilot_windows.geojson").to_crs("EPSG:32650")
    inner_zone = unary_union(wgdf.geometry).buffer(-180.0)

    z18_pq = ROOT / "cell_metrics" / f"pilot_cell200_bunds_{year}.parquet"
    df = pd.read_parquet(z18_pq).merge(pcells, on="cell200_id", how="inner")
    good = df[(df["valid_frac"] >= 0.99) & (df["farmland_area_mu"] >= 10.0) & (df["n_paddies"] >= 2)].copy()

    # Require cells to be strictly inside pilot_windows (>=180m from edge) so z18 had full context too
    cxs = good["gx"].values * 200.0 + 100.0
    cys = good["gy"].values * 200.0 + 100.0
    good = good[[inner_zone.contains(Point(float(x), float(y))) for x, y in zip(cxs, cys)]].copy()

    gx = good["gx"].values
    gy = good["gy"].values
    pad = 150.0
    x0 = gx * 200.0 - pad
    y0 = gy * 200.0 - pad
    x1 = (gx + 1) * 200.0 + pad
    y1 = (gy + 1) * 200.0 + pad
    cx = np.stack([x0, x1, x1, x0], axis=1).ravel()
    cy = np.stack([y0, y0, y1, y1], axis=1).ravel()
    mx, my = to_merc.transform(cx, cy)
    mx = mx.reshape(-1, 4)
    my = my.reshape(-1, 4)

    tx0 = np.floor((mx.min(axis=1) + ORIGIN) / TILE_SPAN_Z17).astype(int)
    tx1 = np.floor((mx.max(axis=1) + ORIGIN) / TILE_SPAN_Z17).astype(int)
    ty0 = np.floor((ORIGIN - my.max(axis=1)) / TILE_SPAN_Z17).astype(int)
    ty1 = np.floor((ORIGIN - my.min(axis=1)) / TILE_SPAN_Z17).astype(int)

    ready_by_win = {}
    for row_tup, a, b, c, d in zip(good.itertuples(index=False), tx0, tx1, ty0, ty1):
        ctx_tiles = {(tx, ty) for tx in range(int(a), int(b) + 1) for ty in range(int(c), int(d) + 1)}
        if not ctx_tiles.issubset(tset):
            continue
        imm_halo = {(tx, ty) for tx in range(int(a) - 1, int(b) + 2) for ty in range(int(c) - 1, int(d) + 2)}
        halo_cov = len(imm_halo & tset) / len(imm_halo)
        if halo_cov < 0.70:
            continue
        ready_by_win.setdefault(str(row_tup.window_id), []).append((row_tup, halo_cov))

    selected_rows = []
    window_counts = {}
    for wid, items in sorted(ready_by_win.items()):
        # Prefer full halo coverage, then evenly spaced spatially
        items.sort(key=lambda it: (-round(it[1], 2), int(it[0].gx), int(it[0].gy)))
        # Keep top halo_cov tier if >= per_window exist, else take all high-cov
        full_items = [it for it in items if it[1] >= 0.999]
        pool = full_items if len(full_items) >= per_window else items
        pool.sort(key=lambda it: (int(it[0].gx), int(it[0].gy)))
        if len(pool) > per_window:
            idxs = np.linspace(0, len(pool) - 1, per_window, dtype=int)
            chosen = [pool[i][0] for i in idxs]
        else:
            chosen = [it[0] for it in pool]
        selected_rows.extend(chosen)
        window_counts[wid] = len(chosen)

    selected_cells = sorted({int(r.cell200_id) for r in selected_rows})

    # Include ALL blocks overlapping the 1km macro-chunks (+130m) of selected cells so macro aggregation is untruncated
    needed_macros = {(int(r.gx) * 200 // 1000, int(r.gy) * 200 // 1000) for r in selected_rows}
    block_keys = set()
    for mx_km, my_km in needed_macros:
        X0, Y0 = mx_km * 1000.0 - 130.0, my_km * 1000.0 - 130.0
        X1, Y1 = mx_km * 1000.0 + 1130.0, my_km * 1000.0 + 1130.0
        mxs, mys = to_merc.transform([X0, X1, X1, X0], [Y0, Y0, Y1, Y1])
        a = math.floor((min(mxs) + ORIGIN) / TILE_SPAN_Z17)
        b = math.floor((max(mxs) + ORIGIN) / TILE_SPAN_Z17)
        c = math.floor((ORIGIN - max(mys)) / TILE_SPAN_Z17)
        d = math.floor((ORIGIN - min(mys)) / TILE_SPAN_Z17)
        for tx17 in range(a, b + 1):
            for ty17 in range(c, d + 1):
                if (tx17, ty17) in tset:
                    block_keys.add((tx17 // Z17_CORE_TILES, ty17 // Z17_CORE_TILES))

    blocks = []
    for bx17, by17 in sorted(block_keys):
        x0_b, y0_b = bx17 * Z17_CORE_TILES, by17 * Z17_CORE_TILES
        core_coords = [
            (x0_b + dx, y0_b + dy)
            for dx in range(Z17_CORE_TILES)
            for dy in range(Z17_CORE_TILES)
            if (x0_b + dx, y0_b + dy) in tset
        ]
        halo_coords = [
            (x0_b + dx, y0_b + dy)
            for dx in range(-1, Z17_CORE_TILES + 1)
            for dy in range(-1, Z17_CORE_TILES + 1)
            if (x0_b + dx, y0_b + dy) in tset
        ]
        blocks.append(
            {
                "id": f"z17_{bx17}_{by17}",
                "x17": x0_b,
                "y17": y0_b,
                "core_coords": sorted(core_coords),
                "halo_coords": sorted(halo_coords),
            }
        )
    return selected_cells, blocks, len(tset), window_counts


def phase_plan(args):
    CALIB_TMP.mkdir(parents=True, exist_ok=True)
    cells25, blocks25, n25, wc25 = select_ready_cells(2025, per_window=args.per_window)
    cells22, blocks22, n22, wc22 = select_ready_cells(2022, per_window=args.per_window)
    plan = {
        "n_z17_tiles_2025": n25,
        "n_z17_tiles_2022": n22,
        "window_counts_2025": wc25,
        "window_counts_2022": wc22,
        "cells_2025": cells25,
        "blocks_2025": blocks25,
        "cells_2022": cells22,
        "blocks_2022": blocks22,
    }
    plan_path = CALIB_TMP / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(
        f"PLAN_OK: 2025={len(cells25)} cells {wc25} / {len(blocks25)} blocks (from {n25} z17 tiles) | "
        f"2022={len(cells22)} cells {wc22} / {len(blocks22)} blocks (from {n22} z17 tiles)",
        flush=True,
    )
    if len(cells25) < args.min_cells:
        raise RuntimeError(f"Only {len(cells25)} ready 2025 cells (< min_cells={args.min_cells}).")


def phase_gpu(args):
    from batch_infer_bunds_z17 import read_z17_block_canvas
    from ridge_infer import CORE_PIXELS, HALO_PIXELS, infer_ridge_probabilities, load_ridge_new_model

    plan = json.loads((CALIB_TMP / "plan.json").read_text(encoding="utf-8"))
    model = load_ridge_new_model(device="cuda", verify_sha=True)
    crop = np.s_[HALO_PIXELS : HALO_PIXELS + CORE_PIXELS, HALO_PIXELS : HALO_PIXELS + CORE_PIXELS]

    targets = [("2025", "blocks_2025"), ("2022", "blocks_2022")] if args.year == 0 else [(str(args.year), f"blocks_{args.year}")]
    for year_str, blocks_key in targets:
        year = int(year_str)
        blocks = plan[blocks_key]
        if not blocks:
            continue
        tile_map = scan_z17_tiles(ROOT / "tiles" / f"jl1_{year}_z17" / "17")
        pdir = CALIB_TMP / "probs" / year_str
        pdir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        skipped = 0
        done_b = 0
        for i, blk in enumerate(blocks, 1):
            bid = blk["id"]
            npz_path = pdir / f"{bid}.npz"
            if npz_path.is_file():
                skipped += 1
                continue
            rgb, valid, _ = read_z17_block_canvas(blk, tile_map)
            valid_core = valid[crop]
            if int(valid_core.sum()) == 0:
                continue
            prob = infer_ridge_probabilities(rgb, model, device="cuda", batch=args.batch)
            p_core = prob[:, HALO_PIXELS : HALO_PIXELS + CORE_PIXELS, HALO_PIXELS : HALO_PIXELS + CORE_PIXELS].astype(np.float16)
            np.savez(npz_path, p_core=p_core, valid_core=valid_core.astype(np.uint8))
            done_b += 1
            if done_b % 10 == 0 or i == len(blocks):
                print(f"[GPU year={year}] {i}/{len(blocks)} (new={done_b}, skip={skipped}, {time.perf_counter()-t0:.1f}s)", flush=True)
        print(f"[GPU year={year}] FINISHED total={len(blocks)}, new={done_b}, skip={skipped}", flush=True)


def _init_agg(tmap, rmap, f200, yr, rzoom, max_m2, max_dmax, rice_tif, rice_thr, rice_clip):
    import aggregate_cells as ac
    ac.MAX_PADDY_M2 = max_m2
    ac.MAX_PADDY_DMAX_M = max_dmax
    ac.init_worker(tmap, rmap, f200, set(), yr, rzoom, rice_tif, rice_thr, rice_clip)


def aggregate_label_dir(
    year: int,
    lbl_18_dir: Path,
    raw_dir: Path | None,
    raw_zoom: int,
    cell_ids: list[int],
    workers: int,
    max_m2: float,
    max_dmax: float,
    rice_tif: str | None = None,
    rice_thr: float = 0.35,
    rice_clip: bool = True,
):
    import aggregate_cells as ac

    tile_map = ac.scan_label_tiles(lbl_18_dir)
    raw_map = ac.scan_raw_tiles(raw_dir) if raw_dir is not None else {}

    tile_macros = set()
    for tx, ty in tile_map:
        mx0, my0, mx1, my1 = ac.tile_bounds_merc(tx, ty)
        uxs, uys = ac.MERC_TO_UTM.transform([mx0, mx1, mx1, mx0], [my0, my0, my1, my1])
        for gx in range(math.floor(min(uxs) / ac.MACRO_SIZE_M), math.floor(max(uxs) / ac.MACRO_SIZE_M) + 1):
            for gy in range(math.floor(min(uys) / ac.MACRO_SIZE_M), math.floor(max(uys) / ac.MACRO_SIZE_M) + 1):
                tile_macros.add((gx, gy))

    f200 = set(cell_ids)
    macros = sorted({
        (math.floor((cid // 100000) * 200 / ac.MACRO_SIZE_M), math.floor((cid % 100000) * 200 / ac.MACRO_SIZE_M))
        for cid in f200
    } & tile_macros)

    rows = []
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_agg,
        initargs=(tile_map, raw_map, f200, year, raw_zoom, max_m2, max_dmax, rice_tif, rice_thr, rice_clip),
    ) as ex:
        for r200, _ in ex.map(ac.process_macro_chunk, macros, chunksize=2):
            rows.extend(r200)
    return pd.DataFrame(rows)


def _mat_one_block(task):
    year, blk, thr = task
    from affine import Affine
    import rasterio

    probs_dir = CALIB_TMP / "probs" / str(year)
    out_18 = CALIB_TMP / "labels" / str(year) / f"thr_{thr:.3f}" / "18"
    z18_px = 2 * ORIGIN / (2**18 * 256)
    bid = blk["id"]
    npz_path = probs_dir / f"{bid}.npz"
    if not npz_path.is_file():
        return
    data = np.load(npz_path)
    p_core = data["p_core"].astype(np.float32)
    valid_core = data["valid_core"].astype(bool)
    labels_core = (p_core[0] >= thr).astype(np.uint8)
    labels_core[p_core[1] >= 0.5] = 2
    labels_core[~valid_core] = 255
    bx17, by17 = blk["x17"], blk["y17"]
    for tx17, ty17 in blk["core_coords"]:
        ox17 = (tx17 - bx17) * 512
        oy17 = (ty17 - by17) * 512
        if int(valid_core[oy17 : oy17 + 512, ox17 : ox17 + 512].sum()) == 0:
            continue
        for ix in (0, 1):
            for iy in (0, 1):
                tx18, ty18 = 2 * tx17 + ix, 2 * ty17 + iy
                ox = ox17 + ix * 256
                oy = oy17 + iy * 256
                p = out_18 / str(tx18) / f"{ty18}.tif"
                p.parent.mkdir(parents=True, exist_ok=True)
                tf = Affine(z18_px, 0.0, -ORIGIN + tx18 * 256 * z18_px, 0.0, -z18_px, ORIGIN - ty18 * 256 * z18_px)
                with rasterio.open(p, "w", driver="GTiff", height=256, width=256, count=1, dtype="uint8", crs="EPSG:3857", transform=tf, nodata=255, compress="deflate") as ds:
                    ds.write(labels_core[oy : oy + 256, ox : ox + 256], 1)


def materialize_thr(year: int, blocks: list[dict], thr: float):
    lbl_root = CALIB_TMP / "labels" / str(year) / f"thr_{thr:.3f}"
    out_18 = lbl_root / "18"
    done_marker = lbl_root / f".done_{len(blocks)}"
    if done_marker.is_file() and out_18.is_dir():
        return out_18
    if out_18.exists():
        shutil.rmtree(out_18)
    out_18.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        list(ex.map(_mat_one_block, [(year, b, thr) for b in blocks], chunksize=4))
    done_marker.write_text("ok", encoding="utf-8")
    return out_18


def compare_against_z18(df_z17: pd.DataFrame, df_z18: pd.DataFrame, thr: float):
    m = df_z18.merge(df_z17, on="cell200_id", suffixes=("_z18", "_z17"), how="inner")
    m = m[(m["valid_frac_z17"] >= 0.99) & (m["valid_frac_z18"] >= 0.99) & m["lam_ridge_farmland_z17"].notna() & m["lam_ridge_farmland_z18"].notna()].copy()
    d = m["lam_ridge_farmland_z17"] - m["lam_ridge_farmland_z18"]
    da = m["lam_ridge_allvalid_z17"] - m["lam_ridge_allvalid_z18"]
    metrics = {
        "ridge_thr": round(float(thr), 4),
        "n_matched_cells": int(len(m)),
        "mean_lam_z18": round(float(m["lam_ridge_farmland_z18"].mean()), 6),
        "mean_lam_z17": round(float(m["lam_ridge_farmland_z17"].mean()), 6),
        "median_lam_z18": round(float(m["lam_ridge_farmland_z18"].median()), 6),
        "median_lam_z17": round(float(m["lam_ridge_farmland_z17"].median()), 6),
        "mean_bias": round(float(d.mean()), 6),
        "median_bias": round(float(d.median()), 6),
        "mae": round(float(d.abs().mean()), 6),
        "rmse": round(float(np.sqrt((d ** 2).mean())), 6),
        "pearson_r": round(float(m["lam_ridge_farmland_z17"].corr(m["lam_ridge_farmland_z18"], method="pearson")), 6),
        "spearman_r": round(float(m["lam_ridge_farmland_z17"].corr(m["lam_ridge_farmland_z18"], method="spearman")), 6),
        "p95_abs_diff": round(float(d.abs().quantile(0.95)), 6),
        "allvalid_mean_bias": round(float(da.mean()), 6),
        "allvalid_mae": round(float(da.abs().mean()), 6),
        "allvalid_pearson_r": round(float(m["lam_ridge_allvalid_z17"].corr(m["lam_ridge_allvalid_z18"], method="pearson")), 6),
        "n_paddies_bias": round(float((m["n_paddies_z17"] - m["n_paddies_z18"]).mean()), 3),
        "n_paddies_r": round(float(m["n_paddies_z17"].corr(m["n_paddies_z18"], method="pearson")), 6),
        "farmland_area_mu_bias": round(float((m["farmland_area_mu_z17"] - m["farmland_area_mu_z18"]).mean()), 4),
        "farmland_area_mu_r": round(float(m["farmland_area_mu_z17"].corr(m["farmland_area_mu_z18"], method="pearson")), 6),
    }
    return metrics, m


def phase_eval(args):
    plan = json.loads((CALIB_TMP / "plan.json").read_text(encoding="utf-8"))
    max_m2 = args.max_paddy_m2
    max_dmax = args.max_paddy_dmax_m
    rice_tif = str(args.rice_union_tif) if (args.rice_union_tif and args.rice_union_tif.is_file()) else None
    rice_thr = float(args.rice_guard_thr)
    rice_clip = bool(args.rice_clip)
    print(f"Using paddy limits: MAX_PADDY_M2={max_m2}, MAX_PADDY_DMAX_M={max_dmax}, rice_tif={rice_tif}, rice_thr={rice_thr}, rice_clip={rice_clip}", flush=True)

    df_z18_25 = aggregate_label_dir(
        2025,
        ROOT / "bund_labels/2025/18",
        ROOT / "tiles/jl1_2025/18",
        18,
        plan["cells_2025"],
        args.workers,
        max_m2,
        max_dmax,
        rice_tif,
        rice_thr,
        rice_clip,
    )

    grid_results = {}
    dfs_by_thr = {}
    for thr in GRID_THRS:
        out_18 = materialize_thr(2025, plan["blocks_2025"], thr)
        df17 = aggregate_label_dir(2025, out_18, ROOT / "tiles/jl1_2025_z17/17", 17, plan["cells_2025"], args.workers, max_m2, max_dmax, rice_tif, rice_thr, rice_clip)
        met, m = compare_against_z18(df17, df_z18_25, thr)
        grid_results[f"{thr:.2f}"] = met
        dfs_by_thr[round(thr, 3)] = (met, m)
        print(
            f"GRID thr={thr:.3f} | n={met['n_matched_cells']} | bias={met['mean_bias']:+.6f} (med={met['median_bias']:+.6f}) | "
            f"mae={met['mae']:.6f} | r_farm={met['pearson_r']:.6f} | farm_r={met['farmland_area_mu_r']:.4f} | farm_bias={met['farmland_area_mu_bias']:+.2f} | r_all={met['allvalid_pearson_r']:.6f}",
            flush=True,
        )

    ordered = sorted(dfs_by_thr.items())
    fine_results = {}
    lo_thr, hi_thr = None, None
    for (t1, (m1, _)), (t2, (m2, _)) in zip(ordered[:-1], ordered[1:]):
        if m1["mean_bias"] >= 0 >= m2["mean_bias"]:
            lo_thr, hi_thr = t1, t2
            break
    if lo_thr is not None:
        t = round(lo_thr + 0.002, 3)
        while t < hi_thr - 1e-6:
            if t not in dfs_by_thr:
                out_18 = materialize_thr(2025, plan["blocks_2025"], t)
                df17 = aggregate_label_dir(2025, out_18, ROOT / "tiles/jl1_2025_z17/17", 17, plan["cells_2025"], args.workers, max_m2, max_dmax, rice_tif, rice_thr, rice_clip)
                met, m = compare_against_z18(df17, df_z18_25, t)
                fine_results[f"{t:.3f}"] = met
                dfs_by_thr[t] = (met, m)
                print(
                    f"FINE thr={t:.3f} | n={met['n_matched_cells']} | bias={met['mean_bias']:+.6f} | "
                    f"mae={met['mae']:.6f} | r_farm={met['pearson_r']:.6f} | farm_r={met['farmland_area_mu_r']:.4f} | farm_bias={met['farmland_area_mu_bias']:+.2f} | r_all={met['allvalid_pearson_r']:.6f}",
                    flush=True,
                )
                if met["mean_bias"] < 0:
                    break
            t = round(t + 0.002, 3)

    best_grid_thr, (best_grid_met, _) = min(
        [(t, dfs_by_thr[round(t, 3)]) for t in GRID_THRS],
        key=lambda kv: (abs(kv[1][0]["mean_bias"]), kv[1][0]["mae"]),
    )
    best_fine_thr, (best_fine_met, best_m25) = min(
        dfs_by_thr.items(),
        key=lambda kv: (abs(kv[1][0]["mean_bias"]), kv[1][0]["mae"]),
    )

    rec_thr = float(best_fine_thr)

    # Also test default 35000/45 WITHOUT Rice-Prior Guard at recommended thr for ablation transparency
    df_z18_25_def = pd.read_parquet(ROOT / "cell_metrics/pilot_cell200_bunds_2025.parquet")
    out_18_rec = materialize_thr(2025, plan["blocks_2025"], rec_thr)
    df17_25_def = aggregate_label_dir(2025, out_18_rec, ROOT / "tiles/jl1_2025_z17/17", 17, plan["cells_2025"], args.workers, 35000.0, 45.0, None, 0.35, False)
    met25_35k, _ = compare_against_z18(df17_25_def, df_z18_25_def, rec_thr)

    # Out-of-sample 2022 evaluation (ensure all blocks materialized at rec_thr)
    val_2022 = None
    m22 = None
    if plan["cells_2022"] and (CALIB_TMP / "probs" / "2022").is_dir():
        df_z18_22 = aggregate_label_dir(2022, ROOT / "bund_labels/2022/18", ROOT / "tiles/jl1_2022/18", 18, plan["cells_2022"], args.workers, max_m2, max_dmax, rice_tif, rice_thr, rice_clip)
        out_18_22 = materialize_thr(2022, plan["blocks_2022"], rec_thr)
        df17_22 = aggregate_label_dir(2022, out_18_22, ROOT / "tiles/jl1_2022_z17/17", 17, plan["cells_2022"], args.workers, max_m2, max_dmax, rice_tif, rice_thr, rice_clip)
        if len(df17_22):
            val_2022, m22 = compare_against_z18(df17_22, df_z18_22, rec_thr)
            print(
                f"OOS 2022 thr={rec_thr:.3f} | n={val_2022['n_matched_cells']} | bias={val_2022['mean_bias']:+.6f} | "
                f"mae={val_2022['mae']:.6f} | r_farm={val_2022['pearson_r']:.6f} | farm_r={val_2022['farmland_area_mu_r']:.4f} | farm_bias={val_2022['farmland_area_mu_bias']:+.2f} | r_all={val_2022['allvalid_pearson_r']:.6f}",
                flush=True,
            )

    pcells = pd.read_parquet(ROOT / "pilot/pilot_cells.parquet")[["cell200_id", "window_id", "county"]]
    comp_frames = []
    m25_out = best_m25.merge(pcells, on="cell200_id", how="left")
    m25_out["year_img"] = 2025
    m25_out["ridge_thr_z17"] = rec_thr
    comp_frames.append(m25_out)
    if m22 is not None and len(m22):
        m22_out = m22.merge(pcells, on="cell200_id", how="left")
        m22_out["year_img"] = 2022
        m22_out["ridge_thr_z17"] = rec_thr
        comp_frames.append(m22_out)
    comp_df = pd.concat(comp_frames, ignore_index=True)
    comp_pq = ROOT / "cell_metrics/pilot_z17_vs_z18_cell200_comparison.parquet"
    comp_csv = ROOT / "inference/pilot_z17_vs_z18_cell200_comparison.csv"
    comp_df.to_parquet(comp_pq, index=False)
    comp_df.to_csv(comp_csv, index=False)

    # Breakdown by window
    win_summary = {}
    for yr, sub in comp_df.groupby("year_img"):
        win_summary[str(yr)] = {}
        for wid, g in sub.groupby("window_id"):
            d = g["lam_ridge_farmland_z17"] - g["lam_ridge_farmland_z18"]
            win_summary[str(yr)][str(wid)] = {
                "n": int(len(g)),
                "mean_bias": round(float(d.mean()), 5),
                "mae": round(float(d.abs().mean()), 5),
                "r_farmland": round(float(g["lam_ridge_farmland_z17"].corr(g["lam_ridge_farmland_z18"])), 5) if len(g) > 2 else None,
                "r_allvalid": round(float(g["lam_ridge_allvalid_z17"].corr(g["lam_ridge_allvalid_z18"])), 5) if len(g) > 2 else None,
            }

    report = {
        "preprocess": "Lanczos_2x + PIL.ImageFilter.UnsharpMask(radius=1.0, percent=80, threshold=2)",
        "paddy_limits_used": {"MAX_PADDY_M2": max_m2, "MAX_PADDY_DMAX_M": max_dmax, "rice_union_tif": rice_tif, "rice_guard_thr": rice_thr, "rice_clip": rice_clip},
        "window_sample_counts_2025": plan["window_counts_2025"],
        "window_sample_counts_2022": plan["window_counts_2022"],
        "baseline_z18_ridge_thr": 0.40,
        "recommended_ridge_thr": rec_thr,
        "best_grid_ridge_thr": float(best_grid_thr),
        "recommended_metrics_2025": best_fine_met,
        "best_grid_metrics_2025": best_grid_met,
        "sensitivity_2025_with_35k_45m_cap": met25_35k,
        "out_of_sample_2022_at_recommended": val_2022,
        "by_window_summary": win_summary,
        "grid_scan_2025": [grid_results[f"{t:.2f}"] for t in GRID_THRS],
        "fine_scan_2025": [fine_results[k] for k in sorted(fine_results.keys())],
        "comparison_parquet": str(comp_pq),
        "comparison_csv": str(comp_csv),
    }
    rep_path = ROOT / "inference/z17_calibration_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"REPORT_SAVED -> {rep_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["plan", "gpu", "eval"], required=True)
    ap.add_argument("--per-window", type=int, default=80)
    ap.add_argument("--min-cells", type=int, default=200)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--year", type=int, choices=[0, 2022, 2025], default=0)
    ap.add_argument("--max-paddy-m2", type=float, default=35000.0)
    ap.add_argument("--max-paddy-dmax-m", type=float, default=45.0)
    ap.add_argument("--rice-union-tif", type=Path, default=ROOT / "rice_maps/rice_cropland_union_10m_fjjx.tif")
    ap.add_argument("--rice-guard-thr", type=float, default=0.35)
    ap.add_argument("--rice-clip", action="store_true", default=True)
    args = ap.parse_args()
    if args.phase == "plan":
        phase_plan(args)
    elif args.phase == "gpu":
        phase_gpu(args)
    else:
        phase_eval(args)


if __name__ == "__main__":
    main()
