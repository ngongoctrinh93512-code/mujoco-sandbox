#!/usr/bin/env python3
"""Resumable, multi-GPU shardable 3x3 z17-block (2x Lanczos + UnsharpMask -> z18-equivalent) SegFormer-B1 bund inference.

Outputs per-tile z18-grid EPSG:3857 GeoTIFFs (256x256, labels {0,1,2,255}) into bund_labels_z17/{year}/18/{tx18}/{ty18}.tif
so that z17 inference never mixes with native z18 bund_labels/ and aligns 1:1 with aggregate_cells.py.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from affine import Affine
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ridge_infer import (
    CORE_PIXELS,
    EXPECTED_SHA256,
    HALO_PIXELS,
    ORIGIN,
    Z18_PIXEL,
    infer_ridge_probabilities,
    load_ridge_new_model,
    probs_to_labels,
)

ROOT = Path("/data/fp_bunds_imagery_20261209")
Z17_CORE_TILES = 3  # 3x3 z17 tiles == 6x6 z18 tiles == 1536x1536 z18 px
Z17_CANVAS_TILES = Z17_CORE_TILES + 2  # 5x5 z17 tiles -> 1280x1280 z17 -> 2560x2560 z18
Z18_OFFSET_IN_2560 = 512 - HALO_PIXELS  # 320; [320:2240] = 1920x1920 (1536 core + 192 halo)
VALID_EXTS = {".tile", ".webp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}
PREPROCESS_TAG = "z17_lanczos2x_unsharp_r1.0_p80_t2"


def atomic_write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def z18_tile_transform(tx18: int, ty18: int) -> Affine:
    return Affine(
        Z18_PIXEL,
        0.0,
        -ORIGIN + tx18 * 256 * Z18_PIXEL,
        0.0,
        -Z18_PIXEL,
        ORIGIN - ty18 * 256 * Z18_PIXEL,
    )


def scan_z17_tiles(tile_zoom_dir: Path) -> dict[tuple[int, int], Path]:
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
                    if p.suffix.lower() not in VALID_EXTS:
                        continue
                    try:
                        ty = int(p.stem)
                    except ValueError:
                        continue
                    tiles[(tx, ty)] = p
    return tiles


def build_z17_blocks(tile_map: dict[tuple[int, int], Path], filter_coords: set[tuple[int, int]] | None = None):
    groups = defaultdict(list)
    for (tx17, ty17) in tile_map:
        if filter_coords is not None and (tx17, ty17) not in filter_coords:
            continue
        groups[(tx17 // Z17_CORE_TILES, ty17 // Z17_CORE_TILES)].append((tx17, ty17))
    blocks = []
    for (bx17, by17), core_coords in sorted(groups.items()):
        x0, y0 = bx17 * Z17_CORE_TILES, by17 * Z17_CORE_TILES
        halo_coords = []
        for dy in range(-1, Z17_CORE_TILES + 1):
            for dx in range(-1, Z17_CORE_TILES + 1):
                c = (x0 + dx, y0 + dy)
                if c in tile_map:
                    halo_coords.append(c)
        blocks.append(
            {
                "id": f"z17_{bx17}_{by17}",
                "x17": x0,
                "y17": y0,
                "core_coords": sorted(core_coords),
                "halo_coords": sorted(halo_coords),
            }
        )
    return blocks


def upsample_z17_to_z18_canvas(rgb17: np.ndarray) -> np.ndarray:
    im = Image.fromarray(rgb17).resize(
        (rgb17.shape[1] * 2, rgb17.shape[0] * 2),
        Image.Resampling.LANCZOS,
    )
    im = im.filter(ImageFilter.UnsharpMask(radius=1.0, percent=80, threshold=2))
    return np.asarray(im, dtype=np.uint8)


def read_z17_block_canvas(block: dict, tile_map: dict[tuple[int, int], Path]):
    x0, y0 = block["x17"] - 1, block["y17"] - 1
    size17 = Z17_CANVAS_TILES * 256  # 1280
    canvas17 = np.zeros((size17, size17, 3), dtype=np.uint8)
    valid17 = np.zeros((size17, size17), dtype=bool)
    halo_set = {tuple(c) for c in block["halo_coords"]}
    bad_tiles = []
    for dy in range(Z17_CANVAS_TILES):
        for dx in range(Z17_CANVAS_TILES):
            tx, ty = x0 + dx, y0 + dy
            if (tx, ty) not in halo_set:
                continue
            p = tile_map[(tx, ty)]
            try:
                with Image.open(p) as im:
                    if im.size != (256, 256):
                        bad_tiles.append((tx, ty, f"bad_size:{im.size}"))
                        continue
                    arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                canvas17[dy * 256 : (dy + 1) * 256, dx * 256 : (dx + 1) * 256] = arr
                valid17[dy * 256 : (dy + 1) * 256, dx * 256 : (dx + 1) * 256] = True
            except Exception as exc:
                bad_tiles.append((tx, ty, f"{type(exc).__name__}:{exc}"))

    rgb2560 = upsample_z17_to_z18_canvas(canvas17)
    valid2560 = np.repeat(np.repeat(valid17, 2, axis=0), 2, axis=1)
    s = Z18_OFFSET_IN_2560
    e = s + CORE_PIXELS + 2 * HALO_PIXELS  # 320 + 1920 = 2240
    return rgb2560[s:e, s:e], valid2560[s:e, s:e], bad_tiles


def block_signature(block: dict, ridge_thr: float, road_thr: float) -> str:
    payload = {
        "core": block["core_coords"],
        "halo": block["halo_coords"],
        "model_sha256": EXPECTED_SHA256,
        "ridge_thr": round(float(ridge_thr), 6),
        "road_thr": round(float(road_thr), 6),
        "preprocess": PREPROCESS_TAG,
    }
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def is_block_done(done_path: Path, sig: str, out_dir: Path, core_coords: list[tuple[int, int]]) -> bool:
    if not done_path.is_file():
        return False
    try:
        meta = json.loads(done_path.read_text(encoding="utf-8"))
        if meta.get("sig") != sig:
            return False
        for tx17, ty17 in core_coords:
            for ix in (0, 1):
                for iy in (0, 1):
                    tx18, ty18 = 2 * tx17 + ix, 2 * ty17 + iy
                    if not (out_dir / "18" / str(tx18) / f"{ty18}.tif").is_file():
                        return False
        return True
    except Exception:
        return False


def write_z18_tile_tif(path: Path, arr: np.ndarray, tx18: int, ty18: int, year: int, ridge_thr: float, road_thr: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.tif")
    with rasterio.open(
        tmp,
        "w",
        driver="GTiff",
        height=256,
        width=256,
        count=1,
        dtype="uint8",
        crs="EPSG:3857",
        transform=z18_tile_transform(tx18, ty18),
        nodata=255,
        compress="deflate",
        predictor=2,
    ) as ds:
        ds.write(arr, 1)
        ds.update_tags(
            year=str(year),
            src_zoom="17",
            preprocess=PREPROCESS_TAG,
            model_sha256=EXPECTED_SHA256[:16],
            ridge_thr=f"{ridge_thr:.4f}",
            road_thr=f"{road_thr:.4f}",
        )
    os.replace(tmp, path)


def load_locked_ridge_thr(calib_path: Path) -> float:
    rep = json.loads(calib_path.read_text(encoding="utf-8"))
    return float(rep["recommended_ridge_thr"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, choices=[2022, 2025], required=True)
    ap.add_argument("--tiles-dir", type=Path, default=None, help="Default tiles/jl1_<year>_z17/17")
    ap.add_argument("--out-dir", type=Path, default=None, help="Default bund_labels_z17/<year>")
    ap.add_argument("--manifest", type=Path, default=ROOT / "manifest/full_z17_manifest.parquet")
    ap.add_argument("--max-tier", type=int, default=None, help="Optional max tier from manifest (e.g., 2 = SampleA core+halo)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--ridge-thr", type=float, default=None, help="Locked z17 threshold; defaults to z17_calibration_report.json")
    ap.add_argument("--calib-json", type=Path, default=ROOT / "inference/z17_calibration_report.json")
    ap.add_argument("--road-thr", type=float, default=0.5)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ridge_thr = float(args.ridge_thr) if args.ridge_thr is not None else load_locked_ridge_thr(args.calib_json)
    tiles_dir = args.tiles_dir or (ROOT / "tiles" / f"jl1_{args.year}_z17" / "17")
    out_dir = args.out_dir or (ROOT / "bund_labels_z17" / str(args.year))
    blocks_dir = out_dir / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)

    filter_coords = None
    if args.max_tier is not None and args.manifest.is_file():
        mdf = pd.read_parquet(args.manifest, columns=["x", "y", "tier"])
        sub = mdf[mdf["tier"] <= args.max_tier]
        filter_coords = {(int(r.x), int(r.y)) for r in sub.itertuples()}

    t_scan = time.perf_counter()
    tile_map = scan_z17_tiles(tiles_dir)
    all_blocks = build_z17_blocks(tile_map, filter_coords=filter_coords)
    shard_blocks = all_blocks[args.shard :: args.shards]

    todo = []
    skipped = 0
    for blk in shard_blocks:
        sig = block_signature(blk, ridge_thr, args.road_thr)
        done_path = blocks_dir / f"{blk['id']}.done.json"
        if is_block_done(done_path, sig, out_dir, blk["core_coords"]):
            skipped += 1
        else:
            todo.append((blk, sig, done_path))

    todo_z17 = sum(len(b["core_coords"]) for b, _, _ in todo)
    total_z17 = sum(len(b["core_coords"]) for b in shard_blocks)
    print(
        f"[z17 year={args.year} thr={ridge_thr:.4f} max_tier={args.max_tier} shard={args.shard}/{args.shards}] "
        f"scanned={len(tile_map)} z17 tiles ({time.perf_counter()-t_scan:.1f}s) | "
        f"shard_blocks={len(shard_blocks)} ({total_z17} z17 tiles) | skipped={skipped} | todo={len(todo)} blocks ({todo_z17} z17 tiles)",
        flush=True,
    )
    if args.dry_run or not todo:
        return

    model = load_ridge_new_model(device="cuda", verify_sha=True)
    crop = np.s_[HALO_PIXELS : HALO_PIXELS + CORE_PIXELS, HALO_PIXELS : HALO_PIXELS + CORE_PIXELS]
    started = time.perf_counter()
    done_z17 = 0
    done_z18 = 0
    bad_records = []

    for idx, (blk, sig, done_path) in enumerate(todo, 1):
        rgb, valid, bad_tiles = read_z17_block_canvas(blk, tile_map)
        if bad_tiles:
            bad_records.extend(bad_tiles)
        valid_core = valid[crop]
        if int(valid_core.sum()) == 0:
            continue

        prob = infer_ridge_probabilities(rgb, model, device="cuda", batch=args.batch)
        p_core = prob[:, HALO_PIXELS : HALO_PIXELS + CORE_PIXELS, HALO_PIXELS : HALO_PIXELS + CORE_PIXELS]
        labels_core = probs_to_labels(p_core, valid_core, ridge_thr=ridge_thr, road_thr=args.road_thr)

        bx17, by17 = blk["x17"], blk["y17"]
        written_z17 = []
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
                    sub_lbl = labels_core[oy : oy + 256, ox : ox + 256]
                    write_z18_tile_tif(
                        out_dir / "18" / str(tx18) / f"{ty18}.tif",
                        sub_lbl,
                        tx18,
                        ty18,
                        args.year,
                        ridge_thr,
                        args.road_thr,
                    )
                    done_z18 += 1
            written_z17.append([tx17, ty17])
            done_z17 += 1

        meta = {
            "id": blk["id"],
            "year": args.year,
            "ridge_thr": ridge_thr,
            "road_thr": args.road_thr,
            "preprocess": PREPROCESS_TAG,
            "sig": sig,
            "core_z17_n": len(written_z17),
            "halo_z17_n": len(blk["halo_coords"]),
            "bad_tiles": bad_tiles,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        atomic_write_text(done_path, json.dumps(meta))

        if idx % 10 == 0 or idx == len(todo):
            elapsed = time.perf_counter() - started
            rate17 = done_z17 / max(1e-6, elapsed)
            eta = (todo_z17 - done_z17) / max(1e-6, rate17)
            prog = {
                "year": args.year,
                "ridge_thr": ridge_thr,
                "shard": args.shard,
                "shards": args.shards,
                "done_blocks": idx,
                "total_todo_blocks": len(todo),
                "done_z17_tiles": done_z17,
                "total_todo_z17_tiles": todo_z17,
                "done_z18_subtiles": done_z18,
                "z17_tiles_per_sec": round(rate17, 2),
                "elapsed_sec": round(elapsed, 1),
                "eta_sec": round(eta, 1),
                "bad_tiles_count": len(bad_records),
            }
            atomic_write_text(out_dir / f"progress_shard_{args.shard}.json", json.dumps(prog, indent=2))
            print(json.dumps(prog), flush=True)


if __name__ == "__main__":
    main()
