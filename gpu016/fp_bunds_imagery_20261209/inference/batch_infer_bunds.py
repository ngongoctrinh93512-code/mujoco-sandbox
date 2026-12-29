#!/usr/bin/env python3
"""Resumable, multi-GPU shardable 6x6-block SegFormer-B1 bund inference -> per-tile EPSG:3857 GeoTIFFs."""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

from affine import Affine
import numpy as np
from PIL import Image
import rasterio
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ridge_infer import (
    CORE_PIXELS,
    CORE_TILES,
    EXPECTED_SHA256,
    HALO_PIXELS,
    ORIGIN,
    Z18_PIXEL,
    infer_ridge_probabilities,
    load_ridge_new_model,
    probs_to_labels,
)

ROOT = Path("/data/fp_bunds_imagery_20261209")
VALID_EXTS = {".tile", ".webp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def atomic_write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def tile_transform(tx: int, ty: int) -> Affine:
    return Affine(
        Z18_PIXEL,
        0.0,
        -ORIGIN + tx * 256 * Z18_PIXEL,
        0.0,
        -Z18_PIXEL,
        ORIGIN - ty * 256 * Z18_PIXEL,
    )


def scan_tiles(tile_zoom_dir: Path) -> dict[tuple[int, int], Path]:
    """Scan tiles/{layer}/18/{x}/{y}.* ignoring temp files."""
    tiles = {}
    if not tile_zoom_dir.is_dir():
        return tiles
    with os.scandir(tile_zoom_dir) as x_entries:
        for xd in x_entries:
            if not xd.is_dir():
                continue
            try:
                tx = int(xd.name)
            except ValueError:
                continue
            with os.scandir(xd.path) as y_entries:
                for yf in y_entries:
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


def load_pilot_tile_filter(geojson_path: Path) -> set[tuple[int, int]]:
    """Compute set of z18 (x, y) tiles intersecting geometries in pilot_windows.geojson (EPSG:4326)."""
    gj = json.loads(geojson_path.read_text(encoding="utf-8"))
    features = gj.get("features", [gj] if gj.get("type") == "Feature" else [])
    # Collect bounding boxes in lon/lat and convert to z18 x/y ranges (conservative bbox filter + exact shapely if available)
    try:
        from shapely.geometry import box, shape
        geoms = [shape(f["geometry"]) for f in features if f.get("geometry")]
    except Exception:
        geoms = None

    def lonlat_to_tile(lon: float, lat: float):
        lat = max(-85.0511, min(85.0511, lat))
        n = 1 << 18
        tx = int(math.floor((lon + 180.0) / 360.0 * n))
        lat_rad = math.radians(lat)
        ty = int(math.floor((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n))
        return tx, ty

    def tile_bbox_lonlat(tx: int, ty: int):
        n = 1 << 18
        lon0 = tx / n * 360.0 - 180.0
        lon1 = (tx + 1) / n * 360.0 - 180.0
        lat1 = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * ty / n))))
        lat0 = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (ty + 1) / n))))
        return lon0, lat0, lon1, lat1

    allowed = set()
    for f in features:
        geom_dict = f.get("geometry")
        if not geom_dict:
            continue
        coords = []
        def walk(c):
            if isinstance(c[0], (int, float)):
                coords.append(c)
            else:
                for sub in c:
                    walk(sub)
        walk(geom_dict["coordinates"])
        lons = [c[0] for c in coords]
        lats = [c[1] for c in coords]
        x_min, y_max = lonlat_to_tile(min(lons), min(lats))
        x_max, y_min = lonlat_to_tile(max(lons), max(lats))
        for tx in range(x_min - 1, x_max + 2):
            for ty in range(y_min - 1, y_max + 2):
                if geoms is not None:
                    tb = box(*tile_bbox_lonlat(tx, ty))
                    if any(g.intersects(tb) for g in geoms):
                        allowed.add((tx, ty))
                else:
                    allowed.add((tx, ty))
    return allowed


def build_blocks(tile_map: dict[tuple[int, int], Path], filter_coords: set[tuple[int, int]] | None = None):
    groups = defaultdict(list)
    for (tx, ty) in tile_map:
        if filter_coords is not None and (tx, ty) not in filter_coords:
            continue
        groups[(tx // CORE_TILES, ty // CORE_TILES)].append((tx, ty))
    blocks = []
    for (bx, by), core_coords in sorted(groups.items()):
        x0, y0 = bx * CORE_TILES, by * CORE_TILES
        halo_coords = []
        for dy in range(-1, CORE_TILES + 1):
            for dx in range(-1, CORE_TILES + 1):
                c = (x0 + dx, y0 + dy)
                if c in tile_map:
                    halo_coords.append(c)
        blocks.append(
            {
                "id": f"{bx}_{by}",
                "x": x0,
                "y": y0,
                "core_coords": sorted(core_coords),
                "halo_coords": sorted(halo_coords),
            }
        )
    return blocks


def block_signature(block: dict, ridge_thr: float, road_thr: float) -> str:
    payload = {
        "core": block["core_coords"],
        "halo": block["halo_coords"],
        "model_sha256": EXPECTED_SHA256,
        "ridge_thr": ridge_thr,
        "road_thr": road_thr,
    }
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def is_block_done(done_path: Path, sig: str, out_dir: Path, core_coords: list[tuple[int, int]]) -> bool:
    if not done_path.is_file():
        return False
    try:
        meta = json.loads(done_path.read_text(encoding="utf-8"))
        if meta.get("sig") != sig:
            return False
        for tx, ty in core_coords:
            if not (out_dir / "18" / str(tx) / f"{ty}.tif").is_file():
                return False
        return True
    except Exception:
        return False


def read_block_canvas(block: dict, tile_map: dict[tuple[int, int], Path]):
    x0, y0 = block['x'] - 1, block['y'] - 1
    size = (CORE_TILES + 2) * 256
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    valid = np.zeros((size, size), dtype=bool)
    halo_set = set(block["halo_coords"])
    bad_tiles = []
    for dy in range(CORE_TILES + 2):
        for dx in range(CORE_TILES + 2):
            tx, ty = x0 + dx, y0 + dy
            if (tx, ty) not in halo_set:
                continue
            p = tile_map[(tx, ty)]
            try:
                with Image.open(p) as im:
                    if im.size != (256, 256):
                        bad_tiles.append((tx, ty, f"bad_size:{im.size}"))
                        continue
                    arr = np.asarray(im.convert("RGB"))
                canvas[dy * 256 : (dy + 1) * 256, dx * 256 : (dx + 1) * 256] = arr
                valid[dy * 256 : (dy + 1) * 256, dx * 256 : (dx + 1) * 256] = True
            except Exception as exc:
                bad_tiles.append((tx, ty, f"{type(exc).__name__}:{exc}"))
    margin = 256 - HALO_PIXELS
    return canvas[margin:-margin, margin:-margin], valid[margin:-margin, margin:-margin], bad_tiles


def write_tile_tif(path: Path, arr: np.ndarray, tx: int, ty: int, year: int):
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
        transform=tile_transform(tx, ty),
        nodata=255,
        compress="deflate",
        predictor=2,
    ) as ds:
        ds.write(arr, 1)
        ds.update_tags(year=str(year), model_sha256=EXPECTED_SHA256[:16], ridge_thr="0.4", road_thr="0.5")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, choices=[2022, 2025], required=True)
    ap.add_argument("--layer", type=str, default=None, help="Override tile subdir (default jl1_<year>)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Override output dir (default bund_labels/<year>)")
    ap.add_argument("--pilot-geojson", type=Path, default=None, help="Optional pilot_windows.geojson filter")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--ridge-thr", type=float, default=0.4)
    ap.add_argument("--road-thr", type=float, default=0.5)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    layer = args.layer or f"jl1_{args.year}"
    tile_zoom_dir = ROOT / "tiles" / layer / "18"
    out_dir = args.out_dir or (ROOT / "bund_labels" / str(args.year))
    blocks_dir = out_dir / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)

    t_scan = time.perf_counter()
    tile_map = scan_tiles(tile_zoom_dir)
    filter_coords = load_pilot_tile_filter(args.pilot_geojson) if args.pilot_geojson else None
    all_blocks = build_blocks(tile_map, filter_coords=filter_coords)
    shard_blocks = all_blocks[args.shard :: args.shards]

    todo = []
    skipped = 0
    for blk in shard_blocks:
        sig = block_signature(blk, args.ridge_thr, args.road_thr)
        done_path = blocks_dir / f"{blk['id']}.done.json"
        if is_block_done(done_path, sig, out_dir, blk["core_coords"]):
            skipped += 1
        else:
            todo.append((blk, sig, done_path))

    todo_tiles = sum(len(b["core_coords"]) for b, _, _ in todo)
    total_shard_tiles = sum(len(b["core_coords"]) for b in shard_blocks)
    print(
        f"[year={args.year} shard={args.shard}/{args.shards}] scanned={len(tile_map)} tiles ({time.perf_counter()-t_scan:.1f}s) | "
        f"shard_blocks={len(shard_blocks)} ({total_shard_tiles} tiles) | skipped={skipped} | todo={len(todo)} blocks ({todo_tiles} tiles)",
        flush=True,
    )
    if args.dry_run or not todo:
        return

    model = load_ridge_new_model(device="cuda", verify_sha=True)
    crop = np.s_[HALO_PIXELS : HALO_PIXELS + CORE_PIXELS, HALO_PIXELS : HALO_PIXELS + CORE_PIXELS]
    started = time.perf_counter()
    done_tiles = 0
    bad_records = []

    for idx, (blk, sig, done_path) in enumerate(todo, 1):
        rgb, valid, bad_tiles = read_block_canvas(blk, tile_map)
        if bad_tiles:
            bad_records.extend(bad_tiles)
        valid_core = valid[crop]
        if int(valid_core.sum()) == 0:
            continue

        prob = infer_ridge_probabilities(rgb, model, device="cuda", batch=args.batch)
        p_core = prob[:, HALO_PIXELS : HALO_PIXELS + CORE_PIXELS, HALO_PIXELS : HALO_PIXELS + CORE_PIXELS]
        labels_core = probs_to_labels(p_core, valid_core, ridge_thr=args.ridge_thr, road_thr=args.road_thr)

        bx0, by0 = blk['x'], blk['y']
        written_tiles = []
        for tx, ty in blk["core_coords"]:
            ox = (tx - bx0) * 256
            oy = (ty - by0) * 256
            sub_v = valid_core[oy : oy + 256, ox : ox + 256]
            if int(sub_v.sum()) == 0:
                continue
            sub_lbl = labels_core[oy : oy + 256, ox : ox + 256]
            write_tile_tif(out_dir / "18" / str(tx) / f"{ty}.tif", sub_lbl, tx, ty, args.year)
            written_tiles.append([tx, ty])
            done_tiles += 1

        meta = {
            "id": blk['id'],
            "year": args.year,
            "sig": sig,
            "core_n": len(written_tiles),
            "halo_n": len(blk["halo_coords"]),
            "bad_tiles": bad_tiles,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        atomic_write_text(done_path, json.dumps(meta))

        if idx % 10 == 0 or idx == len(todo):
            elapsed = time.perf_counter() - started
            rate = done_tiles / max(1e-6, elapsed)
            eta = (todo_tiles - done_tiles) / max(1e-6, rate)
            prog = {
                "year": args.year,
                "shard": args.shard,
                "shards": args.shards,
                "done_blocks": idx,
                "total_todo_blocks": len(todo),
                "done_tiles": done_tiles,
                "total_todo_tiles": todo_tiles,
                "tiles_per_sec": round(rate, 2),
                "elapsed_sec": round(elapsed, 1),
                "eta_sec": round(eta, 1),
                "bad_tiles_count": len(bad_records),
            }
            atomic_write_text(out_dir / f"progress_shard_{args.shard}.json", json.dumps(prog, indent=2))
            print(json.dumps(prog), flush=True)


if __name__ == "__main__":
    main()
