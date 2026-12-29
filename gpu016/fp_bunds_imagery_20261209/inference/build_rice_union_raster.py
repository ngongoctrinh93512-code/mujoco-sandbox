#!/usr/bin/env python3
"""Build unified 10m binary rice/cropland union GeoTIFF across Fujian & Jiangxi.

Combines EA-MSRice (2020-2024), Single-Season Rice 10m (2020-2023),
CCD 30m Cropland (2020-2024), into one fast tiled GeoTIFF:
  rice_maps/rice_cropland_union_10m_fjjx.tif (uint8: 1=rice/cropland, 0=other)
"""
from concurrent.futures import ProcessPoolExecutor
import math
import os
from pathlib import Path
import time

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window

ROOT = Path("/data/fp_bunds_imagery_20261209")
OUT_TIF = ROOT / "rice_maps" / "rice_cropland_union_10m_fjjx.tif"
LON0, LAT0, LON1, LAT1 = 113.50, 23.50, 120.80, 30.60
PX_DEG = 8.983152841195215e-05
BLOCK = 2048

SOURCES = (
    [p for p in sorted((ROOT / "rice_maps/ea_msrice_10m").glob("[0-9]*.tif")) if not p.name.startswith(".")]
    + [p for p in sorted((ROOT / "rice_maps/single_rice_10m").glob("*.tif")) if not p.name.startswith(".")]
    + [p for p in sorted((ROOT / "rice_maps/ccd_30m").glob("*.tif")) if not p.name.startswith(".")]
)

_G = {}


def init_worker():
    _G["dss"] = []
    for p in SOURCES:
        ds = rasterio.open(p)
        b = ds.bounds
        _G["dss"].append((ds, (b.left, b.bottom, b.right, b.top)))


def process_block(args):
    c0, r0, bw, bh = args
    tf_blk = Affine(PX_DEG, 0.0, LON0 + c0 * PX_DEG, 0.0, -PX_DEG, LAT1 - r0 * PX_DEG)
    lo0 = LON0 + c0 * PX_DEG
    lo1 = LON0 + (c0 + bw) * PX_DEG
    la1 = LAT1 - r0 * PX_DEG
    la0 = LAT1 - (r0 + bh) * PX_DEG

    mask = np.zeros((bh, bw), dtype=bool)
    tmp = np.zeros((bh, bw), dtype=np.int32)
    for ds, (bl, bb, br, bt) in _G["dss"]:
        if br < lo0 or bl > lo1 or bt < la0 or bb > la1:
            continue
        tmp.fill(0)
        reproject(
            source=rasterio.band(ds, 1),
            destination=tmp,
            dst_transform=tf_blk,
            dst_crs="EPSG:4326",
            resampling=Resampling.nearest,
        )
        mask |= (tmp > 0) & (tmp < 100)
    if not mask.any():
        return c0, r0, bw, bh, None
    return c0, r0, bw, bh, mask.astype(np.uint8)


def main():
    t0 = time.perf_counter()
    width = math.ceil((LON1 - LON0) / PX_DEG)
    height = math.ceil((LAT1 - LAT0) / PX_DEG)
    tf = Affine(PX_DEG, 0.0, LON0, 0.0, -PX_DEG, LAT1)
    blocks = []
    for r0 in range(0, height, BLOCK):
        bh = min(BLOCK, height - r0)
        for c0 in range(0, width, BLOCK):
            bw = min(BLOCK, width - c0)
            blocks.append((c0, r0, bw, bh))

    print(f"Building {OUT_TIF.name}: {width}x{height} across {len(SOURCES)} sources, {len(blocks)} blocks...", flush=True)
    tmp_tif = OUT_TIF.with_name(f".{OUT_TIF.name}.tmp.{os.getpid()}.tif")
    non_empty = 0
    ones_px = 0
    with rasterio.open(
        tmp_tif,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=tf,
        tiled=True,
        blockxsize=512,
        blockysize=512,
        compress="deflate",
        nodata=0,
        SPARSE_OK="TRUE",
    ) as dst:
        with ProcessPoolExecutor(max_workers=24, initializer=init_worker) as ex:
            for i, (c0, r0, bw, bh, arr) in enumerate(ex.map(process_block, blocks, chunksize=4), 1):
                if arr is not None:
                    dst.write(arr, 1, window=Window(c0, r0, bw, bh))
                    non_empty += 1
                    ones_px += int(arr.sum())
                if i % 200 == 0 or i == len(blocks):
                    print(f"  block {i}/{len(blocks)} non_empty={non_empty} ({time.perf_counter()-t0:.1f}s)", flush=True)
    os.replace(tmp_tif, OUT_TIF)
    sz_mb = OUT_TIF.stat().st_size / (1024 * 1024)
    print(f"DONE {OUT_TIF} ({sz_mb:.1f} MB, non_empty_blocks={non_empty}, positive_px={ones_px:,}) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
