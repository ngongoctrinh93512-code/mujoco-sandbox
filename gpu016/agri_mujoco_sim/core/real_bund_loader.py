"""Ingest Real 16-Server Pixel-Level Bund Rasters (z18 ~0.5m) & Real Parcel Polygons into MuJoCo.

Sources on gpu016 (strictly read-only):
  - /data/fp_bunds_imagery_20261209/bund_labels/2025/18/{x}/{y}.tif       (0=crop, 1=bund, 2=road)
  - /data/fp_bunds_imagery_20261209/bund_labels_z17/2025/18/{x}/{y}.tif   (0=crop, 1=bund, 2=road)
  - /data/fp_nongjing_side_20261209/raw/浦城_农户地块轨迹_学生包_20261208/02_地块/分析地块库_南平_library.parquet
  - Pilot-level GeoJSON parcel polygons: /data/dji_incremental_20261024/outputs/<pilot>/地块/<pilot>/新版原始文件/P*/geometry.geojson

Builds a real-world FieldScene + exact pixel-aligned DepositionGrid2D where every landed fertilizer
granule or spray droplet is evaluated against real 0.5m satellite-segmented field bunds, roads,
and real farm parcel boundaries!
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
import shapely
from shapely.geometry import Polygon, box

from .field_scenes import FieldScene
from fertilizer.deposition_grid import DepositionGrid2D

BUND_DIRS = [
    Path('/data/fp_bunds_imagery_20261209/bund_labels/2025/18'),
    Path('/data/fp_bunds_imagery_20261209/bund_labels_z17/2025/18'),
    Path('/data/fp_bunds_imagery_20261209/bund_labels/2022/18'),
    Path('/data/fp_bunds_imagery_20261209/bund_labels_z17/2022/18'),
]

WGS84_A = 6378137.0
WGS84_E2 = 0.00669437999014
ORIGIN_SHIFT = math.pi * WGS84_A


def latlon_to_tile18(lat: float, lon: float) -> Tuple[int, int]:
    lat_r = math.radians(lat)
    n = 1 << 18
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    return x, y


def latlon_to_epsg3857(lat: np.ndarray, lon: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mx = lon * ORIGIN_SHIFT / 180.0
    my = np.log(np.tan((90.0 + lat) * math.pi / 360.0)) * WGS84_A
    return mx, my


def wgs84_m_per_deg(lat_deg: float) -> Tuple[float, float]:
    rad = math.radians(lat_deg)
    s, c = math.sin(rad), math.cos(rad)
    w = math.sqrt(1.0 - WGS84_E2 * s * s)
    n_rad = WGS84_A / w
    m_rad = WGS84_A * (1.0 - WGS84_E2) / (w * w * w)
    d2r = math.pi / 180.0
    return (n_rad * c * d2r, m_rad * d2r)


def find_bund_tile(tx: int, ty: int) -> Optional[Path]:
    for root in BUND_DIRS:
        p = root / str(tx) / f'{ty}.tif'
        if p.exists():
            return p
    return None


def sample_real_bund_grid_enu(
    lat0: float,
    lon0: float,
    bounds_enu: Tuple[float, float, float, float],
    cell_size_m: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Sample real 16-server z18 bund/road raster onto a local ENU grid (ny, nx).

    Returns:
        label_grid (ny, nx) uint8: 0=crop/interior, 1=real bund (田埂), 2=real road (道路), 255=no_tile
        meta dict with tile_coverage_frac, bund_frac_in_valid, road_frac_in_valid, n_tiles_used
    """
    xmin, xmax, ymin, ymax = map(float, bounds_enu)
    nx = max(4, int(math.ceil((xmax - xmin) / cell_size_m)))
    ny = max(4, int(math.ceil((ymax - ymin) / cell_size_m)))
    label_grid = np.full((ny, nx), 255, dtype=np.uint8)

    m_lon, m_lat = wgs84_m_per_deg(lat0)
    xs = xmin + (np.arange(nx) + 0.5) * cell_size_m
    ys = ymin + (np.arange(ny) + 0.5) * cell_size_m
    xx, yy = np.meshgrid(xs, ys)
    lons = lon0 + xx / m_lon
    lats = lat0 + yy / m_lat

    lat_min, lat_max = float(lats.min()), float(lats.max())
    lon_min, lon_max = float(lons.min()), float(lons.max())
    tx_min, ty_min = latlon_to_tile18(lat_max, lon_min)
    tx_max, ty_max = latlon_to_tile18(lat_min, lon_max)

    mx, my = latlon_to_epsg3857(lats, lons)
    n_tiles = 0
    for tx in range(tx_min, tx_max + 1):
        for ty in range(ty_min, ty_max + 1):
            tp = find_bund_tile(tx, ty)
            if tp is None:
                continue
            with rasterio.open(tp) as src:
                arr = src.read(1)
                b = src.bounds
                in_t = (mx >= b.left) & (mx < b.right) & (my >= b.bottom) & (my < b.top)
                if not np.any(in_t):
                    continue
                n_tiles += 1
                h_px, w_px = arr.shape
                cols = np.clip(((mx[in_t] - b.left) / (b.right - b.left) * w_px).astype(np.int32), 0, w_px - 1)
                rows = np.clip(((b.top - my[in_t]) / (b.top - b.bottom) * h_px).astype(np.int32), 0, h_px - 1)
                label_grid[in_t] = arr[rows, cols]

    valid = label_grid != 255
    valid_frac = float(valid.mean())
    bund_frac = float((label_grid[valid] == 1).mean()) if np.any(valid) else 0.0
    road_frac = float((label_grid[valid] == 2).mean()) if np.any(valid) else 0.0
    return label_grid, {
        'n_tiles_used': n_tiles,
        'tile_coverage_frac': round(valid_frac, 4),
        'real_bund_frac': round(bund_frac, 4),
        'real_road_frac': round(road_frac, 4),
    }


def apply_real_bund_raster_to_grid(
    grid: DepositionGrid2D,
    lat0: float,
    lon0: float,
    parcel_poly_enu: Optional[Any] = None,
) -> Dict[str, Any]:
    """Overwrite a DepositionGrid2D's crop_mask / bund_mask / outside_mask using real 16-server bund rasters
    and (when available) the exact real parcel polygon in local ENU meters!
    """
    lbl, meta = sample_real_bund_grid_enu(
        lat0=lat0,
        lon0=lon0,
        bounds_enu=(grid.xmin, grid.xmax, grid.ymin, grid.ymax),
        cell_size_m=grid.dx,
    )
    if meta['n_tiles_used'] == 0:
        meta['applied'] = False
        return meta

    # Define parcel interior mask: either exact matched parcel polygon OR existing convex-hull crop_mask
    if parcel_poly_enu is not None and not parcel_poly_enu.is_empty:
        xs = grid.xmin + (np.arange(grid.nx) + 0.5) * grid.dx
        ys = grid.ymin + (np.arange(grid.ny) + 0.5) * grid.dx
        xx, yy = np.meshgrid(xs, ys)
        pts = shapely.points(xx.ravel(), yy.ravel())
        in_parcel = shapely.contains(parcel_poly_enu, pts).reshape(grid.ny, grid.nx)
        meta['used_exact_parcel_polygon'] = True
    else:
        in_parcel = grid.crop_mask.copy()
        meta['used_exact_parcel_polygon'] = False

    # Inside parcel: pixels with label==1 (real bund) or label==2 (real road) are bund/non-crop!
    real_bund = (lbl == 1)
    real_road = (lbl == 2)
    # Also include 2m perimeter bunds outside parcel if raster labels them as bund
    grid.bund_mask = (in_parcel & (real_bund | real_road)) | ((~in_parcel) & real_bund)
    grid.crop_mask = in_parcel & (~real_bund) & (~real_road)
    grid.outside_mask = (~grid.crop_mask) & (~grid.bund_mask)

    parcel_valid = in_parcel & (lbl != 255)
    meta['parcel_bund_density_pct'] = round(100.0 * float((real_bund[parcel_valid]).mean()), 2) if np.any(parcel_valid) else 0.0
    meta['parcel_road_density_pct'] = round(100.0 * float((real_road[parcel_valid]).mean()), 2) if np.any(parcel_valid) else 0.0
    meta['parcel_crop_area_mu'] = round(float(grid.crop_mask.sum()) * (grid.dx ** 2) / 666.6667, 3)
    meta['parcel_bund_area_mu'] = round(float(grid.bund_mask.sum()) * (grid.dx ** 2) / 666.6667, 3)
    meta['applied'] = True
    return meta
