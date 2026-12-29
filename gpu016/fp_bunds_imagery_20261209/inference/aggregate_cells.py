#!/usr/bin/env python3
"""Aggregate per-tile bund labels (EPSG:3857 z18 grid) to unified EPSG:32650 200m and 100m grids.

Follows s4_tier1_paddy_buf100.py & s5_ridge.py strictly:
- Closing (8-neighbor, 5 iters) on separator (label in {1, 2}) -> connected field components
- Watershed r=3.0 m (EDT true meters, seed >= 20 m2, min paddy >= 200 m2)
- Farmland denominator = union(intersecting paddies).buffer(3.0 m) & cell & valid (excludes label=0 non-farmland)
- Supports both native z18 raw RGB and z17 raw RGB (2x Lanczos upsampled to z18 grid)
- Computes both whole-cell (exg_mean, grad_mean, lum_mean) and pure-farmland (farmland_exg_mean, farmland_grad_mean, farmland_lum_mean) QA features.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import time
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from PIL import Image
import rasterio
from rasterio.features import rasterize, shapes
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject
from scipy import ndimage
from shapely import STRtree
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box, shape
from shapely.ops import transform as shp_transform, unary_union
from shapely.validation import make_valid
from skimage.segmentation import watershed

warnings.filterwarnings("ignore")

ROOT = Path("/data/fp_bunds_imagery_20261209")
ORIGIN = 20037508.342789244
Z18_PIXEL = 2 * ORIGIN / (2**18 * 256)
TILE_EXTENT_MERC = 256 * Z18_PIXEL

MU_M2 = 2000.0 / 3.0
MIN_PADDY_M2 = 200.0
MAX_PADDY_M2 = 35000.0  # 52.5 mu; excludes unenclosed forest/water/urban mega-blobs
MAX_PADDY_DMAX_M = 45.0  # max interior distance to nearest ridge (90m width)
MIN_SEED_M2 = 20.0
CLOSE_ITERATIONS = 5
R_WATERSHED_M = 3.0
PADDY_BUF_M = 3.0
BUF_MARGIN_M = 100.0
CONTEXT_M = 30.0
MACRO_SIZE_M = 1000

MERC_TO_UTM = Transformer.from_crs("EPSG:3857", "EPSG:32650", always_xy=True)
UTM_TO_MERC = Transformer.from_crs("EPSG:32650", "EPSG:3857", always_xy=True)

_WORKER_TILES = {}
_WORKER_RAW_TILES = {}
_WORKER_FILTER_200 = None
_WORKER_FILTER_100 = None
_WORKER_YEAR = None
_WORKER_RAW_ZOOM = 18
_WORKER_RICE_DS = None
_WORKER_RICE_BOUNDS = None
_WORKER_RICE_THR = 0.35
_WORKER_RICE_CLIP = True
_WORKER_RICE_DIL_ITERS = 10
_WORKER_MERC_TO_WGS = None
DEFAULT_RICE_UNION_TIF = ROOT / "rice_maps" / "rice_cropland_union_10m_fjjx.tif"


def safe_geom(g):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = make_valid(g)
    if isinstance(g, GeometryCollection):
        polys = [p for p in g.geoms if isinstance(p, (Polygon, MultiPolygon)) and not p.is_empty]
        if not polys:
            return None
        g = unary_union(polys)
    return g


def metric_at(mx: float, my: float, pdx: float, pdy: float):
    xa = np.asarray(MERC_TO_UTM.transform(mx + pdx / 2, my)) - np.asarray(MERC_TO_UTM.transform(mx - pdx / 2, my))
    ya = np.asarray(MERC_TO_UTM.transform(mx, my + pdy / 2)) - np.asarray(MERC_TO_UTM.transform(mx, my - pdy / 2))
    return float(np.linalg.norm(xa)), float(np.linalg.norm(ya)), float(abs(np.linalg.det(np.column_stack([xa, ya]))))


def utm_bounds_to_merc_bounds(minx, miny, maxx, maxy):
    xs = [minx, maxx, maxx, minx]
    ys = [miny, miny, maxy, maxy]
    mxs, mys = UTM_TO_MERC.transform(xs, ys)
    return min(mxs), min(mys), max(mxs), max(mys)


def tile_bounds_merc(tx: int, ty: int):
    x0 = -ORIGIN + tx * TILE_EXTENT_MERC
    x1 = x0 + TILE_EXTENT_MERC
    y1 = ORIGIN - ty * TILE_EXTENT_MERC
    y0 = y1 - TILE_EXTENT_MERC
    return x0, y0, x1, y1


def count_partition(comp, dx, dy, pixel_area, r_cut, D=None):
    if D is None:
        D = ndimage.distance_transform_edt(comp, sampling=(dy, dx))
    if D.max() <= r_cut:
        return None, None
    seeds, n0 = ndimage.label(D > r_cut)
    if n0 <= 1:
        return None, None
    counts = np.bincount(seeds.ravel())
    keep = {i for i in range(1, n0 + 1) if counts[i] * pixel_area >= MIN_SEED_M2}
    if len(keep) <= 1:
        return None, None
    dropped = np.isin(seeds, list(set(range(1, n0 + 1)) - keep))
    markers = np.where(np.isin(seeds, list(keep)), seeds, 0)
    w = watershed(-D, markers=markers, mask=comp & ~dropped)
    w_counts = np.bincount(w.ravel())
    flags = {i: (w_counts[i] * pixel_area >= MIN_PADDY_M2) for i in keep}
    return w, flags


def scan_label_tiles(labels_dir: Path) -> dict[tuple[int, int], Path]:
    tiles = {}
    if not labels_dir.is_dir():
        return tiles
    with os.scandir(labels_dir) as xe:
        for xd in xe:
            if not xd.is_dir():
                continue
            try:
                tx = int(xd.name)
            except ValueError:
                continue
            with os.scandir(xd.path) as ye:
                for yf in ye:
                    if not yf.is_file() or not yf.name.endswith(".tif") or yf.name.startswith("."):
                        continue
                    try:
                        ty = int(yf.name[:-4])
                    except ValueError:
                        continue
                    tiles[(tx, ty)] = Path(yf.path)
    return tiles


VALID_RAW_EXTS = {".tile", ".webp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def scan_raw_tiles(raw_zoom_dir: Path) -> dict[tuple[int, int], Path]:
    tiles = {}
    if not raw_zoom_dir.is_dir():
        return tiles
    with os.scandir(raw_zoom_dir) as xe:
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
                    rp = Path(yf.path)
                    if rp.suffix.lower() not in VALID_RAW_EXTS:
                        continue
                    try:
                        ty = int(rp.stem)
                    except ValueError:
                        continue
                    tiles[(tx, ty)] = rp
    return tiles


def init_worker(
    tile_map,
    raw_map,
    filter_200,
    filter_100,
    year,
    raw_zoom=18,
    rice_union_tif=None,
    rice_guard_thr=0.35,
    rice_clip=True,
):
    global _WORKER_TILES, _WORKER_RAW_TILES, _WORKER_FILTER_200, _WORKER_FILTER_100, _WORKER_YEAR, _WORKER_RAW_ZOOM
    global _WORKER_RICE_DS, _WORKER_RICE_BOUNDS, _WORKER_RICE_THR, _WORKER_RICE_CLIP, _WORKER_MERC_TO_WGS
    _WORKER_TILES = tile_map
    _WORKER_RAW_TILES = raw_map
    _WORKER_FILTER_200 = filter_200
    _WORKER_FILTER_100 = filter_100
    _WORKER_YEAR = year
    _WORKER_RAW_ZOOM = raw_zoom
    _WORKER_RICE_THR = float(rice_guard_thr)
    _WORKER_RICE_CLIP = bool(rice_clip)
    _WORKER_MERC_TO_WGS = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    if _WORKER_RICE_DS is not None:
        try:
            _WORKER_RICE_DS.close()
        except Exception:
            pass
    _WORKER_RICE_DS = None
    _WORKER_RICE_BOUNDS = None
    if rice_union_tif is not None and Path(rice_union_tif).is_file():
        ds = rasterio.open(rice_union_tif)
        b = ds.bounds
        _WORKER_RICE_DS = ds
        _WORKER_RICE_BOUNDS = (b.left, b.bottom, b.right, b.top)


def read_raw_rgb_window(x0_px: int, y0_px: int, width: int, height: int):
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    has_rgb = np.zeros((height, width), dtype=bool)
    if not _WORKER_RAW_TILES:
        return rgb, has_rgb

    if _WORKER_RAW_ZOOM == 17:
        x17_0 = math.floor(x0_px / 2) - 2
        x17_1 = math.ceil((x0_px + width) / 2) + 2
        y17_0 = math.floor(y0_px / 2) - 2
        y17_1 = math.ceil((y0_px + height) / 2) + 2
        w17 = x17_1 - x17_0
        h17 = y17_1 - y17_0
        rgb17 = np.zeros((h17, w17, 3), dtype=np.uint8)
        has17 = np.zeros((h17, w17), dtype=bool)

        tx_min = math.floor(x17_0 / 256)
        tx_max = math.floor((x17_1 - 1) / 256)
        ty_min = math.floor(y17_0 / 256)
        ty_max = math.floor((y17_1 - 1) / 256)
        any_hit = False
        for tx in range(tx_min, tx_max + 1):
            for ty in range(ty_min, ty_max + 1):
                rp = _WORKER_RAW_TILES.get((tx, ty))
                if rp is None:
                    continue
                gx0 = tx * 256
                gy0 = ty * 256
                ox0 = max(x17_0, gx0)
                oy0 = max(y17_0, gy0)
                ox1 = min(x17_1, gx0 + 256)
                oy1 = min(y17_1, gy0 + 256)
                if ox1 <= ox0 or oy1 <= oy0:
                    continue
                try:
                    with Image.open(rp) as im:
                        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                except Exception:
                    continue
                rgb17[oy0 - y17_0 : oy1 - y17_0, ox0 - x17_0 : ox1 - x17_0] = arr[
                    oy0 - gy0 : oy1 - gy0, ox0 - gx0 : ox1 - gx0
                ]
                has17[oy0 - y17_0 : oy1 - y17_0, ox0 - x17_0 : ox1 - x17_0] = True
                any_hit = True
        if not any_hit:
            return rgb, has_rgb
        rgb18_full = np.asarray(
            Image.fromarray(rgb17).resize((2 * w17, 2 * h17), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
        has18_full = np.repeat(np.repeat(has17, 2, axis=0), 2, axis=1)
        sx0 = x0_px - 2 * x17_0
        sy0 = y0_px - 2 * y17_0
        return (
            rgb18_full[sy0 : sy0 + height, sx0 : sx0 + width].copy(),
            has18_full[sy0 : sy0 + height, sx0 : sx0 + width].copy(),
        )

    tx_min = math.floor(x0_px / 256)
    tx_max = math.floor((x0_px + width - 1) / 256)
    ty_min = math.floor(y0_px / 256)
    ty_max = math.floor((y0_px + height - 1) / 256)
    for tx in range(tx_min, tx_max + 1):
        for ty in range(ty_min, ty_max + 1):
            rp = _WORKER_RAW_TILES.get((tx, ty))
            if rp is None:
                continue
            gx0 = tx * 256
            gy0 = ty * 256
            ox0 = max(x0_px, gx0)
            oy0 = max(y0_px, gy0)
            ox1 = min(x0_px + width, gx0 + 256)
            oy1 = min(y0_px + height, gy0 + 256)
            if ox1 <= ox0 or oy1 <= oy0:
                continue
            try:
                with Image.open(rp) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            except Exception:
                continue
            rgb[oy0 - y0_px : oy1 - y0_px, ox0 - x0_px : ox1 - x0_px] = arr[
                oy0 - gy0 : oy1 - gy0, ox0 - gx0 : ox1 - gx0
            ]
            has_rgb[oy0 - y0_px : oy1 - y0_px, ox0 - x0_px : ox1 - x0_px] = True
    return rgb, has_rgb


def read_tile_grid_window(x0_px: int, y0_px: int, width: int, height: int):
    labels = np.full((height, width), 255, dtype=np.uint8)
    tx_min = math.floor(x0_px / 256)
    tx_max = math.floor((x0_px + width - 1) / 256)
    ty_min = math.floor(y0_px / 256)
    ty_max = math.floor((y0_px + height - 1) / 256)
    for tx in range(tx_min, tx_max + 1):
        for ty in range(ty_min, ty_max + 1):
            p = _WORKER_TILES.get((tx, ty))
            if p is None:
                continue
            gx0 = tx * 256
            gy0 = ty * 256
            ox0 = max(x0_px, gx0)
            oy0 = max(y0_px, gy0)
            ox1 = min(x0_px + width, gx0 + 256)
            oy1 = min(y0_px + height, gy0 + 256)
            if ox1 <= ox0 or oy1 <= oy0:
                continue
            with rasterio.open(p) as ds:
                arr = ds.read(1)
            labels[oy0 - y0_px : oy1 - y0_px, ox0 - x0_px : ox1 - x0_px] = arr[
                oy0 - gy0 : oy1 - gy0, ox0 - gx0 : ox1 - gx0
            ]
    return labels


def compute_cell_metrics(
    gx: int,
    gy: int,
    cell_size: int,
    tf_in: Affine,
    vl: np.ndarray,
    ll: np.ndarray,
    exg_in: np.ndarray | None,
    grad_in: np.ndarray | None,
    lum_in: np.ndarray | None,
    has_rgb_in: np.ndarray | None,
    dx: float,
    dy: float,
    pixel_area: float,
    paddy_geoms: list,
    paddy_buf3_geoms: list,
    paddy_tree: STRtree | None,
):
    cx0 = gx * cell_size
    cy0 = gy * cell_size
    cell_utm = box(cx0, cy0, cx0 + cell_size, cy0 + cell_size)
    cell_merc = shp_transform(UTM_TO_MERC.transform, cell_utm)
    cm_minx, cm_miny, cm_maxx, cm_maxy = cell_merc.bounds

    fw = rasterio.windows.from_bounds(cm_minx, cm_miny, cm_maxx, cm_maxy, transform=tf_in)
    c0 = max(0, math.floor(fw.col_off))
    r0 = max(0, math.floor(fw.row_off))
    c1 = min(vl.shape[1], math.ceil(fw.col_off + fw.width))
    r1 = min(vl.shape[0], math.ceil(fw.row_off + fw.height))
    if c1 <= c0 or r1 <= r0:
        return None

    sub_tf = tf_in * Affine.translation(c0, r0)
    sub_shape = (r1 - r0, c1 - c0)
    vl_sub = vl[r0:r1, c0:c1]
    ll_sub = ll[r0:r1, c0:c1]

    u_mask = rasterize(
        [(cell_merc, 1)],
        out_shape=sub_shape,
        transform=sub_tf,
        dtype="uint8",
        fill=0,
    ).astype(bool)

    total_px = int(u_mask.sum())
    u_valid = u_mask & vl_sub
    valid_px = int(u_valid.sum())
    if valid_px == 0:
        return None

    tx0 = math.floor((cm_minx + ORIGIN) / TILE_EXTENT_MERC)
    tx1 = math.floor((cm_maxx + ORIGIN) / TILE_EXTENT_MERC)
    ty0 = math.floor((ORIGIN - cm_maxy) / TILE_EXTENT_MERC)
    ty1 = math.floor((ORIGIN - cm_miny) / TILE_EXTENT_MERC)
    source_tiles_n = sum(
        1 for tx in range(tx0, tx1 + 1) for ty in range(ty0, ty1 + 1) if (tx, ty) in _WORKER_TILES
    )

    allvalid_ridge_px = int((u_valid & (ll_sub == 1)).sum())
    allvalid_road_px = int((u_valid & (ll_sub == 2)).sum())
    valid_frac = float(valid_px / total_px) if total_px > 0 else 0.0
    lam_ridge_allvalid = float(allvalid_ridge_px / valid_px)

    paddies_buf3_inter = []
    n_paddies = 0
    paddy_area_m2 = 0.0
    if paddy_tree is not None and paddy_geoms:
        cand_idxs = paddy_tree.query(cell_utm)
        for idx in cand_idxs:
            i = int(idx)
            pg = paddy_geoms[i]
            if not pg.intersects(cell_utm):
                continue
            inter = pg.intersection(cell_utm)
            if inter.is_empty or inter.area <= 0:
                continue
            paddies_buf3_inter.append(paddy_buf3_geoms[i])
            paddy_area_m2 += float(inter.area)
            if cell_utm.contains(pg.centroid):
                n_paddies += 1

    farmland_valid_px = 0
    farmland_ridge_px = 0
    farmland_road_px = 0
    farmland_exg_mean = np.nan
    farmland_grad_mean = np.nan
    farmland_lum_mean = np.nan

    if paddies_buf3_inter:
        paddy_3m_utm = safe_geom(unary_union(paddies_buf3_inter).intersection(cell_utm))
        if paddy_3m_utm is not None and not paddy_3m_utm.is_empty:
            paddy_3m_merc = shp_transform(UTM_TO_MERC.transform, paddy_3m_utm)
            p3m_mask = rasterize(
                [(paddy_3m_merc, 1)],
                out_shape=sub_shape,
                transform=sub_tf,
                dtype="uint8",
                fill=0,
            ).astype(bool)
            p3m_valid = p3m_mask & u_valid
            farmland_valid_px = int(p3m_valid.sum())
            if farmland_valid_px > 0:
                farmland_ridge_px = int((p3m_valid & (ll_sub == 1)).sum())
                farmland_road_px = int((p3m_valid & (ll_sub == 2)).sum())
                if has_rgb_in is not None:
                    f_rgb_valid = p3m_valid & has_rgb_in[r0:r1, c0:c1]
                    if f_rgb_valid.any():
                        farmland_exg_mean = float(exg_in[r0:r1, c0:c1][f_rgb_valid].mean())
                        farmland_grad_mean = float(grad_in[r0:r1, c0:c1][f_rgb_valid].mean())
                        farmland_lum_mean = float(lum_in[r0:r1, c0:c1][f_rgb_valid].mean())

    farmland_area_mu = float((farmland_valid_px * pixel_area) / MU_M2)
    paddy_area_mu = float(paddy_area_m2 / MU_M2)
    farmland_share = float(farmland_valid_px / valid_px) if valid_px > 0 else np.nan
    lam_ridge_farmland = float(farmland_ridge_px / farmland_valid_px) if farmland_valid_px > 0 else np.nan
    lam_road_farmland = float(farmland_road_px / farmland_valid_px) if farmland_valid_px > 0 else np.nan
    paddy_density_mu = float(n_paddies / paddy_area_mu) if paddy_area_mu > 0 else np.nan
    paddy_density_farmland_mu = float(n_paddies / farmland_area_mu) if farmland_area_mu > 0 else np.nan

    exg_mean = np.nan
    grad_mean = np.nan
    lum_mean = np.nan
    if has_rgb_in is not None:
        rgb_valid = u_valid & has_rgb_in[r0:r1, c0:c1]
        if rgb_valid.any():
            exg_mean = float(exg_in[r0:r1, c0:c1][rgb_valid].mean())
            grad_mean = float(grad_in[r0:r1, c0:c1][rgb_valid].mean())
            lum_mean = float(lum_in[r0:r1, c0:c1][rgb_valid].mean())

    cell_id = int(gx) * 100000 + int(gy)
    id_col = "cell200_id" if cell_size == 200 else "cell100_id"
    return {
        id_col: cell_id,
        "year_img": int(_WORKER_YEAR),
        "valid_frac": round(valid_frac, 6),
        "farmland_area_mu": round(farmland_area_mu, 6),
        "farmland_share": round(farmland_share, 6) if not np.isnan(farmland_share) else np.nan,
        "lam_ridge_farmland": round(lam_ridge_farmland, 6) if not np.isnan(lam_ridge_farmland) else np.nan,
        "lam_road_farmland": round(lam_road_farmland, 6) if not np.isnan(lam_road_farmland) else np.nan,
        "lam_ridge_allvalid": round(lam_ridge_allvalid, 6),
        "n_paddies": int(n_paddies),
        "paddy_density_mu": round(paddy_density_mu, 6) if not np.isnan(paddy_density_mu) else np.nan,
        "source_tiles_n": int(source_tiles_n),
        "gx": int(gx),
        "gy": int(gy),
        "paddy_area_mu": round(paddy_area_mu, 6),
        "paddy_density_farmland_mu": round(paddy_density_farmland_mu, 6) if not np.isnan(paddy_density_farmland_mu) else np.nan,
        "valid_px": int(valid_px),
        "total_px": int(total_px),
        "farmland_valid_px": int(farmland_valid_px),
        "farmland_ridge_px": int(farmland_ridge_px),
        "farmland_road_px": int(farmland_road_px),
        "allvalid_ridge_px": int(allvalid_ridge_px),
        "allvalid_road_px": int(allvalid_road_px),
        "pixel_area_m2": round(pixel_area, 6),
        "exg_mean": round(exg_mean, 4) if not np.isnan(exg_mean) else np.nan,
        "grad_mean": round(grad_mean, 4) if not np.isnan(grad_mean) else np.nan,
        "lum_mean": round(lum_mean, 4) if not np.isnan(lum_mean) else np.nan,
        "farmland_exg_mean": round(farmland_exg_mean, 4) if not np.isnan(farmland_exg_mean) else np.nan,
        "farmland_grad_mean": round(farmland_grad_mean, 4) if not np.isnan(farmland_grad_mean) else np.nan,
        "farmland_lum_mean": round(farmland_lum_mean, 4) if not np.isnan(farmland_lum_mean) else np.nan,
    }


def process_macro_chunk(macro_key: tuple[int, int]):
    mx_km, my_km = macro_key
    X0 = mx_km * MACRO_SIZE_M
    Y0 = my_km * MACRO_SIZE_M
    X1 = X0 + MACRO_SIZE_M
    Y1 = Y0 + MACRO_SIZE_M

    cells_200 = []
    for dx_i in range(5):
        for dy_i in range(5):
            gx, gy = mx_km * 5 + dx_i, my_km * 5 + dy_i
            cid = gx * 100000 + gy
            if _WORKER_FILTER_200 is None or cid in _WORKER_FILTER_200:
                cells_200.append((gx, gy))

    cells_100 = []
    for dx_i in range(10):
        for dy_i in range(10):
            gx, gy = mx_km * 10 + dx_i, my_km * 10 + dy_i
            cid = gx * 100000 + gy
            if _WORKER_FILTER_100 is None or cid in _WORKER_FILTER_100:
                cells_100.append((gx, gy))

    if not cells_200 and not cells_100:
        return [], []

    merc_bounds = utm_bounds_to_merc_bounds(
        X0 - BUF_MARGIN_M, Y0 - BUF_MARGIN_M, X1 + BUF_MARGIN_M, Y1 + BUF_MARGIN_M
    )
    center_mx = 0.5 * (merc_bounds[0] + merc_bounds[2])
    center_my = 0.5 * (merc_bounds[1] + merc_bounds[3])
    dx, dy, pixel_area = metric_at(center_mx, center_my, Z18_PIXEL, Z18_PIXEL)

    x0 = math.floor((merc_bounds[0] + ORIGIN) / Z18_PIXEL)
    x1 = math.ceil((merc_bounds[2] + ORIGIN) / Z18_PIXEL)
    y0 = math.floor((ORIGIN - merc_bounds[3]) / Z18_PIXEL)
    y1 = math.ceil((ORIGIN - merc_bounds[1]) / Z18_PIXEL)

    px = math.ceil(CONTEXT_M / dx)
    py = math.ceil(CONTEXT_M / dy)
    w_x0 = x0 - px
    w_y0 = y0 - py
    w_w = (x1 - x0) + 2 * px
    w_h = (y1 - y0) + 2 * py

    labels = read_tile_grid_window(w_x0, w_y0, w_w, w_h)
    valid = np.isin(labels, [0, 1, 2])
    inner = (slice(py, py + (y1 - y0)), slice(px, px + (x1 - x0)))
    vl = valid[inner]
    if not vl.any():
        return [], []
    ll = labels[inner]

    exg_in = grad_in = lum_in = has_rgb_in = None
    if _WORKER_RAW_TILES:
        rgb_w, has_rgb_w = read_raw_rgb_window(x0 - 1, y0 - 1, (x1 - x0) + 2, (y1 - y0) + 2)
        if has_rgb_w[1:-1, 1:-1].any():
            rf = rgb_w.astype(np.float32)
            r_c, g_c, b_c = rf[:, :, 0], rf[:, :, 1], rf[:, :, 2]
            lum_w = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
            exg_w = 2.0 * g_c - r_c - b_c
            gx_abs = np.abs(lum_w[1:-1, 2:] - lum_w[1:-1, :-2]) * 0.5
            gy_abs = np.abs(lum_w[2:, 1:-1] - lum_w[:-2, 1:-1]) * 0.5
            grad_in = 0.5 * (gx_abs + gy_abs)
            exg_in = exg_w[1:-1, 1:-1]
            lum_in = lum_w[1:-1, 1:-1]
            has_rgb_in = has_rgb_w[1:-1, 1:-1]

    tf_in = Affine(
        Z18_PIXEL,
        0.0,
        -ORIGIN + x0 * Z18_PIXEL,
        0.0,
        -Z18_PIXEL,
        ORIGIN - y0 * Z18_PIXEL,
    )

    sep = valid & np.isin(labels, [1, 2])
    closed = (
        ndimage.binary_closing(
            sep,
            structure=ndimage.generate_binary_structure(2, 2),
            iterations=CLOSE_ITERATIONS,
        )
        & valid
    )
    field = valid & ~closed
    lab, _ = ndimage.label(field)
    wl = lab[inner]

    ids = np.unique(wl[wl > 0])
    paddy_geoms = []
    paddy_buf3_geoms = []
    if len(ids) > 0:
        counts = np.bincount(wl.ravel())
        good_ids = [int(cid) for cid in ids if counts[cid] * pixel_area >= MIN_PADDY_M2]
        if good_ids:
            Dshared = ndimage.distance_transform_edt(wl > 0, sampling=(dy, dx))
            slices = ndimage.find_objects(wl)
            paddy_labs = np.zeros_like(wl, dtype=np.int32)
            offset = 0
            mega_cands = []
            for cid in good_ids:
                reg = slices[cid - 1]
                if reg is None:
                    continue
                comp = wl[reg] == cid
                D = np.where(comp, Dshared[reg], 0.0)
                wlab, flags = count_partition(comp, dx, dy, pixel_area, R_WATERSHED_M, D)
                if wlab is None:
                    area_m2 = comp.sum() * pixel_area
                    dmax_m = float(D.max())
                    if area_m2 <= MAX_PADDY_M2 and dmax_m <= MAX_PADDY_DMAX_M:
                        offset += 1
                        paddy_labs[reg][comp] = offset
                    else:
                        mega_cands.append((reg, comp, area_m2, dmax_m))
                else:
                    sub_ids = [v for v, ok in flags.items() if ok]
                    for sv in sub_ids:
                        smask = wlab == sv
                        area_m2 = smask.sum() * pixel_area
                        dmax_m = float(D[smask].max())
                        if area_m2 <= MAX_PADDY_M2 and dmax_m <= MAX_PADDY_DMAX_M:
                            offset += 1
                            paddy_labs[reg][smask] = offset
                        else:
                            mega_cands.append((reg, smask, area_m2, dmax_m))

            if mega_cands and _WORKER_RICE_DS is not None:
                m_x0 = -ORIGIN + x0 * Z18_PIXEL
                m_x1 = -ORIGIN + x1 * Z18_PIXEL
                m_y1 = ORIGIN - y0 * Z18_PIXEL
                m_y0 = ORIGIN - y1 * Z18_PIXEL
                lons, lats = _WORKER_MERC_TO_WGS.transform([m_x0, m_x1], [m_y0, m_y1])
                lo0, lo1 = min(lons), max(lons)
                la0, la1 = min(lats), max(lats)
                bl, bb, br, bt = _WORKER_RICE_BOUNDS
                if not (br < lo0 or bl > lo1 or bt < la0 or bb > la1):
                    dst_r = np.zeros(vl.shape, dtype=np.uint8)
                    reproject(
                        source=rasterio.band(_WORKER_RICE_DS, 1),
                        destination=dst_r,
                        dst_transform=tf_in,
                        dst_crs="EPSG:3857",
                        resampling=Resampling.nearest,
                    )
                    rice_in = dst_r > 0
                    rice_dil = None
                    for reg, smask, _, _ in mega_cands:
                        rf = float(rice_in[reg][smask].sum()) / max(1, int(smask.sum()))
                        if rf >= _WORKER_RICE_THR:
                            offset += 1
                            paddy_labs[reg][smask] = offset
                        elif _WORKER_RICE_CLIP and (rice_in[reg] & smask).any():
                            if rice_dil is None:
                                rice_dil = ndimage.binary_dilation(rice_in, iterations=_WORKER_RICE_DIL_ITERS)
                            clipped = smask & rice_dil[reg]
                            if clipped.sum() * pixel_area >= MIN_PADDY_M2:
                                offset += 1
                                paddy_labs[reg][clipped] = offset
                else:
                    for reg, smask, area_m2, dmax_m in mega_cands:
                        if area_m2 <= 500000.0 and dmax_m <= 75.0:
                            offset += 1
                            paddy_labs[reg][smask] = offset

            if (paddy_labs > 0).any():
                for g, _ in shapes(paddy_labs, mask=(paddy_labs > 0), transform=tf_in):
                    pg = safe_geom(shp_transform(MERC_TO_UTM.transform, shape(g)))
                    if pg is not None and pg.area >= MIN_PADDY_M2:
                        pb = safe_geom(pg.buffer(PADDY_BUF_M))
                        if pb is not None and not pb.is_empty:
                            paddy_geoms.append(pg)
                            paddy_buf3_geoms.append(pb)

    paddy_tree = STRtree(paddy_geoms) if paddy_geoms else None

    rows_200 = []
    for gx, gy in cells_200:
        r = compute_cell_metrics(gx, gy, 200, tf_in, vl, ll, exg_in, grad_in, lum_in, has_rgb_in, dx, dy, pixel_area, paddy_geoms, paddy_buf3_geoms, paddy_tree)
        if r is not None:
            rows_200.append(r)

    rows_100 = []
    for gx, gy in cells_100:
        r = compute_cell_metrics(gx, gy, 100, tf_in, vl, ll, exg_in, grad_in, lum_in, has_rgb_in, dx, dy, pixel_area, paddy_geoms, paddy_buf3_geoms, paddy_tree)
        if r is not None:
            rows_100.append(r)

    return rows_200, rows_100


def build_pilot_cell_filters(pilot_geojson: Path):
    gdf = gpd.read_file(pilot_geojson)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    gdf_utm = gdf.to_crs("EPSG:32650")
    union_utm = unary_union(gdf_utm.geometry)
    minx, miny, maxx, maxy = union_utm.bounds

    def cells_for_size(sz):
        gx0 = math.floor(minx / sz)
        gx1 = math.floor(maxx / sz)
        gy0 = math.floor(miny / sz)
        gy1 = math.floor(maxy / sz)
        ids = set()
        macros = set()
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                cb = box(gx * sz, gy * sz, (gx + 1) * sz, (gy + 1) * sz)
                if union_utm.intersects(cb):
                    ids.add(gx * 100000 + gy)
                    macros.add((math.floor(gx * sz / MACRO_SIZE_M), math.floor(gy * sz / MACRO_SIZE_M)))
        return ids, macros

    f200, m200 = cells_for_size(200)
    f100, m100 = cells_for_size(100)
    return f200, f100, sorted(m200 | m100)


def build_parquet_cell_filters(cell_ids_parquet: Path, tile_macros: set[tuple[int, int]]):
    df = pd.read_parquet(cell_ids_parquet)
    if "in_fj_jx" in df.columns:
        df = df[df["in_fj_jx"] == 1]
    cids = sorted(set(int(c) for c in df["cell200_id"].dropna().tolist()))
    f200 = set()
    f100 = set()
    macros = set()
    for cid in cids:
        # Handle Python floor division parity cleanly via round/mod or explicit gx200 if present
        gx = cid // 100000 if cid >= 0 else -((-cid + 99999) // 100000)
        gy = cid - gx * 100000
        if gx < 0:
            continue
        f200.add(cid)
        for ix in (0, 1):
            for iy in (0, 1):
                f100.add((2 * gx + ix) * 100000 + (2 * gy + iy))
        mk = (math.floor(gx * 200 / MACRO_SIZE_M), math.floor(gy * 200 / MACRO_SIZE_M))
        if mk in tile_macros:
            macros.add(mk)
    return f200, f100, sorted(macros)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, choices=[2022, 2025], required=True)
    ap.add_argument("--labels-dir", type=Path, default=None, help="Default bund_labels/<year>/18")
    ap.add_argument("--raw-dir", type=Path, default=None, help="Default tiles/jl1_<year>/18")
    ap.add_argument("--raw-zoom", type=int, choices=[17, 18], default=None, help="Auto-detected from raw-dir if omitted")
    ap.add_argument("--pilot-geojson", type=Path, default=None)
    ap.add_argument("--cell-ids-parquet", type=Path, default=None, help="Optional parquet with cell200_id filter")
    ap.add_argument("--no-100m", action="store_true", help="Skip 100m table output (fast mode)")
    ap.add_argument("--out-prefix", type=str, default="cell", help="Output prefix: cell or pilot_cell")
    ap.add_argument("--out-dir", type=Path, default=None, help="Default cell_metrics/")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-paddy-m2", type=float, default=35000.0)
    ap.add_argument("--max-paddy-dmax-m", type=float, default=45.0)
    ap.add_argument("--rice-union-tif", type=Path, default=DEFAULT_RICE_UNION_TIF)
    ap.add_argument("--no-rice-guard", action="store_true")
    ap.add_argument("--rice-guard-thr", type=float, default=0.35)
    ap.add_argument("--no-rice-clip", action="store_true")
    args = ap.parse_args()
    global MAX_PADDY_M2, MAX_PADDY_DMAX_M
    MAX_PADDY_M2 = float(args.max_paddy_m2)
    MAX_PADDY_DMAX_M = float(args.max_paddy_dmax_m)

    labels_dir = args.labels_dir or (ROOT / "bund_labels" / str(args.year) / "18")
    raw_dir = args.raw_dir or (ROOT / "tiles" / f"jl1_{args.year}" / "18")
    if args.raw_zoom is not None:
        raw_zoom = args.raw_zoom
    elif raw_dir.name == "17" or "_z17" in str(raw_dir):
        raw_zoom = 17
    else:
        raw_zoom = 18

    out_dir = args.out_dir or (ROOT / "cell_metrics")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    tile_map = scan_label_tiles(labels_dir)
    raw_map = scan_raw_tiles(raw_dir)
    print(
        f"[aggregate year={args.year} raw_zoom={raw_zoom}] scanned {len(tile_map)} label tiles and {len(raw_map)} raw RGB tiles in {time.perf_counter()-t0:.2f}s",
        flush=True,
    )
    if not tile_map:
        raise RuntimeError(f"No label tiles found under {labels_dir}")

    tile_macros = set()
    for tx, ty in tile_map:
        mx0, my0, mx1, my1 = tile_bounds_merc(tx, ty)
        uxs, uys = MERC_TO_UTM.transform([mx0, mx1, mx1, mx0], [my0, my0, my1, my1])
        gx0 = math.floor(min(uxs) / MACRO_SIZE_M)
        gx1 = math.floor(max(uxs) / MACRO_SIZE_M)
        gy0 = math.floor(min(uys) / MACRO_SIZE_M)
        gy1 = math.floor(max(uys) / MACRO_SIZE_M)
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                tile_macros.add((gx, gy))

    if args.pilot_geojson:
        f200, f100, macro_list = build_pilot_cell_filters(args.pilot_geojson)
        macro_list = [m for m in macro_list if m in tile_macros]
        print(f"Pilot filter: {len(f200)} cell200, {len(f100)} cell100 across {len(macro_list)} active 1km macro-chunks.", flush=True)
    elif args.cell_ids_parquet:
        f200, f100, macro_list = build_parquet_cell_filters(args.cell_ids_parquet, tile_macros)
        print(f"Parquet filter ({args.cell_ids_parquet.name}): {len(f200)} cell200, {len(f100)} cell100 across {len(macro_list)} active 1km macro-chunks.", flush=True)
    else:
        f200 = f100 = None
        macro_list = sorted(tile_macros)
        print(f"Full coverage: {len(macro_list)} 1km macro-chunks.", flush=True)

    if args.no_100m:
        f100 = set()

    t1 = time.perf_counter()
    all_200, all_100 = [], []
    rice_tif = None if args.no_rice_guard else (args.rice_union_tif if args.rice_union_tif.is_file() else None)
    print(f"[aggregate year={args.year}] paddy_cap=({MAX_PADDY_M2:.0f}m2,{MAX_PADDY_DMAX_M:.0f}m) rice_guard={rice_tif.name if rice_tif else 'OFF'} (thr={args.rice_guard_thr}, clip={not args.no_rice_clip})", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_worker,
        initargs=(tile_map, raw_map, f200, f100, args.year, raw_zoom, str(rice_tif) if rice_tif else None, args.rice_guard_thr, not args.no_rice_clip),
    ) as ex:
        for i, (r200, r100) in enumerate(ex.map(process_macro_chunk, macro_list, chunksize=4), 1):
            all_200.extend(r200)
            all_100.extend(r100)
            if i % 100 == 0 or i == len(macro_list):
                print(f"  macro {i}/{len(macro_list)} | cell200={len(all_200)} cell100={len(all_100)} ({time.perf_counter()-t1:.1f}s)", flush=True)

    df200 = pd.DataFrame(all_200).sort_values("cell200_id").reset_index(drop=True) if all_200 else pd.DataFrame()
    df100 = pd.DataFrame(all_100).sort_values("cell100_id").reset_index(drop=True) if all_100 else pd.DataFrame()

    p200 = out_dir / f"{args.out_prefix}200_bunds_{args.year}.parquet"
    tmp200 = p200.with_suffix(".parquet.tmp")
    df200.to_parquet(tmp200, index=False)
    os.replace(tmp200, p200)

    if not args.no_100m:
        p100 = out_dir / f"{args.out_prefix}100_bunds_{args.year}.parquet"
        tmp100 = p100.with_suffix(".parquet.tmp")
        df100.to_parquet(tmp100, index=False)
        os.replace(tmp100, p100)

    print(
        f"DONE year={args.year}: wrote {p200.name} ({len(df200)} rows)"
        + ("" if args.no_100m else f" and {p100.name} ({len(df100)} rows)")
        + f" in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    if len(df200):
        print(
            "cell200 summary:",
            df200[[c for c in ["valid_frac", "farmland_area_mu", "farmland_share", "lam_ridge_farmland", "lam_road_farmland", "lam_ridge_allvalid", "n_paddies", "farmland_exg_mean", "farmland_grad_mean"] if c in df200.columns]].describe().round(4).to_string(),
            flush=True,
        )


if __name__ == "__main__":
    main()
