#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Subagent 1: Tier 1 Own Paddy ("对应小丘") & 100m Buffer Builder + Econometric Suite
==================================================================================
1. Extracts matched own-paddy geometry, shape metrics, and 3m-buffer ridge/road share
   for all 444 non-ambiguous Tobacco Bureau sign-in HH (1,384 HH-point links / 1,373
   unique points), strictly reusing s5_ridge.py constants & functions.
2. Constructs unioned 100m buffers around matched own paddies (or sign-in points when
   paddy_found_flag == 0) per HH, computes VRT coverage, overall ridge/road share,
   paddy-only ridge share (excluding non-farmland label=0 background), r=3 (plus r=2,4)
   paddy count/density/mean size, and area-weighted 100m paddy shape metrics.
3. Outputs ONLY the 4 owned files inside OUT:
   - s4_tier1_paddy_buf100.py
   - tier1_paddy_buf100_hh.csv (567 rows keyed by hhid, ZERO real names/phones)
   - tier1_paddy_polygons_wgs84.json (<= 1.2 MB, ZERO real names/phones)
   - tier1_paddy_reg_results.json
"""

import json
import math
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
import statsmodels.api as sm
from pyproj import Transformer
from rasterio.features import rasterize, shapes
from rasterio.windows import Window
from scipy import ndimage, stats
from shapely import from_wkb, to_wkb
from shapely.geometry import GeometryCollection, MultiPolygon, Point, Polygon, box, shape
from shapely.ops import transform as shp_transform, unary_union
from shapely.validation import make_valid

warnings.filterwarnings("ignore")

# Strictly read-only paths
BASE = Path("/Users/hangyu/Desktop/龙行2024/化肥项目/浦城_农户地块轨迹_学生包_20261208")
S5_DIR = Path("/Users/hangyu/Desktop/龙行2024/化肥项目/撒肥模拟器_学生包_20261101/_build")
OUT = Path("/Users/hangyu/Desktop/龙行2024/化肥项目/浦城_烟农1km时空与采纳分析_20261208")

sys.path.insert(0, str(S5_DIR))
import s5_ridge  # noqa: E402
from s5_ridge import (  # noqa: E402
    CLOSE_ITERATIONS,
    CONTEXT_M,
    MIN_PADDY_M2,
    MIN_SEED_M2,
    RADII,
    TO_MERC,
    TO_UTM,
    VRT_RIDGE,
    VRT_VALID,
    count_partition,
    metric_at,
    read_window,
)

MERC_UTM = s5_ridge.MERC_UTM
UTM_MERC = Transformer.from_crs("EPSG:32650", "EPSG:3857", always_xy=True)
UTM_WGS = Transformer.from_crs("EPSG:32650", "EPSG:4326", always_xy=True)

MU_M2 = 666.6667
STAGE1_RADIUS_M = 165.0
MATCH_RADIUS_M = 25.0
PADDY_BUF_M = 3.0
BUF100_M = 100.0
CLUSTER_GAP_M = 200.0
BUF100_MARGIN_M = 65.0
IOU_DEDUP_THR = 0.95


def clean_sign_name(s):
    if pd.isna(s):
        return ""
    return re.sub(r"[（(].*", "", str(s)).strip()


def to_py(obj):
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(obj, dict):
        return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_py(v) for v in obj.tolist()]
    if isinstance(obj, pd.Series):
        return to_py(obj.to_dict())
    if isinstance(obj, pd.DataFrame):
        return [to_py(r) for r in obj.to_dict(orient="records")]
    return str(obj)


def r6(x):
    if x is None:
        return None
    try:
        v = float(x)
        return None if (np.isnan(v) or np.isinf(v)) else round(v, 6)
    except Exception:
        return None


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


def utm_bounds_to_merc_bounds(minx, miny, maxx, maxy):
    xs = [minx, maxx, maxx, minx]
    ys = [miny, miny, maxy, maxy]
    mxs, mys = UTM_MERC.transform(xs, ys)
    return min(mxs), min(mys), max(mxs), max(mys)


def compute_shape_metrics(pg):
    """Compute shape metrics for a single polygon in EPSG:32650."""
    area_m2 = float(pg.area)
    area_mu = area_m2 / MU_M2
    perim_m = float(pg.length)
    par = perim_m / area_m2 if area_m2 > 0 else np.nan
    par_mu = perim_m / area_mu if area_mu > 0 else np.nan
    compactness = (4.0 * math.pi * area_m2 / (perim_m ** 2)) if perim_m > 0 else np.nan
    shape_idx = (perim_m / (2.0 * math.sqrt(math.pi * area_m2))) if area_m2 > 0 else np.nan

    mrr = pg.minimum_rotated_rectangle
    mrr_area = float(mrr.area) if mrr is not None else 0.0
    rect_fill = (area_m2 / mrr_area) if mrr_area > 0 else np.nan
    aspect_ratio = np.nan
    if isinstance(mrr, Polygon) and not mrr.is_empty:
        coords = list(mrr.exterior.coords)
        if len(coords) >= 4:
            d1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
            d2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
            mn, mx = min(d1, d2), max(d1, d2)
            if mn > 1e-6:
                aspect_ratio = mx / mn

    return {
        "area_m2": area_m2,
        "area_mu": area_mu,
        "perim_m": perim_m,
        "par": par,
        "par_mu": par_mu,
        "compactness": compactness,
        "shape_idx": shape_idx,
        "rect_fill": rect_fill,
        "aspect_ratio": aspect_ratio,
    }


def geom_to_wgs84_json(geom_32650, tol_m=1.5, decimals=5):
    g = safe_geom(geom_32650)
    if g is None:
        return None
    if tol_m and tol_m > 0:
        g = g.simplify(tol_m, preserve_topology=True)
    g_wgs = shp_transform(UTM_WGS.transform, g)

    def round_ring(coords):
        return [[round(pt[0], decimals), round(pt[1], decimals)] for pt in coords]

    def poly_to_rings(poly):
        rings = [round_ring(poly.exterior.coords)]
        for interior in poly.interiors:
            rings.append(round_ring(interior.coords))
        return rings

    if isinstance(g_wgs, Polygon):
        return {"type": "Polygon", "coordinates": poly_to_rings(g_wgs)}
    elif isinstance(g_wgs, MultiPolygon):
        polys = [poly_to_rings(p) for p in g_wgs.geoms if not p.is_empty]
        if len(polys) == 1:
            return {"type": "Polygon", "coordinates": polys[0]}
        return {"type": "MultiPolygon", "coordinates": polys}
    elif isinstance(g_wgs, GeometryCollection):
        polys = []
        for sub in g_wgs.geoms:
            if isinstance(sub, Polygon) and not sub.is_empty:
                polys.append(poly_to_rings(sub))
            elif isinstance(sub, MultiPolygon):
                for p in sub.geoms:
                    if not p.is_empty:
                        polys.append(poly_to_rings(p))
        if not polys:
            return None
        if len(polys) == 1:
            return {"type": "Polygon", "coordinates": polys[0]}
        return {"type": "MultiPolygon", "coordinates": polys}
    return None


def poly_iou(g1, g2):
    if not g1.intersects(g2):
        return 0.0
    inter = g1.intersection(g2).area
    if inter <= 0:
        return 0.0
    union = g1.area + g2.area - inter
    return float(inter / union) if union > 0 else 0.0


def run_s5_morphology_and_watershed(valid, labels, inner, tf_in, dx, dy, pixel_area, radii=(3.0,), filter_box_merc=None, a_transform=None):
    """Exact s5_ridge morphology on full window, then watershed on eligible components inside inner."""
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
    vl = valid[inner]
    ll = labels[inner]

    ids = np.unique(wl[wl > 0])
    if len(ids) == 0:
        return vl, ll, {r: [] for r in radii}

    counts = np.bincount(wl.ravel())
    good_ids = [int(cid) for cid in ids if counts[cid] * pixel_area >= MIN_PADDY_M2]
    if not good_ids:
        return vl, ll, {r: [] for r in radii}

    Dshared = ndimage.distance_transform_edt(wl > 0, sampling=(dy, dx))
    slices = ndimage.find_objects(wl)

    # Optional bounding box slice filter in inner coordinates for Stage 1 speedup
    rmin_f, rmax_f, cmin_f, cmax_f = 0, wl.shape[0], 0, wl.shape[1]
    if filter_box_merc is not None:
        fw_f = rasterio.windows.from_bounds(*filter_box_merc, transform=tf_in)
        cmin_f = max(0, math.floor(fw_f.col_off))
        rmin_f = max(0, math.floor(fw_f.row_off))
        cmax_f = min(wl.shape[1], math.ceil(fw_f.col_off + fw_f.width))
        rmax_f = min(wl.shape[0], math.ceil(fw_f.row_off + fw_f.height))

    out_geoms = {r: [] for r in radii}
    paddy_labs = {r: np.zeros_like(wl, dtype=np.int32) for r in radii}
    offsets = {r: 0 for r in radii}

    for cid in good_ids:
        reg = slices[cid - 1]
        if reg is None:
            continue
        r0, r1 = reg[0].start, reg[0].stop
        c0, c1 = reg[1].start, reg[1].stop
        if r1 <= rmin_f or r0 >= rmax_f or c1 <= cmin_f or c0 >= cmax_f:
            continue

        comp = wl[reg] == cid
        local_gp = np.ones_like(comp, dtype=bool)
        D = np.where(comp, Dshared[reg], 0.0)

        for r in radii:
            st, wlab, flags = count_partition(comp, local_gp, dx, dy, pixel_area, r, D)
            if wlab is None:
                offsets[r] += 1
                paddy_labs[r][reg][comp] = offsets[r]
            else:
                keep_vals = [v for v, ok in flags.items() if ok]
                if keep_vals:
                    mask_keep = np.isin(wlab, keep_vals)
                    paddy_labs[r][reg][mask_keep] = wlab[mask_keep] + offsets[r]
                    offsets[r] += int(wlab.max())

    for r in radii:
        pl = paddy_labs[r]
        if not (pl > 0).any():
            continue
        for g, v in shapes(pl, mask=(pl > 0), transform=tf_in):
            pg = safe_geom(shp_transform(MERC_UTM.transform, shape(g)))
            if pg is not None and pg.area >= MIN_PADDY_M2:
                out_geoms[r].append(pg)

    return vl, ll, out_geoms


def stage1_point_worker(rec):
    """Extract matched own paddy (<= 25 m) inside 165 m window for one unique sign-in point."""
    pt_idx, lon, lat = rec
    ux, uy = TO_UTM.transform(lon, lat)
    mx, my = TO_MERC.transform(lon, lat)
    pt_utm = Point(ux, uy)
    box165_utm = box(ux - STAGE1_RADIUS_M, uy - STAGE1_RADIUS_M, ux + STAGE1_RADIUS_M, uy + STAGE1_RADIUS_M)
    merc_bounds = utm_bounds_to_merc_bounds(
        ux - STAGE1_RADIUS_M, uy - STAGE1_RADIUS_M, ux + STAGE1_RADIUS_M, uy + STAGE1_RADIUS_M
    )

    with rasterio.open(str(VRT_VALID)) as vs, rasterio.open(str(VRT_RIDGE)) as rs:
        a = vs.transform
        dx, dy, pixel_area = metric_at(mx, my, abs(a.a), abs(a.e))
        fw = rasterio.windows.from_bounds(*merc_bounds, transform=a)
        x0 = math.floor(fw.col_off)
        y0 = math.floor(fw.row_off)
        x1 = math.ceil(fw.col_off + fw.width)
        y1 = math.ceil(fw.row_off + fw.height)
        px = math.ceil(CONTEXT_M / dx)
        py = math.ceil(CONTEXT_M / dy)
        countw = Window(x0, y0, x1 - x0, y1 - y0)
        w = Window(x0 - px, y0 - py, (x1 - x0) + 2 * px, (y1 - y0) + 2 * py)
        tf_in = vs.window_transform(countw)
        tf_w = vs.window_transform(w)
        valid = read_window(vs, w, 0) == 1
        labels = read_window(rs, w, 255)

    inner = (slice(py, py + int(countw.height)), slice(px, px + int(countw.width)))
    if int(valid[inner].sum()) == 0:
        return {
            "pt_idx": pt_idx,
            "ux": ux,
            "uy": uy,
            "valid_any": False,
            "found": False,
            "match_dist_m": np.nan,
            "touch_165": False,
            "paddy_wkb": None,
        }

    match_merc_bounds = utm_bounds_to_merc_bounds(
        ux - (MATCH_RADIUS_M + 5.0),
        uy - (MATCH_RADIUS_M + 5.0),
        ux + (MATCH_RADIUS_M + 5.0),
        uy + (MATCH_RADIUS_M + 5.0),
    )
    _, _, out_geoms = run_s5_morphology_and_watershed(
        valid,
        labels,
        inner,
        tf_in,
        dx,
        dy,
        pixel_area,
        radii=(3.0,),
        filter_box_merc=match_merc_bounds,
    )
    paddies = out_geoms[3.0]
    if not paddies:
        return {
            "pt_idx": pt_idx,
            "ux": ux,
            "uy": uy,
            "valid_any": True,
            "found": False,
            "match_dist_m": np.nan,
            "touch_165": False,
            "paddy_wkb": None,
        }

    dists = [(float(pt_utm.distance(pg)), pg) for pg in paddies]
    dists.sort(key=lambda x: (x[0], -x[1].area))
    min_dist, best_pg = dists[0]
    if min_dist > MATCH_RADIUS_M:
        return {
            "pt_idx": pt_idx,
            "ux": ux,
            "uy": uy,
            "valid_any": True,
            "found": False,
            "match_dist_m": min_dist,
            "touch_165": False,
            "paddy_wkb": None,
        }

    touch_165 = bool(best_pg.intersects(box165_utm.boundary))
    shapes_info = compute_shape_metrics(best_pg)

    # 3m buffer ridge/road share computed on outer window w (never clipped at 165m boundary)
    buf3_merc = shp_transform(UTM_MERC.transform, best_pg.buffer(PADDY_BUF_M))
    b3_mask = rasterize(
        [(buf3_merc, 1)],
        out_shape=valid.shape,
        transform=tf_w,
        dtype="uint8",
        fill=0,
    ).astype(bool)
    b3_total = int(b3_mask.sum())
    b3_valid_mask = b3_mask & valid
    b3_valid = int(b3_valid_mask.sum())
    b3_ridge = int((b3_valid_mask & (labels == 1)).sum())
    b3_road = int((b3_valid_mask & (labels == 2)).sum())

    return {
        "pt_idx": pt_idx,
        "ux": ux,
        "uy": uy,
        "valid_any": True,
        "found": True,
        "match_dist_m": min_dist,
        "touch_165": touch_165,
        "paddy_wkb": to_wkb(best_pg),
        "shapes": shapes_info,
        "b3_total_px": b3_total,
        "b3_valid_px": b3_valid,
        "b3_ridge_px": b3_ridge,
        "b3_road_px": b3_road,
    }


def stage2_buf100_cluster_worker(rec):
    """Compute exact unioned buf100 raster + r=2,3,4 paddy + paddy-3m metrics for one cluster."""
    hhid, cid, cluster_wkb = rec
    cluster_utm = safe_geom(from_wkb(cluster_wkb))
    cminx, cminy, cmaxx, cmaxy = cluster_utm.bounds
    cent_utm = cluster_utm.centroid
    mx, my = UTM_MERC.transform(cent_utm.x, cent_utm.y)

    # Pad countw by BUF100_MARGIN_M (65m) so intersecting neighboring paddies are unclipped,
    # and pad outer read window w by CONTEXT_M (30m) for binary_closing edge safety.
    merc_bounds = utm_bounds_to_merc_bounds(
        cminx - BUF100_MARGIN_M,
        cminy - BUF100_MARGIN_M,
        cmaxx + BUF100_MARGIN_M,
        cmaxy + BUF100_MARGIN_M,
    )
    with rasterio.open(str(VRT_VALID)) as vs, rasterio.open(str(VRT_RIDGE)) as rs:
        a = vs.transform
        dx, dy, pixel_area = metric_at(mx, my, abs(a.a), abs(a.e))
        fw = rasterio.windows.from_bounds(*merc_bounds, transform=a)
        x0 = math.floor(fw.col_off)
        y0 = math.floor(fw.row_off)
        x1 = math.ceil(fw.col_off + fw.width)
        y1 = math.ceil(fw.row_off + fw.height)
        px = math.ceil(CONTEXT_M / dx)
        py = math.ceil(CONTEXT_M / dy)
        countw = Window(x0, y0, x1 - x0, y1 - y0)
        w = Window(x0 - px, y0 - py, (x1 - x0) + 2 * px, (y1 - y0) + 2 * py)
        tf_in = vs.window_transform(countw)
        valid = read_window(vs, w, 0) == 1
        labels = read_window(rs, w, 255)

    inner = (slice(py, py + int(countw.height)), slice(px, px + int(countw.width)))
    cluster_merc = shp_transform(UTM_MERC.transform, cluster_utm)
    u_mask = rasterize(
        [(cluster_merc, 1)],
        out_shape=(int(countw.height), int(countw.width)),
        transform=tf_in,
        dtype="uint8",
        fill=0,
    ).astype(bool)

    vl = valid[inner]
    ll = labels[inner]
    total_px = int(u_mask.sum())
    u_valid = u_mask & vl
    valid_px = int(u_valid.sum())
    ridge_px = int((u_valid & (ll == 1)).sum())
    road_px = int((u_valid & (ll == 2)).sum())

    base_res = {
        "hhid": hhid,
        "cid": cid,
        "area_m2": float(cluster_utm.area),
        "total_px": total_px,
        "valid_px": valid_px,
        "ridge_px": ridge_px,
        "road_px": road_px,
        "paddy3m_total_px": 0,
        "paddy3m_valid_px": 0,
        "paddy3m_ridge_px": 0,
        "paddy3m_road_px": 0,
        "n_paddies_r3": 0,
        "n_paddies_r2": 0,
        "n_paddies_r4": 0,
        "paddy_area_m2_r3": 0.0,
        "paddy_area_m2_r2": 0.0,
        "paddy_area_m2_r4": 0.0,
        "w_shape_sums": {},
        "w_shape_tots": {},
    }
    if valid_px == 0:
        return base_res

    cluster_merc_bounds = cluster_merc.bounds
    _, _, out_geoms = run_s5_morphology_and_watershed(
        valid,
        labels,
        inner,
        tf_in,
        dx,
        dy,
        pixel_area,
        radii=RADII,
        filter_box_merc=cluster_merc_bounds,
    )

    # r=2 and r=4 counts and area inside cluster_utm
    for r_val, r_tag in ((2.0, "r2"), (4.0, "r4")):
        cnt_r = 0
        area_r = 0.0
        for pg in out_geoms[r_val]:
            if pg.intersects(cluster_utm):
                inter = pg.intersection(cluster_utm)
                if not inter.is_empty and inter.area > 0:
                    area_r += float(inter.area)
                    if cluster_utm.contains(pg.centroid):
                        cnt_r += 1
        base_res[f"n_paddies_{r_tag}"] = int(cnt_r)
        base_res[f"paddy_area_m2_{r_tag}"] = float(area_r)

    # r=3 main: count, area, shape averages, and paddy+3m ridge share
    paddies_inter = []
    cnt_r3 = 0
    area_r3 = 0.0
    shape_keys = ["par", "par_mu", "compactness", "shape_idx", "rect_fill", "aspect_ratio"]
    w_sums = {k: 0.0 for k in shape_keys}
    w_tot = {k: 0.0 for k in shape_keys}

    for pg in out_geoms[3.0]:
        if not pg.intersects(cluster_utm):
            continue
        inter = pg.intersection(cluster_utm)
        if inter.is_empty or inter.area <= 0:
            continue
        ia = float(inter.area)
        paddies_inter.append(pg)
        area_r3 += ia
        if cluster_utm.contains(pg.centroid):
            cnt_r3 += 1
        sm_pg = compute_shape_metrics(pg)
        for k in shape_keys:
            val = sm_pg[k]
            if not np.isnan(val):
                w_sums[k] += ia * val
                w_tot[k] += ia

    base_res["n_paddies_r3"] = int(cnt_r3)
    base_res["paddy_area_m2_r3"] = float(area_r3)
    base_res["w_shape_sums"] = w_sums
    base_res["w_shape_tots"] = w_tot

    if paddies_inter:
        paddy_3m_utm = safe_geom(unary_union(paddies_inter).buffer(PADDY_BUF_M).intersection(cluster_utm))
        if paddy_3m_utm is not None and not paddy_3m_utm.is_empty:
            paddy_3m_merc = shp_transform(UTM_MERC.transform, paddy_3m_utm)
            p3m_mask = rasterize(
                [(paddy_3m_merc, 1)],
                out_shape=(int(countw.height), int(countw.width)),
                transform=tf_in,
                dtype="uint8",
                fill=0,
            ).astype(bool)
            p3m_valid = p3m_mask & vl
            base_res["paddy3m_total_px"] = int(p3m_mask.sum())
            base_res["paddy3m_valid_px"] = int(p3m_valid.sum())
            base_res["paddy3m_ridge_px"] = int((p3m_valid & (ll == 1)).sum())
            base_res["paddy3m_road_px"] = int((p3m_valid & (ll == 2)).sum())

    return base_res


def build_tier1_features():
    t_start = time.time()
    print("[1/5] Loading survey dataset, match table, and sign-in points...")
    df_hh = pd.read_csv(OUT / "hh_1km_ridge_adoption_dataset.csv")
    assert len(df_hh) == 567 and df_hh["hhid"].nunique() == 567

    smap = pd.read_csv(BASE / "06_烟草局数据/户级匹配表_567户_签到点.csv")
    sgdf = gpd.read_file(BASE / "06_烟草局数据/签到点/烟农签到点_1760.geojson")
    sgdf["clean_name"] = sgdf["姓名"].apply(clean_sign_name)
    sgdf = sgdf.reset_index(drop=False).rename(columns={"index": "pt_idx"})

    elig_smap = smap[(smap["matched_flag"] == 1) & (smap["match_ambiguous"] != 1)].copy()
    assert len(elig_smap) == 444

    # Map clean_name -> list of pt records
    pts_by_name = {}
    unique_pts = {}
    for row in sgdf.itertuples():
        nm = row.clean_name
        pts_by_name.setdefault(nm, []).append(int(row.pt_idx))

    elig_pt_indices = set()
    hh_to_pt_indices = {}
    for row in elig_smap.itertuples():
        nm = str(row.姓名).strip()
        pidxs = pts_by_name.get(nm, [])
        assert len(pidxs) == int(row.烟农点数), f"Mismatch for {row.hhid}: {len(pidxs)} vs {row.烟农点数}"
        hh_to_pt_indices[row.hhid] = pidxs
        for pidx in pidxs:
            elig_pt_indices.add(pidx)
            if pidx not in unique_pts:
                pt_geom = sgdf.loc[pidx, "geometry"]
                unique_pts[pidx] = (pidx, float(pt_geom.x), float(pt_geom.y))

    assert sum(len(v) for v in hh_to_pt_indices.values()) == 1384
    assert len(unique_pts) == 1373
    print(f"  Matched 444 eligible HHs -> 1,384 HH-point links ({len(unique_pts)} unique points).")

    print("[2/5] Stage 1: Extracting matched own paddies across 1,373 unique sign-in points...")
    t1 = time.time()
    pt_tasks = [unique_pts[k] for k in sorted(unique_pts.keys())]
    with ProcessPoolExecutor(max_workers=8) as ex:
        pt_results = {r["pt_idx"]: r for r in ex.map(stage1_point_worker, pt_tasks, chunksize=20)}
    n_pt_valid = sum(1 for r in pt_results.values() if r["valid_any"])
    n_pt_found = sum(1 for r in pt_results.values() if r["found"])
    print(f"  Stage 1 done in {time.time() - t1:.2f}s: valid_pts={n_pt_valid}, found_pts={n_pt_found}.")

    print("[3/5] Deduplicating HH own paddies (IoU > 0.95) & clustering buf100 buffers...")
    smap_idx = smap.set_index("hhid")
    hh_own_paddies = {}
    hh_meta_rows = {}
    cluster_tasks = []

    for hhid in df_hh["hhid"]:
        srow = smap_idx.loc[hhid]
        matched = int(srow["matched_flag"])
        ambig = int(srow["match_ambiguous"])
        if not (matched == 1 and ambig != 1):
            hh_meta_rows[hhid] = {
                "hhid": hhid,
                "signin_matched": matched,
                "match_ambiguous": ambig,
                "tier1_eligible": 0,
                "n_signin_pts": int(srow["烟农点数"]) if pd.notna(srow["烟农点数"]) else 0,
                "n_pts_vrt_covered": np.nan,
                "n_pts_paddy_found": np.nan,
                "paddy_found_flag": np.nan,
                "n_unique_own_paddies": np.nan,
            }
            continue

        pidxs = hh_to_pt_indices[hhid]
        pt_recs = [pt_results[i] for i in pidxs]
        n_valid_pts = sum(1 for r in pt_recs if r["valid_any"])
        found_recs = [r for r in pt_recs if r["found"]]

        # Deduplicate matched own paddies via IoU > 0.95
        found_recs_sorted = sorted(
            found_recs,
            key=lambda r: (r["match_dist_m"], -r["shapes"]["area_m2"], r["pt_idx"]),
        )
        kept_paddies = []
        for r in found_recs_sorted:
            pg = safe_geom(from_wkb(r["paddy_wkb"]))
            merged = False
            for kp in kept_paddies:
                if poly_iou(pg, kp["geom"]) > IOU_DEDUP_THR:
                    kp["min_match_dist_m"] = min(kp["min_match_dist_m"], r["match_dist_m"])
                    kp["n_pts_matched"] += 1
                    merged = True
                    break
            if not merged:
                kept_paddies.append(
                    {
                        "hhid": hhid,
                        "paddy_idx": len(kept_paddies) + 1,
                        "geom": pg,
                        "min_match_dist_m": float(r["match_dist_m"]),
                        "touch_165": bool(r["touch_165"]),
                        "n_pts_matched": 1,
                        "shapes": r["shapes"],
                        "b3_total_px": r["b3_total_px"],
                        "b3_valid_px": r["b3_valid_px"],
                        "b3_ridge_px": r["b3_ridge_px"],
                        "b3_road_px": r["b3_road_px"],
                    }
                )
        hh_own_paddies[hhid] = kept_paddies

        # Aggregate own-paddy metrics at HH level
        if kept_paddies:
            areas_m2 = np.array([kp["shapes"]["area_m2"] for kp in kept_paddies], dtype=float)
            tot_area_m2 = float(areas_m2.sum())
            mean_area_m2 = float(areas_m2.mean())
            mean_area_mu = mean_area_m2 / MU_M2
            tot_area_mu = tot_area_m2 / MU_M2

            def aw(key):
                vals = np.array([kp["shapes"][key] for kp in kept_paddies], dtype=float)
                ok = ~np.isnan(vals)
                if not ok.any():
                    return np.nan
                return float(np.sum(areas_m2[ok] * vals[ok]) / np.sum(areas_m2[ok]))

            b3_tot = sum(kp["b3_total_px"] for kp in kept_paddies)
            b3_val = sum(kp["b3_valid_px"] for kp in kept_paddies)
            b3_rdg = sum(kp["b3_ridge_px"] for kp in kept_paddies)
            b3_rd = sum(kp["b3_road_px"] for kp in kept_paddies)
            min_mdist = min(kp["min_match_dist_m"] for kp in kept_paddies)
            mean_mdist = float(np.mean([kp["min_match_dist_m"] for kp in kept_paddies]))

            own_dict = {
                "paddy_found_flag": 1,
                "n_unique_own_paddies": len(kept_paddies),
                "paddy_match_dist_m": float(min_mdist),
                "paddy_mean_match_dist_m": mean_mdist,
                "paddy_exact_inside_flag": 1 if min_mdist == 0.0 else 0,
                "paddy_touch_165_flag": 1 if any(kp["touch_165"] for kp in kept_paddies) else 0,
                "paddy_area_m2": mean_area_m2,
                "paddy_total_area_m2": tot_area_m2,
                "paddy_area_mu": mean_area_mu,
                "paddy_total_area_mu": tot_area_mu,
                "ln_paddy_mu": float(math.log(mean_area_mu)),
                "paddy_perim_m": aw("perim_m"),
                "paddy_par": aw("par"),
                "paddy_par_mu": aw("par_mu"),
                "paddy_compactness": aw("compactness"),
                "paddy_shape_idx": aw("shape_idx"),
                "paddy_rect_fill": aw("rect_fill"),
                "paddy_aspect_ratio": aw("aspect_ratio"),
                "paddy_buf3m_valid_frac": float(b3_val / b3_tot) if b3_tot > 0 else np.nan,
                "paddy_buf3m_lam_ridge": float(b3_rdg / b3_val) if b3_val > 0 else np.nan,
                "paddy_buf3m_lam_road": float(b3_rd / b3_val) if b3_val > 0 else np.nan,
                "paddy_buf3m_lam_total": float((b3_rdg + b3_rd) / b3_val) if b3_val > 0 else np.nan,
            }
        else:
            own_dict = {
                "paddy_found_flag": 0,
                "n_unique_own_paddies": 0,
            }

        hh_meta_rows[hhid] = {
            "hhid": hhid,
            "signin_matched": 1,
            "match_ambiguous": 0,
            "tier1_eligible": 1,
            "n_signin_pts": len(pidxs),
            "n_pts_vrt_covered": n_valid_pts,
            "n_pts_paddy_found": len(found_recs),
            **own_dict,
        }

        # Construct union of buf100 buffers across all points of this HH
        bufs = []
        for r in pt_recs:
            if r["found"]:
                pg = safe_geom(from_wkb(r["paddy_wkb"]))
                bufs.append(pg.buffer(BUF100_M))
            else:
                bufs.append(Point(r["ux"], r["uy"]).buffer(BUF100_M))
        u_geom = safe_geom(unary_union(bufs))
        hh_meta_rows[hhid]["buf100_union_area_m2"] = float(u_geom.area)

        # Split into connected polygon components and group components within CLUSTER_GAP_M (200m)
        if isinstance(u_geom, Polygon):
            polys = [u_geom]
        else:
            polys = [p for p in u_geom.geoms if isinstance(p, Polygon) and not p.is_empty]

        # Union-find grouping of polygons closer than CLUSTER_GAP_M
        n_p = len(polys)
        parent = list(range(n_p))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(n_p):
            for j in range(i + 1, n_p):
                if polys[i].distance(polys[j]) <= CLUSTER_GAP_M:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri

        groups = {}
        for i in range(n_p):
            groups.setdefault(find(i), []).append(polys[i])

        hh_meta_rows[hhid]["buf100_n_clusters"] = len(groups)
        for cid_idx, g_list in enumerate(groups.values()):
            cg = safe_geom(unary_union(g_list))
            cluster_tasks.append((hhid, cid_idx, to_wkb(cg)))

    print(f"  Stage 2: Running buf100 extraction across {len(cluster_tasks)} spatial clusters (444 HHs)...")
    t2 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        c_results = list(ex.map(stage2_buf100_cluster_worker, cluster_tasks, chunksize=8))
    print(f"  Stage 2 done in {time.time() - t2:.2f}s.")

    # Aggregate clusters back to HH
    by_hh = {}
    for cr in c_results:
        by_hh.setdefault(cr["hhid"], []).append(cr)

    shape_keys = ["par", "par_mu", "compactness", "shape_idx", "rect_fill", "aspect_ratio"]
    for hhid, clist in by_hh.items():
        tot_px = sum(c["total_px"] for c in clist)
        val_px = sum(c["valid_px"] for c in clist)
        rdg_px = sum(c["ridge_px"] for c in clist)
        rd_px = sum(c["road_px"] for c in clist)
        p3m_tot = sum(c["paddy3m_total_px"] for c in clist)
        p3m_val = sum(c["paddy3m_valid_px"] for c in clist)
        p3m_rdg = sum(c["paddy3m_ridge_px"] for c in clist)
        p3m_rd = sum(c["paddy3m_road_px"] for c in clist)

        row = hh_meta_rows[hhid]
        row["buf100_valid_frac"] = float(val_px / tot_px) if tot_px > 0 else 0.0
        row["buf100_lam_ridge"] = float(rdg_px / val_px) if val_px > 0 else np.nan
        row["buf100_lam_road"] = float(rd_px / val_px) if val_px > 0 else np.nan
        row["buf100_lam_total"] = float((rdg_px + rd_px) / val_px) if val_px > 0 else np.nan

        row["buf100_paddy_3m_valid_frac"] = float(p3m_val / p3m_tot) if p3m_tot > 0 else np.nan
        row["buf100_paddy_lam_ridge"] = float(p3m_rdg / p3m_val) if p3m_val > 0 else np.nan
        row["buf100_paddy_lam_road"] = float(p3m_rd / p3m_val) if p3m_val > 0 else np.nan
        row["buf100_paddy_lam_total"] = float((p3m_rdg + p3m_rd) / p3m_val) if p3m_val > 0 else np.nan

        for r_tag, suf in (("r3", ""), ("r2", "_r2"), ("r4", "_r4")):
            npad = int(sum(c[f"n_paddies_{r_tag}"] for c in clist))
            pa_m2 = float(sum(c[f"paddy_area_m2_{r_tag}"] for c in clist))
            pa_mu = pa_m2 / MU_M2
            row[f"buf100_n_paddies{suf}"] = npad
            row[f"buf100_paddy_area_mu{suf}"] = pa_mu
            row[f"buf100_ln_n_paddies{suf}"] = float(math.log(npad)) if npad > 0 else np.nan
            row[f"buf100_paddy_density{suf}"] = float(npad / pa_mu) if pa_mu > 0 else np.nan
            row[f"buf100_mean_paddy_mu{suf}"] = float(pa_mu / npad) if npad > 0 else np.nan
            row[f"buf100_ln_mean_paddy_mu{suf}"] = float(math.log(pa_mu / npad)) if (npad > 0 and pa_mu > 0) else np.nan
            if r_tag == "r3":
                u_area = row["buf100_union_area_m2"]
                row["buf100_paddy_share"] = float(pa_m2 / u_area) if u_area > 0 else np.nan

        for k in shape_keys:
            ws = sum(c.get("w_shape_sums", {}).get(k, 0.0) for c in clist)
            wt = sum(c.get("w_shape_tots", {}).get(k, 0.0) for c in clist)
            row[f"buf100_mean_{k}"] = float(ws / wt) if wt > 0 else np.nan

    # Assemble 567-row DataFrame preserving exact hhid order
    ordered_cols = [
        "hhid", "signin_matched", "match_ambiguous", "tier1_eligible",
        "n_signin_pts", "n_pts_vrt_covered", "n_pts_paddy_found",
        "paddy_found_flag", "n_unique_own_paddies",
        "paddy_match_dist_m", "paddy_mean_match_dist_m", "paddy_exact_inside_flag", "paddy_touch_165_flag",
        "paddy_area_m2", "paddy_total_area_m2", "paddy_area_mu", "paddy_total_area_mu", "ln_paddy_mu",
        "paddy_perim_m", "paddy_par", "paddy_par_mu", "paddy_compactness", "paddy_shape_idx",
        "paddy_rect_fill", "paddy_aspect_ratio",
        "paddy_buf3m_valid_frac", "paddy_buf3m_lam_ridge", "paddy_buf3m_lam_road", "paddy_buf3m_lam_total",
        "buf100_union_area_m2", "buf100_n_clusters", "buf100_valid_frac",
        "buf100_lam_ridge", "buf100_lam_road", "buf100_lam_total",
        "buf100_paddy_3m_valid_frac", "buf100_paddy_lam_ridge", "buf100_paddy_lam_road", "buf100_paddy_lam_total",
        "buf100_n_paddies", "buf100_ln_n_paddies", "buf100_paddy_area_mu", "buf100_paddy_share",
        "buf100_paddy_density", "buf100_mean_paddy_mu", "buf100_ln_mean_paddy_mu",
        "buf100_mean_par", "buf100_mean_par_mu", "buf100_mean_compactness",
        "buf100_mean_shape_idx", "buf100_mean_rect_fill", "buf100_mean_aspect_ratio",
        "buf100_n_paddies_r2", "buf100_ln_n_paddies_r2", "buf100_paddy_area_mu_r2",
        "buf100_paddy_density_r2", "buf100_mean_paddy_mu_r2", "buf100_ln_mean_paddy_mu_r2",
        "buf100_n_paddies_r4", "buf100_ln_n_paddies_r4", "buf100_paddy_area_mu_r4",
        "buf100_paddy_density_r4", "buf100_mean_paddy_mu_r4", "buf100_ln_mean_paddy_mu_r4",
    ]
    out_rows = [hh_meta_rows[hhid] for hhid in df_hh["hhid"]]
    tier1_df = pd.DataFrame(out_rows).reindex(columns=ordered_cols)
    assert len(tier1_df) == 567 and tier1_df["hhid"].nunique() == 567

    # Privacy check against real names and 11-digit phones
    forbidden_names = set()
    for col in ["姓名", "姓名原始"]:
        if col in smap.columns:
            for v in smap[col].dropna():
                s = clean_sign_name(v)
                if len(s) >= 2:
                    forbidden_names.add(s)

    def check_privacy_text(text_str, label):
        assert not re.search(r"(?<![.\d])1[3-9]\d{9}(?![.\d])", text_str), f"Phone detected in {label}"
        for col in tier1_df.columns:
            assert not any(k in col.lower() for k in ["姓名", "name", "phone", "tel", "手机"]), f"Bad col {col}"

    print("[4/5] Writing tier1_paddy_buf100_hh.csv and tier1_paddy_polygons_wgs84.json...")
    csv_path = OUT / "tier1_paddy_buf100_hh.csv"
    for _c in tier1_df.select_dtypes(include=[np.floating]).columns:
        tier1_df[_c] = tier1_df[_c].round(6)
    tier1_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    csv_text = csv_path.read_text(encoding="utf-8-sig")
    check_privacy_text(csv_text, "tier1_paddy_buf100_hh.csv")

    # Export simplified WGS84 polygons
    tier1_idx = tier1_df.set_index("hhid")
    poly_records = []
    for hhid in df_hh["hhid"]:
        kplist = hh_own_paddies.get(hhid, [])
        if not kplist:
            continue
        trow = tier1_idx.loc[hhid]
        for kp in kplist:
            gjson = geom_to_wgs84_json(kp["geom"], tol_m=1.5, decimals=5)
            if gjson is None:
                continue
            b3v = kp["b3_valid_px"]
            b3r = kp["b3_ridge_px"]
            poly_records.append(
                {
                    "hhid": hhid,
                    "paddy_idx": int(kp["paddy_idx"]),
                    "paddy_area_mu": r6(kp["shapes"]["area_mu"]),
                    "paddy_par": r6(kp["shapes"]["par"]),
                    "paddy_compactness": r6(kp["shapes"]["compactness"]),
                    "paddy_shape_idx": r6(kp["shapes"]["shape_idx"]),
                    "paddy_rect_fill": r6(kp["shapes"]["rect_fill"]),
                    "paddy_buf3m_lam_ridge": r6(b3r / b3v) if b3v > 0 else None,
                    "buf100_paddy_lam_ridge": r6(trow["buf100_paddy_lam_ridge"]),
                    "buf100_n_paddies": int(trow["buf100_n_paddies"]) if pd.notna(trow["buf100_n_paddies"]) else None,
                    "buf100_valid_frac": r6(trow["buf100_valid_frac"]),
                    "paddy_match_dist_m": r6(kp["min_match_dist_m"]),
                    "geom": gjson,
                }
            )

    poly_payload = {
        "meta": {
            "simplify_tol_m": 1.5,
            "coord_decimals": 5,
            "n_paddies": len(poly_records),
            "n_hh_with_paddy": int((tier1_df["paddy_found_flag"] == 1).sum()),
            "privacy": "All farmer names and phone numbers stripped.",
        },
        "paddies": poly_records,
    }
    json_poly_path = OUT / "tier1_paddy_polygons_wgs84.json"
    json_str = json.dumps(to_py(poly_payload), ensure_ascii=False, separators=(",", ":"))
    check_privacy_text(json_str, "tier1_paddy_polygons_wgs84.json")
    for nm in forbidden_names:
        assert nm not in json_str and nm not in csv_text, "Real farmer name leak detected!"
    json_poly_path.write_text(json_str, encoding="utf-8")
    poly_mb = json_poly_path.stat().st_size / (1024.0 * 1024.0)
    print(f"  Saved {len(poly_records)} simplified own paddies -> {poly_mb:.3f} MB (limit 1.2 MB).")
    assert poly_mb <= 1.2, f"Polygon JSON too large: {poly_mb:.3f} MB"
    print(f"  Feature extraction total time: {time.time() - t_start:.2f}s")
    return df_hh, tier1_df


# =============================================================================
# PART 2: ECONOMETRIC SUITE
# =============================================================================
def group_diff_stats(df, var_col, group_col):
    sub = df[[var_col, group_col]].dropna()
    g0 = sub.loc[sub[group_col] == 0, var_col].astype(float)
    g1 = sub.loc[sub[group_col] == 1, var_col].astype(float)
    def summ(s):
        if len(s) == 0:
            return {"n": 0, "mean": None, "sd": None, "median": None, "p25": None, "p75": None, "min": None, "max": None}
        return {
            "n": int(len(s)),
            "mean": r6(s.mean()),
            "sd": r6(s.std(ddof=1)) if len(s) > 1 else 0.0,
            "median": r6(s.median()),
            "p25": r6(s.quantile(0.25)),
            "p75": r6(s.quantile(0.75)),
            "min": r6(s.min()),
            "max": r6(s.max()),
        }
    t_p, u_p = None, None
    if len(g0) >= 2 and len(g1) >= 2:
        _, tp = stats.ttest_ind(g1, g0, equal_var=False)
        _, up = stats.mannwhitneyu(g1, g0, alternative="two-sided")
        t_p, u_p = r6(tp), r6(up)
    diff = r6(g1.mean() - g0.mean()) if (len(g0) > 0 and len(g1) > 0) else None
    return {
        "var": var_col,
        "group": group_col,
        "g0": summ(g0),
        "g1": summ(g1),
        "diff_1_minus_0": diff,
        "welch_t_p": t_p,
        "mwu_p": u_p,
    }


def run_ols_dual_se(df, y_col, x_cols, fe_cols=None, cluster_col="village_id", weights_col=None, label=""):
    fe_cols = fe_cols or []
    use_cols = [y_col] + list(x_cols) + list(fe_cols)
    if cluster_col and cluster_col not in use_cols:
        use_cols.append(cluster_col)
    if weights_col and weights_col not in use_cols:
        use_cols.append(weights_col)
    use_cols = list(dict.fromkeys(use_cols))

    sub = df[use_cols].dropna().copy()
    n = len(sub)
    if n < 15:
        return {"label": label, "y": y_col, "x": list(x_cols), "n": int(n), "error": "too_few_obs"}

    X_parts = [pd.Series(1.0, index=sub.index, name="const")]
    for c in x_cols:
        X_parts.append(sub[c].astype(float))
    for fc in fe_cols:
        dums = pd.get_dummies(sub[fc], prefix=f"fe_{fc}", drop_first=True, dtype=float)
        dums = dums.loc[:, dums.std() > 0]
        if dums.shape[1] > 0:
            X_parts.append(dums)

    X = pd.concat(X_parts, axis=1)
    if any(X[c].std() == 0 for c in x_cols):
        return {"label": label, "y": y_col, "x": list(x_cols), "n": int(n), "error": "zero_var_x"}

    # Full column rank guard
    rank = int(np.linalg.matrix_rank(X.values))
    if rank < X.shape[1]:
        keep_cols = ["const"] + list(x_cols)
        base_rank = int(np.linalg.matrix_rank(X[keep_cols].values))
        if base_rank < len(keep_cols):
            return {"label": label, "y": y_col, "x": list(x_cols), "n": int(n), "error": "collinear_x"}
        for fc in [c for c in X.columns if c not in keep_cols]:
            cand = X[keep_cols + [fc]].values
            if int(np.linalg.matrix_rank(cand)) > base_rank:
                keep_cols.append(fc)
                base_rank += 1
        X = X[keep_cols]

    y = sub[y_col].astype(float)
    w = sub[weights_col].astype(float) if weights_col else None
    model = sm.WLS(y, X, weights=w) if weights_col else sm.OLS(y, X)
    fit_base = model.fit()

    fit_hc1 = fit_base.get_robustcov_results(cov_type="HC1")
    hc1_names = list(X.columns)
    params_hc1 = np.asarray(fit_hc1.params)
    bse_hc1 = np.asarray(fit_hc1.bse)
    t_hc1 = np.asarray(fit_hc1.tvalues)
    p_hc1 = np.asarray(fit_hc1.pvalues)

    cluster_res = None
    n_clusters = None
    if cluster_col and cluster_col in sub.columns:
        groups = sub[cluster_col]
        n_clusters = int(groups.nunique())
        if n_clusters >= 3:
            cluster_res = fit_base.get_robustcov_results(cov_type="cluster", groups=groups)
            bse_cl = np.asarray(cluster_res.bse)
            t_cl = np.asarray(cluster_res.tvalues)
            p_cl = np.asarray(cluster_res.pvalues)

    coefs = {}
    for c in x_cols:
        idx = hc1_names.index(c)
        entry = {
            "coef": r6(params_hc1[idx]),
            "hc1_se": r6(bse_hc1[idx]),
            "hc1_t": r6(t_hc1[idx]),
            "hc1_p": r6(p_hc1[idx]),
            "x_sd": r6(sub[c].std()),
        }
        if cluster_res is not None:
            entry.update(
                {
                    "cl_se": r6(bse_cl[idx]),
                    "cl_t": r6(t_cl[idx]),
                    "cl_p": r6(p_cl[idx]),
                }
            )
        coefs[c] = entry

    fe_info = {}
    if fe_cols:
        last_fe = fe_cols[-1]
        vc = sub[last_fe].value_counts()
        fe_info = {
            "n_fe_groups": int(len(vc)),
            "n_nonsingleton_groups": int((vc > 1).sum()),
            "n_singleton_obs": int((vc == 1).sum()),
        }

    return {
        "label": label,
        "y": y_col,
        "x": list(x_cols),
        "fe": list(fe_cols),
        "cluster_col": cluster_col if n_clusters else None,
        "weights_col": weights_col,
        "n": int(n),
        "n_clusters": n_clusters,
        "df_resid": int(fit_base.df_resid),
        "r2": r6(fit_base.rsquared),
        "adj_r2": r6(fit_base.rsquared_adj),
        "y_mean": r6(y.mean()),
        "y_sd": r6(y.std()),
        **fe_info,
        "coefs": coefs,
    }


def run_econometrics(df_hh, tier1_df):
    print("[5/5] Running Tier 1 Econometric Suite...")
    # Merge non-overlapping columns onto df_hh
    merge_cols = [c for c in tier1_df.columns if c not in df_hh.columns or c == "hhid"]
    df = df_hh.drop(columns=["signin_matched", "match_ambiguous", "n_signin_pts"], errors="ignore").merge(
        tier1_df, on="hhid", how="inner"
    )
    assert len(df) == 567

    elig = df[df["tier1_eligible"] == 1].copy()
    elig["buf100_valid50"] = (elig["buf100_valid_frac"] >= 0.5).astype(int)
    elig["buf100_valid80"] = (elig["buf100_valid_frac"] >= 0.8).astype(int)
    elig["tier1_main_sample"] = ((elig["paddy_found_flag"] == 1) & (elig["buf100_valid_frac"] >= 0.5)).astype(int)

    main_df = elig[elig["tier1_main_sample"] == 1].copy()
    sens80_df = elig[(elig["paddy_found_flag"] == 1) & (elig["buf100_valid_frac"] >= 0.8)].copy()
    exact0_df = elig[(elig["paddy_found_flag"] == 1) & (elig["buf100_valid_frac"] >= 0.5) & (elig["paddy_exact_inside_flag"] == 1)].copy()

    # IPW weights on 444 eligible HHs predicting tier1_main_sample
    ipw_covs = [
        "ln_tr_area", "tr_hstd", "ln1p_frames_1km_all", "ln1p_dist_nearest_frame_m",
        "age", "edu", "hh_agrilabor", "coop", "hire_diff", "willing_newtech",
        "tr_dist_home_km", "tr_rent_price",
    ]
    ipw_sub = elig[["hhid", "tier1_main_sample", "town_id"] + ipw_covs].dropna().copy()
    # Include town dummies only for towns that vary in tier1_main_sample
    town_rates = ipw_sub.groupby("town_id")["tier1_main_sample"].agg(["count", "mean"])
    X_ipw_parts = [pd.Series(1.0, index=ipw_sub.index, name="const"), ipw_sub[ipw_covs].astype(float)]
    # Add coarse town dummies where 0 < mean < 1 (or use regularized logit across all town dummies)
    t_dums = pd.get_dummies(ipw_sub["town_id"], prefix="town", drop_first=True, dtype=float)
    X_ipw = pd.concat(X_ipw_parts + [t_dums], axis=1)
    try:
        logit_mod = sm.Logit(ipw_sub["tier1_main_sample"].astype(float), X_ipw)
        # Mild ridge regularization avoids separation if any town is 0% or 100% VRT covered
        logit_res = logit_mod.fit_regularized(method="l1", alpha=0.05, disp=False)
        p_hat = np.asarray(logit_res.predict(X_ipw))
        p_clip = np.clip(p_hat, 0.05, 0.95)
        ipw_sub["ipw_w"] = float(ipw_sub["tier1_main_sample"].mean()) / p_clip
        ipw_info = {
            "n_elig_model": int(len(ipw_sub)),
            "n_in_main": int(ipw_sub["tier1_main_sample"].sum()),
            "p_hat_min": r6(p_hat.min()),
            "p_hat_max": r6(p_hat.max()),
            "w_min": r6(ipw_sub.loc[ipw_sub["tier1_main_sample"] == 1, "ipw_w"].min()),
            "w_max": r6(ipw_sub.loc[ipw_sub["tier1_main_sample"] == 1, "ipw_w"].max()),
            "w_mean": r6(ipw_sub.loc[ipw_sub["tier1_main_sample"] == 1, "ipw_w"].mean()),
        }
        main_ipw_df = main_df.merge(ipw_sub[["hhid", "ipw_w"]], on="hhid", how="left")
    except Exception as exc:
        ipw_info = {"error": str(exc)}
        main_ipw_df = main_df.copy()
        main_ipw_df["ipw_w"] = 1.0

    # 1. Sample coverage & VRT selection check
    sel_vars = ["uav_fert_2025", "uav_spray_2025", "tr_hstd", "tr_area_mu", "n_frames_1km_all"]
    selection_checks = {
        "buf100_valid50": [group_diff_stats(elig, v, "buf100_valid50") for v in sel_vars],
        "buf100_valid80": [group_diff_stats(elig, v, "buf100_valid80") for v in sel_vars],
        "paddy_found_flag": [group_diff_stats(elig, v, "paddy_found_flag") for v in sel_vars],
        "tier1_main_sample": [group_diff_stats(elig, v, "tier1_main_sample") for v in sel_vars],
        "by_town": [],
    }
    for tid, grp in elig.groupby("town_id"):
        selection_checks["by_town"].append(
            {
                "town_id": int(tid),
                "town_name": str(grp["乡镇_规范"].iloc[0]),
                "n_elig": int(len(grp)),
                "n_paddy_found": int((grp["paddy_found_flag"] == 1).sum()),
                "n_valid50": int((grp["buf100_valid_frac"] >= 0.5).sum()),
                "n_main_sample": int((grp["tier1_main_sample"] == 1).sum()),
                "mean_buf100_valid_frac": r6(grp["buf100_valid_frac"].mean()),
            }
        )

    # 2. Descriptive stats & quartiles across uav_fert_2025, uav_spray_2025, tr_hstd
    desc_vars = [
        "paddy_area_mu", "ln_paddy_mu", "paddy_par", "paddy_par_mu", "paddy_compactness",
        "paddy_shape_idx", "paddy_rect_fill", "paddy_aspect_ratio", "paddy_buf3m_lam_ridge",
        "buf100_valid_frac", "buf100_lam_ridge", "buf100_paddy_lam_ridge",
        "buf100_n_paddies", "buf100_ln_n_paddies", "buf100_paddy_area_mu",
        "buf100_paddy_density", "buf100_mean_paddy_mu", "buf100_ln_mean_paddy_mu",
        "buf100_mean_par", "buf100_mean_compactness", "buf100_mean_shape_idx",
        "buf100_mean_rect_fill", "buf100_mean_aspect_ratio", "paddy_match_dist_m",
    ]
    desc_overall = {}
    for v in desc_vars:
        s = main_df[v].dropna().astype(float)
        desc_overall[v] = {
            "n": int(len(s)),
            "mean": r6(s.mean()),
            "sd": r6(s.std(ddof=1)) if len(s) > 1 else 0.0,
            "p25": r6(s.quantile(0.25)),
            "median": r6(s.median()),
            "p75": r6(s.quantile(0.75)),
            "min": r6(s.min()),
            "max": r6(s.max()),
        }

    group_diffs = {
        "uav_fert_2025": [group_diff_stats(main_df, v, "uav_fert_2025") for v in desc_vars],
        "uav_spray_2025": [group_diff_stats(main_df, v, "uav_spray_2025") for v in desc_vars],
        "tr_hstd": [group_diff_stats(main_df, v, "tr_hstd") for v in desc_vars],
    }

    quartile_vars = [
        "ln_paddy_mu", "paddy_par", "paddy_compactness", "paddy_rect_fill",
        "paddy_buf3m_lam_ridge", "buf100_lam_ridge", "buf100_paddy_lam_ridge",
        "buf100_paddy_density", "buf100_ln_mean_paddy_mu", "buf100_mean_par",
        "buf100_mean_compactness",
    ]
    quartiles = {}
    for v in quartile_vars:
        sub = main_df[[v, "uav_fert_2025", "uav_spray_2025", "uav_fert_cond_spray", "tr_hstd", "noreas_ridge"]].dropna(subset=[v]).copy()
        if len(sub) < 20:
            continue
        sub["q"] = pd.qcut(sub[v], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
        q_rows = []
        for qlab, grp in sub.groupby("q", observed=False):
            q_rows.append(
                {
                    "quartile": str(qlab),
                    "n": int(len(grp)),
                    "x_mean": r6(grp[v].mean()),
                    "uav_fert_2025": r6(grp["uav_fert_2025"].mean()),
                    "uav_spray_2025": r6(grp["uav_spray_2025"].mean()),
                    "uav_fert_cond_spray": r6(grp["uav_fert_cond_spray"].mean()),
                    "tr_hstd": r6(grp["tr_hstd"].mean()),
                    "noreas_ridge": r6(grp["noreas_ridge"].mean()),
                }
            )
        quartiles[v] = q_rows

    # 3. Primary Regressions
    hh_ctrls = [
        "age", "edu", "hh_agrilabor", "coop",
        "hire_diff", "willing_newtech", "tr_dist_home_km", "tr_rent_price",
    ]
    supply_ctrls = ["dist_nearest_frame_m", "ln1p_frames_1km_2024"]

    focal_xs = [
        "ln_paddy_mu", "paddy_par", "paddy_compactness", "paddy_shape_idx",
        "paddy_rect_fill", "paddy_buf3m_lam_ridge",
        "buf100_lam_ridge", "buf100_paddy_lam_ridge",
        "buf100_ln_n_paddies", "buf100_paddy_density", "buf100_ln_mean_paddy_mu",
        "buf100_mean_par", "buf100_mean_compactness", "buf100_mean_rect_fill",
    ]
    lhs_list = [
        "uav_fert_2025", "uav_spray_2025", "uav_fert_cond_spray",
        "tr_uav_share", "noreas_ridge", "uav_spill_pct", "tr_weed_ridge_times",
    ]

    def run_spec_suite(df_sub, xcols, y, weights_col=None, tag="main"):
        specs = [
            ("M1_raw", xcols, []),
            ("M2_area_town", xcols + ["ln_tr_area"], ["town_id"]),
            ("M3_hh_ctrl", xcols + ["ln_tr_area"] + hh_ctrls, ["town_id"]),
            ("M4_village_fe", xcols + ["ln_tr_area"] + hh_ctrls, ["village_id"]),
            ("M5_supply_town", xcols + ["ln_tr_area"] + hh_ctrls + supply_ctrls, ["town_id"]),
            ("M5b_supply_village", xcols + ["ln_tr_area"] + hh_ctrls + supply_ctrls, ["village_id"]),
        ]
        out = []
        for mname, xc, fe in specs:
            res = run_ols_dual_se(
                df_sub, y, xc, fe_cols=fe, cluster_col="village_id", weights_col=weights_col,
                label=f"{tag}:{mname}:{y}~{'+'.join(xcols)}",
            )
            res["model"] = mname
            res["focal_x"] = xcols[0] if len(xcols) == 1 else "+".join(xcols)
            out.append(res)
        return out

    primary_regs = []
    for fx in focal_xs:
        for y in lhs_list:
            primary_regs.extend(run_spec_suite(main_df, [fx], y, tag="main"))

    # Joint models combining own paddy + 100m buffer metrics
    joint_sets = [
        ("own_size_vs_buf100_size", ["ln_paddy_mu", "buf100_ln_mean_paddy_mu"]),
        ("own_par_vs_buf100_par", ["paddy_par", "buf100_mean_par"]),
        ("own_ridge_vs_buf100_paddy_ridge", ["paddy_buf3m_lam_ridge", "buf100_paddy_lam_ridge"]),
        ("own_compact_vs_buf100_compact", ["paddy_compactness", "buf100_mean_compactness"]),
        ("own_rect_vs_buf100_rect", ["paddy_rect_fill", "buf100_mean_rect_fill"]),
        ("own_scale_ridge_plus_buf100_ridge_dens", ["ln_paddy_mu", "paddy_buf3m_lam_ridge", "buf100_paddy_lam_ridge", "buf100_paddy_density"]),
        ("full_tier1_bundle", ["ln_paddy_mu", "paddy_par", "paddy_buf3m_lam_ridge", "buf100_paddy_lam_ridge", "buf100_ln_n_paddies"]),
    ]
    joint_regs = []
    for jname, jcols in joint_sets:
        for y in lhs_list:
            rows = run_spec_suite(main_df, jcols, y, tag=f"joint:{jname}")
            for r in rows:
                r["joint_name"] = jname
            joint_regs.extend(rows)

    # Sensitivity checks on core focal Xs & core LHS
    sens_xs = [
        "ln_paddy_mu", "paddy_par", "paddy_compactness", "paddy_rect_fill",
        "paddy_buf3m_lam_ridge", "buf100_lam_ridge", "buf100_paddy_lam_ridge",
        "buf100_ln_n_paddies", "buf100_paddy_density", "buf100_ln_mean_paddy_mu",
        "buf100_mean_par", "buf100_mean_compactness",
    ]
    sens_lhs = ["uav_fert_2025", "uav_spray_2025", "uav_fert_cond_spray", "tr_uav_share", "noreas_ridge", "tr_weed_ridge_times"]
    sens_valid80, sens_exact0, sens_ipw = [], [], []
    for fx in sens_xs:
        for y in sens_lhs:
            sens_valid80.extend(run_spec_suite(sens80_df, [fx], y, tag="valid80"))
            sens_exact0.extend(run_spec_suite(exact0_df, [fx], y, tag="exact0"))
            sens_ipw.extend(run_spec_suite(main_ipw_df, [fx], y, weights_col="ipw_w", tag="ipw"))

    # r2 / r4 radii sensitivity
    sens_radii = []
    for fx in [
        "buf100_ln_n_paddies_r2", "buf100_paddy_density_r2", "buf100_ln_mean_paddy_mu_r2",
        "buf100_ln_n_paddies_r4", "buf100_paddy_density_r4", "buf100_ln_mean_paddy_mu_r4",
    ]:
        for y in sens_lhs:
            sens_radii.extend(run_spec_suite(main_df, [fx], y, tag="radii"))

    # tr_hstd physical validation regressions (Y = physical paddy metrics, X = tr_hstd)
    hstd_validation = []
    for phys_y in [
        "ln_paddy_mu", "paddy_par", "paddy_compactness", "paddy_rect_fill",
        "paddy_buf3m_lam_ridge", "buf100_paddy_lam_ridge", "buf100_paddy_density",
        "buf100_ln_mean_paddy_mu", "buf100_mean_par", "buf100_mean_compactness",
    ]:
        for mname, xc, fe in [
            ("M1_raw", ["tr_hstd"], []),
            ("M2_area_town", ["tr_hstd", "ln_tr_area"], ["town_id"]),
            ("M3_hh_ctrl", ["tr_hstd", "ln_tr_area"] + hh_ctrls, ["town_id"]),
            ("M4_village_fe", ["tr_hstd", "ln_tr_area"] + hh_ctrls, ["village_id"]),
        ]:
            res = run_ols_dual_se(main_df, phys_y, xc, fe_cols=fe, cluster_col="village_id", label=f"hstd:{mname}:{phys_y}~tr_hstd")
            res["model"] = mname
            hstd_validation.append(res)

    payload = {
        "sample_counts": {
            "total_survey_hh": int(len(df)),
            "signin_matched_hh": int((df["signin_matched"] == 1).sum()),
            "tier1_eligible_hh": int(len(elig)),
            "buf100_valid_any_hh": int((elig["buf100_valid_frac"] > 0).sum()),
            "buf100_valid50_hh": int((elig["buf100_valid_frac"] >= 0.5).sum()),
            "buf100_valid80_hh": int((elig["buf100_valid_frac"] >= 0.8).sum()),
            "paddy_found_hh": int((elig["paddy_found_flag"] == 1).sum()),
            "tier1_main_hh": int(len(main_df)),
            "tier1_valid80_hh": int(len(sens80_df)),
            "tier1_exact0_hh": int(len(exact0_df)),
            "paddy_exact_inside_hh": int((main_df["paddy_exact_inside_flag"] == 1).sum()),
            "paddy_touch_165_hh": int((main_df["paddy_touch_165_flag"] == 1).sum()),
            "n_unique_own_paddies_total": int(elig["n_unique_own_paddies"].sum()),
            "n_unique_own_paddies_main": int(main_df["n_unique_own_paddies"].sum()),
        },
        "ipw_diagnostics": ipw_info,
        "selection_checks": selection_checks,
        "descriptive_overall": desc_overall,
        "group_diffs": group_diffs,
        "quartiles": quartiles,
        "primary_regressions": primary_regs,
        "joint_models": joint_regs,
        "sensitivity_valid80": sens_valid80,
        "sensitivity_exact0": sens_exact0,
        "sensitivity_ipw": sens_ipw,
        "sensitivity_radii_r2_r4": sens_radii,
        "tr_hstd_physical_validation": hstd_validation,
    }

    reg_path = OUT / "tier1_paddy_reg_results.json"
    reg_str = json.dumps(to_py(payload), ensure_ascii=False, indent=2)
    assert not re.search(r"(?<![.\d])1[3-9]\d{9}(?![.\d])", reg_str), "Phone leak in reg JSON!"
    reg_path.write_text(reg_str, encoding="utf-8")
    print(f"  Saved {reg_path.name} ({reg_path.stat().st_size / 1024:.1f} KB).")
    return payload


if __name__ == "__main__":
    df_hh, tier1_df = build_tier1_features()
    payload = run_econometrics(df_hh, tier1_df)
    print("\n=== DONE! Sample Counts ===")
    print(json.dumps(payload["sample_counts"], indent=2))
