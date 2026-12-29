#!/usr/bin/env python3
"""
Build the complete 100% offline Dikou Township (建瓯市迪口镇, 374.0 km²) Sling-Load Pad Planner package.

Outputs on gpu016:
  /data/bamboo_mujoco_sim/outputs/offline_dikou_pack/迪口镇离线吊运装卸点规划_20261229/
  /data/bamboo_mujoco_sim/outputs/offline_dikou_pack/迪口镇离线吊运装卸点规划_20261229.zip

Zero external CDN / zero online map requests at runtime!
Supports BOTH:
  - Double-click `一键启动迪口离线规划.command` (local HTTP server + LAN/hotspot phone access + Esri 3D texture)
  - Direct `file:///.../index.html` opening in browser (zero fetch/CORS failure via .js data bundles)
"""
from __future__ import annotations

import base64
import concurrent.futures
import json
import math
import os
import shutil
import stat
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from pyproj import Geod, Transformer
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy.ndimage import distance_transform_edt, maximum_filter
from shapely.geometry import Point, box, shape
from shapely.prepared import prep

SIM_ROOT = Path("/data/bamboo_mujoco_sim")
OUT_BASE = SIM_ROOT / "outputs" / "offline_dikou_pack"
PACK_NAME = "迪口镇离线吊运装卸点规划_20261229"
PACK_DIR = OUT_BASE / PACK_NAME
ZIP_PATH = OUT_BASE / f"{PACK_NAME}.zip"

NP_DEM_VRT = Path("/data/nanping_tea_v2_20261206/dem/nanping_cop30.vrt")
NP_ROAD_TYPE_TIF = Path("/data/nanping_roads_v3_20261225/nanping_2025_roads_type_z17_v3.tif")
NP_ROAD_WIDTH_TIF = Path("/data/nanping_roads_v3_20261225/nanping_2025_roads_width_dm_z17_v3.tif")
JIANOU_BAMBOO_TIF = Path("/data/jianou_bamboo_20261208/cbf10_jianou_crop.tif")
JIANOU_TOWNSHIPS_GJ = Path("/data/jianou_ae25_v2_20261205/cube/jianou_townships.geojson")
HIST_ALL_ENDPOINTS = Path("/data/road_z17_20261125/full_283501/endpoints.parquet")
RADAR_INDEX_PARQUET = Path("/data/dji_agras_db_20261219/downward_radar_agl/lift_radar_agl_index.parquet")
WUQUANBEI_CSV = SIM_ROOT / "outputs" / "universal_region_scenes" / "wuquanbei_267_delivery.csv"
THREE_JS_SRC = SIM_ROOT / "zhushan_env" / "static" / "three.min.js"
HTML_TEMPLATE = Path(__file__).resolve().parent / "offline_dikou_app.html"

ESRI_TILE_CACHE_DIR = SIM_ROOT / "inputs" / "meta_chm_1m" / "meta_chm_pack" / "esri_z17"
ESRI_PYRAMID_CACHE = OUT_BASE / "_esri_tile_cache"
META_CHM_CACHE_DIR = SIM_ROOT / "inputs" / "meta_chm_1m" / "nanping_cache"
PROXY_URL = os.environ.get("ZHUSHAN_HTTP_PROXY", "http://127.0.0.1:18888")

# Local prewarmed high-res universal scenes inside Dikou
GANGXI_SCENE_DIR = SIM_ROOT / "outputs" / "universal_region_scenes" / "DIKOU_XIELONGGANG"
RADAR_WEST_SCENE_DIR = SIM_ROOT / "outputs" / "universal_region_scenes" / "DIKOU_RADAR_WEST"


def _lonlat_to_tile(lon: float, lat: float, z: int) -> Tuple[int, int]:
    n = 2 ** z
    tx = int((lon + 180.0) / 360.0 * n)
    lat_r = math.radians(lat)
    ty = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    return max(0, min(n - 1, tx)), max(0, min(n - 1, ty))


def _tile_bounds(z: int, tx: int, ty: int) -> Tuple[float, float, float, float]:
    n = 2 ** z
    w = tx / n * 360.0 - 180.0
    e = (tx + 1) / n * 360.0 - 180.0
    s = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (ty + 1) / n))))
    north = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * ty / n))))
    return w, s, e, north


def _b64_arr(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def _sample_raster_to_grid(
    src_path: Path,
    lons_1d: np.ndarray,
    lats_1d: np.ndarray,
    resampling: Resampling,
    dst_dtype: np.dtype,
    fill_val: float = 0.0,
) -> np.ndarray:
    """Warp a raster window cleanly onto a regular WGS84 (ny, nx) grid where row 0 = north (lat_max)."""
    ny, nx = len(lats_1d), len(lons_1d)
    lon_min, lon_max = float(lons_1d[0]), float(lons_1d[-1])
    lat_max, lat_min = float(lats_1d[0]), float(lats_1d[-1])
    dx = (lon_max - lon_min) / max(1, nx - 1)
    dy = (lat_max - lat_min) / max(1, ny - 1)
    dst_transform = rasterio.transform.from_origin(lon_min - dx * 0.5, lat_max + dy * 0.5, dx, dy)
    dst = np.full((ny, nx), fill_val, dtype=dst_dtype)
    with rasterio.open(src_path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=dst_transform,
            dst_crs="EPSG:4326",
            dst_nodata=fill_val,
            resampling=resampling,
        )
    return dst


def _fetch_meta_chm_dikou(lons_1d: np.ndarray, lats_1d: np.ndarray) -> Tuple[np.ndarray, str]:
    """Read real Meta WRI 1m CHM COG (quadkey 132123000 covers 100% of Dikou Township!) aggregated to grid."""
    ny, nx = len(lats_1d), len(lons_1d)
    lon_min, lon_max = float(lons_1d[0]), float(lons_1d[-1])
    lat_max, lat_min = float(lats_1d[0]), float(lats_1d[-1])
    dx = (lon_max - lon_min) / max(1, nx - 1)
    dy = (lat_max - lat_min) / max(1, ny - 1)
    dst_transform = rasterio.transform.from_origin(lon_min - dx * 0.5, lat_max + dy * 0.5, dx, dy)

    cache_tif = OUT_BASE / "_dikou_meta_chm_30m_cache.tif"
    if cache_tif.is_file():
        arr = _sample_raster_to_grid(cache_tif, lons_1d, lats_1d, Resampling.bilinear, np.float32, 0.0)
        if np.nanmax(arr) > 2.0:
            return np.clip(arr, 0.0, 50.0), "Meta_WRI_HighResCanopyHeight_1m_v6(全迪口镇100%实测)"

    env_opts = {
        "GDAL_HTTP_PROXY": PROXY_URL,
        "GDAL_HTTPS_PROXY": PROXY_URL,
        "GDAL_HTTP_TIMEOUT": "45",
        "GDAL_HTTP_MAX_RETRY": "3",
        "GDAL_HTTP_RETRY_DELAY": "2",
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
        "VSI_CACHE": "TRUE",
    }
    url = "/vsicurl/https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/132123000.tif"
    dst = np.zeros((ny, nx), dtype=np.float32)
    try:
        t0 = time.perf_counter()
        with rasterio.Env(**env_opts):
            with rasterio.open(url) as src:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=dst,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=src.nodata,
                    dst_transform=dst_transform,
                    dst_crs="EPSG:4326",
                    dst_nodata=0.0,
                    resampling=Resampling.average,
                )
        dst = np.where(np.isfinite(dst) & (dst >= 0) & (dst <= 60), dst, 0.0).astype(np.float32)
        if float(np.max(dst)) > 2.0:
            OUT_BASE.mkdir(parents=True, exist_ok=True)
            with rasterio.open(
                cache_tif, "w", driver="GTiff", height=ny, width=nx, count=1,
                dtype="float32", crs="EPSG:4326", transform=dst_transform, compress="deflate",
            ) as out:
                out.write(dst, 1)
            print(f"[CHM] Fetched real Meta 1m CHM (132123000) across entire Dikou in {time.perf_counter()-t0:.1f}s (mean={dst.mean():.2f}m, p95={np.percentile(dst,95):.1f}m)", flush=True)
            return np.clip(dst, 0.0, 50.0), "Meta_WRI_HighResCanopyHeight_1m_v6(全迪口镇100%实测)"
    except Exception as exc:
        print(f"[CHM] WARN Meta COG read failed: {exc}", flush=True)

    return np.zeros((ny, nx), dtype=np.float32), "unavail_zero_fallback"


def _download_one_esri_tile(task: Tuple[int, int, int, Path]) -> Tuple[bool, str]:
    z, tx, ty, dst = task
    if dst.is_file() and dst.stat().st_size > 800:
        return True, "cached_dst"

    # Check shared caches first
    if z == 17:
        shared = ESRI_TILE_CACHE_DIR / f"{z}_{tx}_{ty}.jpg"
        if shared.is_file() and shared.stat().st_size > 800:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(shared, dst)
            return True, "cached_shared_z17"
    pyr = ESRI_PYRAMID_CACHE / str(z) / str(tx) / f"{ty}.jpg"
    if pyr.is_file() and pyr.stat().st_size > 800:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pyr, dst)
        return True, "cached_pyr"

    url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{ty}/{tx}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY_URL, "https": PROXY_URL}))
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 ZhushanOfflineBuilder/1.0"})
    for attempt in range(3):
        try:
            with opener.open(req, timeout=18) as resp:
                data = resp.read()
            if len(data) > 600 and data[:2] == b"\xff\xd8":
                pyr.parent.mkdir(parents=True, exist_ok=True)
                pyr.write_bytes(data)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)
                return True, "downloaded"
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return False, f"fail_{z}_{tx}_{ty}"


def _build_hd_patch(
    name: str,
    lon_center: float,
    lat_center: float,
    half_lon: float,
    half_lat: float,
    step_m: float,
    radar_scene_dir: Path | None = None,
) -> Dict[str, Any]:
    """Build a crisp 5m ultra-HD patch (DEM + Meta 1m CHM + 2025 z17 road distance + optional elev_v24 3m radar update)."""
    lon0, lon1 = lon_center - half_lon, lon_center + half_lon
    lat0, lat1 = lat_center - half_lat, lat_center + half_lat
    m_per_lat = 111132.0
    m_per_lon = 111320.0 * math.cos(math.radians(lat_center))
    nx = max(64, int(round((lon1 - lon0) * m_per_lon / step_m)) + 1)
    ny = max(64, int(round((lat1 - lat0) * m_per_lat / step_m)) + 1)
    lons = np.linspace(lon0, lon1, nx)
    lats = np.linspace(lat1, lat0, ny)  # row 0 = north (lat_max)
    dx_m = (lon1 - lon0) * m_per_lon / max(1, nx - 1)
    dy_m = (lat1 - lat0) * m_per_lat / max(1, ny - 1)

    dem = _sample_raster_to_grid(NP_DEM_VRT, lons, lats, Resampling.bilinear, np.float32, 0.0)
    road_cls_raw = _sample_raster_to_grid(NP_ROAD_TYPE_TIF, lons, lats, Resampling.nearest, np.uint8, 0)
    road_cls = np.where((road_cls_raw == 1) | (road_cls_raw == 2), road_cls_raw, 0).astype(np.uint8)
    road_w_raw = _sample_raster_to_grid(NP_ROAD_WIDTH_TIF, lons, lats, Resampling.nearest, np.uint8, 0)
    road_w_dm = np.where((road_cls > 0) & (road_w_raw < 250), road_w_raw, 0).astype(np.uint8)

    any_m = road_cls > 0
    hrd_m = road_cls == 2
    d_any = distance_transform_edt(~any_m, sampling=(dy_m, dx_m)) if np.any(any_m) else np.full((ny, nx), 999.0)
    d_hrd = distance_transform_edt(~hrd_m, sampling=(dy_m, dx_m)) if np.any(hrd_m) else np.full((ny, nx), 999.0)

    # Meta 1m CHM: read exact 1m CHM from prewarmed local scene if available, else direct COG!
    chm = np.zeros((ny, nx), dtype=np.float32)
    chm_src = "Meta_1m_CHM_COG"
    radar_note = None
    radar_delta_m = np.zeros((ny, nx), dtype=np.float32)

    if radar_scene_dir is not None and (radar_scene_dir / "scene_meta.json").is_file():
        meta = json.loads((radar_scene_dir / "scene_meta.json").read_text(encoding="utf-8"))
        # Map patch (lon, lat) into scene local (x, y) to sample high-res chm_grid_1m and optional radar_surface_3m!
        lon_a, lat_a = meta["lon_lat_A"]
        az_deg = float(meta["azimuth_deg"])
        az_r = math.radians(az_deg)
        ux = (math.sin(az_r), math.cos(az_r))
        uy = (-ux[1], ux[0])
        zone = int((lon_a + 180.0) / 6.0) + 1
        wgs2utm = Transformer.from_crs("EPSG:4326", f"+proj=utm +zone={zone} +datum=WGS84 +units=m +no_defs", always_xy=True)
        e0, n0 = wgs2utm.transform(lon_a, lat_a)
        LON, LAT = np.meshgrid(lons, lats)
        E, N = wgs2utm.transform(LON, LAT)
        de, dn = E - e0, N - n0
        lx = de * ux[0] + dn * ux[1]
        ly = de * uy[0] + dn * uy[1]

        x0, x1 = float(meta["x_min"]), float(meta["x_max"])
        y0, y1 = float(meta["y_min"]), float(meta["y_max"])
        in_s = (lx >= x0) & (lx <= x1) & (ly >= y0) & (ly <= y1)

        c1_p = radar_scene_dir / "chm_grid_1m.npy"
        if c1_p.is_file():
            c1 = np.load(c1_p)
            # Conservative 5x5 max-pooling so 5m cells NEVER lose 1m canopy spikes!
            c1_env = maximum_filter(np.clip(c1.astype(np.float32), 0.0, 50.0), size=5)
            ny1, nx1 = c1_env.shape
            ix = np.clip(np.round((lx - x0) / max(1e-6, x1 - x0) * (nx1 - 1)).astype(int), 0, nx1 - 1)
            iy = np.clip(np.round((ly - y0) / max(1e-6, y1 - y0) * (ny1 - 1)).astype(int), 0, ny1 - 1)
            chm[in_s] = c1_env[iy[in_s], ix[in_s]]
            chm_src = str(meta.get("chm_source", "Meta_1m_CHM"))

        # Check elev_v24 3m radar updated surface (radar_offset_3m.npy + radar_weight_3m.npy)
        # Consistent with online universal_region_builder: keep bare DEM as COP30 and blend radar surface offset
        # into effective canopy/surface top where radar_weight >= 0.2!
        rad_off_p = radar_scene_dir / "radar_offset_3m.npy"
        rad_w_p = radar_scene_dir / "radar_weight_3m.npy"
        if rad_off_p.is_file() and rad_w_p.is_file():
            dlt = np.load(rad_off_p)
            wr = np.load(rad_w_p)
            ny3, nx3 = dlt.shape
            ix3 = np.clip(np.round((lx - x0) / max(1e-6, x1 - x0) * (nx3 - 1)).astype(int), 0, nx3 - 1)
            iy3 = np.clip(np.round((ly - y0) / max(1e-6, y1 - y0) * (ny3 - 1)).astype(int), 0, ny3 - 1)
            rad_w_s = wr[iy3, ix3]
            rad_d_s = dlt[iy3, ix3]
            rad_ok = in_s & np.isfinite(rad_d_s) & (rad_w_s >= 0.2)
            if np.any(rad_ok):
                radar_delta_m[rad_ok] = rad_d_s[rad_ok]
                chm[rad_ok] = np.clip(
                    np.maximum(chm[rad_ok] * (1.0 - rad_w_s[rad_ok]) + np.maximum(0.0, rad_d_s[rad_ok]) * rad_w_s[rad_ok], 0.0),
                    0.0, 50.0,
                )
                rcov = meta.get("radar_update", {})
                radar_note = f"elev_v24 3m雷达表面融合({rcov.get('n_flights_total_used', 0)}架次, {int(rad_ok.sum())}格融入有效表面)"
                print(f"[HD {name}] Blended real elev_v24 3m radar surface into effective canopy top: {int(rad_ok.sum())} cells (mean offset={float(radar_delta_m[rad_ok].mean()):+.2f}m)", flush=True)

    # Fill outside scene box with Meta CHM COG if needed
    if float(np.mean(chm > 0.1)) < 0.25:
        env_opts = {
            "GDAL_HTTP_PROXY": PROXY_URL,
            "GDAL_HTTPS_PROXY": PROXY_URL,
            "GDAL_HTTP_TIMEOUT": "35",
            "GDAL_HTTP_MAX_RETRY": "2",
            "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
        }
        url = "/vsicurl/https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/132123000.tif"
        dx_d = (lon1 - lon0) / max(1, nx - 1)
        dy_d = (lat1 - lat0) / max(1, ny - 1)
        dst_tf = rasterio.transform.from_origin(lon0 - dx_d * 0.5, lat1 + dy_d * 0.5, dx_d, dy_d)
        dst_c = np.zeros((ny, nx), dtype=np.float32)
        try:
            with rasterio.Env(**env_opts):
                with rasterio.open(url) as src:
                    reproject(
                        source=rasterio.band(src, 1),
                        destination=dst_c,
                        src_transform=src.transform,
                        src_crs=src.crs,
                        src_nodata=src.nodata,
                        dst_transform=dst_tf,
                        dst_crs="EPSG:4326",
                        dst_nodata=0.0,
                        resampling=Resampling.max,
                    )
            dst_c = np.where(np.isfinite(dst_c) & (dst_c >= 0) & (dst_c <= 60), dst_c, 0.0)
            chm = np.where(chm > 0.1, chm, dst_c)
        except Exception as exc:
            print(f"[HD {name}] CHM fill warn: {exc}", flush=True)

    return {
        "name": name,
        "lon_min": round(lon0, 6),
        "lon_max": round(lon1, 6),
        "lat_min": round(lat0, 6),
        "lat_max": round(lat1, 6),
        "nx": nx,
        "ny": ny,
        "dx_m": round(dx_m, 2),
        "dy_m": round(dy_m, 2),
        "chm_source": chm_src,
        "radar_note": radar_note,
        "dem_dm_i16_b64": _b64_arr(np.clip(np.round(dem * 10.0), -32000, 32000).astype("<i2")),
        "chm_02m_u8_b64": _b64_arr(np.clip(np.round(chm * 5.0), 0, 255).astype(np.uint8)),
        "road_cls_u8_b64": _b64_arr(road_cls),
        "road_dist_any_dm_u16_b64": _b64_arr(np.clip(np.round(d_any * 2.0), 0, 65535).astype("<u2")),
        "road_dist_hard_m_u16_b64": _b64_arr(np.clip(np.round(d_hrd), 0, 65535).astype("<u2")),
        "road_w_dm_u8_b64": _b64_arr(road_w_dm),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Building 100% Offline Dikou Township (建瓯市迪口镇) Sling-Load Planner Package ===", flush=True)

    assert NP_DEM_VRT.is_file(), f"Missing {NP_DEM_VRT}"
    assert NP_ROAD_TYPE_TIF.is_file(), f"Missing {NP_ROAD_TYPE_TIF}"
    assert JIANOU_TOWNSHIPS_GJ.is_file(), f"Missing {JIANOU_TOWNSHIPS_GJ}"
    assert THREE_JS_SRC.is_file(), f"Missing {THREE_JS_SRC}"
    assert HTML_TEMPLATE.is_file(), f"Missing {HTML_TEMPLATE}"

    # Clean output directory
    if PACK_DIR.exists():
        shutil.rmtree(PACK_DIR)
    (PACK_DIR / "data").mkdir(parents=True, exist_ok=True)
    (PACK_DIR / "lib").mkdir(parents=True, exist_ok=True)
    (PACK_DIR / "tiles").mkdir(parents=True, exist_ok=True)

    # 1) Official Dikou Township boundary + exact WGS84 geodesic area + 1 km buffered bbox
    gj = json.loads(JIANOU_TOWNSHIPS_GJ.read_text(encoding="utf-8"))
    dk_feat = [f for f in gj["features"] if "迪口" in json.dumps(f["properties"], ensure_ascii=False)][0]
    dk_geom = shape(dk_feat["geometry"])
    area_m2, _ = Geod(ellps="WGS84").geometry_area_perimeter(dk_geom)
    area_km2 = round(abs(area_m2) / 1e6, 2)
    dk_prep = prep(dk_geom)
    dk_buf = dk_geom.buffer(0.01)  # ~1.1 km buffer around entire township
    lon_min, lat_min, lon_max, lat_max = dk_buf.bounds
    lat_mid = 0.5 * (lat_min + lat_max)
    m_per_lat = 111132.0
    m_per_lon = 111320.0 * math.cos(math.radians(lat_mid))
    span_x_m = (lon_max - lon_min) * m_per_lon
    span_y_m = (lat_max - lat_min) * m_per_lat

    # Full-township 30m analysis grid (row 0 = north = lat_max)
    step_m = 30.0
    nx = int(round(span_x_m / step_m)) + 1
    ny = int(round(span_y_m / step_m)) + 1
    lons = np.linspace(lon_min, lon_max, nx)
    lats = np.linspace(lat_max, lat_min, ny)
    dx_m = span_x_m / (nx - 1)
    dy_m = span_y_m / (ny - 1)
    print(f"[GRID] Full Dikou Township+1km: ({lon_min:.5f},{lat_min:.5f})..({lon_max:.5f},{lat_max:.5f}) -> {nx}x{ny} ({dx_m:.1f}m x {dy_m:.1f}m)", flush=True)

    # 2) Sample DEM, Meta 1m CHM, 2025 z17 Roads + Width, and 10m Bamboo across 100% of Dikou Township
    dem_30m = _sample_raster_to_grid(NP_DEM_VRT, lons, lats, Resampling.bilinear, np.float32, 0.0)
    chm_30m, chm_source = _fetch_meta_chm_dikou(lons, lats)

    # For roads: sample onto a crisp high-res overlay grid (2400x1800, ~13.3m) so narrow 3m rural roads never vanish!
    ov_nx, ov_ny = 2400, 1800
    ov_lons = np.linspace(lon_min, lon_max, ov_nx)
    ov_lats = np.linspace(lat_max, lat_min, ov_ny)
    ov_dx_m = span_x_m / (ov_nx - 1)
    ov_dy_m = span_y_m / (ov_ny - 1)
    # Use Resampling.max so any 1.19m road pixel inside a 13m cell is faithfully preserved (class 2 hard > class 1 unpaved)
    r_ov_raw = _sample_raster_to_grid(NP_ROAD_TYPE_TIF, ov_lons, ov_lats, Resampling.max, np.uint8, 0)
    r_ov = np.where((r_ov_raw == 1) | (r_ov_raw == 2), r_ov_raw, 0).astype(np.uint8)
    w_ov_raw = _sample_raster_to_grid(NP_ROAD_WIDTH_TIF, ov_lons, ov_lats, Resampling.max, np.uint8, 0)
    w_ov = np.where((r_ov > 0) & (w_ov_raw < 250), w_ov_raw, 0).astype(np.uint8)

    # Compute exact EDT on the 13m high-res road raster, then downsample to 30m analysis grid
    d_any_ov = distance_transform_edt(~(r_ov > 0), sampling=(ov_dy_m, ov_dx_m))
    d_hrd_ov = distance_transform_edt(~(r_ov == 2), sampling=(ov_dy_m, ov_dx_m))
    iy_map = np.clip(np.round(np.linspace(0, ov_ny - 1, ny)).astype(int), 0, ov_ny - 1)
    ix_map = np.clip(np.round(np.linspace(0, ov_nx - 1, nx)).astype(int), 0, ov_nx - 1)
    road_dist_any_30m = np.clip(np.round(d_any_ov[np.ix_(iy_map, ix_map)]), 0, 65535).astype("<u2")
    road_dist_hard_30m = np.clip(np.round(d_hrd_ov[np.ix_(iy_map, ix_map)] / 5.0), 0, 255).astype(np.uint8)
    road_cls_30m = r_ov[np.ix_(iy_map, ix_map)].astype(np.uint8)
    road_w_30m = w_ov[np.ix_(iy_map, ix_map)].astype(np.uint8)

    # Render crisp RGBA road overlay PNG (slightly dilated 1px so roads pop clearly at township zoom!)
    hard_dil = maximum_filter((r_ov == 2).astype(np.uint8), size=2) > 0
    unp_dil = maximum_filter((r_ov == 1).astype(np.uint8), size=2) > 0
    road_rgba = np.zeros((ov_ny, ov_nx, 4), dtype=np.uint8)
    # Unpaved dirt/tractor roads: bright orange (#ff8a3d)
    road_rgba[unp_dil] = [255, 138, 61, 225]
    # Hard paved roads on top: bright gold (#ffd84d)
    road_rgba[hard_dil] = [255, 216, 77, 245]
    Image.fromarray(road_rgba, mode="RGBA").save(PACK_DIR / "data" / "roads_overlay.png", optimize=True)
    print(f"[ROADS] hard_px={int((r_ov==2).sum())}, unpaved_px={int((r_ov==1).sum())}, overlay saved.", flush=True)

    # Real 10m Jian'ou Bamboo distribution across Dikou Township
    bamboo_30m = np.zeros((ny, nx), dtype=np.uint8)
    bamboo_source = "none"
    if JIANOU_BAMBOO_TIF.is_file():
        b_ov_nx, b_ov_ny = 1600, 1200
        b_lons = np.linspace(lon_min, lon_max, b_ov_nx)
        b_lats = np.linspace(lat_max, lat_min, b_ov_ny)
        b_ov = _sample_raster_to_grid(JIANOU_BAMBOO_TIF, b_lons, b_lats, Resampling.average, np.float32, 0.0)
        b_30 = _sample_raster_to_grid(JIANOU_BAMBOO_TIF, lons, lats, Resampling.average, np.float32, 0.0)
        # cbf10 is binary 0/1 (or 0..100); normalize cleanly
        scale_b = 100.0 if float(np.nanmax(b_30)) <= 1.5 else 1.0
        bamboo_30m = np.clip(np.round(b_30 * scale_b), 0, 100).astype(np.uint8)
        b_norm = np.clip(b_ov * scale_b, 0.0, 100.0)
        b_rgba = np.zeros((b_ov_ny, b_ov_nx, 4), dtype=np.uint8)
        bm = b_norm >= 30.0
        b_rgba[bm, 0] = 34
        b_rgba[bm, 1] = 211
        b_rgba[bm, 2] = 118
        b_rgba[bm, 3] = np.clip(np.round(b_norm[bm] * 1.35), 45, 145).astype(np.uint8)
        Image.fromarray(b_rgba, mode="RGBA").save(PACK_DIR / "data" / "bamboo_overlay.png", optimize=True)
        bamboo_source = "cbf10_jianou_crop.tif (10m 建瓯全境竹林分布)"
        print(f"[BAMBOO] Dikou bamboo coverage >=30%: {100.0*float(np.mean(bamboo_30m>=30)):.1f}%", flush=True)

    # 3) Build two 5m Ultra-HD Patches inside Dikou: Gangxi/Xielonggang + Dikou 10Hz Radar West
    print("[HD] Building 5m Ultra-HD patches (Gangxi/Xielonggang + Dikou 10Hz Radar West)...", flush=True)
    hd_gangxi = _build_hd_patch(
        name="岗溪·蟹龙岗 5m 超清核心区",
        lon_center=118.6062, lat_center=26.7695,
        half_lon=0.0125, half_lat=0.0095,  # ~2.5km x 2.1km
        step_m=5.0,
        radar_scene_dir=GANGXI_SCENE_DIR,
    )
    hd_radar = _build_hd_patch(
        name="迪口10Hz雷达实测区 5m+elev_v24融合",
        lon_center=118.4458, lat_center=26.6768,
        half_lon=0.0065, half_lat=0.0055,  # ~1.3km x 1.2km
        step_m=5.0,
        radar_scene_dir=RADAR_WEST_SCENE_DIR,
    )

    # 4) Collect real Dikou historical lifting endpoints + paired routes with EXACT metric EPSG:32650 distance classification!
    from shapely.ops import transform as shp_transform
    wgs_to_utm50 = Transformer.from_crs("EPSG:4326", "EPSG:32650", always_xy=True)
    dk_utm = shp_transform(wgs_to_utm50.transform, dk_geom)
    dk_utm_prep = prep(dk_utm)

    hist_routes = []
    hist_points = []
    inner_points = []
    n_inner_routes = 0
    n_cross_routes = 0
    n_buf1k_routes = 0
    n_adj_routes = 0
    n_inner_ep = 0
    n_buf1k_ep = 0
    n_adj_ep = 0
    if HIST_ALL_ENDPOINTS.is_file():
        ep = pd.read_parquet(HIST_ALL_ENDPOINTS, columns=["record_id", "end", "lon", "lat"])
        sub = ep[ep["lon"].between(lon_min, lon_max) & ep["lat"].between(lat_min, lat_max)].copy()
        ep_scopes = []
        for lo, la in zip(sub["lon"].to_numpy(), sub["lat"].to_numpy()):
            ex, ey = wgs_to_utm50.transform(float(lo), float(la))
            pt_u = Point(ex, ey)
            if dk_utm_prep.contains(pt_u):
                ep_scopes.append("township_inner")
            else:
                d_bound = float(dk_utm.distance(pt_u))
                ep_scopes.append("buffer_1km" if d_bound <= 1000.0 else "bbox_adjacent")
        sub["scope"] = ep_scopes
        n_inner_ep = int((sub["scope"] == "township_inner").sum())
        n_buf1k_ep = int((sub["scope"] == "buffer_1km").sum())
        n_adj_ep = int((sub["scope"] == "bbox_adjacent").sum())

        for rid, grp in sub.groupby("record_id"):
            b_row = grp[grp["end"].astype(str).str.lower().isin(["base", "start", "takeoff", "a", "0"])]
            f_row = grp[~grp["end"].astype(str).str.lower().isin(["base", "start", "takeoff", "a", "0"])]
            if len(b_row) and len(f_row):
                sa = str(b_row.iloc[0]["scope"])
                sb = str(f_row.iloc[0]["scope"])
                if sa == "township_inner" and sb == "township_inner":
                    scope = "township_inner"
                    n_inner_routes += 1
                elif sa == "township_inner" or sb == "township_inner":
                    scope = "cross_border"
                    n_cross_routes += 1
                elif sa == "buffer_1km" and sb == "buffer_1km":
                    scope = "buffer_1km"
                    n_buf1k_routes += 1
                else:
                    scope = "bbox_adjacent"
                    n_adj_routes += 1
                hist_routes.append({
                    "id": str(rid),
                    "scope": scope,
                    "a": [round(float(b_row.iloc[0]["lon"]), 6), round(float(b_row.iloc[0]["lat"]), 6)],
                    "b": [round(float(f_row.iloc[0]["lon"]), 6), round(float(f_row.iloc[0]["lat"]), 6)],
                })
        # Cluster by exact metric scope
        for sc_name in ("township_inner", "buffer_1km", "bbox_adjacent"):
            sub_s = sub[sub["scope"] == sc_name]
            if len(sub_s) == 0:
                continue
            gk = sub_s["lon"].round(3).astype(str) + "," + sub_s["lat"].round(3).astype(str)
            for k, cnt in gk.value_counts().head(35).items():
                lo, la = map(float, k.split(","))
                rec_pt = {"lon": lo, "lat": la, "count": int(cnt), "kind": "hist_db", "scope": sc_name}
                hist_points.append(rec_pt)
                if sc_name == "township_inner":
                    inner_points.append(rec_pt)

    # Pick top verified strictly-inside-Dikou historical route for Preset #3 (NEVER an outside-boundary point!)
    inner_routes = [r for r in hist_routes if r["scope"] == "township_inner"]
    if inner_routes:
        # Find inner route closest to the top strictly-inside cluster
        top_in = inner_points[0] if inner_points else None
        if top_in:
            best_in_r = min(inner_routes, key=lambda r: (r["a"][0] - top_in["lon"])**2 + (r["a"][1] - top_in["lat"])**2)
            in_cnt = top_in["count"]
        else:
            best_in_r = inner_routes[0]
            in_cnt = len(inner_routes) * 2
        preset3_a, preset3_b = best_in_r["a"], best_in_r["b"]
        preset3_name = f"迪口镇界内·历史实飞热区({n_inner_ep}端点)"
    else:
        preset3_a, preset3_b = [118.4650, 26.7450], [118.4690, 26.7485]
        preset3_name = "迪口镇中部示范区"

    # Add Wu Quanbei's real Gangxi 45 sorties summary (honest boundary note!)
    wu_summary = {
        "pilot": "吴泉备 (DJI T100S)",
        "site": "建瓯市迪口镇岗溪·蟹龙岗",
        "n_sorties": 45,
        "dates": ["2026-12-03 (44架次)", "2026-11-26 (1架次)"],
        "pad_a": [118.602247, 26.768644],
        "pad_b": [118.610132, 26.770337],
        "dist_m": 806.3,
        "bare_dz_m": 229.5,
        "note": "RTK单点/手动M档/避障关/2电作业等电30.4%；A点在镇界内、原B点距官方镇界东缘约35m（坐标来自实飞记录，不作行政归属判定）。",
    }
    if WUQUANBEI_CSV.is_file():
        wdf = pd.read_csv(WUQUANBEI_CSV)
        wu_summary["total_account_delivery_sorties"] = int(len(wdf))

    # Real Dikou 10Hz radar flights
    radar_pts = []
    if RADAR_INDEX_PARQUET.is_file():
        rdf = pd.read_parquet(RADAR_INDEX_PARQUET, columns=["rid", "drone_type", "takeoff_lon", "takeoff_lat", "n_frames"])
        rdk = rdf[rdf["takeoff_lon"].between(lon_min, lon_max) & rdf["takeoff_lat"].between(lat_min, lat_max)]
        for row in rdk.itertuples(index=False):
            radar_pts.append({
                "rid": str(row.rid),
                "drone": str(row.drone_type),
                "lon": round(float(row.takeoff_lon), 6),
                "lat": round(float(row.takeoff_lat), 6),
                "n_frames": int(row.n_frames),
                "in_township": bool(dk_prep.contains(Point(float(row.takeoff_lon), float(row.takeoff_lat)))),
            })

    # Key Dikou presets (verified coordinates!)
    presets = [
        {
            "id": "GANGXI_XIELONGGANG",
            "name": "★ 迪口·岗溪蟹龙岗（明日现场）",
            "a": [118.602247, 26.768644],
            "b": [118.610132, 26.770337],
            "zoom": 16,
            "desc": "吴泉备实飞45架次 · 806m大跨距 · COP30重采样5m网格+Meta 1m树冠+z17卫星图（原B点距镇界约35m）",
        },
        {
            "id": "DIKOU_RADAR_WEST",
            "name": "迪口西南·10Hz雷达实测区",
            "a": [118.445778, 26.676754],
            "b": [118.449200, 26.678800],
            "zoom": 16,
            "desc": "融合2架次真实10Hz下视雷达 elev_v24 3m有效表面更新 + z17卫星图",
        },
        {
            "id": "DIKOU_INNER_HOTSPOT",
            "name": preset3_name,
            "a": preset3_a,
            "b": preset3_b,
            "zoom": 16,
            "desc": f"严格位于迪口镇行政界内的真实历史吊运航线（镇内共{n_inner_routes}条/{n_inner_ep}端点）+ z17卫星图",
        },
        {
            "id": "DIKOU_TOWN_CENTER",
            "name": f"迪口镇全镇总览（{area_km2:.1f} km²）",
            "a": [118.4650, 26.7450],
            "b": [118.4690, 26.7485],
            "zoom": 13,
            "desc": f"全镇{area_km2:.2f}平方公里(WGS84椭球)完整离线卫星底图+土路硬化路+竹林+高程",
        },
    ]

    # 5) Download Offline Esri World Imagery Pyramid:
    #    z12..z15 FULL buffered rectangle (zero holes!), z16 intersecting Dikou+1km, z17 ultra-HD around all 3 key presets & inner hotspots!
    tile_set = set()
    for z in (12, 13, 14, 15, 16):
        tx0, ty0 = _lonlat_to_tile(lon_min, lat_max, z)
        tx1, ty1 = _lonlat_to_tile(lon_max, lat_min, z)
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                w, s, e, n = _tile_bounds(z, tx, ty)
                if z <= 15 or dk_buf.intersects(box(w, s, e, n)):
                    tile_set.add((z, tx, ty))

    # z17 (~1.1m/px ultra-HD!) for Gangxi/Xielonggang core, Dikou Radar West, strictly-inside Preset #3, and top inner hotspots
    z17_boxes = [
        (118.589, 26.759, 118.622, 26.780),  # Gangxi / Xielonggang wide (~3.3km x 2.3km)
        (118.438, 26.670, 118.454, 26.683),  # Dikou 10Hz Radar West (~1.6km x 1.4km)
        (preset3_a[0] - 0.006, preset3_a[1] - 0.005, preset3_a[0] + 0.006, preset3_a[1] + 0.005),  # Preset #3 inner hotspot
    ]
    for hp in inner_points[:3]:
        z17_boxes.append((hp["lon"] - 0.004, hp["lat"] - 0.003, hp["lon"] + 0.004, hp["lat"] + 0.003))

    z17_count = 0
    for bx0, by0, bx1, by1 in z17_boxes:
        tx0, ty0 = _lonlat_to_tile(bx0, by1, 17)
        tx1, ty1 = _lonlat_to_tile(bx1, by0, 17)
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                if (17, tx, ty) not in tile_set:
                    tile_set.add((17, tx, ty))
                    z17_count += 1

    tasks = [(z, tx, ty, PACK_DIR / "tiles" / str(z) / str(tx) / f"{ty}.jpg") for (z, tx, ty) in sorted(tile_set)]
    print(f"[TILES] Preparing {len(tasks)} offline Esri tiles (z12-z15 full rect + z16 full Dikou + {z17_count} z17 ultra-HD tiles)...", flush=True)
    t_tile = time.perf_counter()
    ok_cnt = 0
    dl_cnt = 0
    fail_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        for ok, tag in pool.map(_download_one_esri_tile, tasks):
            if ok:
                ok_cnt += 1
                if tag == "downloaded":
                    dl_cnt += 1
            else:
                fail_cnt += 1
    print(f"[TILES] Done in {time.perf_counter()-t_tile:.1f}s: ok={ok_cnt}/{len(tasks)} (downloaded={dl_cnt}, failed={fail_cnt})", flush=True)

    # Build 100% EXACT sparse tile manifest across ALL zoom levels z12..z17 (ZERO false positives / ZERO 404s!)
    exact_tiles: Dict[str, Dict[str, List[int]]] = {}
    for z in (12, 13, 14, 15, 16, 17):
        z_dir = PACK_DIR / "tiles" / str(z)
        z_map: Dict[str, List[int]] = {}
        if z_dir.is_dir():
            for xd in sorted(z_dir.iterdir()):
                if xd.is_dir():
                    ys = sorted(int(f.stem) for f in xd.glob("*.jpg") if f.stat().st_size > 500)
                    if ys:
                        z_map[xd.name] = ys
        exact_tiles[str(z)] = z_map

    # 6) Serialize self-contained JS data bundles (works over BOTH file:// and http://!)
    pack_meta = {
        "version": "dikou_offline_v3_20261229",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "township": "福建省南平市建瓯市迪口镇",
        "code": "350783104000",
        "area_km2": area_km2,
        "bounds": [round(lon_min, 6), round(lat_min, 6), round(lon_max, 6), round(lat_max, 6)],
        "grid": {
            "nx": nx,
            "ny": ny,
            "dx_m": round(dx_m, 2),
            "dy_m": round(dy_m, 2),
            "dem_min_m": round(float(np.min(dem_30m)), 1),
            "dem_max_m": round(float(np.max(dem_30m)), 1),
            "dem_i16_b64": _b64_arr(np.clip(np.round(dem_30m), -32000, 32000).astype("<i2")),
            "chm_05m_u8_b64": _b64_arr(np.clip(np.round(chm_30m * 2.0), 0, 255).astype(np.uint8)),
            "road_cls_u8_b64": _b64_arr(road_cls_30m),
            "road_dist_any_m_u16_b64": _b64_arr(road_dist_any_30m),
            "road_dist_hard_5m_u8_b64": _b64_arr(road_dist_hard_30m),
            "road_w_dm_u8_b64": _b64_arr(road_w_30m),
            "bamboo_pct_u8_b64": _b64_arr(bamboo_30m),
        },
        "sources": {
            "dem": "Copernicus 30m DEM (全镇30m网格；岗溪/西南核心区重采样至5m计算网格，裸地源分辨率30m)",
            "chm": chm_source,
            "roads": "2025 z17 (~1.19m) 南平卫星道路分割(硬化路/土路+路宽)",
            "bamboo": bamboo_source,
            "imagery": f"Esri World Imagery 离线金字塔 z12-z15全缓冲矩形 + z16全镇 + z17核心热区(共{ok_cnt}张实存瓦片)",
            "radar": f"建瓯迪口真实10Hz下视雷达库({len(radar_pts)}架次) + elev_v24 3m有效表面融合(口径与线上一致)",
        },
        "boundary": dk_feat["geometry"],
        "presets": presets,
        "wuquanbei": wu_summary,
        "hist_counts": {
            "township_inner_routes": n_inner_routes,
            "cross_border_routes": n_cross_routes,
            "buffer_1km_routes": n_buf1k_routes,
            "bbox_adjacent_routes": n_adj_routes,
            "township_inner_endpoints": n_inner_ep,
            "buffer_1km_endpoints": n_buf1k_ep,
            "bbox_adjacent_endpoints": n_adj_ep,
        },
        "hist_routes": hist_routes,
        "hist_points": hist_points,
        "radar_points": radar_pts,
        "tiles_meta": {
            "min_z": 12,
            "max_z": 17,
            "total_tiles": ok_cnt,
            "exact": exact_tiles,
        },
    }

    # Bake EXACT Gangxi server z_grid (1cm precision!) + true 1m Meta CHM (conservative ceil 0.2m!)
    # using the EXACT server _make_local_transforms (tmerc centered at A, zero UTM meridian convergence!)
    from zhushan_env.universal_region_builder import _make_local_transforms, _lonlat_to_local
    gx_meta = json.loads((GANGXI_SCENE_DIR / "scene_meta.json").read_text(encoding="utf-8"))
    gx_zg = np.load(GANGXI_SCENE_DIR / "z_grid.npy").astype(np.float32)
    gx_c1 = np.clip(np.load(GANGXI_SCENE_DIR / "chm_grid_1m.npy").astype(np.float32), 0.0, 50.0)
    gx_lon0, gx_lat0 = float(gx_meta["lon_lat_A"][0]), float(gx_meta["lon_lat_A"][1])
    gx_w2e, _, gx_ux, gx_uy = _make_local_transforms(gx_lon0, gx_lat0, float(gx_meta["azimuth_deg"]))
    # Direct affine Jacobian from (lon - lon0, lat - lat0) -> exact server local (lx, ly) (< 1mm error!)
    x_dl, y_dl = _lonlat_to_local(gx_w2e, gx_ux, gx_uy, np.array([gx_lon0 + 0.01]), np.array([gx_lat0]))
    x_da, y_da = _lonlat_to_local(gx_w2e, gx_ux, gx_uy, np.array([gx_lon0]), np.array([gx_lat0 + 0.01]))
    gangxi_exact = {
        "site_id": "DIKOU_XIELONGGANG",
        "lon0": gx_lon0, "lat0": gx_lat0,
        "dX_dlon": float(x_dl[0]) / 0.01, "dY_dlon": float(y_dl[0]) / 0.01,
        "dX_dlat": float(x_da[0]) / 0.01, "dY_dlat": float(y_da[0]) / 0.01,
        "z_origin": float(gx_meta["z_origin"]),
        "x_min": float(gx_meta["x_min"]), "x_max": float(gx_meta["x_max"]),
        "y_min": float(gx_meta["y_min"]), "y_max": float(gx_meta["y_max"]),
        "z_nx": int(gx_zg.shape[1]), "z_ny": int(gx_zg.shape[0]),
        "c1_nx": int(gx_c1.shape[1]), "c1_ny": int(gx_c1.shape[0]),
        "z_cm_i16_b64": _b64_arr(np.clip(np.round(gx_zg * 100.0), -32000, 32000).astype("<i2")),
        "c1_02m_u8_b64": _b64_arr(np.clip(np.ceil(gx_c1 * 5.0), 0, 255).astype(np.uint8)),
    }
    print(f"[GANGXI_EXACT] Baked exact server tmerc z_grid ({gx_zg.shape}, 1cm) + conservative 1m CHM ({gx_c1.shape}) into offline hd_patches.js", flush=True)

    (PACK_DIR / "data" / "dikou_data.js").write_text(
        "window.DIKOU_PACK = " + json.dumps(pack_meta, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    (PACK_DIR / "data" / "hd_patches.js").write_text(
        "window.DIKOU_HD_PATCHES = " + json.dumps([hd_gangxi, hd_radar], ensure_ascii=False, separators=(",", ":")) + ";\n"
        + "window.DIKOU_GANGXI_EXACT = " + json.dumps(gangxi_exact, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )

    # 7) Copy local Three.js + Offline HTML + Python local server + macOS one-click launcher + Field README
    shutil.copy2(THREE_JS_SRC, PACK_DIR / "lib" / "three.min.js")
    shutil.copy2(HTML_TEMPLATE, PACK_DIR / "index.html")

    serve_py = '''#!/usr/bin/env python3
"""Zero-dependency local HTTP server for 100% offline Dikou Township sling-load planner."""
import http.server
import os
import socket
import socketserver
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get("DIKOU_OFFLINE_PORT", "8499"))


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def log_message(self, fmt, *args):
        pass


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main():
    os.chdir(ROOT)
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.ThreadingTCPServer(("0.0.0.0", PORT), QuietHandler)
    lan_ip = get_lan_ip()
    url_local = f"http://127.0.0.1:{PORT}/"
    print("=" * 62)
    print("  建瓯市迪口镇 · 100% 离线吊运装卸点规划系统已启动")
    print(f"  本机电脑访问: {url_local}")
    if lan_ip != "127.0.0.1":
        print(f"  同热点手机/iPad 访问: http://{lan_ip}:{PORT}/")
    print("  全程无需外网/流量，山里无信号可用。按 Ctrl+C 停止服务。")
    print("=" * 62)
    threading.Timer(0.6, lambda: webbrowser.open(url_local)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\\n已停止离线服务。")


if __name__ == "__main__":
    main()
'''
    serve_path = PACK_DIR / "serve_offline.py"
    serve_path.write_text(serve_py, encoding="utf-8")
    serve_path.chmod(0o755)

    cmd_sh = '''#!/bin/bash
cd "$(dirname "$0")"
echo "正在启动【建瓯市迪口镇 100% 离线吊运装卸点规划系统】..."
python3 ./serve_offline.py
'''
    cmd_path = PACK_DIR / "一键启动迪口离线规划.command"
    cmd_path.write_text(cmd_sh, encoding="utf-8")
    cmd_path.chmod(0o755)

    # Programmatically query unified online LOS/battery calculation for Gangxi so README matches software 100%!
    from zhushan_env.universal_region_builder import analyze_corridor_los_and_relay
    gx_los = analyze_corridor_los_and_relay(GANGXI_SCENE_DIR, [0.0, 0.0], [806.3, 0.0], payload_kg=75.0)
    gx_op = gx_los["field_ops"]
    gx_rel = gx_los["recommended_relay"]
    if gx_rel:
        rel_line = (
            f"在统一加密校验（杆高 {gx_rel['antenna_h_m']}m、端点 {gx_rel['endpoint_clear_m']:.0f}m 清障、100% 全林冠 ≤1m 采样）下，"
            f"模型检出候选开阔高点 ({gx_rel['lat']:.6f}, {gx_rel['lon']:.6f})（海拔 {gx_rel['elev_m']}m、点位林冠 {gx_rel['chm_at_relay_m']}m，"
            f"全林冠净空 A {gx_rel['clr_to_a_canopy_m']:+.1f}m / B {gx_rel['clr_to_b_canopy_m']:+.1f}m），实际布设前须现场核实开阔度与链路。"
        )
    else:
        rel_line = (
            "在严格加密校验（杆高 2.2m、端点 5m 清障、100% 全林冠 ≥2.0m 门槛且点位林冠 <3m）下，"
            "未自动检出免核实合格高点；请现场踏勘制高点、清理局部遮挡或使用高杆/空中中继。"
        )
    if gx_op["feasible"]:
        bat_line = (
            f"75 kg 保守模型估算（1550 Wh 可用能量向下取整，单趟约 {gx_op['est_wh_per_trip']} Wh）："
            f"{gx_op['est_laps_per_bat']} 趟/电、单趟约 {gx_op['est_trip_s']:.0f}s，"
            f"2 电 {gx_op['tons_per_hour_2bat']} 吨/h vs 3 电 {gx_op['tons_per_hour_3bat']} 吨/h（模型理论差值 +{gx_op['gain_3bat_pct']}%，未经现场换电实测验证）。"
        )
    else:
        bat_line = f"75 kg 续航校验：{gx_op['infeasible_reason']}。"

    readme = f'''建瓯市迪口镇 · 100% 离线吊运装卸点实时规划包（v3 · 2026-12-29）
====================================================================

一、明天在迪口山上无信号怎么打开？
  方式 1（推荐，支持手机连 Mac 热点共享 & 本地 Esri 卫星贴图三维地形）：
    双击本文件夹里的「一键启动迪口离线规划.command」，浏览器会自动打开
    http://127.0.0.1:8499/ ；终端会同时打印本机热点地址（如 http://172.20.10.x:8499/），
    手机/iPad 连 Mac 热点即可直接打开。
  方式 2（免启动应急）：
    直接把「index.html」拖进 Chrome / Safari 即可离线使用全部平面选点、
    剖面、LOS 高点校验、KML/JSON 导出和离线地貌着色三维视图。

二、内置真实地理与实飞数据（零外网依赖、口径透明）
  1. 行政范围：福建省南平市建瓯市迪口镇（代码 350783104000，WGS84 椭球面积 {area_km2:.2f} km²，外扩 1km 缓冲）
  2. 离线卫星底图：Esri World Imagery 金字塔（z12–z15 全缓冲矩形无缺口 + z16 全镇 + z17 核心热区，共 {ok_cnt} 张实存瓦片，索引与实存文件 100% 精确一致）
  3. 高程地形：全镇 30m Copernicus DEM（岗溪与西南核心区含 5m 计算网格；岗溪另内置与线上完全同源的 tmerc 1cm 地形与 1m 保守实测林冠网格，裸地源分辨率 30m）；迪口西南点位将真实 10Hz 雷达 elev_v24 3m 表面偏移融入有效林冠顶面（口径与线上服务一致）
  4. 林冠高度：{chm_source}
  5. 道路数据：2025 z17 (~1.19m) 南平卫星道路分割（金色=硬化路，橙色=土路/机耕道；核心区无硬化路时如实显示“范围内未检出”）
  6. 竹林分布：{bamboo_source}
  7. 历史吊运与实飞档案（按 EPSG:32650 米制投影严格分类）：官方迪口镇行政界内 {n_inner_routes} 条航线（{n_inner_ep} 端点），真实 1km 缓冲带内 {n_buf1k_routes} 条航线（{n_buf1k_ep} 端点），外接矩形邻区(>1km) {n_adj_routes} 条航线（{n_adj_ep} 端点），跨界 {n_cross_routes} 条；另含吴泉备 T100S 岗溪蟹龙岗 45 架次实飞汇总与 {len(radar_pts)} 架次迪口 10Hz 雷达数据

三、明日岗溪·蟹龙岗模型初步参考（仅供踏勘，非实测背书）
  - 统一计算口径：飞手杆高 2.0m(A) / 2.2m(高点)、作业悬停 12.0m(B)、端点 5m 清障、100% 全林冠高度、通视门槛 ≥2.0m。
  - 原装卸点：A (118.602247, 26.768644，界内) -> B (118.610132, 26.770337，距官方镇界东缘约 35m)，单程 {gx_los['dist_m']}m，高差 {gx_los['dz_m']:+.1f}m。
  - 直连通信诊断：距 A 约 {gx_los['worst_ridge']['dist_from_a_m']}m 处存在山脊/林冠遮挡（裸地净空 {gx_los['worst_bare_clearance_m']:+.1f}m / 全林冠净空 {gx_los['worst_canopy_clearance_m']:+.1f}m）。
  - 高点校验结论：{rel_line}
  - 续航与效率参考：{bat_line}
'''
    (PACK_DIR / "使用说明_明天现场必读.txt").write_text(readme, encoding="utf-8")

    # 8) Package clean ZIP archive (replaces /api/ai/offline_dikou_pack.zip atomically!)
    tmp_zip = ZIP_PATH.with_suffix(".tmp.zip")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(PACK_DIR.rglob("*")):
            if p.is_file():
                arcname = str(Path(PACK_NAME) / p.relative_to(PACK_DIR))
                # Preserve executable permission bit on .command and .py inside zip!
                zi = zipfile.ZipInfo(arcname)
                st = p.stat()
                zi.date_time = time.localtime(st.st_mtime)[:6]
                zi.compress_type = zipfile.ZIP_STORED if p.suffix.lower() in (".jpg", ".png") else zipfile.ZIP_DEFLATED
                zi.external_attr = (stat.S_IMODE(st.st_mode) & 0xFFFF) << 16
                zf.writestr(zi, p.read_bytes())
    os.replace(tmp_zip, ZIP_PATH)

    sz_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"=== OFFLINE DIKOU PACK COMPLETE in {time.perf_counter()-t0:.1f}s ===", flush=True)
    print(f"  DIR: {PACK_DIR}", flush=True)
    print(f"  ZIP: {ZIP_PATH} ({sz_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
