#!/usr/bin/env python3
"""Precompute real Cop30 outer terrain grid [-1800, 2200] x [-1800, 1800] m @ 20 m for A0048_S0035."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import rasterio
from pyproj import CRS, Transformer
from scipy.ndimage import map_coordinates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-dir", default="/data/bamboo_mujoco_sim/zhushan_env/scenes_20/A0048_S0035")
    ap.add_argument("--cop30-tif", default="/data/bamboo_econ_20261103/dem/Cop30_N28_00_E104_00.tif")
    ap.add_argument("--out-npz", default="/data/openwam_A0048_v26_pipeline/inputs/cop30_outer_grid.npz")
    args = ap.parse_args()

    sd = Path(args.scene_dir)
    meta = json.loads((sd / "scene_meta.json").read_text())
    rsm = json.loads((sd / "radar_surface_meta.json").read_text())
    cop_origin = float(rsm["cop30_meta"]["cop30_z_origin_equiv"])

    lon_a, lat_a = float(meta["lon_lat_A"][0]), float(meta["lon_lat_A"][1])
    lon_b, lat_b = float(meta["lon_lat_B"][0]), float(meta["lon_lat_B"][1])
    crs_enu = CRS.from_proj4(f"+proj=aeqd +lat_0={lat_a} +lon_0={lon_a} +datum=WGS84 +units=m +no_defs")
    w2e = Transformer.from_crs("EPSG:4326", crs_enu, always_xy=True)
    e2w = Transformer.from_crs(crs_enu, "EPSG:4326", always_xy=True)
    eb, nb = w2e.transform(lon_b, lat_b)
    dab = math.hypot(eb, nb)
    ux, uy = eb / dab, nb / dab

    ox_min, ox_max, oy_min, oy_max, step = -1800.0, 2200.0, -1800.0, 1800.0, 20.0
    xs = np.arange(ox_min, ox_max + 0.1, step, dtype=np.float64)
    ys = np.arange(oy_min, oy_max + 0.1, step, dtype=np.float64)
    XX, YY = np.meshgrid(xs, ys)
    ee = ux * XX - uy * YY
    nn = uy * XX + ux * YY
    lons, lats = e2w.transform(ee.ravel(), nn.ravel())

    with rasterio.open(args.cop30_tif) as src:
        arr = src.read(1).astype(np.float64)
        tf = src.transform
        cols = (lons - tf.c) / tf.a - 0.5
        rows = (lats - tf.f) / tf.e - 0.5
        vals = map_coordinates(arr, [rows, cols], order=1, mode="nearest", prefilter=False)

    z_outer = (vals.reshape(XX.shape) - cop_origin).astype(np.float32)
    out_p = Path(args.out_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        z_outer=z_outer,
        x_min=np.float64(ox_min), x_max=np.float64(ox_max),
        y_min=np.float64(oy_min), y_max=np.float64(oy_max),
        dx=np.float64(step), dy=np.float64(step),
        cop30_z_origin_equiv=np.float64(cop_origin),
    )
    ix0 = int(round((0.0 - ox_min) / step))
    iy0 = int(round((0.0 - oy_min) / step))
    pad_a_ref = float(meta["pad_A"][2])
    print(
        f"COP30_OUTER_OK: shape={z_outer.shape} min={float(z_outer.min()):.2f} "
        f"max={float(z_outer.max()):.2f} at_padA={float(z_outer[iy0, ix0]):.3f} (ref={pad_a_ref:.3f}) -> {out_p}",
        flush=True,
    )


if __name__ == "__main__":
    main()
