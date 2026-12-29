# -*- coding: utf-8 -*-
"""W4a: 组装 visualization_bundle(无凭据)。DEM降采样 + 汇集w3d/w2b2产物。"""
import json
import os
import numpy as np
import rasterio
from rasterio.enums import Resampling

ROI = "/data/bamboo_econ_20261103/roi/"
B = "/data/bamboo_econ_20261103/bundle/"
os.makedirs(B + "dem", exist_ok=True)
os.makedirs(B + "cases", exist_ok=True)
os.makedirs(B + "validation", exist_ok=True)
os.makedirs(B + "regression", exist_ok=True)
os.makedirs(B + "params", exist_ok=True)

# 1) DEM 降采样 (÷4 → ~585x702)
src = rasterio.open(ROI + "pingshan_dem.tif")
scale = 4
data = src.read(1, out_shape=(src.height // scale, src.width // scale),
                resampling=Resampling.average)
from rasterio.transform import from_origin
new_t = src.transform * src.transform.scale(scale, scale)
with rasterio.open(B + "dem/pingshan_dem_ds4.tif", "w", **{
        "driver": "GTiff", "height": data.shape[0], "width": data.shape[1],
        "count": 1, "dtype": "float32", "transform": new_t,
        "crs": src.crs, "nodata": np.nan, "compress": "lzw"}) as dst:
    dst.write(data.astype(np.float32), 1)
meta = {"crs": str(src.crs), "transform": [new_t.a, new_t.b, new_t.c,
                                           new_t.d, new_t.e, new_t.f],
        "bounds": list(src.bounds), "shape_full": [src.height, src.width],
        "shape_ds": list(data.shape), "downsample_factor": scale,
        "source": "Copernicus GLO-30 COG (AWS), 2026-11-03 下载, 县界掩膜",
        "caveat": "表面模型含植被冠层, 坡度偏高; FABDEM 裸地表复算待做"}
with open(B + "dem/dem_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

# 2) 汇集
import shutil
for i in (1, 2, 3):
    shutil.copy(f"/data/bamboo_econ_20261103/out/w3d/cases/case_{i:02d}.geojson",
                B + f"cases/case_{i:02d}.geojson")
for name, path in {
    "w3d_summary.json": "/data/bamboo_econ_20261103/out/w3d/w3d_summary.json",
    "w3d_segments.json": "/data/bamboo_econ_20261103/out/w3d/w3d_segments.json",
    "w3b_validation.json": "/data/bamboo_econ_20261103/out/w3/w3b_validation.json",
    "w3c_results.json": "/data/bamboo_econ_20261103/out/w3/w3c_results.json",
}.items():
    shutil.copy(path, B + "validation/" + name)
shutil.copy("/data/bamboo_econ_20261103/out/w2/w2b2_results.json",
            B + "regression/w2b2_results.json")
shutil.copy("/data/bamboo_econ_20261103/out/w2/w2b2_binned.csv",
            B + "regression/w2b2_binned.csv")
shutil.copy("/data/bamboo_econ_20261103/out/w2/w2_summary.json",
            B + "regression/w2_summary.json")
print("bundle staged:", os.popen("find " + B + " -type f | wc -l").read())
