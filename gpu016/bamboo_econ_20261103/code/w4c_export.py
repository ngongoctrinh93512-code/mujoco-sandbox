# -*- coding: utf-8 -*-
"""W4c 补充导出: 10%约束下路网可达域 GeoJSON(供本地侧画图)。
dist_road.npy -> 有限值mask -> rasterio.features.shapes -> 简化 -> GeoJSON。
"""
import json
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape as sh_shape

ROI = "/data/bamboo_econ_20261103/roi/"
OUT = "/data/bamboo_econ_20261103/out/w4c/"
fab = rasterio.open(ROI + "FABDEM_pingshan.tif")
T = fab.transform
dist = np.load(OUT + "dist_road.npy")
reach = np.isfinite(dist).astype(np.uint8)
feats = []
for geom, val in shapes(reach, mask=reach == 1, transform=T):
    p = sh_shape(geom).simplify(abs(T.a) * 0.5)
    if p.area < 3 * abs(T.a) * abs(T.e):   # <3格噪声斑丢弃
        continue
    feats.append({"type": "Feature",
                  "geometry": p.__geo_interface__,
                  "properties": {"n": len(feats)}})
with open(OUT + "w4c_reachable_domain.geojson", "w", encoding="utf-8") as f:
    json.dump({"type": "FeatureCollection", "features": feats,
               "meta": {"crs": "EPSG:4326", "version": "w4c-v1",
                        "meaning": "10%link约束下存在到OSM路网可行路径的格"}},
              f, ensure_ascii=False)
import os
print("features", len(feats), "size_MB",
      round(os.path.getsize(OUT + "w4c_reachable_domain.geojson") / 1e6, 1))
