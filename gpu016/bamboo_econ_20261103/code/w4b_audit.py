# -*- coding: utf-8 -*-
"""W4b P0 audit: projection/area/distance units in w4b_bamboo.py.
Checks: (1) FABDEM vs bamboo bounds alignment for out_shape-average resample;
(2) actual CELL_M2 & what MIN_PATCH_CELLS=55 equals in ha;
(3) line_profile s-units; (4) OSM road vertex spacing (nearest-vertex bias).
Output: /data/bamboo_econ_20261103/out/w4b/w4b_audit.json
"""
import json, math, os
import numpy as np
import rasterio

ROI = "/data/bamboo_econ_20261103/roi/"
OUT = "/data/bamboo_econ_20261103/out/w4b/"
os.makedirs(OUT, exist_ok=True)

fab = rasterio.open(ROI + "FABDEM_pingshan.tif")
bam_src = rasterio.open(
    "/data/bamboo_econ_20261103/inputs/bamboo/bamboo_pingshan_10m.tif")

fb, bb = fab.bounds, bam_src.bounds
dx0 = bb.left - fb.left; dx1 = bb.right - fb.right
dy0 = bb.top - fb.top; dy1 = bb.bottom - fb.bottom

KX = math.cos(math.radians(28.6))
T = fab.transform
cell_m2 = abs(T.a) * 111320.0 * KX * abs(T.e) * 110574.0
cell_w = abs(T.a) * 111320.0 * KX
cell_h = abs(T.e) * 110574.0

# line_profile unit check: known 2-point profile, s must be meters
import sys
sys.path.insert(0, "/data/bamboo_econ_20261103/code")
from bamboo_common import line_profile
Z = fab.read(1)
p0 = (T.c + 0.05, T.f - 0.05)
p1 = (T.c + 0.05 + 0.001, T.f - 0.05 - 0.001)  # ~105 m E, ~111 m N
s, z_, g = line_profile(Z, T, p0, p1)
s_end = float(s[-1]) if len(s) else float("nan")

# road vertex spacing
roads = json.load(open(ROI + "pingshan_roads.geojson", encoding="utf-8"))["features"]
seg_m, nseg = [], 0
for f in roads:
    c = np.array(f["geometry"]["coordinates"], dtype=float)
    if len(c) < 2:
        continue
    dlat = np.diff(c[:, 1]) * 110574.0
    dlon = np.diff(c[:, 0]) * 111320.0 * KX
    seg_m.extend(np.hypot(dlon, dlat).tolist())
    nseg += 1
seg_m = np.array(seg_m)

res = {
    "fab": {"transform": [round(x, 10) for x in T[:6]],
            "bounds": list(map(float, fb)), "shape": [fab.height, fab.width],
            "crs": str(fab.crs)},
    "bam": {"transform": [round(x, 10) for x in bam_src.transform[:6]],
            "bounds": list(map(float, bb)), "shape": [bam_src.height, bam_src.width],
            "crs": str(bam_src.crs)},
    "bounds_misalign_m": {
        "west": round(dx0 * 111320.0 * KX, 1), "east": round(dx1 * 111320.0 * KX, 1),
        "north": round(dy0 * 110574.0, 1), "south": round(dy1 * 110574.0, 1)},
    "cell": {"width_m": round(cell_w, 2), "height_m": round(cell_h, 2),
             "area_m2": round(cell_m2, 1),
             "naive_30m_m2": 900.0,
             "ratio_vs_900": round(cell_m2 / 900.0, 4)},
    "min_patch": {"cells": 55, "actual_ha": round(55 * cell_m2 / 10000.0, 3),
                  "cells_for_5ha": round(5 * 10000 / cell_m2, 1)},
    "line_profile_s_last_for_153m_diag": round(s_end, 1),
    "roads": {"features": len(roads), "segments": nseg,
              "seg_len_m_q": {"p50": round(float(np.percentile(seg_m, 50)), 1),
                              "p90": round(float(np.percentile(seg_m, 90)), 1),
                              "max": round(float(seg_m.max()), 1)},
              "n_gt200m": int((seg_m > 200).sum())},
}
with open(OUT + "w4b_audit.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print(json.dumps(res, ensure_ascii=False, indent=2))
