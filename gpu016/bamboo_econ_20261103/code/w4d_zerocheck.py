# -*- coding: utf-8 -*-
"""核查 w4d 中 C_lcp==0 的斑: 是"已在路网上"还是"旧SegFormer误报路"。
只读现有结果, 新输出写 out/w4d_zerocheck/ (不动 w4d 原结果)。
"""
import json
import math
import os
import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform

ROI = "/data/bamboo_econ_20261103/roi/"
OUT = "/data/bamboo_econ_20261103/out/w4d/"
NEW = "/data/bamboo_econ_20261103/out/w4d_zerocheck/"
os.makedirs(NEW, exist_ok=True)

fab = rasterio.open(ROI + "FABDEM_pingshan.tif")
Z = fab.read(1).astype(np.float64)
T = fab.transform
H, W = Z.shape
KX = math.cos(math.radians(28.65))

roads = json.load(open(ROI + "pingshan_roads.geojson", encoding="utf-8"))["features"]
osm_cells = set()
for f in roads:
    c = np.array(f["geometry"]["coordinates"], dtype=float)
    dlon = np.diff(c[:, 0]) * 111320.0 * KX
    dlat = np.diff(c[:, 1]) * 110574.0
    for k in range(len(c) - 1):
        segm = math.hypot(dlon[k], dlat[k])
        nsub = max(1, int(math.ceil(segm / 50.0)))
        for j in range(nsub + 1):
            tt = j / nsub
            lo = c[k, 0] + (c[k + 1, 0] - c[k, 0]) * tt
            la = c[k, 1] + (c[k + 1, 1] - c[k, 1]) * tt
            col = int((lo - T.c) / T.a)
            row = int((la - T.f) / T.e)
            if 0 <= row < H and 0 <= col < W and np.isfinite(Z[row, col]):
                osm_cells.add(row * W + col)
print("osm_cells", len(osm_cells), flush=True)

rf = rasterio.open("/data/bamboo_econ_20261103/out/sc_roads/road_dist_z17s2_x4.tif")
dist_field = rf.read(1)
fT = rf.transform
ys, xs = np.nonzero(dist_field == 0)
del dist_field
xs_f, ys_f = fT * (xs + 0.5, ys + 0.5)
lons, lats = warp_transform("EPSG:3857", "EPSG:4326", xs_f, ys_f)
cols = ((np.asarray(lons) - T.c) / T.a).astype(np.int64)
rows = ((np.asarray(lats) - T.f) / T.e).astype(np.int64)
inb = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
real_cells = set((rows[inb] * W + cols[inb]).tolist())
real_cells = {c_ for c_ in real_cells if np.isfinite(Z[(c_ // W), (c_ % W)])}
print("segformer_cells", len(real_cells), flush=True)
del xs, ys, xs_f, ys_f, lons, lats, cols, rows, inb

dist = np.load(OUT + "cost_klen150_track.npy")
print("dist shape", dist.shape, "zeros", int((dist == 0).sum()), flush=True)

tr = json.load(open(OUT + "w4d_patches_klen150_track.json", encoding="utf-8"))
v2 = {(round(p["lon"], 5), round(p["lat"], 5)): p
      for p in json.load(open("/data/bamboo_econ_20261103/out/w4c/w4c_v2_patches.json", encoding="utf-8"))}

# 新 DINOv3 路占比(若已生成全量汇总)
dinov3_frac = {}
for cand in ["/data/bamboo_econ_20261103/out/sc_roads_dinov3/road_frac_by_tile.json",
             "/data/bamboo_econ_20261103/out/sc_roads_dinov3/full_compare.json"]:
    if os.path.exists(cand):
        print("dinov3 file found:", cand, flush=True)

rows_out = []
for p in tr:
    if p.get("C_lcp") != 0:
        continue
    r = min(max(int(round((p["lat"] - T.f) / T.e - 0.5)), 0), H - 1)
    c = min(max(int(round((p["lon"] - T.c) / T.a - 0.5)), 0), W - 1)
    cell = r * W + c
    key = (round(p["lon"], 5), round(p["lat"], 5))
    q = v2.get(key, {})
    in_osm = cell in osm_cells
    in_sf = cell in real_cells
    # 邻域 3x3 / 5x5 是否有 OSM(判断是否只是格点错位)
    def near(src, rad):
        n = 0
        for dr in range(-rad, rad + 1):
            for dc in range(-rad, rad + 1):
                rr_, cc_ = r + dr, c + dc
                if 0 <= rr_ < H and 0 <= cc_ < W and (rr_ * W + cc_) in src:
                    n += 1
        return n
    rows_out.append({
        "lon": p["lon"], "lat": p["lat"], "in_pingshan": p["in_pingshan"],
        "area_ha": p["area_ha"], "row": r, "col": c,
        "dist_at_cell": float(dist[r, c]),
        "cell_is_source": bool(dist[r, c] == 0),
        "source_osm": in_osm, "source_segformer": in_sf,
        "source_only_segformer": bool(in_sf and not in_osm),
        "osm_in_3x3": near(osm_cells, 1), "osm_in_5x5": near(osm_cells, 2),
        "sf_in_3x3": near(real_cells, 1),
        "L_lcp_v2": q.get("L_lcp_v2"), "d_road_w4c": q.get("d_road"),
        "L_road_w4c": q.get("L_road"),
        "verdict": ("已在OSM路网上(真零)" if in_osm else
                    "仅旧SegFormer判为路(疑似误报)" if in_sf else
                    "dist=0但不在任何源集(异常)"),
    })

json.dump(rows_out, open(NEW + "zero_capex_check.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(json.dumps(rows_out, ensure_ascii=False, indent=1), flush=True)
from collections import Counter
print("SUMMARY", dict(Counter(x["verdict"] for x in rows_out)), flush=True)
print("saved", NEW + "zero_capex_check.json", flush=True)