# -*- coding: utf-8 -*-
"""W4b v2: 核配准修正版(coreg-fixed)——修复 v1 的 bounds 错位 bug。
v1 bug: bam_src.read(out_shape=fab.shape) 只对竹林裁片自身 bounds 比例重采样,
        与 FABDEM 格网错位 10-16 km, 所有斑块坐标/μ/距路全部错位 → v1 作废。
v2 修复:
  1) rasterio.warp.reproject 到 FABDEM transform/shape(显式配准);
  2) 配准自检: 随机点直接查源像元 vs 重投影 share 一致性;
  3) MIN_PATCH_CELLS = ceil(5ha / cell_m2) 动态(784.9 m²/px → 64 格);
  4) 路段>100m 加密到<=50m 再建 KDTree;
  5) 其余参数与 v1 一致(κ=5k, F=5k, CRF=0.189, Δc∈{38,67,25旧}, y∈{5,10,20})。
输出: /data/bamboo_econ_20261103/out/w4b/w4b_{summary,patches,patches_v2...}_v2.*
"""
import json, math, os, sys
import numpy as np
import rasterio
from rasterio.warp import reproject
from rasterio.enums import Resampling
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, "/data/bamboo_econ_20261103/code")
from bamboo_common import line_profile

ROI = "/data/bamboo_econ_20261103/roi/"
OUT = "/data/bamboo_econ_20261103/out/w4b/"
os.makedirs(OUT, exist_ok=True)
G_MAX = 0.10
CRF_M = 0.189
KAPPA, FEE = 5000.0, 5000.0
DC_SET = {"dc38": 38.0, "dc67": 67.0, "dc25_old": 25.0}
Y_SET = [5.0, 10.0, 20.0]
MIN_PATCH_HA = 5.0

fab = rasterio.open(ROI + "FABDEM_pingshan.tif")
Z = fab.read(1)
T = fab.transform
bam_src = rasterio.open(
    "/data/bamboo_econ_20261103/inputs/bamboo/bamboo_pingshan_10m.tif")
src10 = bam_src.read(1)
src_share = (src10 >= 1).astype(np.float32)

# ---- 1) 显式配准重投影: FABDEM 格网上的竹林占比 ----
share = np.zeros((fab.height, fab.width), dtype=np.float32)
reproject(source=src_share, destination=share,
          src_transform=bam_src.transform, src_crs=bam_src.crs,
          dst_transform=T, dst_crs=fab.crs,
          resampling=Resampling.average)
bam = (share >= 0.5).astype(np.uint8)
zfin = np.isfinite(Z)
bam &= zfin.astype(np.uint8)
print(f"bamboo 30m share>=50% fraction: {bam.mean():.4f} "
      f"(mean share {np.nanmean(share):.4f})", flush=True)

# ---- 2) 配准自检: 格脚印内直接求源均值 vs 重投影 share ----
rng = np.random.default_rng(42)
diffs = []
for _ in range(400):
    r = int(rng.integers(0, fab.height))
    c = int(rng.integers(0, fab.width))
    lon_c, lat_c = T * (c + 0.5, r + 0.5)
    half_w, half_h = abs(T.a) / 2.0, abs(T.e) / 2.0
    r0, c0 = bam_src.index(lon_c - half_w, lat_c + half_h)
    r1, c1 = bam_src.index(lon_c + half_w, lat_c - half_h)
    r0, r1 = max(r0, 0), min(r1 + 1, bam_src.height)
    c0, c1 = max(c0, 0), min(c1 + 1, bam_src.width)
    if r1 <= r0 or c1 <= c0:
        continue
    direct = float(src_share[r0:r1, c0:c1].mean())
    diffs.append(abs(direct - float(share[r, c])))
diffs = np.array(diffs)
selfcheck = {"n": len(diffs),
             "absdiff_mean": round(float(diffs.mean()), 4),
             "absdiff_p95": round(float(np.percentile(diffs, 95)), 4),
             "absdiff_max": round(float(diffs.max()), 4),
             "pass_lt_0.15": bool((diffs < 0.15).mean() > 0.95)}
print("coreg selfcheck:", selfcheck, flush=True)

# ---- 3) 连通域 → 竹斑 ----
KX = math.cos(math.radians(28.65))
CELL_M2 = abs(T.a) * 111320.0 * KX * abs(T.e) * 110574.0
MIN_PATCH_CELLS = int(math.ceil(MIN_PATCH_HA * 10000.0 / CELL_M2))
print(f"cell {CELL_M2:.1f} m2 -> MIN_PATCH_CELLS={MIN_PATCH_CELLS}", flush=True)
lab, nlab = ndimage.label(bam, structure=np.ones((3, 3)))
sizes = ndimage.sum(bam, lab, range(1, nlab + 1))
big_ids = np.where(sizes >= MIN_PATCH_CELLS)[0] + 1
centroids = ndimage.center_of_mass(bam, lab, big_ids)
print(f"patches>= {MIN_PATCH_HA}ha: {len(big_ids)}", flush=True)

# ---- 4) 路网: 长段加密后 KDTree ----
import shapely
from shapely.geometry import shape
roads = json.load(open(ROI + "pingshan_roads.geojson",
                       encoding="utf-8"))["features"]
pts = []
n_split = 0
for f in roads:
    c = np.array(f["geometry"]["coordinates"], dtype=float)
    for k in range(len(c) - 1):
        p0, p1 = c[k], c[k + 1]
        dlon = (p1[0] - p0[0]) * 111320.0 * KX
        dlat = (p1[1] - p0[1]) * 110574.0
        segm = math.hypot(dlon, dlat)
        nsub = int(math.ceil(segm / 50.0))
        if nsub > 1:
            n_split += 1
        for j in range(nsub + 1):
            t_ = j / nsub
            pts.append((p0[0] + (p1[0] - p0[0]) * t_,
                        p0[1] + (p1[1] - p0[1]) * t_))
pts = np.array(pts)
rtree = cKDTree(np.column_stack([pts[:, 0] * KX * 111320.0,
                                 pts[:, 1] * 110574.0]))
print(f"road pts {len(pts)} (split segs {n_split})", flush=True)

bj = json.load(open(ROI + "pingshan_boundary.json", encoding="utf-8"))
county = shape(bj["features"][0]["geometry"])

rows = []
for cid, cen in zip(big_ids, centroids):
    r, c = int(cen[0]), int(cen[1])
    lon, lat = T * (c + 0.5, r + 0.5)
    if not np.isfinite(Z[r, c]):
        continue
    in_ps = bool(shapely.contains_xy(county, lon, lat))
    area_ha = float(sizes[cid - 1]) * CELL_M2 / 10000.0
    dd, _ = rtree.query([lon * KX * 111320.0, lat * 110574.0])
    d = max(float(dd), 50.0)
    mus = []
    for ang in range(0, 360, 30):
        p1 = (lon + d / 111320.0 / KX * math.cos(math.radians(ang)),
              lat + d / 110574.0 * math.sin(math.radians(ang)))
        try:
            s, z_, g = line_profile(Z, T, (lon, lat), p1)
            if len(g) < 3:
                continue
            S = float(np.abs(np.diff(z_)).sum() / max(s[-1] - s[0], 1e-6))
            mus.append(max(1.0, S / G_MAX))
        except Exception:
            continue
    if not mus:
        continue
    mu = float(np.median(mus))
    L = mu * d
    vstar = {k: round((KAPPA * CRF_M * (L / 1000.0) + FEE) / dc, 1)
             for k, dc in DC_SET.items()}
    Vi = {f"y{int(y)}": round(y * area_ha, 1) for y in Y_SET}
    steep40 = mu > 4.0
    verdict = {}
    for yk, V in Vi.items():
        verdict[yk] = "road" if V >= vstar["dc38"] else (
            "steep_drone" if steep40 else "drone")
    rows.append(dict(lon=round(lon, 5), lat=round(lat, 5),
                     in_pingshan=in_ps, area_ha=round(area_ha, 1),
                     d_road=round(d, 0), mu=round(mu, 2),
                     L_road=round(L, 0), Vstar=vstar, Vi=Vi,
                     verdict=verdict, n_cells=int(sizes[cid - 1])))

ok = [r for r in rows if r["in_pingshan"]]
q = lambda key, p_: round(float(np.percentile([r[key] for r in ok], p_)), 2)
areas = [r["area_ha"] for r in ok]
cnt = {yk: {} for yk in ("y5", "y10", "y20")}
for r in ok:
    for yk, v in r["verdict"].items():
        cnt[yk][v] = cnt[yk].get(v, 0) + 1
summary = {
    "version": "w4b-v2 核配准修正版(coreg-fixed)",
    "v1_invalidation": "v1 read(out_shape) 按竹林裁片bounds重采样, 与FABDEM错位"
                       "10-16km, 斑块坐标/μ/距路全部错位, 作废",
    "bamboo_source": "figshare 10.6084/m9.figshare.32345244 (CC BY 4.0), "
                     "10m→FABDEM格网 warp.reproject 占比>=50%",
    "coreg_selfcheck": selfcheck,
    "cell": {"m2": round(CELL_M2, 1), "min_patch_cells": MIN_PATCH_CELLS,
             "min_patch_ha": MIN_PATCH_HA},
    "n_patches_ge5ha_total": len(rows), "n_in_pingshan": len(ok),
    "area_ha_q": {"p50": q("area_ha", 50), "p75": q("area_ha", 75),
                  "p90": q("area_ha", 90), "sum": round(sum(areas), 0)},
    "d_road_q": {"p50": q("d_road", 50), "p90": q("d_road", 90)},
    "mu_q": {"p50": q("mu", 50), "p90": q("mu", 90)},
    "Vstar_dc38_q": {"p50": round(float(np.percentile(
        [r["Vstar"]["dc38"] for r in ok], 50)), 1)},
    "verdict_counts_k5k_F5k_dc38": cnt,
    "params": {"kappa": KAPPA, "F": FEE, "CRF_M": CRF_M,
               "DC": DC_SET, "Y_t_ha_yr": Y_SET,
               "note": "Δc38=电池修正资源成本; dc25_old仅对照"},
    "limitations": [
        "μ/L 为下界口径(12方向中位, 非LCP) — L偏短, 对修路有利",
        "单产y★未确认, 三情景; 距OSM路网(漏土路), 路段已加密<=50m",
        "竹林图多判14%(稀疏混交), 面积/产量为相对比较用",
        "Δc与F均未人工确认; 判决随情景敏感, 见 verdict_counts",
    ],
}
with open(OUT + "w4b_summary_v2.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
with open(OUT + "w4b_patches_v2.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, default=str)
feats = [{"type": "Feature",
          "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]},
          "properties": {k: v for k, v in r.items() if k not in ("lon", "lat")}}
         for r in rows]
with open(OUT + "w4b_patches_v2.geojson", "w", encoding="utf-8") as f:
    json.dump({"type": "FeatureCollection", "features": feats,
               "meta": {"crs": "EPSG:4326", "version": "w4b-v2 coreg-fixed",
                        "verdict_scenario": "k5k F5k dc38, y=10 main"}}, f,
              ensure_ascii=False)
print(json.dumps(summary, ensure_ascii=False, indent=2))
