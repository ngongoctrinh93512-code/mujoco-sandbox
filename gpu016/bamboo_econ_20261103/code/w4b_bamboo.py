# -*- coding: utf-8 -*-
"""W4b: 竹斑版 V* 分级 v1(几何审查版)——真数据首版。
竹斑 = 全国竹林分布10m2024(figshare DOI 10.6084/m9.figshare.32345244)
       在屏山30m网格上按像元占比>=50%重采样;
μ = FABDEM 12方向探针中位(下界口径); L = μ·d;
V* = (κ·0.189·L_km + F)/Δc, Δc∈{38,67}(电池修正) 与 25(旧口径) 三档;
V_i = 单产y × 面积, y∈{5,10,20}吨/公顷/年(★待确认)三情景;
判决: V_i vs V*(κ=5k,F=5k,Δc=38)。
口径: 竹林图密林区准/稀疏区多判14%; 不可做绝对面积点估计(README红线)。
输出: /data/bamboo_econ_20261103/out/w4b/
"""
import json
import math
import os
import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy import ndimage
from scipy.spatial import cKDTree
import sys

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
MIN_PATCH_CELLS = 55          # ≈5 ha @30m
OBS_YEARS = 20 / 12

# ---- 数据 ----
fab = rasterio.open(ROI + "FABDEM_pingshan.tif")
Z = fab.read(1)
T = fab.transform
bam_src = rasterio.open(
    "/data/bamboo_econ_20261103/inputs/bamboo/bamboo_pingshan_10m.tif")
bam = bam_src.read(1, out_shape=(fab.height, fab.width),
                   resampling=Resampling.average)
bam = (bam >= 0.5).astype(np.uint8)      # 30m 像元竹林占比>=50%
zfin = np.isfinite(Z)
bam &= zfin.astype(np.uint8)
print(f"bamboo 30m share in county-ish window: {bam.mean():.4f}", flush=True)

# ---- 连通域 → 竹斑 ----
lab, nlab = ndimage.label(bam, structure=np.ones((3, 3)))
sizes = ndimage.sum(bam, lab, range(1, nlab + 1))
big_ids = np.where(sizes >= MIN_PATCH_CELLS)[0] + 1
centroids = ndimage.center_of_mass(bam, lab, big_ids)
print(f"patches>=5ha: {len(big_ids)}", flush=True)

# ---- 路网 KDTree ----
import shapely
from shapely.geometry import shape
roads = json.load(open(ROI + "pingshan_roads.geojson",
                       encoding="utf-8"))["features"]
vx, vy = [], []
for f in roads:
    c = np.array(f["geometry"]["coordinates"])
    vx.append(c[:, 0]); vy.append(c[:, 1])
vx = np.concatenate(vx); vy = np.concatenate(vy)
bj = json.load(open(ROI + "pingshan_boundary.json", encoding="utf-8"))
county = shape(bj["features"][0]["geometry"])
lat0 = float(np.mean([c[0] for c in centroids[:1]]) or 28.6)
KX = math.cos(math.radians(28.6))
rtree = cKDTree(np.column_stack([vx * KX * 111320.0, vy * 110574.0]))

CELL_M2 = abs(T.a) * 111320.0 * KX * abs(T.e) * 110574.0
rows = []
for i, (cid, cen) in enumerate(zip(big_ids, centroids)):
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
    "version": "w4b-v1 真竹林版(几何审查)",
    "bamboo_source": "figshare 10.6084/m9.figshare.32345244 (CC BY 4.0), "
                     "10m→30m 占比>=50%, 密区准/稀疏多判14%",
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
        "单产y★未确认, 三情景; 距路=OSM口径(漏标土路)",
        "竹林图多判14%(稀疏混交), 面积/产量为相对比较用",
        "Δc与F均未人工确认; 判决随情景敏感, 见 verdict_counts",
    ],
}
with open(OUT + "w4b_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
with open(OUT + "w4b_patches.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, default=str)
feats = [{"type": "Feature",
          "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]},
          "properties": {k: v for k, v in r.items() if k not in ("lon", "lat")}}
         for r in rows]
with open(OUT + "w4b_patches.geojson", "w", encoding="utf-8") as f:
    json.dump({"type": "FeatureCollection", "features": feats,
               "meta": {"crs": "EPSG:4326",
                        "verdict_scenario": "k5k F5k dc38, y=10 main"}}, f,
              ensure_ascii=False)
print(json.dumps(summary, ensure_ascii=False, indent=2))
