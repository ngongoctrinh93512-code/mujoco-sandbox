# -*- coding: utf-8 -*-
"""W2c: 轨迹锚点跨R聚类(起降点/装卸点网络) + 到路网距离分布。
锚点定义: 每R主折线的起点 与 距起点最远点(沿用W2口径)。
DBSCAN(eps=50m, min_samples=10) 聚成物理作业点; 每点算到OSM路网最近顶点距离。
输出: /data/bamboo_econ_20261103/out/w2c/
  anchors_summary.json / anchor_clusters.geojson(按吨位top500) / w2c_hist.png
口径: 唯一R去重; 川渝bbox; 锚点≠地块; 距离为到路网顶点的下界近似。
"""
import json
import math
import os
import numpy as np
import pyarrow.parquet as pq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import shape

BASE = "/data/sc_diaoyun_23acct_20261102/trajectory/"
ROI = "/data/bamboo_econ_20261103/roi/"
OUT = "/data/bamboo_econ_20261103/out/w2c/"
os.makedirs(OUT, exist_ok=True)
BBOX = (97, 26, 110.5, 34.5)
R_E = 6371000.0


def hav(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = (np.radians(np.asarray(x, dtype=float))
                              for x in (lon1, lat1, lon2, lat2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * R_E * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _pts(x):
    """段→(N,2); 对象dtype嵌套数组须逐点vstack(W2实证)。"""
    try:
        arr = np.asarray(x, dtype=float)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, :2]
    except (ValueError, TypeError):
        pass
    try:
        arr = np.vstack([np.asarray(pt, dtype=float) for pt in x])
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, :2]
    except Exception:
        return None
    return None


def to_polylines(parts):
    for seg in parts:
        a = _pts(seg)
        if a is not None and len(a) >= 3:
            yield a
            continue
        try:
            for sub in seg:
                b = _pts(sub)
                if b is not None and len(b) >= 3:
                    yield b
        except TypeError:
            pass


g = pq.read_table(BASE + "geometry_all_sources.parquet",
                 columns=["R", "parts", "coordinate_valid",
                          "lonc", "latc"]).to_pandas()
g = g.drop_duplicates(subset=["R"])
g = g[g["parts"].map(lambda p: p is not None and len(p) > 0)]
g = g[g["coordinate_valid"].astype(bool)]
g = g[(g.lonc.between(97, 110.5)) & (g.latc.between(26, 34.5))]

j = pq.read_table(BASE + "joined_unique_r.parquet",
                  columns=["R", "kg", "mode"]).to_pandas()
g = g.merge(j, on="R", how="left")

pts_R, pts_lon, pts_lat, pts_role = [], [], [], []
for r in g.itertuples(index=False):
    try:
        polys = [p for p in to_polylines(r.parts) if len(p) >= 3]
        if not polys:
            continue
        mp = max(polys, key=len)
        s = mp[0]
        d = hav(mp[:, 0], mp[:, 1], s[0], s[1])
        fp = mp[int(np.argmax(d))]
        for role, p in (("start", s), ("far", fp)):
            pts_R.append(r.R)
            pts_lon.append(float(p[0]))
            pts_lat.append(float(p[1]))
            pts_role.append(role)
    except Exception:
        continue

import pandas as pd
ap = pd.DataFrame(dict(R=pts_R, lon=pts_lon, lat=pts_lat, role=pts_role))
ap = ap[np.isfinite(ap.lon) & np.isfinite(ap.lat)
        & ap.lon.between(97, 110.5) & ap.lat.between(26, 34.5)]
ap = ap.merge(g[["R", "kg", "mode"]], on="R", how="left")
ap = ap[ap["mode"] == "吊运"]
print(f"anchor points={len(ap)}", flush=True)

# ---- 聚类: 等距投影后 层次聚类(距离50m) -- DBSCAN太慢用单链代替?
# 23万点: scipy DBSCAN不可用(scikit-learn未装)。用 cKDTree 半径邻居+联通分量。
from scipy.sparse import coo_matrix as coo
from scipy.sparse.csgraph import connected_components

lat0 = ap.lat.mean()
kx = math.cos(math.radians(lat0))
X = np.column_stack([ap.lon.values * kx * 111320.0, ap.lat.values * 110574.0])
print("X finite:", bool(np.isfinite(X).all()), "n=", len(X),
      flush=True)
tree = cKDTree(X)
pairs = tree.query_pairs(50.0, output_type="ndarray")
n = len(X)
A = coo((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
ncomp, labels = connected_components(A, directed=False)
sizes = np.bincount(labels)
big = sizes >= 10
print(f"components={ncomp}, >=10pts={int(big.sum())}", flush=True)

# 每个大簇: 中心, 记录数, 吨位(far点归属), role构成
ap["cl"] = labels
info = []
for cl in np.where(big)[0]:
    sub = ap[ap.cl == cl]
    lon_c, lat_c = float(sub.lon.mean()), float(sub.lat.mean())
    tons = float(sub.loc[sub.role == "far", "kg"].sum()) / 1000.0
    info.append(dict(cl=int(cl), lon=lon_c, lat=lat_c, n_pts=len(sub),
                     n_R=int(sub.R.nunique()), tons=tons,
                     far_share=float((sub.role == "far").mean())))
info.sort(key=lambda d: -d["tons"])

# ---- 到路网最近距离 ----
roads = json.load(open(ROI + "pingshan_roads.geojson",
                       encoding="utf-8"))["features"]
vx, vy = [], []
for f in roads:
    c = np.array(f["geometry"]["coordinates"])
    vx.append(c[:, 0]); vy.append(c[:, 1])
vx = np.concatenate(vx); vy = np.concatenate(vy)
fin = np.isfinite(vx) & np.isfinite(vy)
vx, vy = vx[fin], vy[fin]
RXY = np.column_stack([vx * kx * 111320.0, vy * 110574.0])
print("RXY finite:", bool(np.isfinite(RXY).all()), "n=", len(RXY),
      flush=True)
rtree = cKDTree(RXY)

# 注意: OSM路网只覆盖屏山bbox——县外锚点的"距路"无效, 分开处理
in_bbox = lambda lo, la: (103.80 <= lo <= 104.58) and (28.32 <= la <= 28.97)
bj = json.load(open(ROI + "pingshan_boundary.json", encoding="utf-8"))
county = shape(bj["features"][0]["geometry"])

dists = []
for d in info:
    if in_bbox(d["lon"], d["lat"]):
        dd, _ = rtree.query([d["lon"] * kx * 111320.0,
                             d["lat"] * 110574.0])
        d["road_dist_m"] = round(float(dd), 1)
        d["in_pingshan"] = bool(shapely.contains_xy(county, d["lon"], d["lat"]))
        dists.append(d)
    else:
        d["road_dist_m"] = None
        d["in_pingshan"] = False

db = [d for d in dists if d["road_dist_m"] is not None]
q = lambda p: round(float(np.percentile([d["road_dist_m"] for d in db], p)), 1)
tons_all = sum(d["tons"] for d in db)
tons_far = sum(d["tons"] for d in db if d["road_dist_m"] > 100)
summary = {
    "anchor_points": int(len(ap)),
    "clusters_ge10": int(big.sum()),
    "clusters_in_osm_bbox_with_roaddist": len(db),
    "tons_in_those_clusters": round(tons_all, 1),
    "road_dist_m_q": {"p25": q(25), "p50": q(50), "p75": q(75),
                      "p90": q(90), "p99": q(99)},
    "share_tons_gt100m": round(tons_far / tons_all, 3) if tons_all else None,
    "share_tons_gt300m": round(
        sum(d["tons"] for d in db if d["road_dist_m"] > 300) / tons_all, 3)
    if tons_all else None,
    "n_clusters_in_pingshan": sum(1 for d in db if d["in_pingshan"]),
    "top5_clusters_tons": [
        {"lon": round(d["lon"], 5), "lat": round(d["lat"], 5),
         "tons": round(d["tons"], 1), "road_dist_m": d["road_dist_m"],
         "in_pingshan": d["in_pingshan"]}
        for d in db[:5]],
    "caveats": ["锚点=起点/最远点, 不区分装卸方向",
                "距路=到OSM顶点下界, OSM山区漏标会高估距离",
                "县外锚点无OSM覆盖, 只统计bbox内"],
}
with open(OUT + "anchors_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

feats = []
for d in info[:500]:
    feats.append({"type": "Feature",
                  "geometry": {"type": "Point",
                               "coordinates": [d["lon"], d["lat"]]},
                  "properties": {"tons": round(d["tons"], 1),
                                 "n_R": d["n_R"], "n_pts": d["n_pts"],
                                 "far_share": round(d["far_share"], 2),
                                 "road_dist_m": d["road_dist_m"],
                                 "in_pingshan": d["in_pingshan"]}})
with open(OUT + "anchor_clusters.geojson", "w", encoding="utf-8") as f:
    json.dump({"type": "FeatureCollection", "features": feats,
               "meta": {"crs": "EPSG:4326", "top500_by_tons": True,
                        "cluster_rule": "50m连通分量, >=10锚点"}}, f,
              ensure_ascii=False)

fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
dd = np.array([d["road_dist_m"] for d in db])
ax.hist(dd[dd < 2000], bins=60, color="#1f6fb4", alpha=.85)
for v, lab in ((100, "100m"), (300, "300m")):
    ax.axvline(v, color="r", ls="--", lw=1, label=lab)
ax.set_title("Anchor clusters distance to OSM road (Pingshan bbox)")
ax.set_xlabel("m"); ax.legend()
plt.tight_layout()
plt.savefig(OUT + "w2c_hist.png", bbox_inches="tight")
print(json.dumps(summary, ensure_ascii=False, indent=2))
