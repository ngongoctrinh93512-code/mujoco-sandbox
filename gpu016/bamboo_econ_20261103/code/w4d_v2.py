# -*- coding: utf-8 -*-
"""W4d-v2: A_cut 挖填代价 LCP (真路网源, 接 w4c-v2)。
回答: 挖填造坡能救回多少 w4c-v2 的 148 个不可达斑? 每吨路成本多少?
造价模型: link_cost = klen·L + c_cut·w·L·max(0,|dz|-10%L)/2 (挖方三角楔)
          kappa_len ∈ {5 元/m 挖机下界, 150 元/m 机耕道}
          c_cut=20 元/m3, w=4m;  已有路源豁免。
判决: V* = (0.189·C_LCP + 5000)/38, y∈{5,10,20}。
"""
import json
import math
import os
import time
import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

ROI = "/data/bamboo_econ_20261103/roi/"
OUT = "/data/bamboo_econ_20261103/out/w4d/"
os.makedirs(OUT, exist_ok=True)
G_MAX = 0.10
CRF_M = 0.189
FEE = 5000.0
DC = 38.0
Y_SET = [5.0, 10.0, 20.0]
KLEN = {"klen5_dig": 5.0, "klen150_track": 150.0}
C_CUT = 20.0
W_ROAD = 4.0
t0 = time.time()

fab = rasterio.open(ROI + "FABDEM_pingshan.tif")
Z = fab.read(1).astype(np.float64)
T = fab.transform
H, W = Z.shape
KX = math.cos(math.radians(28.65))
CELL_NS = abs(T.e) * 110574.0
CELL_EW = abs(T.a) * 111320.0 * KX

# 源: OSM + SegFormer 真路网(同 w4c-v2)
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
rf = rasterio.open("/data/bamboo_econ_20261103/out/sc_roads/"
                   "road_dist_z17s2_x4.tif")
dist_field = rf.read(1)
fT = rf.transform
ys, xs = np.nonzero(dist_field == 0)
del dist_field
xs_f, ys_f = fT * (xs + 0.5, ys + 0.5)
lons, lats = warp_transform("EPSG:3857", "EPSG:4326", xs_f, ys_f)
cols = ((np.asarray(lons) - T.c) / T.a).astype(np.int64)
rows = ((np.asarray(lats) - T.f) / T.e).astype(np.int64)
inb = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
real_cells = {(rows[inb] * W + cols[inb]).tolist()[i] for i in range(int(inb.sum()))} \
    if False else set((rows[inb] * W + cols[inb]).tolist())
real_cells = {c_ for c_ in real_cells if np.isfinite(Z[(c_ // W), (c_ % W)])}
del xs, ys, xs_f, ys_f, lons, lats, cols, rows, inb
src_arr = np.array(sorted(osm_cells | real_cells), dtype=np.int32)
print(f"sources {len(src_arr)}, {time.time()-t0:.0f}s", flush=True)

# 边(公共结构)
SHIFTS = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
          (0, 1), (1, -1), (1, 0), (1, 1)]
rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
node = rr * W + cc
EDGES = []
for dr, dc in SHIFTS:
    r_lo, r_hi = max(0, -dr), H - max(0, dr)
    c_lo, c_hi = max(0, -dc), W - max(0, dc)
    ln = math.hypot(dr * CELL_NS, dc * CELL_EW)
    Zu = Z[r_lo:r_hi, c_lo:c_hi]
    Zv = Z[r_lo + dr:r_hi + dr, c_lo + dc:c_hi + dc]
    u = node[r_lo:r_hi, c_lo:c_hi].ravel()
    v = node[r_lo + dr:r_hi + dr, c_lo + dc:c_hi + dc].ravel()
    dz = np.abs(Zv - Zu).ravel()
    ok = np.isfinite(Zu).ravel() & np.isfinite(Zv).ravel()
    EDGES.append((u[ok].astype(np.int32), v[ok].astype(np.int32), ln, dz[ok]))
del node, rr, cc
print(f"edges built {time.time()-t0:.0f}s", flush=True)

patches = json.load(open("/data/bamboo_econ_20261103/out/w4b/w4b_patches_v2.json",
                         encoding="utf-8"))
v2 = json.load(open("/data/bamboo_econ_20261103/out/w4c/w4c_v2_patches.json",
                    encoding="utf-8"))
Lh = {(round(x["lon"], 5), round(x["lat"], 5)): x["L_lcp_v2"] for x in v2}

summary = {"version": "w4d-v2 A_cut earthwork LCP (real-road sources)",
           "model": "link_cost = klen·L + 20·4·L·max(0,|dz|-0.1L)/2 元",
           "klen": KLEN, "results": {}}
for kn, klen in KLEN.items():
    us, vs, ws_ = [], [], []
    for u_, v_, ln, dz in EDGES:
        excess = np.maximum(0.0, dz - G_MAX * ln)
        cost = klen * ln + C_CUT * W_ROAD * ln * excess / 2.0
        us.append(u_); vs.append(v_); ws_.append(cost.astype(np.float64))
        us.append(v_); vs.append(u_); ws_.append(cost.astype(np.float64))
    g = coo_matrix((np.concatenate(ws_), (np.concatenate(us),
                                          np.concatenate(vs))),
                   shape=(H * W, H * W)).tocsr()
    del us, vs, ws_
    dist = dijkstra(g, directed=False, indices=src_arr, min_only=True)
    del g
    dist = dist.reshape(H, W)
    np.save(OUT + f"cost_{kn}.npy", dist.astype(np.float64))
    rows_out = []
    for p in patches:
        r = min(max(int(round((p["lat"] - T.f) / T.e - 0.5)), 0), H - 1)
        c = min(max(int(round((p["lon"] - T.c) / T.a - 0.5)), 0), W - 1)
        C = float(dist[r, c])
        row = dict(lon=p["lon"], lat=p["lat"], in_pingshan=p["in_pingshan"],
                   area_ha=p["area_ha"], Vi=p["Vi"], mu=p["mu"],
                   was_unreachable=(Lh.get((round(p["lon"], 5),
                                            round(p["lat"], 5))) is None))
        if np.isfinite(C):
            vstar = (CRF_M * C + FEE) / DC
            row.update(C_lcp=round(C), Vstar=round(vstar, 1),
                       verdict={yk: ("road" if p["Vi"][yk] >= vstar else
                                     ("steep_drone" if p["mu"] > 4 else "drone"))
                                for yk in p["Vi"]})
        else:
            row.update(C_lcp=None, verdict={yk: "no_road_access"
                                            for yk in p["Vi"]})
        rows_out.append(row)
    ok_ps = [r for r in rows_out if r["in_pingshan"]]
    was = [r for r in ok_ps if r["was_unreachable"]]
    saved = [r for r in was if r["C_lcp"] is not None]
    from collections import Counter
    cnt = {y: dict(Counter(r["verdict"][y] for r in ok_ps)) for y in
           ("y5", "y10", "y20")}
    saved_road_y10 = sum(1 for r in saved if r["verdict"]["y10"] == "road")
    summary["results"][kn] = {
        "patches": len(ok_ps),
        "was_unreachable": len(was),
        "earthwork_saved_finite": len(saved),
        "saved_road_at_y10": saved_road_y10,
        "C_p50_of_saved": round(float(np.percentile([r["C_lcp"] for r in saved], 50))) if saved else None,
        "verdicts": cnt}
    print(kn, summary["results"][kn], flush=True)

summary["runtime_s"] = round(time.time() - t0)
json.dump(summary, open(OUT + "w4d_v2_summary.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2, default=str)
print(json.dumps(summary["results"], ensure_ascii=False, indent=1), flush=True)
print("done", round(time.time() - t0), "s", flush=True)
