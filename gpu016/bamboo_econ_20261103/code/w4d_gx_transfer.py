# -*- coding: utf-8 -*-
"""W4d-DINOv3: 用 DINOv3+OSM(masks_clean) 替换旧 SegFormer 路源, 重算精确挖填 LCP。
动机: w4d 原源集 = OSM ∪ 旧SegFormer; 已核实 10 个 C_lcp==0 的斑全部是
      "仅旧SegFormer判为路"(斑中心5x5邻域内无OSM), 即误报假路把造价压成 0。
      旧SegFormer纯林误报路占比中位 4.70%, DINOv3+OSM 降到 0.29%(≈16倍)。
模型与 w4d_acut.py 完全一致(不改成本口径):
      link 造价 = klen·L + c_cut·w_road·L·max(0,|dz|-g_max·L)/2
      G_MAX=0.10, C_CUT=20元/m3, W_ROAD=4m, CRF_M=0.189, FEE=5000, DC=38
只读现有结果; 新输出写 out/w4d_dinov3/ (不动 out/w4d 与 out/sc_roads)。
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
from PIL import Image

ROI = "/data/bamboo_econ_20261103/roi/"
OLD = "/data/bamboo_econ_20261103/out/w4d/"
MASKS = "/data/bamboo_econ_20261103/out/sc_roads_dinov3/masks_clean/"
OUT = "/data/bamboo_econ_20261103/out/w4d_gx/"
os.makedirs(OUT, exist_ok=True)
Image.MAX_IMAGE_PIXELS = None

G_MAX, CRF_M, FEE, DC = 0.10, 0.189, 5000.0, 38.0
C_CUT, W_ROAD = 20.0, 4.0
KLEN_SET = {"gx12_transfer": (12.0, 20.0), "gx12_rock": (12.0, 40.0), "gx12_flat_cf": (12.0, 0.0), "cx749_allin": (74.875, 0.0), "anji738_allin": (73.8, 0.0)}
ZOOM, MSIZE = 17, 512
WORLD = 40075016.686
TS = WORLD / 2 ** ZOOM
t0 = time.time()

fab = rasterio.open(ROI + "FABDEM_pingshan.tif")
Z = fab.read(1).astype(np.float64)
T = fab.transform
H, W = Z.shape
KX = math.cos(math.radians(28.65))
CELL_NS = abs(T.e) * 110574.0
CELL_EW = abs(T.a) * 111320.0 * KX
print("FABDEM", H, W, "cell_m", round(CELL_EW, 1), round(CELL_NS, 1), flush=True)

# ---- OSM 源(与原脚本逐行一致) ----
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
print("osm_cells", len(osm_cells), round(time.time() - t0), "s", flush=True)

# ---- 旧 SegFormer 源(用于对比) ----
rf = rasterio.open("/data/bamboo_econ_20261103/out/sc_roads/road_dist_z17s2_x4.tif")
df = rf.read(1)
fT = rf.transform
ys, xs = np.nonzero(df == 0)
del df
xf, yf = fT * (xs + 0.5, ys + 0.5)
lo_, la_ = warp_transform("EPSG:3857", "EPSG:4326", xf, yf)
cc = ((np.asarray(lo_) - T.c) / T.a).astype(np.int64)
rr = ((np.asarray(la_) - T.f) / T.e).astype(np.int64)
ib = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
sf_cells = set((rr[ib] * W + cc[ib]).tolist())
sf_cells = {c_ for c_ in sf_cells if np.isfinite(Z[c_ // W, c_ % W])}
del ys, xs, xf, yf, lo_, la_, cc, rr, ib
print("segformer_cells", len(sf_cells), round(time.time() - t0), "s", flush=True)

# ---- DINOv3 源: 逐瓦片把 road 像素映射到 FABDEM 格 ----
lon0, lat0 = T.c, T.f
lon1 = T.c + T.a * W
lat1 = T.f + T.e * H


def ytile(lat):
    return int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * 2 ** ZOOM)


x0 = int((lon0 + 180) / 360 * 2 ** ZOOM) - 1
x1 = int((lon1 + 180) / 360 * 2 ** ZOOM) + 2
y0 = ytile(lat0) - 1   # 北(lat0=T.f)→tile y 小
y1 = ytile(lat1) + 2   # 南(lat1=T.f+T.e*H)→tile y 大
dinov3_cells = set()
ntile = npx = 0
HALF = WORLD / 2   # 20037508.343 墨卡托半宽
for tx in range(x0, x1):
    xm = -HALF + tx * TS
    for ty in range(y0, y1):
        fn = MASKS + "%d_%d.png" % (tx, ty)
        if not os.path.exists(fn):
            continue
        a = np.asarray(Image.open(fn))
        if a.ndim == 3:
            a = a[:, :, 0]
        ry, rx = np.nonzero(a > 0)
        if len(ry) == 0:
            continue
        ntile += 1
        npx += len(ry)
        ym = HALF - ty * TS
        mx = xm + (rx + 0.5) * (TS / MSIZE)
        my = ym - (ry + 0.5) * (TS / MSIZE)
        lon = mx / HALF * 180.0
        lat = np.degrees(np.arctan(np.sinh(my / HALF * math.pi)))
        col = ((lon - T.c) / T.a).astype(np.int64)
        row = ((lat - T.f) / T.e).astype(np.int64)
        ok = (row >= 0) & (row < H) & (col >= 0) & (col < W)
        if ok.any():
            dinov3_cells.update((row[ok] * W + col[ok]).tolist())
    if tx % 40 == 0:
        print("tile x", tx, "cells", len(dinov3_cells), round(time.time() - t0), "s", flush=True)
dinov3_cells = {c_ for c_ in dinov3_cells if np.isfinite(Z[c_ // W, c_ % W])}
print("dinov3 tiles", ntile, "road_px", npx, "cells", len(dinov3_cells),
      round(time.time() - t0), "s", flush=True)

src_new = np.array(sorted(osm_cells | dinov3_cells), dtype=np.int32)
src_old = np.array(sorted(osm_cells | sf_cells), dtype=np.int32)
print("src_new", len(src_new), "src_old", len(src_old),
      "sf_only", len(sf_cells - osm_cells), "dino_only", len(dinov3_cells - osm_cells),
      "sf_not_in_dino", len(sf_cells - dinov3_cells - osm_cells), flush=True)

# ---- 边(与原脚本一致) ----
SHIFTS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
rr_, cc_ = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
node = rr_ * W + cc_
edges = []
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
    edges.append((u[ok].astype(np.int32), v[ok].astype(np.int32), ln, dz[ok]))
del node, rr_, cc_
print("edges built", round(time.time() - t0), "s", flush=True)

patches = json.load(open("/data/bamboo_econ_20261103/out/w4b/w4b_patches_v2.json", encoding="utf-8"))
old_tr = {(round(p["lon"], 5), round(p["lat"], 5)): p
          for p in json.load(open(OLD + "w4d_patches_klen150_track.json", encoding="utf-8"))}
v2 = {(round(p["lon"], 5), round(p["lat"], 5)): p
      for p in json.load(open("/data/bamboo_econ_20261103/out/w4c/w4c_v2_patches.json", encoding="utf-8"))}

summary = {"version": "w4d-gx-transfer-v1",
           "model": "link_cost = klen*L + 20*4*L*max(0,|dz|-0.1L)/2 (与w4d_acut一致)",
           "source_change": "OSM ∪ 旧SegFormer → OSM ∪ DINOv3+OSM(masks_clean)",
           "source_cells": {"osm": len(osm_cells), "segformer": len(sf_cells),
                            "dinov3": len(dinov3_cells), "src_old": len(src_old), "src_new": len(src_new),
                            "segformer_only_not_osm": len(sf_cells - osm_cells),
                            "dinov3_only_not_osm": len(dinov3_cells - osm_cells),
                            "segformer_cells_dropped": len(sf_cells - dinov3_cells - osm_cells)},
           "results": {}}

for kn, (klen, ccut) in KLEN_SET.items():
    us, vs, ws = [], [], []
    for u_, v_, ln, dz in edges:
        excess = np.maximum(0.0, dz - G_MAX * ln)
        cost = klen * ln + ccut * W_ROAD * ln * excess / 2.0
        us.append(u_); vs.append(v_); ws.append(cost.astype(np.float64))
        us.append(v_); vs.append(u_); ws.append(cost.astype(np.float64))
    g = coo_matrix((np.concatenate(ws), (np.concatenate(us), np.concatenate(vs))),
                   shape=(H * W, H * W)).tocsr()
    del us, vs, ws
    dist, pred, _srcs = dijkstra(g, directed=False, indices=src_new, min_only=True,
                                 return_predecessors=True)
    dist = dist.reshape(H, W)
    pred = pred.reshape(H, W)
    del g
    pass  # gx: 不存 npy
    print(kn, "dijkstra done", round(time.time() - t0), "s", flush=True)

    rows_out = []
    for p in patches:
        r = min(max(int(round((p["lat"] - T.f) / T.e - 0.5)), 0), H - 1)
        c = min(max(int(round((p["lon"] - T.c) / T.a - 0.5)), 0), W - 1)
        C = float(dist[r, c])
        # 回溯 LCP 路径长度(米): 沿 predecessor 走到源(pred<0)
        Lp, cur, hops = 0.0, r * W + c, 0
        while cur >= 0 and hops < 200000:
            pr = pred[cur // W, cur % W]
            if pr < 0:
                break
            r1, c1 = cur // W, cur % W
            r2, c2 = pr // W, pr % W
            Lp += math.hypot((r2 - r1) * CELL_NS, (c2 - c1) * CELL_EW)
            cur = int(pr)
            hops += 1
        key = (round(p["lon"], 5), round(p["lat"], 5))
        o = old_tr.get(key, {})
        q = v2.get(key, {})
        cell = r * W + c
        row = dict(lon=p["lon"], lat=p["lat"], in_pingshan=p["in_pingshan"],
                   area_ha=p["area_ha"], Vi=p["Vi"], mu=p["mu"],
                   L_hard_cap=q.get("L_lcp_v2"), d_road_w4c=q.get("d_road"), L_road_w4c=q.get("L_road"),
                   L_lcp_dinov3_m=round(Lp, 1), lcp_hops=hops,
                   C_lcp_old=o.get("C_lcp"), Vstar_old=o.get("Vstar_w4d"),
                   src_osm=cell in osm_cells, src_segformer=cell in sf_cells, src_dinov3=cell in dinov3_cells)
        if np.isfinite(C):
            vs_ = (CRF_M * C + FEE) / DC
            row.update(C_lcp=round(C, 0), Vstar_w4d=round(vs_, 1),
                       kappa_implied_yuan_km=round(C / (Lp / 1000.0), 0) if Lp > 0 else None,
                       verdict_w4d={yk: ("road" if V >= vs_ else ("steep_drone" if p["mu"] > 4 else "drone"))
                                    for yk, V in p["Vi"].items()})
            Ecut = C - klen * Lp
            row.update(E_cut=round(Ecut, 0),
                       E_cut_per_m=round(Ecut / Lp, 3) if Lp > 0 else None,
                       excess_depth_m=round(Ecut / (ccut * W_ROAD * Lp), 4) if (Lp > 0 and ccut > 0) else None,
                       terrain_multiplier=round(C / (klen * Lp), 3) if Lp > 0 else None,
                       kappa_base_yuan_m=klen, c_cut_used=ccut)
        else:
            row.update(C_lcp=None, verdict_w4d={yk: "no_road_access" for yk in p["Vi"]})
        co, cn = row["C_lcp_old"], row["C_lcp"]
        row["delta_yuan"] = round(cn - co, 0) if (co is not None and cn is not None) else None
        row["was_zero_now_positive"] = bool(co == 0 and cn is not None and cn > 0)
        rows_out.append(row)
    json.dump(rows_out, open(OUT + "w4d_patches_%s_dinov3.json" % kn, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    ps = [r for r in rows_out if r["in_pingshan"]]
    both = [r for r in ps if r["C_lcp_old"] is not None and r["C_lcp"] is not None]
    dz = [r for r in both if r["delta_yuan"] != 0]
    summary["results"][kn] = {
        "patches_in_pingshan": len(ps),
        "old_zero_capex": sum(1 for r in ps if r["C_lcp_old"] == 0),
        "new_zero_capex": sum(1 for r in ps if r["C_lcp"] == 0),
        "new_unreachable": sum(1 for r in ps if r["C_lcp"] is None),
        "changed_n": len(dz),
        "increased_n": sum(1 for r in dz if r["delta_yuan"] > 0),
        "decreased_n": sum(1 for r in dz if r["delta_yuan"] < 0),
        "delta_p50": round(float(np.median([r["delta_yuan"] for r in dz])), 0) if dz else None,
        "C_new_p50": round(float(np.median([r["C_lcp"] for r in ps if r["C_lcp"] is not None])), 0),
        "C_old_p50": round(float(np.median([r["C_lcp_old"] for r in ps if r["C_lcp_old"] is not None])), 0),
    }
    print(kn, json.dumps(summary["results"][kn], ensure_ascii=False), flush=True)

summary["runtime_s"] = round(time.time() - t0)
json.dump(summary, open(OUT + "w4d_dinov3_summary.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1, default=str)
print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
print("done", round(time.time() - t0), "s", flush=True)