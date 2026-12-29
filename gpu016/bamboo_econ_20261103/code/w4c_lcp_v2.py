# -*- coding: utf-8 -*-
"""W4c v2: 路源升级 OSM ∪ SegFormer真路网(16服务器 out/sc_roads)。
背景: w4c-v1 仅用 OSM 源, 155/158 斑不可达是"OSM漏土路"口径的上界;
协作者 2026-11-06 深夜已产出真路网距离场(18,687张 z17s2 卫片 SegFormer-B1,
清洗 area>=100px & elongation>=1.8, 路面占3.22%, unpaved IoU 0.128 弱类须引用)。
模型: 已有路(OSM∪真路网)为源、豁免坡度约束; 新建路段 link |Δz|/len<=10%;
      8邻域 Dijkstra 长度代价 → 每竹斑 L_lcp_v2。
判决: V* = (κ·0.189·L_km + F)/Δc, κ∈{5000挖机下界, 150000机耕道主, 350000硬化},
      F=5000, Δc=38主; y∈{5,10,20}; 与 v1(OSM-only) 对比。
输出: /data/bamboo_econ_20261103/out/w4c/{w4c_v2_summary.json, w4c_v2_patches.json,
      dist_road_v2.npy}
"""
import json, math, os, sys, time
import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

ROI = "/data/bamboo_econ_20261103/roi/"
OUT = "/data/bamboo_econ_20261103/out/w4c/"
os.makedirs(OUT, exist_ok=True)
G_MAX = 0.10
CRF_M = 0.189
FEE = 5000.0
DC_SET = {"dc38": 38.0, "dc67": 67.0}
Y_SET = [5.0, 10.0, 20.0]
KAPPA_SET = {"k5k_dig_lower": 5000.0, "k150k_track_main": 150000.0,
             "k350k_hardened": 350000.0}
t0 = time.time()

fab = rasterio.open(ROI + "FABDEM_pingshan.tif")
Z = fab.read(1).astype(np.float64)
T = fab.transform
H, W = Z.shape
KX = math.cos(math.radians(28.65))
CELL_NS = abs(T.e) * 110574.0
CELL_EW = abs(T.a) * 111320.0 * KX

# ---- 源1: OSM 路网(同 v1) ----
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
            t_ = j / nsub
            lo = c[k, 0] + (c[k + 1, 0] - c[k, 0]) * t_
            la = c[k, 1] + (c[k + 1, 1] - c[k, 1]) * t_
            col = int((lo - T.c) / T.a)
            row = int((la - T.f) / T.e)
            if 0 <= row < H and 0 <= col < W and np.isfinite(Z[row, col]):
                osm_cells.add(row * W + col)
print(f"osm source cells {len(osm_cells)}, {time.time()-t0:.0f}s", flush=True)

# ---- 源2: SegFormer 真路网距离场(==0 像元 → FABDEM 30m 格) ----
rf = rasterio.open("/data/bamboo_econ_20261103/out/sc_roads/"
                   "road_dist_z17s2_x4.tif")
dist_field = rf.read(1)
fT = rf.transform
ys, xs = np.nonzero(dist_field == 0)
del dist_field
xs_f, ys_f = fT * (xs + 0.5, ys + 0.5)          # 3857
lons, lats = warp_transform("EPSG:3857", "EPSG:4326", xs_f, ys_f)
cols = ((np.asarray(lons) - T.c) / T.a).astype(np.int64)
rows = ((np.asarray(lats) - T.f) / T.e).astype(np.int64)
inb = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
real_cells = set((rows[inb] * W + cols[inb]).tolist())
# 剔除落在 FABDEM 无效值的格
real_cells = {c_ for c_ in real_cells
              if np.isfinite(Z[(c_ // W), (c_ % W)])}
print(f"segformer road px {len(xs)}, mapped 30m cells {len(real_cells)}, "
      f"{time.time()-t0:.0f}s", flush=True)
del xs, ys, xs_f, ys_f, lons, lats, cols, rows, inb

src_arr = np.array(sorted(osm_cells | real_cells), dtype=np.int32)
# 真路网窗口(3857 bounds)转度, 用于分区归因
lo_c, la_c = warp_transform("EPSG:3857", "EPSG:4326",
                            [rf.bounds.left, rf.bounds.right],
                            [rf.bounds.bottom, rf.bounds.top])
real_win = [round(lo_c[0], 4), round(la_c[0], 4), round(lo_c[1], 4),
            round(la_c[1], 4)]
n_src_real_only = len(real_cells - osm_cells)

# ---- 图(同 v1: 8邻域, 长度代价, |Δz|/len<=10%) ----
SHIFTS = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
          (0, 1), (1, -1), (1, 0), (1, 1)]
rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
node = rr * W + cc
us, vs, ws_ = [], [], []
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
    ok &= (dz / ln) <= G_MAX
    us.append(u[ok].astype(np.int32)); vs.append(v[ok].astype(np.int32))
    ws_.append(np.full(int(ok.sum()), ln, dtype=np.float32))
    us.append(v[ok].astype(np.int32)); vs.append(u[ok].astype(np.int32))
    ws_.append(np.full(int(ok.sum()), ln, dtype=np.float32))
del node, rr, cc
g = coo_matrix((np.concatenate(ws_), (np.concatenate(us), np.concatenate(vs))),
               shape=(H * W, H * W)).tocsr()
del us, vs, ws_
print(f"csr {g.nnz/1e6:.1f}M nnz, {time.time()-t0:.0f}s", flush=True)

dist = dijkstra(g, directed=False, indices=src_arr, min_only=True)
del g
dist = dist.reshape(H, W)
reach = np.isfinite(dist)
print(f"reachable fraction {reach.mean():.3f}, {time.time()-t0:.0f}s", flush=True)
np.save(OUT + "dist_road_v2.npy", dist.astype(np.float32))

# ---- 竹斑读数 + 判决网格 ----
patches = json.load(open("/data/bamboo_econ_20261103/out/w4b/w4b_patches_v2.json",
                         encoding="utf-8"))
rows = []
for p in patches:
    r = min(max(int(round((p["lat"] - T.f) / T.e - 0.5)), 0), H - 1)
    c = min(max(int(round((p["lon"] - T.c) / T.a - 0.5)), 0), W - 1)
    L = float(dist[r, c])
    row = dict(p)
    row["L_lcp_v2"] = round(L, 0) if np.isfinite(L) else None
    row["in_realroad_window"] = bool(real_win[0] <= p["lon"] <= real_win[2]
                                     and real_win[1] <= p["lat"] <= real_win[3])
    vstar_grid, verdict_grid = {}, {}
    for kn, kap in KAPPA_SET.items():
        for dc_k, dc in DC_SET.items():
            key = f"{kn}_{dc_k}"
            if np.isfinite(L):
                vs_ = (kap * CRF_M * (L / 1000.0) + FEE) / dc
                vstar_grid[key] = round(vs_, 1)
                verdict_grid[key] = {}
                for yk, V in p["Vi"].items():
                    verdict_grid[key][yk] = (
                        "road" if V >= vs_ else
                        ("steep_drone" if p["mu"] > 4.0 else "drone"))
            else:
                verdict_grid[key] = {yk: "no_road_access" for yk in p["Vi"]}
    row["Vstar_grid"] = vstar_grid
    row["verdict_grid"] = verdict_grid
    rows.append(row)

ok = [r for r in rows if r["in_pingshan"]]
main_key = "k150k_track_main_dc38"


def cnt_by(key):
    cnt = {yk: {} for yk in ("y5", "y10", "y20")}
    for r in ok:
        for yk, v in r["verdict_grid"][key].items():
            cnt[yk][v] = cnt[yk].get(v, 0) + 1
    return cnt


v1_rows = json.load(open("/data/bamboo_econ_20261103/out/w4c/w4c_patches.json",
                         encoding="utf-8"))
Lv1 = {(round(x["lon"], 5), round(x["lat"], 5)): x["L_lcp"] for x in v1_rows}
ratios = [r["L_lcp_v2"] / Lv1[(round(r["lon"], 5), round(r["lat"], 5))]
          for r in ok if r["L_lcp_v2"] is not None
          and Lv1.get((round(r["lon"], 5), round(r["lat"], 5))) is not None]
unreach_v2 = sum(1 for r in ok if r["L_lcp_v2"] is None)
unreach_win = sum(1 for r in ok if r["L_lcp_v2"] is None
                  and r["in_realroad_window"])
summary = {
    "version": "w4c-v2 真路网源(OSM∪SegFormer) LCP",
    "sources": {"osm_cells": len(osm_cells),
                "segformer_cells": len(real_cells),
                "segformer_real_only": n_src_real_only,
                "realroad_window_deg": real_win,
                "note": "已有路豁免坡度约束; 新建段 link<=10%; "
                        "unpaved IoU 0.128/hard 0.081 弱类须引用; "
                        "缺1瓦片(103411,54448)"},
    "grid": {"shape": [H, W], "reachable_fraction": round(float(reach.mean()), 4)},
    "patches_in_pingshan": len(ok),
    "no_road_access_v2": unreach_v2,
    "no_road_access_in_window": unreach_win,
    "lcp_v2_vs_v1_ratio": {"n": len(ratios),
                           "p50": round(float(np.percentile(ratios, 50)), 3) if ratios else None,
                           "min": round(min(ratios), 3) if ratios else None},
    "verdicts_main_k150k_dc38": cnt_by(main_key),
    "verdicts_k5k_dc38": cnt_by("k5k_dig_lower_dc38"),
    "verdicts_k350k_dc38": cnt_by("k350k_hardened_dc38"),
    "verdicts_k150k_dc67": cnt_by("k150k_track_main_dc67"),
    "params": {"CRF_M": CRF_M, "F": FEE, "DC": DC_SET, "Y": Y_SET,
               "KAPPA": KAPPA_SET,
               "kappa_sources": "5k=挖机开挖下界(旧访谈); 150k=机耕道主情景"
                                "(协作者2026-11-06爬取锚定); 350k=硬化对照"},
    "limitations": [
        "真路网窗口仅主簇(~0.35°×0.35°), 窗外源=OSM(偏不可达)",
        "土路 IoU 0.128: 距离/源位置有噪, 结论按量级读",
        "10% 为 30m link 离散约定; 长度代价无 A_cut",
        "单产y/Δc/F 未定, 全部情景标签",
    ],
    "runtime_s": round(time.time() - t0, 0),
}
print(json.dumps(summary, ensure_ascii=False, indent=2, default=str), flush=True)
with open(OUT + "w4c_v2_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
with open(OUT + "w4c_v2_patches.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, default=str)
