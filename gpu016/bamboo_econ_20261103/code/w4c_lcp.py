# -*- coding: utf-8 -*-
"""W4c: 路网多源 LCP 代价面(FABDEM 30m, 10% 纵坡硬约束) → 竹斑 L_lcp。
替代 W4b 的 μ·d 下界口径:
  - 8 邻域 Dijkstra(sciPy csgraph, 长度代价, |Δz|/link_len<=0.10 才可通行)
  - 源 = OSM 路网(加密<=50m 后映射到格); min_only 合并代价面
  - 每个竹斑(w4b-v2 斑心)读 L_lcp → 重算 V* 与判决; inf=路网不可达(新判决类)
自带验证:
  - 合成平面: dist≈欧氏
  - 合成墙: 绕行或 inf
  - 真实分布: L_lcp/d(L 面直距) sinuosity 分布应>=1
局限(记录进 summary): 8邻域阶梯偏差、无 A_cut 土方代价、无曲线半径项;
  10% 为 link 尺度离散约定(与 w3h 同义, 但无环邻域平滑)。
输出: /data/bamboo_econ_20261103/out/w4c/
"""
import json, math, os, sys, time
import numpy as np
import rasterio
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy import ndimage

ROI = "/data/bamboo_econ_20261103/roi/"
OUT = "/data/bamboo_econ_20261103/out/w4c/"
os.makedirs(OUT, exist_ok=True)
G_MAX = 0.10
CRF_M = 0.189
KAPPA, FEE = 5000.0, 5000.0
DC_SET = {"dc38": 38.0, "dc67": 67.0, "dc25_old": 25.0}
Y_SET = [5.0, 10.0, 20.0]
t0 = time.time()

fab = rasterio.open(ROI + "FABDEM_pingshan.tif")
Z = fab.read(1).astype(np.float64)
T = fab.transform
H, W = Z.shape
KX = math.cos(math.radians(28.65))
CELL_NS = abs(T.e) * 110574.0          # 29.80 m
CELL_EW = abs(T.a) * 111320.0 * KX     # 26.34 m
print(f"grid {H}x{W}, cell {CELL_EW:.1f}x{CELL_NS:.1f}m, "
      f"finite {np.isfinite(Z).mean():.3f}", flush=True)

# ---- 合成自检(小网格): 平面 & 墙 ----
def synth(Hs, Ws, wall=None):
    zs = np.zeros((Hs, Ws))
    if wall is not None:
        r0, c0, r1, c1 = wall
        zs[r0:r1, c0:c1] = 0.5 * CELL_NS  # 单步50% → 远超10%, 不可通行
    return zs

def dij_small(zs, src, dst):
    Hs, Ws = zs.shape
    us, vs, ws_ = [], [], []
    rr, cc = np.meshgrid(np.arange(Hs), np.arange(Ws), indexing="ij")
    for dr in (-1, 0, 1):
        for dc in (-1, 1) if dr == 0 else (-1, 0, 1):
            r_lo, r_hi = max(0, -dr), Hs - max(0, dr)
            c_lo, c_hi = max(0, -dc), Ws - max(0, dc)
            u = (rr[r_lo:r_hi, c_lo:c_hi] * Ws + cc[r_lo:r_hi, c_lo:c_hi]).ravel()
            v = (rr[r_lo + dr:r_hi + dr, c_lo + dc:c_hi + dc] * Ws
                 + cc[r_lo + dr:r_hi + dr, c_lo + dc:c_hi + dc]).ravel()
            ln = math.hypot(dr * CELL_NS, dc * CELL_EW)
            dz = np.abs(zs[r_lo + dr:r_hi + dr, c_lo + dc:c_hi + dc]
                        - zs[r_lo:r_hi, c_lo:c_hi]).ravel()
            ok = (dz / ln) <= G_MAX
            us.append(u[ok]); vs.append(v[ok]); ws_.append(np.full(ok.sum(), ln))
    g = coo_matrix((np.concatenate(ws_),
                    (np.concatenate(us), np.concatenate(vs))),
                   shape=(Hs * Ws, Hs * Ws)).tocsr()
    d = dijkstra(g, directed=False, indices=src, min_only=False)
    return d[dst]

flat = synth(40, 40)
d_flat = dij_small(flat, 0, 39 * 40 + 39)
expect_flat = math.hypot(39 * CELL_NS, 39 * CELL_EW)
wall = synth(60, 60, wall=(25, 0, 30, 60))
d_wall = dij_small(wall, 5 * 60 + 30, 55 * 60 + 30)
bump = np.zeros((60, 60))
bump[25:30, :] = 0.09 * CELL_NS  # 单步9%缓坎, 可通行
d_bump = dij_small(bump, 5 * 60 + 30, 55 * 60 + 30)
synth_tests = {
    "flat_dist_vs_euclid": {"got": round(float(d_flat), 1),
                            "expect": round(expect_flat, 1),
                            "pass": bool(abs(d_flat - expect_flat) < 1.0)},
    "wall_unreachable": {"got": str(d_wall),
                         "pass": bool(not np.isfinite(d_wall))},
    "bump9pct_reachable": {"got": str(d_bump),
                           "pass": bool(np.isfinite(d_bump))},
}
print("synthetic:", synth_tests, flush=True)

# ---- 真实格网边表(8邻域, 长度代价, 双向) ----
SHIFTS = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
          (0, 1), (1, -1), (1, 0), (1, 1)]
us, vs, ws_ = [], [], []
rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
node = rr * W + cc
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
    # 反向边
    us.append(v[ok].astype(np.int32)); vs.append(u[ok].astype(np.int32))
    ws_.append(np.full(int(ok.sum()), ln, dtype=np.float32))
del node, rr, cc
n_edges = int(sum(len(x) for x in us))
print(f"edges {n_edges/1e6:.1f}M, build {time.time()-t0:.0f}s", flush=True)
g = coo_matrix((np.concatenate(ws_),
                (np.concatenate(us), np.concatenate(vs))),
               shape=(H * W, H * W)).tocsr()
del us, vs, ws_
print(f"csr {g.nnz/1e6:.1f}M nnz, {time.time()-t0:.0f}s", flush=True)

# ---- 源: 路网点 → 格 ----
roads = json.load(open(ROI + "pingshan_roads.geojson", encoding="utf-8"))["features"]
src_cells = set()
for f in roads:
    c = np.array(f["geometry"]["coordinates"], dtype=float)
    dlon = np.diff(c[:, 0]) * 111320.0 * KX
    dlat = np.diff(c[:, 1]) * 110574.0
    for k in range(len(c) - 1):
        segm = math.hypot(dlon[k], dlat[k])
        nsub = max(1, int(math.ceil(segm / 50.0)))
        for j in range(nsub + 1):
            t_ = j / nsub
            lo, la = c[k, 0] + (c[k + 1, 0] - c[k, 0]) * t_, \
                     c[k, 1] + (c[k + 1, 1] - c[k, 1]) * t_
            col = int((lo - T.c) / T.a)
            row = int((la - T.f) / T.e)
            if 0 <= row < H and 0 <= col < W and np.isfinite(Z[row, col]):
                src_cells.add(row * W + col)
src_arr = np.array(sorted(src_cells), dtype=np.int32)
print(f"road source cells {len(src_arr)}, {time.time()-t0:.0f}s", flush=True)

dist = dijkstra(g, directed=False, indices=src_arr, min_only=True)
del g
dist = dist.reshape(H, W)
reach = np.isfinite(dist)
print(f"reachable fraction {reach.mean():.3f}, {time.time()-t0:.0f}s", flush=True)
np.save(OUT + "dist_road.npy", dist.astype(np.float32))

# ---- 竹斑(w4b-v2) 读 L_lcp → 重算 V*/判决 ----
patches = json.load(open("/data/bamboo_econ_20261103/out/w4b/w4b_patches_v2.json",
                         encoding="utf-8"))
CELL_M2 = CELL_EW * CELL_NS
rows = []
n_unreach = 0
for p in patches:
    r = int(round((p["lat"] - T.f) / T.e - 0.5))
    c = int(round((p["lon"] - T.c) / T.a - 0.5))
    r = min(max(r, 0), H - 1); c = min(max(c, 0), W - 1)
    L = float(dist[r, c])
    if not np.isfinite(L):
        n_unreach += 1
    Llcp = L if np.isfinite(L) else None
    row = dict(p)
    row["L_lcp"] = round(Llcp, 0) if Llcp is not None else None
    row["lcp_vs_probe"] = (round(Llcp / p["L_road"], 3)
                           if Llcp is not None else None)
    if Llcp is not None:
        vstar = {k: round((KAPPA * CRF_M * (Llcp / 1000.0) + FEE) / dc, 1)
                 for k, dc in DC_SET.items()}
    else:
        vstar = None
    row["Vstar_lcp"] = vstar
    verdict = {}
    for yk, V in p["Vi"].items():
        if vstar is None:
            verdict[yk] = "no_road_access"
        else:
            verdict[yk] = "road" if V >= vstar["dc38"] else (
                "steep_drone" if p["mu"] > 4.0 else "drone")
    row["verdict_lcp"] = verdict
    rows.append(row)

ok = [r for r in rows if r["in_pingshan"]]
ratios = [r["lcp_vs_probe"] for r in ok if r["lcp_vs_probe"] is not None]
cnt = {yk: {} for yk in ("y5", "y10", "y20")}
for r in ok:
    for yk, v in r["verdict_lcp"].items():
        cnt[yk][v] = cnt[yk].get(v, 0) + 1
lq = lambda p_: round(float(np.percentile(ratios, p_)), 3) if ratios else None
unreach_ps = sum(1 for r in ok if r["L_lcp"] is None)
summary = {
    "version": "w4c-v1 多源LCP(FABDEM 30m, 8邻域, 10%link约束, 长度代价)",
    "synthetic_tests": synth_tests,
    "grid": {"shape": [H, W], "cell_ew_m": round(CELL_EW, 2),
             "cell_ns_m": round(CELL_NS, 2), "reachable_fraction":
             round(float(reach.mean()), 4)},
    "road_source_cells": int(len(src_arr)),
    "patches_in_pingshan": len(ok),
    "no_road_access_pingshan": unreach_ps,
    "lcp_vs_probe_ratio": {"n": len(ratios), "p50": lq(50), "p90": lq(90),
                           "max": round(max(ratios), 3) if ratios else None,
                           "min": round(min(ratios), 3) if ratios else None},
    "verdict_counts_lcp_k5k_F5k_dc38": cnt,
    "params": {"kappa": KAPPA, "F": FEE, "CRF_M": CRF_M, "DC": DC_SET,
               "Y_t_ha_yr": Y_SET, "g_max_link": G_MAX,
               "cost": "length-only(无A_cut土方/曲线半径项)"},
    "limitations": [
        "8邻域阶梯: 中等坡上 L_lcp 偏长(对修路不利); 无环邻域平滑",
        "长度代价: 未含 A_cut 土方与横坡造价 → 与 w3 造价最优口径不同",
        "10% 为 link 尺度(30m)离散约定, 非 w3h 环邻域插值约定",
        "OSM 漏土路: 不可达类可能被土路救活; 单产/Δc/F 未定, 情景标签",
    ],
    "runtime_s": round(time.time() - t0, 0),
}
print(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
      flush=True)
with open(OUT + "w4c_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
with open(OUT + "w4c_patches.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, default=str)
