# -*- coding: utf-8 -*-
"""W4d: A_cut 土方代价版 LCP — 回答"挖填能救回多少个 w4c-v2 的不可达斑, 代价多少"。
模型: link 造价(元) = kappa_len·L + c_cut·w_road·L·max(0,|dz|-g_max·L)/2
  - 坡度<=10% 的 link 只付长度项(常规土石方已含在 kappa_len);
  - >10% 的 link 允许通过, 但按"维持 g_max 纵坡需切削的三角楔体积"计挖方费;
  - 体积 = w·L·Δh_excess/2 (Δh_excess=|dz|-g_max·L, 三角近似, 只算挖不算填=保守偏贵一半场景)。
源: 同 w4c-v2 = OSM ∪ SegFormer 真路网(已有路豁免一切代价, 只作起点)。
判决: C_LCP(元) → V* = (CRF_M·C_LCP + F)/Δc, V_i>=V* 判修路;
      与 w4c-v2 硬约束结果对比, 报告"救回数"。
kappa_len 两档: 5 元/m(挖机开挖下界=5k/km), 150 元/m(机耕道=15万/km)。
参数: c_cut=20 元/m3(挖机170元/h, 8-15 m3/h → 12-25 元/m3 取中); w_road=4m;
      CRF_M=0.189, F=5000, Δc=38 主。
输出: /data/bamboo_econ_20261103/out/w4d/
"""
import json, math, os, sys, time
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
KLEN_SET = {"klen5_dig": 5.0, "klen150_track": 150.0}
C_CUT = 20.0     # 元/m3
W_ROAD = 4.0     # m
t0 = time.time()

fab = rasterio.open(ROI + "FABDEM_pingshan.tif")
Z = fab.read(1).astype(np.float64)
T = fab.transform
H, W = Z.shape
KX = math.cos(math.radians(28.65))
CELL_NS = abs(T.e) * 110574.0
CELL_EW = abs(T.a) * 111320.0 * KX

# ---- 合成自检: 平面/墙(可爬但贵)/缓坎 ----
def cost_link(dz, ln, klen):
    excess = np.maximum(0.0, np.abs(dz) - G_MAX * ln)
    return klen * ln + C_CUT * W_ROAD * ln * excess / 2.0

syn = {
    "flat_1km_klen150": round(float(cost_link(np.array([0.0]), 1000.0, 150.0)[0]), 0),
    "cliff_15m_over_30m_klen150": round(float(cost_link(np.array([15.0]), 30.0, 150.0)[0]), 0),
    "gentle_9pct_1km_klen150": round(float(cost_link(np.array([90.0]), 1000.0, 150.0)[0]), 0),
}
print("synthetic link costs:", syn, flush=True)
# 墙(w=0.5*29.8=14.9m/30m)过墙费:
print("wall_cross_cost:", round(float(cost_link(np.array([14.9]), 29.8, 150.0)[0]), 0), flush=True)

# ---- 源: 复用 w4c-v2 的源集 ----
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
real_cells = set((rows[inb] * W + cols[inb]).tolist())
real_cells = {c_ for c_ in real_cells
              if np.isfinite(Z[(c_ // W), (c_ % W)])}
del xs, ys, xs_f, ys_f, lons, lats, cols, rows, inb
src_arr = np.array(sorted(osm_cells | real_cells), dtype=np.int32)
print(f"sources {len(src_arr)}, {time.time()-t0:.0f}s", flush=True)

# ---- 图: 8邻域, 造价 = max(两档klen的边价) 分别跑; 先建公共结构 ----
SHIFTS = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
          (0, 1), (1, -1), (1, 0), (1, 1)]
rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
node = rr * W + cc
edges = []   # (u, v, ln, dz)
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
    edges.append((u[ok].astype(np.int32), v[ok].astype(np.int32),
                  ln, dz[ok]))
del node, rr, cc
print(f"edges built, {time.time()-t0:.0f}s", flush=True)

patches = json.load(open("/data/bamboo_econ_20261103/out/w4b/w4b_patches_v2.json",
                         encoding="utf-8"))
v2 = json.load(open("/data/bamboo_econ_20261103/out/w4c/w4c_v2_patches.json",
                    encoding="utf-8"))
Lv2 = {(round(x["lon"], 5), round(x["lat"], 5)): x["L_lcp_v2"] for x in v2}
results = {}
dists = {}
for kn, klen in KLEN_SET.items():
    us, vs, ws_ = [], [], []
    for u_, v_, ln, dz in edges:
        cost = cost_link(dz, ln, klen)
        us.append(u_); vs.append(v_); ws_.append(cost.astype(np.float64))
        us.append(v_); vs.append(u_); ws_.append(cost.astype(np.float64))
    g = coo_matrix((np.concatenate(ws_), (np.concatenate(us),
                                          np.concatenate(vs))),
                   shape=(H * W, H * W)).tocsr()
    del us, vs, ws_
    d_ = dijkstra(g, directed=False, indices=src_arr, min_only=True)
    del g
    d_ = d_.reshape(H, W)
    dists[kn] = d_
    np.save(OUT + f"cost_{kn}.npy", d_.astype(np.float64))
    print(f"{kn} done, {time.time()-t0:.0f}s", flush=True)

    rows_out = []
    for p in patches:
        r = min(max(int(round((p["lat"] - T.f) / T.e - 0.5)), 0), H - 1)
        c = min(max(int(round((p["lon"] - T.c) / T.a - 0.5)), 0), W - 1)
        C = float(d_[r, c])
        key = (round(p["lon"], 5), round(p["lat"], 5))
        row = dict(lon=p["lon"], lat=p["lat"], in_pingshan=p["in_pingshan"],
                   area_ha=p["area_ha"], Vi=p["Vi"], mu=p["mu"],
                   L_hard_cap=Lv2.get(key))
        if np.isfinite(C):
            vstar = (CRF_M * C + FEE) / DC
            row["C_lcp"] = round(C, 0)
            row["Vstar_w4d"] = round(vstar, 1)
            verd = {}
            for yk, V in p["Vi"].items():
                verd[yk] = "road" if V >= vstar else (
                    "steep_drone" if p["mu"] > 4.0 else "drone")
            row["verdict_w4d"] = verd
        else:
            row["C_lcp"] = None
            row["verdict_w4d"] = {yk: "no_road_access" for yk in p["Vi"]}
        rows_out.append(row)
    results[kn] = rows_out

    ok_ps = [r for r in rows_out if r["in_pingshan"]]
    was_unreach = [r for r in ok_ps if r["L_hard_cap"] is None]
    saved = [r for r in was_unreach if r["C_lcp"] is not None]
    from collections import Counter
    cnt_y = {y: dict(Counter(r["verdict_w4d"][y] for r in ok_ps))
             for y in ("y5", "y10", "y20")}
    results[kn + "_stats"] = {
        "patches": len(ok_ps),
        "was_hardcap_unreachable": len(was_unreach),
        "earthwork_saved_finite_cost": len(saved),
        "saved_and_road_at_y10": sum(
            1 for r in saved if r["verdict_w4d"]["y10"] == "road"),
        "C_lcp_q_of_saved_yuan": {"p50": round(float(np.percentile(
            [r["C_lcp"] for r in saved], 50)), 0) if saved else None,
            "p90": round(float(np.percentile(
                [r["C_lcp"] for r in saved], 90)), 0) if saved else None},
        "verdicts_y10": cnt_y["y10"],
    }
    print(kn, results[kn + "_stats"], flush=True)

summary = {
    "version": "w4d-v1 A_cut土方代价LCP(硬约束→计价)",
    "model": "link_cost = klen·L + c_cut·w·L·max(0,|dz|-10%·L)/2; "
             "c_cut=20元/m3, w=4m; 源=OSM∪SegFormer真路网(豁免)",
    "kappa_len": {k: v for k, v in KLEN_SET.items()},
    "synthetic": syn,
    "klen5_dig": results["klen5_dig_stats"],
    "klen150_track": results["klen150_track_stats"],
    "verdict_rule": "V_i >= (0.189·C_LCP+5000)/38 → road",
    "limitations": [
        "三角楔挖方近似(只算挖不算填, 陡下坡偏贵); 无挡墙/涵洞/曲线半径",
        "c_cut/w_road 未人工确认(挖机170元/h 反标量级)",
        "坡向交替的挖填段成本被高估(同体积分判挖填)",
        "单产y情景标签; 真路网窗内源才含土路",
    ],
    "runtime_s": round(time.time() - t0, 0),
}
with open(OUT + "w4d_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
for kn in KLEN_SET:
    with open(OUT + f"w4d_patches_{kn}.json", "w", encoding="utf-8") as f:
        json.dump(results[kn], f, ensure_ascii=False, default=str)
print(json.dumps(summary, ensure_ascii=False, indent=2, default=str), flush=True)
