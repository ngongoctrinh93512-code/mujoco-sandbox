# -*- coding: utf-8 -*-
"""W3c: 县界精算 + 验证扩容 + M3挖方造价标定。
A) 屏山县界(shapely contains_xy)内轨迹/吨数精算。
B) 长路切~2.5km段逐段验证, 样本扩容。
C) 边成本 = L*(c0 + p_ex/eta_ex * A_cut(s⊥)) (大纲M3公式),
   Dijkstra双跑: 纯长度 vs 造价, 输出 元/km~横坡 标定表。
输出: /data/bamboo_econ_20261103/out/w3/w3c_results.json + w3c_costs.png
"""
import json
import math
import os
import numpy as np
import rasterio
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import pyarrow.parquet as pq
import shapely
from shapely.geometry import shape
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROI = "/data/bamboo_econ_20261103/roi/"
BASE = "/data/sc_diaoyun_23acct_20261102/trajectory/"
OUT = "/data/bamboo_econ_20261103/out/w3/"
BBOX = (103.80, 28.32, 104.58, 28.97)
G_MAX = 0.10
R_PIX = 4
LAT_C = (BBOX[1] + BBOX[3]) / 2
MX = 30.0 * math.cos(math.radians(LAT_C))
MY = 30.0

# ---- M3 造价参数(可调) ----
W_ROAD = 3.5      # 路宽 m
B_HALF = 0.5      # 半挖半填
S_FILL = 0.7      # 超过此横坡全挖
SC = 1.25         # 边坡坡率 tan
P_EX = 170.0      # 挖机 元/h
ETA_EX = 35.0     # 挖机 m3/h (标定目标: 好挖~5000 艰险~10000 元/km)
C0_M = 0.8        # 基础 元/m

R_E = 6371000.0


def hav(a, b):
    lo1, la1, lo2, la2 = map(math.radians, [a[0], a[1], b[0], b[1]])
    h = (math.sin((la2 - la1) / 2) ** 2
         + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2)
    return 2 * R_E * math.asin(math.sqrt(h))


OFFS = [(dx, dy) for dx in range(-R_PIX, R_PIX + 1)
        for dy in range(-R_PIX, R_PIX + 1)
        if (dx, dy) != (0, 0) and dx * dx + dy * dy <= R_PIX * R_PIX]
OFF_LEN = {o: math.hypot(o[0] * MX, o[1] * MY) for o in OFFS}


def a_cut(s):
    """挖方面积 m2; s=横坡tan; b 按 s_fill 切换(支持数组)"""
    s = np.asarray(s, dtype=float)
    b = np.where(s <= S_FILL, B_HALF, 1.0)
    return (b * W_ROAD) ** 2 * s * SC / (2.0 * np.maximum(SC - s, 1e-3))


def solve_window(z, start_rc, end_rc, cost_mode):
    """cost_mode=False 纯长度; True 造价。返回 (值, 路径长度m) 或 (None, None)。"""
    h, w = z.shape
    fx = np.gradient(np.nan_to_num(z), MX, axis=1)
    fy = np.gradient(np.nan_to_num(z), MY, axis=0)
    valid = np.isfinite(z)
    rows, cols, vals, lens = [], [], [], []
    for dx, dy in OFFS:
        L = OFF_LEN[(dx, dy)]
        s_i = np.arange(max(0, -dy), min(h, h - dy))
        keep_j = np.arange(max(0, -dx), min(w, w - dx))
        tg_i, tg_j = s_i + dy, keep_j + dx
        src = s_i[:, None] * w + keep_j[None, :]
        tgt = tg_i[:, None] * w + tg_j[None, :]
        dz = z[tg_i[:, None], tg_j[None, :]] - z[s_i[:, None], keep_j[None, :]]
        ok = (valid[s_i[:, None], keep_j[None, :]]
              & valid[tg_i[:, None], tg_j[None, :]]
              & (np.abs(dz) / L <= G_MAX))
        if cost_mode:
            ux, uy = dx * MX / L, dy * MY / L
            sperp = np.abs(-ux * fy[s_i[:, None], keep_j[None, :]]
                           + uy * fx[s_i[:, None], keep_j[None, :]])
            ac = (P_EX / ETA_EX) * a_cut(sperp)
            v = L * (C0_M + ac)
        else:
            v = np.full(src.shape, L)
        rows.append(src[ok]); cols.append(tgt[ok])
        vals.append(v[ok]); lens.append(np.full(int(ok.sum()), L))
    n = h * w
    Gm = coo_matrix((np.concatenate(vals),
                     (np.concatenate(rows), np.concatenate(cols))),
                    shape=(n, n)).tocsr()
    Lm = coo_matrix((np.concatenate(lens),
                     (np.concatenate(rows), np.concatenate(cols))),
                    shape=(n, n)).tocsr()
    s_idx = start_rc[0] * w + start_rc[1]
    d, pred = dijkstra(Gm, directed=True, indices=s_idx,
                       return_predecessors=True)
    e_idx = end_rc[0] * w + end_rc[1]
    if not np.isfinite(d[e_idx]):
        return None, None
    # 回溯路径累加真实长度
    plen, cur = 0.0, e_idx
    while cur != s_idx and pred[cur] >= 0:
        plen += Lm[pred[cur], cur]
        cur = pred[cur]
    return float(d[e_idx]), float(plen)


report = {}

# ---------- A) 县界精算 ----------
try:
    bj = json.load(open(ROI + "pingshan_boundary.json", encoding="utf-8"))
    geom = shape(bj["features"][0]["geometry"])
    g = pq.read_table(BASE + "geometry_all_sources.parquet",
                      columns=["R", "lonc", "latc"]).to_pandas()
    g = g.drop_duplicates(subset=["R"])
    inb = shapely.contains_xy(geom, g.lonc.values, g.latc.values)
    rs = set(g.loc[inb, "R"])
    j = pq.read_table(BASE + "joined_unique_r.parquet",
                      columns=["R", "kg", "mode"]).to_pandas()
    jj = j[j.R.isin(rs)]
    diao = jj[jj["mode"] == "吊运"]
    report["traj_county_masked"] = {
        "unique_R_in_county": int(len(rs)),
        "diaoyun_R": int(len(diao)),
        "diaoyun_total_t": round(float(diao.kg.sum()) / 1000, 1),
    }
except Exception as e:
    report["traj_county_masked"] = f"FAIL {e}"

# ---------- B+C) 切段验证 + 造价 ----------
dem = rasterio.open(ROI + "pingshan_dem.tif")
Z = dem.read(1)
T = dem.transform
roads = json.load(open(ROI + "pingshan_roads.geojson",
                       encoding="utf-8"))["features"]
MOTORABLE = {"motorway", "trunk", "primary", "secondary", "tertiary",
             "unclassified", "residential", "motorway_link", "trunk_link",
             "primary_link", "secondary_link", "tertiary_link"}

def chunks(c, max_len=2500.0, min_len=400.0):
    out, acc = [], [c[0]]
    accL = 0.0
    for i in range(len(c) - 1):
        seg = hav(c[i], c[i + 1])
        acc.append(c[i + 1]); accL += seg
        if accL >= max_len:
            out.append(list(acc)); acc, accL = [c[i + 1]], 0.0
    if accL >= min_len and len(acc) >= 2:
        out.append(list(acc))
    return out

res = []
for f in roads:
    hw = f["properties"].get("highway")
    if hw not in MOTORABLE or hw in ("motorway", "motorway_link"):
        continue
    c = f["geometry"]["coordinates"]
    if len(c) < 2:
        continue
    inside = [p for p in c if BBOX[0] <= p[0] <= BBOX[2]
              and BBOX[1] <= p[1] <= BBOX[3]]
    if len(inside) < 2:
        continue
    for ch in chunks(inside):
        res.append((hw, ch))

np.random.default_rng(11)
np.random.shuffle(res)
res = res[:250]
print(f"segments picked={len(res)}", flush=True)

rows = []
for hw, ch in res:
    try:
        L_actual = sum(hav(ch[i], ch[i + 1]) for i in range(len(ch) - 1))
        d_straight = hav(ch[0], ch[-1])
        if d_straight < 150:
            continue
        lons = [p[0] for p in ch]; lats = [p[1] for p in ch]
        c0, r0 = ~T * (min(lons), max(lats))
        c1, r1 = ~T * (max(lons), min(lats))
        pad = 20
        r0, r1 = max(0, int(r0) - pad), min(Z.shape[0], int(r1) + pad)
        c0, c1 = max(0, int(c0) - pad), min(Z.shape[1], int(c1) + pad)
        if r1 - r0 < 8 or c1 - c0 < 8 or (r1 - r0) * (c1 - c0) > 650 * 650:
            continue
        zw = Z[r0:r1, c0:c1]

        def to_rc(p):
            cc, rr = ~T * (p[0], p[1])
            r, c = int(rr) - r0, int(cc) - c0
            if (0 <= r < zw.shape[0] and 0 <= c < zw.shape[1]
                    and np.isfinite(zw[r, c])):
                return r, c
            # 螺旋吸附最近有效像元(≤8px)
            best, bd = None, 1e9
            for dr in range(-8, 9):
                for dc in range(-8, 9):
                    rr2, cc2 = r + dr, c + dc
                    if (0 <= rr2 < zw.shape[0] and 0 <= cc2 < zw.shape[1]
                            and np.isfinite(zw[rr2, cc2])):
                        d2 = dr * dr + dc * dc
                        if d2 < bd:
                            bd, best = d2, (rr2, cc2)
            return best

        a, b = to_rc(ch[0]), to_rc(ch[-1])
        if a is None or b is None:
            continue
        (sr, sc), (er, ec) = a, b
        if not (0 <= sr < zw.shape[0] and 0 <= er < zw.shape[0]
                and 0 <= sc < zw.shape[1] and 0 <= ec < zw.shape[1]):
            continue
        if not (np.isfinite(zw[sr, sc]) and np.isfinite(zw[er, ec])):
            continue
        _, L_len = solve_window(zw, (sr, sc), (er, ec), False)
        cost, L_cost = solve_window(zw, (sr, sc), (er, ec), True)
        if L_len is None or L_cost is None or L_cost < 1:
            continue
        rows.append(dict(
            highway=hw, L_actual=L_actual, d=d_straight,
            L_len=L_len, L_cost=L_cost, cost=cost,
            ykm=cost / L_cost * 1000,
            ratio_len=L_len / L_actual, ratio_cost=L_cost / L_actual,
            mu_actual=L_actual / d_straight, mu_len=L_len / d_straight,
        ))
    except Exception as e:
        rows.append(dict(highway=hw, error=str(e)))

ok = [r for r in rows if "ykm" in r]
print(f"validated={len(ok)}", flush=True)
errs = [r.get("error") for r in rows if "error" in r]
if errs:
    from collections import Counter
    print("top errors:", Counter(errs).most_common(3), flush=True)
if ok:
    q = lambda key, p: round(float(np.percentile([r[key] for r in ok], p)), 3)
    # 造价~横坡分位(用路径所在环境的平均横坡代理: 用 mu 和 ykm 的关系简化)
    yk = np.array([r["ykm"] for r in ok])
    report["validation_expanded"] = {
        "n": len(ok),
        "L_len_over_actual": {"p25": q("ratio_len", 25), "p50": q("ratio_len", 50),
                              "p75": q("ratio_len", 75)},
        "L_cost_over_actual": {"p50": q("ratio_cost", 50)},
        "yuan_per_km": {"p25": round(float(np.percentile(yk, 25)), 0),
                        "p50": round(float(np.percentile(yk, 50)), 0),
                        "p75": round(float(np.percentile(yk, 75)), 0),
                        "p90": round(float(np.percentile(yk, 90)), 0)},
        "mu_actual": {"p50": q("mu_actual", 50), "p90": q("mu_actual", 90)},
        "mu_len": {"p50": q("mu_len", 50), "p90": q("mu_len", 90)},
        "params": dict(W=W_ROAD, SC=SC, ETA_EX=ETA_EX, P_EX=P_EX, C0=C0_M,
                       G_MAX=G_MAX),
    }
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), dpi=150)
    axes[0].hist([r["ratio_len"] for r in ok], bins=30, color="#1f6fb4")
    axes[0].axvline(1, color="r", ls="--"); axes[0].set_title("L_len/L_actual")
    axes[1].hist(yk, bins=30, color="#2e8b57")
    for v, lab in ((5000, "easy 5k"), (10000, "hard 10k")):
        axes[1].axvline(v, color="r", ls="--", lw=1, label=lab)
    axes[1].set_title("LCP cost (yuan/km)"); axes[1].legend()
    axes[2].scatter([r["mu_actual"] for r in ok], yk, s=8, alpha=.6)
    axes[2].set_xlabel("mu_actual"); axes[2].set_ylabel("yuan/km")
    axes[2].set_title("cost vs detour")
    plt.tight_layout()
    plt.savefig(OUT + "w3c_costs.png", bbox_inches="tight")

with open(OUT + "w3c_results.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2, default=str)
print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
