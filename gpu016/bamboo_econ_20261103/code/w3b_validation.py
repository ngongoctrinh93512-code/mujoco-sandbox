# -*- coding: utf-8 -*-
"""W3b: 屏山轨迹子集 + M3选线首轮验证(纵坡约束环形邻域LCP vs 真实公路)。
A) 轨迹: 县bbox内唯一R数/吨数(README口径: 先去重再join)。
B) 选线: 对OSM机动化道路抽样, 局部窗口建环形邻域图(g_max=10%), Dijkstra,
   对比 L_LCP/L_actual; 同时采样真实路纵坡分布。
输出: /data/bamboo_econ_20261103/out/w3/w3b_validation.json + .png
"""
import json
import math
import os
import numpy as np
import rasterio
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import pyarrow.parquet as pq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROI = "/data/bamboo_econ_20261103/roi/"
BASE = "/data/sc_diaoyun_23acct_20261102/trajectory/"
OUT = "/data/bamboo_econ_20261103/out/w3/"
os.makedirs(OUT, exist_ok=True)
BBOX = (103.80, 28.32, 104.58, 28.97)
G_MAX = 0.10
R_PIX = 4            # 环半径(像元) = 120m
LAT_C = (BBOX[1] + BBOX[3]) / 2
MX = 30.0 * math.cos(math.radians(LAT_C))   # 经度方向每像元米数
MY = 30.0

report = {}

# ---------- A) 屏山轨迹子集 ----------
try:
    g = pq.read_table(BASE + "geometry_all_sources.parquet",
                      columns=["R", "lonc", "latc"]).to_pandas()
    g = g.drop_duplicates(subset=["R"])
    m = (g.lonc.between(*BBOX[::2]) & g.latc.between(*BBOX[1::2]))
    rs = g.loc[m, "R"]
    j = pq.read_table(BASE + "joined_unique_r.parquet",
                      columns=["R", "kg", "mode", "dur_s"]).to_pandas()
    jj = j[j.R.isin(set(rs))]
    diao = jj[jj["mode"] == "吊运"]
    report["traj_pingshan"] = {
        "unique_R": int(len(rs)),
        "diaoyun_R": int(len(diao)),
        "diaoyun_total_kg": float(diao.kg.sum()),
        "kg_median_per_R": float(diao.kg.median()),
        "note": "kg列为每R总吊运量(README口径)",
    }
except Exception as e:
    report["traj_pingshan"] = f"FAIL {e}"

# ---------- B) 选线验证 ----------
dem = rasterio.open(ROI + "pingshan_dem.tif")
Z = dem.read(1)
T = dem.transform
NODATA = np.nan

roads = json.load(open(ROI + "pingshan_roads.geojson", encoding="utf-8"))["features"]
MOTORABLE = {"motorway", "trunk", "primary", "secondary", "tertiary",
             "unclassified", "residential", "motorway_link", "trunk_link",
             "primary_link", "secondary_link", "tertiary_link"}

R_E = 6371000.0


def hav(a, b):
    lo1, la1, lo2, la2 = map(math.radians, [a[0], a[1], b[0], b[1]])
    h = (math.sin((la2 - la1) / 2) ** 2
         + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2)
    return 2 * R_E * math.asin(math.sqrt(h))


def poly_len(coords):
    return sum(hav(coords[i], coords[i + 1]) for i in range(len(coords) - 1))


# 环形邻域偏移(1..R_PIX)
OFFS = [(dx, dy) for dx in range(-R_PIX, R_PIX + 1)
        for dy in range(-R_PIX, R_PIX + 1)
        if (dx, dy) != (0, 0) and dx * dx + dy * dy <= R_PIX * R_PIX]
OFF_LEN = {(dx, dy): math.hypot(dx * MX, dy * MY) for dx, dy in OFFS}


def build_and_solve(z, start_rc, end_rc):
    """局部窗口内建图并求 start->end 最短可行路。返回米或 None。"""
    h, w = z.shape
    si, sj = start_rc
    valid = np.isfinite(z)

    rows, cols, vals = [], [], []
    for dx, dy in OFFS:
        L = OFF_LEN[(dx, dy)]
        # 源/目标网格切片
        s0, s1 = max(0, -dy), min(h, h - dy)
        t0, t1 = max(0, -dy), min(h, h - dy)
        s_i = np.arange(s0, s1)
        # 目标 = 源 + (dy,dx)
        tg_i = s_i + dy
        keep_j = (np.arange(max(0, -dx), min(w, w - dx)))
        tg_j = keep_j + dx
        src = s_i[:, None] * w + keep_j[None, :]
        tgt = tg_i[:, None] * w + tg_j[None, :]
        dz = z[tg_i[:, None], tg_j[None, :]] - z[s_i[:, None], keep_j[None, :]]
        ok = (valid[s_i[:, None], keep_j[None, :]]
              & valid[tg_i[:, None], tg_j[None, :]]
              & (np.abs(dz) / L <= G_MAX))
        rows.append(src[ok]); cols.append(tgt[ok])
        vals.append(np.full(int(ok.sum()), L))
    n = h * w
    Gm = coo_matrix((np.concatenate(vals),
                     (np.concatenate(rows), np.concatenate(cols))),
                    shape=(n, n)).tocsr()
    s_idx = si * w + sj
    d = dijkstra(Gm, directed=True, indices=s_idx)
    e_idx = end_rc[0] * w + end_rc[1]
    dist = d[e_idx]
    return (float(dist) if np.isfinite(dist) else None), Gm, d


def sample_grades(coords, step=15.0):
    """沿折线每~step米采样DEM高程,返回相邻坡度|dz|/L列表与总长。"""
    pts = []
    for i in range(len(coords) - 1):
        a, b = coords[i], coords[i + 1]
        seg = hav(a, b)
        nsub = max(1, int(seg / step))
        for k in range(nsub):
            t = k / nsub
            pts.append((a[0] + t * (b[0] - a[0]),
                        a[1] + t * (b[1] - a[1])))
    pts.append(tuple(coords[-1]))
    zs, Ls = [], []
    for p in pts:
        c, r = ~T * (p[0], p[1])
        r, c = int(r), int(c)
        if 0 <= r < Z.shape[0] and 0 <= c < Z.shape[1] and np.isfinite(Z[r, c]):
            zs.append(Z[r, c])
        else:
            zs.append(np.nan)
        if len(zs) > 1:
            Ls.append(hav(pts[len(zs) - 2], p))
    zs = np.array(zs); Ls = np.array(Ls[:len(zs) - 1])
    dz = np.abs(np.diff(zs))
    g = dz / np.where(Ls > 1, Ls, np.nan)
    return g[np.isfinite(g)]


cand = []
for f in roads:
    hw = f["properties"].get("highway")
    if hw not in MOTORABLE:
        continue
    c = f["geometry"]["coordinates"]
    if len(c) < 2:
        continue
    L = poly_len(c)
    if L < 800:
        continue
    inside = [p for p in c if BBOX[0] <= p[0] <= BBOX[2]
              and BBOX[1] <= p[1] <= BBOX[3]]
    if len(inside) < 2:
        continue
    cand.append((hw, c, L))
rng = np.random.default_rng(7)
rng.shuffle(cand)
pick = cand[:45]
print(f"candidates={len(cand)} picked={len(pick)}", flush=True)

res, all_grades = [], []
for hw, c, L in pick:
    try:
        gs = sample_grades(c)
        if len(gs) > 5:
            all_grades.append(gs)
        # 局部窗口
        lons = [p[0] for p in c]; lats = [p[1] for p in c]
        c0, r0 = ~T * (min(lons), max(lats))
        c1, r1 = ~T * (max(lons), min(lats))
        pad = 25
        r0, r1 = max(0, int(r0) - pad), min(Z.shape[0], int(r1) + pad)
        c0, c1 = max(0, int(c0) - pad), min(Z.shape[1], int(c1) + pad)
        if r1 - r0 < 10 or c1 - c0 < 10 or (r1 - r0) * (c1 - c0) > 700 * 700:
            continue
        zw = Z[r0:r1, c0:c1]

        def to_rc(p):
            cc, rr = ~T * (p[0], p[1])
            return int(rr) - r0, int(cc) - c0
        (sr, sc), (er, ec) = to_rc(c[0]), to_rc(c[-1])
        if not (0 <= sr < zw.shape[0] and 0 <= er < zw.shape[0]
                and 0 <= sc < zw.shape[1] and 0 <= ec < zw.shape[1]):
            continue
        if not (np.isfinite(zw[sr, sc]) and np.isfinite(zw[er, ec])):
            continue
        dist, _, _ = build_and_solve(zw, (sr, sc), (er, ec))
        d_straight = hav(c[0], c[-1])
        if dist is None or d_straight < 200:
            continue
        res.append(dict(highway=hw, L_actual=L, L_lcp=dist,
                        d_straight=d_straight,
                        mu_actual=L / d_straight, mu_lcp=dist / d_straight,
                        ratio=dist / L,
                        grade_p90=float(np.percentile(gs, 90)) if len(gs) > 5 else None))
    except Exception as e:
        res.append(dict(highway=hw, error=str(e)))

ok = [r for r in res if "ratio" in r]
if ok:
    rq = lambda p: round(float(np.percentile([r["ratio"] for r in ok], p)), 3)
    mq = lambda p: round(float(np.percentile([r["mu_actual"] for r in ok], p)), 3)
    lq = lambda p: round(float(np.percentile([r["mu_lcp"] for r in ok], p)), 3)
    G = np.concatenate(all_grades) * 100
    report["routing_validation"] = {
        "n_tested": len(ok), "n_fail": len(res) - len(ok),
        "L_lcp_over_L_actual": {"p25": rq(25), "p50": rq(50), "p75": rq(75)},
        "mu_actual_q": {"p25": mq(25), "p50": mq(50), "p75": mq(75), "p90": mq(90)},
        "mu_lcp_q": {"p50": lq(50), "p90": lq(90)},
        "g_max": G_MAX, "ring_px": R_PIX,
        "real_road_grade_pct": {"p50": round(float(np.percentile(G, 50)), 1),
                                "p90": round(float(np.percentile(G, 90)), 1),
                                "p99": round(float(np.percentile(G, 99)), 1),
                                "share_le_10": round(float((G <= 10).mean()), 3)},
    }
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), dpi=150)
    axes[0].hist([r["ratio"] for r in ok], bins=25, color="#1f6fb4")
    axes[0].axvline(1.0, color="r", ls="--")
    axes[0].set_title("L_lcp / L_actual")
    axes[1].hist([r["mu_actual"] for r in ok], bins=25, color="#2e8b57",
                 alpha=.8, label="actual")
    axes[1].hist([r["mu_lcp"] for r in ok], bins=25, color="#ff7f0e",
                 alpha=.6, label="LCP")
    axes[1].set_title("mu = L / d_straight"); axes[1].legend()
    gg = G[G < 60]
    axes[2].hist(gg, bins=80, color="#555")
    axes[2].axvline(10, color="r", ls="--", label="g_max 10%")
    axes[2].set_title("Real road longitudinal grade (%)"); axes[2].legend()
    plt.tight_layout()
    plt.savefig(OUT + "w3b_validation.png", bbox_inches="tight")

with open(OUT + "w3b_validation.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2, default=str)
print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
