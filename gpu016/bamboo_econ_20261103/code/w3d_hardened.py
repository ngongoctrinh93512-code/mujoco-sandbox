# -*- coding: utf-8 -*-
"""W3d: 选线验证质量加固版(响应监督意见)。
修正: ① 像元尺度从 raster transform 实测,不再假设 30m;
     ② 120m 跨边加中点纵坡检查(|z_mid-均值|/(L/2) <= g_max*1.5);
     ③ 逐段结果表 + 失败漏斗;
     ④ 导出 3 个屏山真实案例(端点/实路/LCP路径/剖面) GeoJSON。
输出: /data/bamboo_econ_20261103/out/w3d/
"""
import json
import math
import os
import numpy as np
import rasterio
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import matplotlib
matplotlib.use("Agg")

ROI = "/data/bamboo_econ_20261103/roi/"
OUT = "/data/bamboo_econ_20261103/out/w3d/"
os.makedirs(OUT, exist_ok=True)
BBOX = (103.80, 28.32, 104.58, 28.97)
G_MAX = 0.10
MID_TOL = 1.5
R_PIX = 4

# ---- M3 造价参数(情景假设,非独立标定) ----
W_ROAD, B_HALF, S_FILL, SC = 3.5, 0.5, 0.7, 1.25
P_EX, ETA_EX, C0_M = 170.0, 35.0, 0.8

R_E = 6371000.0


def hav(a, b):
    lo1, la1, lo2, la2 = map(math.radians, [a[0], a[1], b[0], b[1]])
    h = (math.sin((la2 - la1) / 2) ** 2
         + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2)
    return 2 * R_E * math.asin(math.sqrt(h))


def a_cut(s):
    s = np.asarray(s, dtype=float)
    b = np.where(s <= S_FILL, B_HALF, 1.0)
    return (b * W_ROAD) ** 2 * s * SC / (2.0 * np.maximum(SC - s, 1e-3))


dem = rasterio.open(ROI + "pingshan_dem.tif")
Z = dem.read(1)
T = dem.transform
LAT_C = float((BBOX[1] + BBOX[3]) / 2)
MX = abs(T.a) * 111320.0 * math.cos(math.radians(LAT_C))   # 实测经向米/像元
MY = abs(T.e) * 110574.0                                    # 实测纬向米/像元
PX_NOTE = {"T_a_deg": T.a, "T_e_deg": T.e, "MX_m": round(MX, 3),
           "MY_m": round(MY, 3), "assumed_before": 30.0,
           "note": "从 rasterio transform 实测, 替代此前假设的 30m"}

OFFS = [(dx, dy) for dx in range(-R_PIX, R_PIX + 1)
        for dy in range(-R_PIX, R_PIX + 1)
        if (dx, dy) != (0, 0) and dx * dx + dy * dy <= R_PIX * R_PIX]
OFF_LEN = {o: math.hypot(o[0] * MX, o[1] * MY) for o in OFFS}


def solve_window(z, start_rc, end_rc, cost_mode, want_path=False):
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
        zs = z[s_i[:, None], keep_j[None, :]]
        zt = z[tg_i[:, None], tg_j[None, :]]
        dz = zt - zs
        ok = (valid[s_i[:, None], keep_j[None, :]]
              & valid[tg_i[:, None], tg_j[None, :]]
              & (np.abs(dz) / L <= G_MAX))
        # 中点检查: 不允许 120m 边跳过冲沟/陡壁
        mr = (s_i[:, None] + tg_i[:, None]) // 2
        mc = (keep_j[None, :] + tg_j[None, :]) // 2
        zm = z[mr, mc]
        dev = np.abs(zm - (zs + zt) / 2.0) / (L / 2.0)
        ok &= valid[mr, mc] & (dev <= G_MAX * MID_TOL)
        if cost_mode:
            ux, uy = dx * MX / L, dy * MY / L
            sperp = np.abs(-ux * fy[s_i[:, None], keep_j[None, :]]
                           + uy * fx[s_i[:, None], keep_j[None, :]])
            v = L * (C0_M + (P_EX / ETA_EX) * a_cut(sperp))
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
        return None, None, None
    plen, cur = 0.0, e_idx
    cells = [e_idx]
    while cur != s_idx and pred[cur] >= 0:
        plen += Lm[pred[cur], cur]
        cur = pred[cur]
        cells.append(cur)
    path = None
    if want_path:
        path = [(int(c) // w, int(c) % w) for c in cells[::-1]]
    return float(d[e_idx]), float(plen), path


roads = json.load(open(ROI + "pingshan_roads.geojson",
                       encoding="utf-8"))["features"]
MOTORABLE = {"trunk", "primary", "secondary", "tertiary", "unclassified",
             "residential", "trunk_link", "primary_link",
             "secondary_link", "tertiary_link"}


def chunks(c, max_len=2500.0, min_len=400.0):
    out, acc, accL = [], [c[0]], 0.0
    for i in range(len(c) - 1):
        acc.append(c[i + 1]); accL += hav(c[i], c[i + 1])
        if accL >= max_len:
            out.append(list(acc)); acc, accL = [c[i + 1]], 0.0
    if accL >= min_len and len(acc) >= 2:
        out.append(list(acc))
    return out


segs = []
for f in roads:
    hw = f["properties"].get("highway")
    if hw not in MOTORABLE:
        continue
    c = f["geometry"]["coordinates"]
    if len(c) < 2:
        continue
    inside = [p for p in c if BBOX[0] <= p[0] <= BBOX[2]
              and BBOX[1] <= p[1] <= BBOX[3]]
    if len(inside) < 2:
        continue
    for ch in chunks(inside):
        segs.append((hw, ch))

np.random.default_rng(11)
np.random.shuffle(segs)
segs = segs[:250]
funnel = {"picked": len(segs), "d_too_short": 0, "window_skip": 0,
          "snap_fail": 0, "solve_fail": 0, "ok": 0}
rows, cases = [], []
for hw, ch in segs:
    try:
        L_actual = sum(hav(ch[i], ch[i + 1]) for i in range(len(ch) - 1))
        d_straight = hav(ch[0], ch[-1])
        if d_straight < 150:
            funnel["d_too_short"] += 1
            rows.append(dict(highway=hw, status="d_too_short"))
            continue
        lons = [p[0] for p in ch]; lats = [p[1] for p in ch]
        c0, r0 = ~T * (min(lons), max(lats))
        c1, r1 = ~T * (max(lons), min(lats))
        pad = 20
        r0, r1 = max(0, int(r0) - pad), min(Z.shape[0], int(r1) + pad)
        c0, c1 = max(0, int(c0) - pad), min(Z.shape[1], int(c1) + pad)
        if r1 - r0 < 8 or c1 - c0 < 8 or (r1 - r0) * (c1 - c0) > 650 * 650:
            funnel["window_skip"] += 1
            rows.append(dict(highway=hw, status="window_skip"))
            continue
        zw = Z[r0:r1, c0:c1]

        def to_rc(p):
            cc, rr = ~T * (p[0], p[1])
            r, c = int(rr) - r0, int(cc) - c0
            if (0 <= r < zw.shape[0] and 0 <= c < zw.shape[1]
                    and np.isfinite(zw[r, c])):
                return r, c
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
            funnel["snap_fail"] += 1
            rows.append(dict(highway=hw, status="snap_fail"))
            continue
        want_path = len(cases) < 3 and L_actual > 1500
        _, L_len, _ = solve_window(zw, a, b, False)
        cost, L_cost, path = solve_window(zw, a, b, True, want_path)
        if L_len is None or L_cost is None or L_cost < 1:
            funnel["solve_fail"] += 1
            rows.append(dict(highway=hw, status="solve_fail"))
            continue
        funnel["ok"] += 1
        rows.append(dict(
            highway=hw, status="ok", L_actual=L_actual, d=d_straight,
            L_len=L_len, L_cost=L_cost, cost=cost,
            ratio_len=L_len / L_actual, ratio_cost=L_cost / L_actual,
            mu_actual=L_actual / d_straight, mu_len=L_len / d_straight,
            ykm=cost / L_cost * 1000))
        if want_path and path:
            def rc2lonlat(r, c):
                x, y = T * (c + c0 + 0.5, r + r0 + 0.5)
                return [float(x), float(y)]
            lcp_coords = [rc2lonlat(r, c) for r, c in path]
            prof = []
            acc = 0.0
            for i, (r, c) in enumerate(path):
                z = float(Z[r + r0, c + c0])
                if i > 0:
                    pr, pc = path[i - 1]
                    acc += math.hypot((c - pc) * MX, (r - pr) * MY)
                prof.append([round(acc, 1), z])
            cases.append(dict(
                highway=hw,
                actual_coords=[[float(p[0]), float(p[1])] for p in ch],
                lcp_coords=lcp_coords, profile_lcp=prof,
                L_actual=L_actual, L_len=L_len, L_cost=L_cost,
                cost=cost, d_straight=d_straight))
    except Exception as e:
        rows.append(dict(highway=hw, status=f"error:{e}"))

ok = [r for r in rows if r["status"] == "ok"]
q = lambda key, p: round(float(np.percentile([r[key] for r in ok], p)), 3)
yk = np.array([r["ykm"] for r in ok])
summary = {
    "pixel_scale": PX_NOTE,
    "midpoint_check": {"tolerance": MID_TOL, "rule": "|z_mid-mean|/(L/2)<=g_max*tol"},
    "funnel": funnel,
    "n_ok": len(ok),
    "L_len_over_actual": {"p25": q("ratio_len", 25), "p50": q("ratio_len", 50),
                          "p75": q("ratio_len", 75)},
    "L_cost_over_actual_p50": q("ratio_cost", 50),
    "mu_actual": {"p50": q("mu_actual", 50), "p90": q("mu_actual", 90)},
    "mu_len": {"p50": q("mu_len", 50), "p90": q("mu_len", 90)},
    "yuan_per_km": {"p25": round(float(np.percentile(yk, 25)), 0),
                    "p50": round(float(np.percentile(yk, 50)), 0),
                    "p75": round(float(np.percentile(yk, 75)), 0),
                    "p90": round(float(np.percentile(yk, 90)), 0),
                    "caveat": "情景假设参数, 非独立标定; p90与访谈10k档接近属一致性检查"},
    "cost_params": dict(W=W_ROAD, SC=SC, ETA_EX=ETA_EX, P_EX=P_EX,
                        C0=C0_M, G_MAX=G_MAX, R_PIX=R_PIX,
                        note="c0=0.8元/m 不含排水涵洞利润; W4用κ情景{3k,5k,10k}"),
}
os.makedirs(OUT + "cases", exist_ok=True)
for i, cs in enumerate(cases, 1):
    feats = [
        {"type": "Feature",
         "geometry": {"type": "Point", "coordinates": cs["actual_coords"][0]},
         "properties": {"role": "start"}},
        {"type": "Feature",
         "geometry": {"type": "Point", "coordinates": cs["actual_coords"][-1]},
         "properties": {"role": "end"}},
        {"type": "Feature",
         "geometry": {"type": "LineString", "coordinates": cs["actual_coords"]},
         "properties": {"role": "osm_actual", "highway": cs["highway"],
                        "length_m": round(cs["L_actual"], 1)}},
        {"type": "Feature",
         "geometry": {"type": "LineString", "coordinates": cs["lcp_coords"]},
         "properties": {"role": "lcp_length_optimal",
                        "length_m": round(cs["L_len"], 1)}},
        {"type": "Feature",
         "geometry": {"type": "LineString", "coordinates": cs["lcp_coords"]},
         "properties": {"role": "lcp_cost_optimal",
                        "length_m": round(cs["L_cost"], 1),
                        "cost_yuan": round(cs["cost"], 0),
                        "profile_d_m_z": cs["profile_lcp"]}},
    ]
    gj = {"type": "FeatureCollection", "features": feats,
          "margs": {"case": i, "d_straight_m": round(cs["d_straight"], 1),
                    "crs": "EPSG:4326",
                    "note": "lcp两种最优共用同一路径导出(成本最优); 剖面沿LCP节点"}}
    with open(OUT + f"cases/case_{i:02d}.geojson", "w", encoding="utf-8") as f:
        json.dump(gj, f, ensure_ascii=False)

with open(OUT + "w3d_segments.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, default=str)
with open(OUT + "w3d_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2))
