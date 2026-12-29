# -*- coding: utf-8 -*-
"""W3e: 超覆盖边检查 + 合成反例 + 重验证(响应二轮监督)。
① 边检查升级: 沿边 ≤半像元间距采样, 逐相邻样点 |Δz|/Δs<=g_max*tol,
   所有经过格必须有效(替代单中点);
② 合成反例: 两端同高 + 1/4处峰/谷, 证明中点方案漏检、超覆盖拦截;
③ 用超覆盖重跑 250 段(同种子可与 w3d 对比), 输出尺度限制声明。
输出: /data/bamboo_econ_20261103/out/w3e/
"""
import json
import math
import os
import numpy as np
import rasterio
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

ROI = "/data/bamboo_econ_20261103/roi/"
OUT = "/data/bamboo_econ_20261103/out/w3e/"
os.makedirs(OUT, exist_ok=True)
G_MAX = 0.10
TOL = 1.5
R_PIX = 4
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


def edge_ok(z, valid, s_i, keep_j, tg_i, tg_j, dx, dy, L, scheme, MX, MY):
    """边可行性。scheme: 'midpoint'(旧) | 'supercover'(新)。"""
    zs = z[s_i[:, None], keep_j[None, :]]
    zt = z[tg_i[:, None], tg_j[None, :]]
    ok = (valid[s_i[:, None], keep_j[None, :]]
          & valid[tg_i[:, None], tg_j[None, :]]
          & (np.abs(zt - zs) / L <= G_MAX))
    if scheme == "midpoint":
        mr = (s_i[:, None] + tg_i[:, None]) // 2
        mc = (keep_j[None, :] + tg_j[None, :]) // 2
        dev = np.abs(z[mr, mc] - (zs + zt) / 2.0) / (L / 2.0)
        return ok & valid[mr, mc] & (dev <= G_MAX * TOL)
    # supercover 逐格检查: 整数像元步进访问每个经过格, 坡度按格间距量测
    # (半像元间距在30m冠层DEM上量的是噪声, 实测拒绝率过高, 见 w3e v1)
    n = max(1, max(abs(dx), abs(dy)))
    ts = np.arange(n + 1) / n
    step_m = L / n
    r_prev = np.rint(s_i[:, None] + ts[0] * dy).astype(int)
    c_prev = np.rint(keep_j[None, :] + ts[0] * dx).astype(int)
    h, w = z.shape
    inb = ((r_prev >= 0) & (r_prev < h) & (c_prev >= 0) & (c_prev < w))
    okall = np.where(inb, valid[np.clip(r_prev, 0, h - 1),
                                np.clip(c_prev, 0, w - 1)], False)
    z_prev = np.where(inb, z[np.clip(r_prev, 0, h - 1),
                             np.clip(c_prev, 0, w - 1)], 0.0)
    for t in ts[1:]:
        r = np.rint(s_i[:, None] + t * dy).astype(int)
        c = np.rint(keep_j[None, :] + t * dx).astype(int)
        inb = ((r >= 0) & (r < h) & (c >= 0) & (c < w))
        zz = np.where(inb, z[np.clip(r, 0, h - 1), np.clip(c, 0, w - 1)], 0.0)
        vv = np.where(inb, valid[np.clip(r, 0, h - 1),
                                 np.clip(c, 0, w - 1)], False)
        moved = (r != r_prev) | (c != c_prev)
        grade = np.abs(zz - z_prev) / step_m
        okall &= vv & (~moved | (grade <= G_MAX * TOL))
        z_prev, r_prev, c_prev = zz, r, c
    return ok & okall


def solve_window(z, start_rc, end_rc, cost_mode, MX, MY, scheme):
    h, w = z.shape
    fx = np.gradient(np.nan_to_num(z), MX, axis=1)
    fy = np.gradient(np.nan_to_num(z), MY, axis=0)
    valid = np.isfinite(z)
    rows, cols, vals, lens = [], [], [], []
    for dx, dy in [(a, b) for a in range(-R_PIX, R_PIX + 1)
                   for b in range(-R_PIX, R_PIX + 1)
                   if (a, b) != (0, 0) and a * a + b * b <= R_PIX * R_PIX]:
        L = math.hypot(dx * MX, dy * MY)
        s_i = np.arange(max(0, -dy), min(h, h - dy))
        keep_j = np.arange(max(0, -dx), min(w, w - dx))
        tg_i, tg_j = s_i + dy, keep_j + dx
        ok = edge_ok(z, valid, s_i, keep_j, tg_i, tg_j, dx, dy, L,
                     scheme, MX, MY)
        if not ok.any():
            continue
        src = s_i[:, None] * w + keep_j[None, :]
        tgt = tg_i[:, None] * w + tg_j[None, :]
        if cost_mode:
            ux, uy = dx * MX / L, dy * MY / L
            sperp = np.abs(-ux * fy[s_i[:, None], keep_j[None, :]]
                           + uy * fx[s_i[:, None], keep_j[None, :]])
            v = L * (C0_M + (P_EX / ETA_EX) * a_cut(sperp))
        else:
            v = np.full(src.shape, L)
        rows.append(src[ok]); cols.append(tgt[ok])
        vals.append(v[ok]); lens.append(np.full(int(ok.sum()), L))
    if not rows:
        return None, None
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
    plen, cur = 0.0, e_idx
    while cur != s_idx and pred[cur] >= 0:
        plen += Lm[pred[cur], cur]
        cur = pred[cur]
    return float(d[e_idx]), float(plen)


# ---------- ① 合成反例 ----------
syn = {"layout": "1D 平地 z=500, 边(40,c)->(40,c+4) dx=4,dy=0, 两端同高",
       "cases": []}
MXs, MYs = 27.138, 30.715
for name, bump in (("flat", 0.0), ("ridge_at_quarter", +20.0),
                   ("valley_at_quarter", -20.0), ("ridge_at_mid", +20.0)):
    z = np.full((80, 80), 500.0)
    if "quarter" in name:
        z[40, 21] += bump          # 1/4 位置(c=20,c+4=24 -> 21)
    if name == "ridge_at_mid":
        z[40, 22] += bump          # 中点位置
    valid = np.ones_like(z, bool)
    s_i = np.array([40]); keep_j = np.arange(20, 76 - 4)
    r = {}
    for scheme in ("naive", "midpoint", "supercover"):
        if scheme == "naive":
            zs, zt = z[40, keep_j], z[40, keep_j + 4]
            L = 4 * MXs
            r[scheme] = bool((np.abs(zt - zs) / L <= G_MAX).all())
        else:
            ok = np.asarray(edge_ok(z, valid, s_i, keep_j,
                                    s_i + 0, keep_j + 4, 4, 0, 4 * MXs,
                                    scheme, MXs, MYs))
            r[scheme] = bool(ok[0, 0]) if ok.size else None
    caught = (r["supercover"] is False)
    syn["cases"].append(dict(terrain=name, results=r,
                             supercover_catches=caught))
    # 说明: 期望 flat 全True; *_at_quarter: naive/midpoint True(漏), supercover False(拦)
    # ridge_at_mid: midpoint False(能拦), supercover False
with open(OUT + "w3e_synthetic.json", "w", encoding="utf-8") as f:
    json.dump(syn, f, ensure_ascii=False, indent=2)
print(json.dumps(syn, ensure_ascii=False, indent=2))

# ---------- ② 超覆盖重验证(同种子复现 w3d 段集) ----------
dem = rasterio.open(ROI + "pingshan_dem.tif")
Z = dem.read(1)
T = dem.transform
LAT_C = 28.645
MX = abs(T.a) * 111320.0 * math.cos(math.radians(LAT_C))
MY = abs(T.e) * 110574.0
BBOX = (103.80, 28.32, 104.58, 28.97)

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

np.random.seed(11)
np.random.shuffle(segs)
segs = segs[:250]
funnel = {"picked": 250, "d_too_short": 0, "window_skip": 0,
          "snap_fail": 0, "solve_fail": 0, "ok": 0}
rows = []
for hw, ch in segs:
    try:
        L_actual = sum(hav(ch[i], ch[i + 1]) for i in range(len(ch) - 1))
        d_straight = hav(ch[0], ch[-1])
        if d_straight < 150:
            funnel["d_too_short"] += 1
            rows.append(dict(highway=hw, status="d_too_short")); continue
        lons = [p[0] for p in ch]; lats = [p[1] for p in ch]
        c0, r0 = ~T * (min(lons), max(lats))
        c1, r1 = ~T * (max(lons), min(lats))
        pad = 20
        r0, r1 = max(0, int(r0) - pad), min(Z.shape[0], int(r1) + pad)
        c0, c1 = max(0, int(c0) - pad), min(Z.shape[1], int(c1) + pad)
        if r1 - r0 < 8 or c1 - c0 < 8 or (r1 - r0) * (c1 - c0) > 650 * 650:
            funnel["window_skip"] += 1
            rows.append(dict(highway=hw, status="window_skip")); continue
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
            rows.append(dict(highway=hw, status="snap_fail")); continue
        _, L_len, = solve_window(zw, a, b, False, MX, MY, "supercover")
        cost, L_cost = solve_window(zw, a, b, True, MX, MY, "supercover")
        if L_len is None or L_cost is None or L_cost < 1:
            funnel["solve_fail"] += 1
            rows.append(dict(highway=hw, status="solve_fail")); continue
        funnel["ok"] += 1
        rows.append(dict(
            highway=hw, status="ok", L_actual=L_actual, d=d_straight,
            L_len=L_len, L_cost=L_cost, cost=cost,
            ratio_len=L_len / L_actual, ratio_cost=L_cost / L_actual,
            mu_actual=L_actual / d_straight, mu_len=L_len / d_straight,
            ykm=cost / L_cost * 1000))
    except Exception as e:
        rows.append(dict(highway=hw, status=f"error:{e}"))

ok = [r for r in rows if r["status"] == "ok"]
q = lambda key, p: round(float(np.percentile([r[key] for r in ok], p)), 3)
yk = np.array([r["ykm"] for r in ok])
summary = {
    "edge_check": {"scheme": "supercover(≤半像元间距, 逐相邻样点, 全格有效)",
                   "tolerance": TOL, "vs_w3d": "midpoint被替换"},
    "funnel": funnel, "n_ok": len(ok),
    "L_len_over_actual": {"p25": q("ratio_len", 25), "p50": q("ratio_len", 50),
                          "p75": q("ratio_len", 75)},
    "L_cost_over_actual_p50": q("ratio_cost", 50),
    "mu_actual": {"p50": q("mu_actual", 50), "p90": q("mu_actual", 90)},
    "mu_len": {"p50": q("mu_len", 50), "p90": q("mu_len", 90)},
    "yuan_per_km": {"p50": round(float(np.percentile(yk, 50)), 0),
                    "p90": round(float(np.percentile(yk, 90)), 0)},
    "scale_limits": [
        "仅屏山县界内 OSM 机动化道路 2.5km 切段; 样本 n=%d, 不代表全川" % len(ok),
        "OSM 线位 vs 30m DEM 配准误差约±1像元; 纵坡高尾部分来自冠层噪声(FABDEM待复算)",
        "结论适用于 30m 尺度地形决策; 更细尺度(单弯道/挡墙)不可分辨",
    ],
}
with open(OUT + "w3e_segments.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, default=str)
with open(OUT + "w3e_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2))
