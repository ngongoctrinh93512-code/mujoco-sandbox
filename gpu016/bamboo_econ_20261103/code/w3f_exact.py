# -*- coding: utf-8 -*-
"""W3f: 真supercover + 双容差 + 县界先行裁剪 + 双路径案例导出(响应三轮复核)。
1) 精确线段-格相交(参数化格线穿越, 角点双格都算经过), 替代 rint 采样;
   合成反例: 斜边(dx=3,dy=1)上 rint 版永不进入的格放 NoData/峰;
2) 局部容差分两档: strict(10%) 与 noise(15%), 分别报全部指标, 不互相背书;
3) OSM 先与县界求交再切段(回收县界外 NaN 造成的 198 段 snap_fail);
4) 案例分别导出 长度最优 与 造价最优 两条真实路径: 各自坐标/几何长度
   (haversine 重算并与求解器对照)/剖面, 版本标注 w3f;
5) 造价发散段只标 cost_overflow_pending, 不作工程不可行结论;
6) 按公路等级分组报比值(空间留出代理)。
输出: /data/bamboo_econ_20261103/out/w3f/
"""
import json
import math
import os
import numpy as np
import rasterio
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import shapely
from shapely.geometry import shape, LineString

ROI = "/data/bamboo_econ_20261103/roi/"
OUT = "/data/bamboo_econ_20261103/out/w3f/"
os.makedirs(OUT, exist_ok=True)
os.makedirs(OUT + "cases", exist_ok=True)
G_MAX = 0.10
R_PIX = 4
W_ROAD, B_HALF, S_FILL, SC = 3.5, 0.5, 0.7, 1.25
P_EX, ETA_EX, C0_M = 170.0, 35.0, 0.8
R_E = 6371000.0
TOL_MODES = {"strict10": 1.0, "noise15": 1.5}


def hav_pts(a, b):
    lo1, la1, lo2, la2 = map(math.radians, [a[0], a[1], b[0], b[1]])
    h = (math.sin((la2 - la1) / 2) ** 2
         + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2)
    return 2 * R_E * math.asin(math.sqrt(h))


def a_cut(s):
    s = np.asarray(s, dtype=float)
    b = np.where(s <= S_FILL, B_HALF, 1.0)
    return (b * W_ROAD) ** 2 * s * SC / (2.0 * np.maximum(SC - s, 1e-3))


def exact_supercover(adx, ady):
    """第一象限 (0,0)->(ady,adx) 的精确经过格及进入参数 t。
    返回 [(rr, cc, t_entry), ...]; 角点同时记两个格(t 相同)。"""
    cells = [(0, 0, 0.0)]
    rr = cc = 0
    ev_r = [(k / ady, 'r') for k in range(1, ady + 1)] if ady else []
    ev_c = [(m / adx, 'c') for m in range(1, adx + 1)] if adx else []
    events = sorted(ev_r + ev_c, key=lambda x: x[0])
    i = 0
    while i < len(events):
        t, kind = events[i]
        same = (i + 1 < len(events) and abs(events[i + 1][0] - t) < 1e-12)
        if kind == 'r' and same and events[i + 1][1] == 'c':
            # 角点: 两个相邻格都算经过
            cells.append((rr + 1, cc, t))
            cells.append((rr, cc + 1, t))
            rr, cc = rr + 1, cc + 1
            i += 2
            continue
        if kind == 'r':
            rr += 1
        else:
            cc += 1
        cells.append((rr, cc, t))
        i += 1
    return cells


OFFSETS = []
for dx in range(-R_PIX, R_PIX + 1):
    for dy in range(-R_PIX, R_PIX + 1):
        if (dx, dy) == (0, 0) or dx * dx + dy * dy > R_PIX * R_PIX:
            continue
        OFFSETS.append((dx, dy))
SUPER = {(dx, dy): exact_supercover(abs(dx), abs(dy)) for dx, dy in OFFSETS}


def edge_ok_true(z, valid, s_i, keep_j, dx, dy, L, tol_mult):
    """真supercover: 逐经过格有效 + 相邻进入点间 |Δz|/Δs <= G_MAX*tol_mult。
    Δs<1m(角点双格)只验有效性。"""
    h, w = z.shape
    sr, sc = (1 if dy >= 0 else -1), (1 if dx >= 0 else -1)
    cells = SUPER[(dx, dy)]
    ok = None
    prev_z = None
    prev_s = None
    for k, (rr, cc, t) in enumerate(cells):
        r = s_i[:, None] + sr * rr
        c = keep_j[None, :] + sc * cc
        inb = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        rr_c, cc_c = np.clip(r, 0, h - 1), np.clip(c, 0, w - 1)
        vv = np.where(inb, valid[rr_c, cc_c], False)
        zz = np.where(inb, z[rr_c, cc_c], 0.0)
        if k == 0:
            ok = vv.copy()
            prev_z, prev_s = zz, t * L
            continue
        ds_arr = np.full(zz.shape, t * L - prev_s)
        grade_ok = np.ones_like(vv)
        m = ds_arr >= 1.0
        grade_ok[m] = (np.abs(zz[m] - prev_z[m]) / ds_arr[m]
                       <= G_MAX * tol_mult)
        ok &= vv & grade_ok
        # 双格同 t 时不更新 prev, 保持上一个真实进入点
        if t * L - prev_s >= 1.0:
            prev_z, prev_s = zz, t * L
    return ok


def solve_window(z, start_rc, end_rc, cost_mode, MX, MY, tol_mult,
                 want_path=False):
    h, w = z.shape
    fx = np.gradient(np.nan_to_num(z), MX, axis=1)
    fy = np.gradient(np.nan_to_num(z), MY, axis=0)
    valid = np.isfinite(z)
    rows, cols, vals, lens = [], [], [], []
    for dx, dy in OFFSETS:
        L = math.hypot(dx * MX, dy * MY)
        s_i = np.arange(max(0, -dy) if dy < 0 else 0,
                        min(h, h - dy) if dy > 0 else h) if dy else np.arange(h)
        s_i = np.arange(max(0, -dy), min(h, h - dy))
        keep_j = np.arange(max(0, -dx), min(w, w - dx))
        tg_i, tg_j = s_i + dy, keep_j + dx
        zs = z[s_i[:, None], keep_j[None, :]]
        zt = z[tg_i[:, None], tg_j[None, :]]
        ok = (valid[s_i[:, None], keep_j[None, :]]
              & valid[tg_i[:, None], tg_j[None, :]]
              & (np.abs(zt - zs) / L <= G_MAX))
        ok &= edge_ok_true(z, valid, s_i, keep_j, dx, dy, L, tol_mult)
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
        return None, None, None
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
    path = [(int(c) // w, int(c) % w) for c in cells[::-1]] if want_path else None
    return float(d[e_idx]), float(plen), path


# ---------- ① 合成测试: 斜边漏格反例 ----------
MXs, MYs = 27.138, 30.715
syn = {"test": "斜边 dx=3,dy=1 从(0,0)->(1,3); rint采样只会访问(0,0)(0,1)(1,2)(1,3),"
              "真实线段经过但rint版永不访问 (0,2)",
       "cases": []}
for name, modify in (
    ("flat", None),
    ("nodata_at_0_2", "nodata"),
    ("ridge_at_0_2", "ridge"),
):
    z = np.full((30, 30), 500.0)
    valid = np.ones_like(z, bool)
    if modify == "nodata":
        valid[0, 2] = False
    elif modify == "ridge":
        z[0, 2] += 25.0
    L = math.hypot(3 * MXs, 1 * MYs)
    s_i = np.array([0]); keep_j = np.array([0])
    res = {}
    # rint 版(旧w3e): n=3 采样
    okr = valid[0, 0] & valid[1, 3]
    zprev = z[0, 0]
    for t in (1 / 3, 2 / 3, 1.0):
        r, c = int(np.rint(t * 1)), int(np.rint(t * 3))
        okr &= valid[r, c] and (abs(z[r, c] - zprev) / (L / 3) <= G_MAX * 1.5)
        zprev = z[r, c]
    res["rint_version"] = bool(okr)
    okt = edge_ok_true(z, valid, s_i, keep_j, 3, 1, L, 1.5)
    res["true_supercover"] = bool(np.asarray(okt).flatten()[0])
    syn["cases"].append(dict(case=name, results=res,
                             expected="flat双True; 其余 rint True(漏) supercover False(拦)"))
with open(OUT + "w3f_synthetic.json", "w", encoding="utf-8") as f:
    json.dump(syn, f, ensure_ascii=False, indent=2)
print(json.dumps(syn, ensure_ascii=False, indent=2))

# ---------- ② 县界先行裁剪 + 双容差验证 ----------
dem = rasterio.open(ROI + "pingshan_dem.tif")
Z = dem.read(1)
T = dem.transform
LAT_C = 28.645
MX = abs(T.a) * 111320.0 * math.cos(math.radians(LAT_C))
MY = abs(T.e) * 110574.0
bj = json.load(open(ROI + "pingshan_boundary.json", encoding="utf-8"))
county = shape(bj["features"][0]["geometry"])

roads = json.load(open(ROI + "pingshan_roads.geojson",
                       encoding="utf-8"))["features"]
MOTORABLE = {"trunk", "primary", "secondary", "tertiary", "unclassified",
             "residential", "trunk_link", "primary_link",
             "secondary_link", "tertiary_link"}


def chunks(c, max_len=2500.0, min_len=400.0):
    out, acc, accL = [], [c[0]], 0.0
    for i in range(len(c) - 1):
        acc.append(c[i + 1]); accL += hav_pts(c[i], c[i + 1])
        if accL >= max_len:
            out.append(list(acc)); acc, accL = [c[i + 1]], 0.0
    if accL >= min_len and len(acc) >= 2:
        out.append(list(acc))
    return out


segs = []
clipped_roads = 0
for f in roads:
    hw = f["properties"].get("highway")
    if hw not in MOTORABLE:
        continue
    line = LineString(f["geometry"]["coordinates"])
    if not line.intersects(county):
        continue
    inter = line.intersection(county)
    parts = []
    if isinstance(inter, LineString):
        parts = [inter]
    else:
        try:
            parts = [g for g in inter.geoms if isinstance(g, LineString)]
        except Exception:
            pass
    for g in parts:
        c = [[x, y] for x, y in g.coords]
        if len(c) >= 2:
            clipped_roads += 1
            for ch in chunks(c):
                segs.append((hw, ch))

np.random.seed(11)
np.random.shuffle(segs)
segs = segs[:250]
print(f"county-clipped roads={clipped_roads} segments picked={len(segs)}",
      flush=True)


def run_tol(tol_name, tol_mult):
    funnel = {"picked": len(segs), "d_too_short": 0, "window_skip": 0,
              "snap_fail": 0, "solve_fail": 0, "ok": 0}
    rows, cases = [], []
    for hw, ch in segs:
        try:
            L_actual = sum(hav_pts(ch[i], ch[i + 1])
                           for i in range(len(ch) - 1))
            d_straight = hav_pts(ch[0], ch[-1])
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
            want = len(cases) < 3 and L_actual > 1500
            _, L_len, path_len = solve_window(zw, a, b, False, MX, MY,
                                              tol_mult, want_path=want)
            cost, L_cost, path_cost = solve_window(zw, a, b, True, MX, MY,
                                                   tol_mult, want_path=want)
            if (L_len is None or L_cost is None or L_cost < 1
                    or not np.isfinite(cost)):
                funnel["solve_fail"] += 1
                rows.append(dict(highway=hw, status="solve_fail")); continue
            ykm = cost / L_cost * 1000
            funnel["ok"] += 1
            rows.append(dict(
                highway=hw, status="ok", L_actual=L_actual, d=d_straight,
                L_len=L_len, L_cost=L_cost, cost=cost,
                ratio_len=L_len / L_actual, ratio_cost=L_cost / L_actual,
                mu_actual=L_actual / d_straight, mu_len=L_len / d_straight,
                ykm=ykm,
                cost_overflow_pending=bool(ykm > 50000)))
            if want and path_len and path_cost:
                def rc2ll(r, c):
                    x, y = T * (c + c0 + 0.5, r + r0 + 0.5)
                    return [float(x), float(y)]
                def mk(path):
                    co = [rc2ll(r, c) for r, c in path]
                    gl = sum(hav_pts(co[i], co[i + 1])
                             for i in range(len(co) - 1))
                    prof, acc = [], 0.0
                    for i, (r, c) in enumerate(path):
                        zz = float(Z[r + r0, c + c0])
                        if i > 0:
                            pr, pc = path[i - 1]
                            acc += math.hypot((c - pc) * MX, (r - pr) * MY)
                        prof.append([round(acc, 1), zz])
                    return co, gl, prof
                cl, gll, prl = mk(path_len)
                cc_, glc, prc = mk(path_cost)
                cases.append(dict(
                    highway=hw, tol=tol_name,
                    actual_coords=[[float(p[0]), float(p[1])] for p in ch],
                    len_optimal=dict(coords=cl, geom_length_m=round(gll, 1),
                                     solver_length_m=round(L_len, 1),
                                     profile=prl),
                    cost_optimal=dict(coords=cc_, geom_length_m=round(glc, 1),
                                      solver_length_m=round(L_cost, 1),
                                      cost_yuan=round(cost, 0),
                                      profile=prc),
                    L_actual=L_actual, d_straight=d_straight))
        except Exception as e:
            rows.append(dict(highway=hw, status=f"error:{e}"))

    ok = [r for r in rows if r["status"] == "ok" and not r["cost_overflow_pending"]]
    ovf = [r for r in rows if r["status"] == "ok" and r["cost_overflow_pending"]]
    q = lambda key, p: (round(float(np.percentile([r[key] for r in ok], p)), 3)
                        if len(ok) >= 5 else None)
    by_class = {}
    for cls in sorted({r["highway"] for r in ok}):
        sub = [r["ratio_len"] for r in ok if r["highway"] == cls]
        if len(sub) >= 3:
            by_class[cls] = {"n": len(sub),
                             "ratio_p50": round(float(np.percentile(sub, 50)), 3)}
    yk = np.array([r["ykm"] for r in ok])
    return {
        "funnel": funnel,
        "n_ok_sane": len(ok), "n_cost_overflow_pending": len(ovf),
        "L_len_over_actual": {"p25": q("ratio_len", 25), "p50": q("ratio_len", 50),
                              "p75": q("ratio_len", 75)},
        "L_cost_over_actual_p50": q("ratio_cost", 50),
        "mu_actual": {"p50": q("mu_actual", 50), "p90": q("mu_actual", 90)},
        "mu_len": {"p50": q("mu_len", 50), "p90": q("mu_len", 90)},
        "yuan_per_km_sane": {"p50": round(float(np.percentile(yk, 50)), 0),
                             "p90": round(float(np.percentile(yk, 90)), 0)}
        if len(ok) >= 5 else None,
        "ratio_by_highway_class": by_class,
    }, rows, cases


results, all_rows, all_cases = {}, {}, {}
for tol_name, tm in TOL_MODES.items():
    print(f"running tol={tol_name}", flush=True)
    summ, rows, cases = run_tol(tol_name, tm)
    results[tol_name] = summ
    all_rows[tol_name] = rows
    all_cases[tol_name] = cases

summary = {
    "version": "w3f: exact line-cell supercover(角点双格), county-clipped OSM, "
               "双容差分报; 案例=各自真实路径+几何长度重算+独立剖面",
    "edge_check": {"scheme": "参数化格线穿越的精确supercover; rint版斜边漏格"
                             "已由 w3f_synthetic.json 反例证实并替换",
                   "local_constraint": {"strict10": "相邻经过格 |Δz|/Δs<=10%",
                                        "noise15": "同上 <=15% (冠层噪声容差)"},
                   "claim_rule": "仅 strict10 结果可表述为'沿途10%硬约束'; "
                                 "noise15 是敏感性情景"},
    "pixel_scale": {"MX_m": round(MX, 3), "MY_m": round(MY, 3)},
    "tolerance_runs": results,
    "cost_overflow_note": "ykm>50000 段标 cost_overflow_pending: 可能是 A_cut "
                          "在 s->sc 处发散的公式问题或路径贴陡壁, 待 FABDEM 与"
                          "参数复核, 不作工程不可行结论",
    "scale_limits": [
        "样本=县界裁剪后的 OSM 机动化道路 2.5km 切段(屏山县内), n 见各容差funnel",
        "OSM 线位 vs 30m DEM 配准误差约±1像元; 纵坡高尾部分来自冠层噪声(FABDEM待复算)",
        "结论适用于 30m 尺度; 单弯道/挡墙不可分辨",
    ],
}
with open(OUT + "w3f_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
with open(OUT + "w3f_segments.json", "w", encoding="utf-8") as f:
    json.dump(all_rows, f, ensure_ascii=False, default=str)
for tol_name, cases in all_cases.items():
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
             "geometry": {"type": "LineString",
                          "coordinates": cs["len_optimal"]["coords"]},
             "properties": {"role": "lcp_length_optimal",
                            "solver_length_m": cs["len_optimal"]["solver_length_m"],
                            "geom_length_m": cs["len_optimal"]["geom_length_m"],
                            "profile_d_z": cs["len_optimal"]["profile"]}},
            {"type": "Feature",
             "geometry": {"type": "LineString",
                          "coordinates": cs["cost_optimal"]["coords"]},
             "properties": {"role": "lcp_cost_optimal",
                            "solver_length_m": cs["cost_optimal"]["solver_length_m"],
                            "geom_length_m": cs["cost_optimal"]["geom_length_m"],
                            "cost_yuan": cs["cost_optimal"]["cost_yuan"],
                            "profile_d_z": cs["cost_optimal"]["profile"]}},
        ]
        gj = {"type": "FeatureCollection", "features": feats,
              "meta": {"version": "w3f exact-supercover",
                       "tol_mode": tol_name, "g_max": G_MAX,
                       "case": i, "d_straight_m": round(cs["d_straight"], 1),
                       "crs": "EPSG:4326",
                       "geom_vs_solver_note": "geom=haversine沿导出坐标重算; "
                                              "与solver长度差应<2%"}}
        with open(OUT + f"cases/{tol_name}_case_{i:02d}.geojson", "w",
                  encoding="utf-8") as f:
            json.dump(gj, f, ensure_ascii=False)
print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
