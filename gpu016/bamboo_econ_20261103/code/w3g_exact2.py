# -*- coding: utf-8 -*-
"""W3g: supercover 修复(中心到中心+角点对角格) + 独立oracle穷举 + 重验证。
修复(三轮复核#2):
  A) 角点分支补对角进入格(此前 dx=dy=2 丢 (1,1) 与终点(2,2));
  B) 事件参数化改为中心到中心: 格边界在 t=(k+0.5)/n, 用 Fraction 精确同刻判定,
     不再用 k/n(角到角约定, 与建图节点=格中心不符, 差半像元);
  C) 坡度定义显式化: 高程=格中心值; 相邻进入点割线 |Δz|/Δs, Δs=(t2-t1)·L;
     角点侧格=闭区域零长接触, 仅验有效性, 同t组内不做坡度检查;
     硬约束表述仅限该离散约定, 非连续地形保证。
测试:
  D) 独立 oracle(线段×闭格盒求交) 对全部 OFFSETS 四象限正反向 集合相等;
  E) 每偏移×每经过格 逐一 NoData / +25m峰 / -25m谷 反例(内部格做峰谷);
验证: 双容差重跑(同 w3f 流程), 版本 w3g。
输出: /data/bamboo_econ_20261103/out/w3g/
"""
import json
import math
import os
from fractions import Fraction
import numpy as np
import rasterio
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import shape, LineString

ROI = "/data/bamboo_econ_20261103/roi/"
OUT = "/data/bamboo_econ_20261103/out/w3g/"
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


def supercover_cc(adx, ady):
    """中心(0,0)到中心(ady,adx)线段的经过格+进入参数t(第一象限规范形)。
    格(i,j)占 [i-0.5,i+0.5]×[j-0.5,j+0.5]; 边界事件 t=(k+0.5)/n (Fraction)。
    角点: 侧格两个(零长接触) + 对角进入格, 同 t。返回 [(rr,cc,t_float),...]
    以及分组 GROUPS=[(t,[cells...]),...](按进入顺序)。"""
    ev = []
    for k in range(ady):
        ev.append((Fraction(2 * k + 1, 2 * ady), 'r'))
    for m in range(adx):
        ev.append((Fraction(2 * m + 1, 2 * adx), 'c'))
    ev.sort()
    cells, groups = [(0, 0, 0.0)], [(0.0, [(0, 0)])]
    rr = cc = 0
    i = 0
    while i < len(ev):
        t, kind = ev[i]
        corner = (i + 1 < len(ev) and ev[i][0] == ev[i + 1][0]
                  and {ev[i][1], ev[i + 1][1]} == {'r', 'c'})
        if corner:
            tf = float(t)
            grp = [(rr, cc + 1), (rr + 1, cc), (rr + 1, cc + 1)]
            rr, cc = rr + 1, cc + 1
            cells += [(a, b, tf) for a, b in grp]
            groups.append((tf, grp))
            i += 2
        else:
            if kind == 'r':
                rr += 1
            else:
                cc += 1
            tf = float(t)
            cells.append((rr, cc, tf))
            groups.append((tf, [(rr, cc)]))
            i += 1
    return cells, groups


OFFSETS = [(dx, dy) for dx in range(-R_PIX, R_PIX + 1)
           for dy in range(-R_PIX, R_PIX + 1)
           if (dx, dy) != (0, 0) and dx * dx + dy * dy <= R_PIX * R_PIX]
SUPER, GROUPS = {}, {}
for dx, dy in OFFSETS:
    cells, groups = supercover_cc(abs(dx), abs(dy))
    SUPER[(dx, dy)] = cells
    GROUPS[(dx, dy)] = groups


def supercover_signed(dx, dy):
    sr = 1 if dy >= 0 else -1
    sc = 1 if dx >= 0 else -1
    return [(sr * rr, sc * cc, t) for rr, cc, t in SUPER[(dx, dy)]]


# ---------- D) 独立 oracle: 线段 × 闭格盒 求交 ----------
def oracle_cells(dx, dy):
    """返回线段(0,0)->(dy,dx)(中心坐标)与闭格盒相交的格集合 (dr,dc)。"""
    i0, i1 = min(0, dy) - 1, max(0, dy) + 1
    j0, j1 = min(0, dx) - 1, max(0, dx) + 1
    out = set()
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            # t 区间: r(t)=dy*t ∈ [i-0.5, i+0.5]
            if dy == 0:
                tr = (0.0, 1.0) if (i - 0.5 <= 0 <= i + 0.5) else None
            else:
                lo = (i - 0.5) / dy
                hi = (i + 0.5) / dy
                tr = (min(lo, hi), max(lo, hi))
            if dx == 0:
                tc = (0.0, 1.0) if (j - 0.5 <= 0 <= j + 0.5) else None
            else:
                lo = (j - 0.5) / dx
                hi = (j + 0.5) / dx
                tc = (min(lo, hi), max(lo, hi))
            if tr is None or tc is None:
                continue
            lo = max(tr[0], tc[0], 0.0)
            hi = min(tr[1], tc[1], 1.0)
            if lo <= hi + 1e-12:
                out.add((i, j))
    return out


oracle_report = {"n_offsets_tested": 0, "mismatches": []}
test_offsets = OFFSETS + [(-dx, -dy) for dx, dy in OFFSETS]
for dx, dy in test_offsets:
    mine = {(dr, dc) for dr, dc, _ in supercover_signed(dx, dy)}
    ref = oracle_cells(dy, dx) if False else oracle_cells(dx, dy)
    # oracle 内部用 (r,c)=(dy,dx) 方向; 集合坐标 (dr,dc) 与 oracle (i,j) 对齐:
    ref = {(i, j) for (i, j) in ref}
    oracle_report["n_offsets_tested"] += 1
    if mine != ref:
        oracle_report["mismatches"].append(
            dict(offset=[dx, dy], missing=sorted(ref - mine),
                 extra=sorted(mine - ref)))

# ---------- E) 每偏移×每经过格 反例穷举 ----------
MXs, MYs = 27.138, 30.715
edge_tests = {"n_tests": 0, "failures": []}


def edge_ok_true(z, valid, s_i, keep_j, dx, dy, L, tol_mult):
    h, w = z.shape
    sr, sc = (1 if dy >= 0 else -1), (1 if dx >= 0 else -1)
    ok = None
    prev_z = None
    prev_s = 0.0
    first = True
    for t, grp in GROUPS[(dx, dy)]:
        r = s_i[:, None] + sr * grp[-1][0]
        c = keep_j[None, :] + sc * grp[-1][1]
        inb = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        # 组内所有格验有效性(闭区域约定: 零长接触也算经过)
        vv_any = np.ones((len(s_i), len(keep_j)), bool)
        zz_last = np.zeros((len(s_i), len(keep_j)))
        for rr, cc in grp:
            rg = s_i[:, None] + sr * rr
            cg = keep_j[None, :] + sc * cc
            inb_g = (rg >= 0) & (rg < h) & (cg >= 0) & (cg < w)
            vv_any &= np.where(inb_g, valid[np.clip(rg, 0, h - 1),
                                             np.clip(cg, 0, w - 1)], False)
        zz_last = np.where(inb, z[np.clip(r, 0, h - 1), np.clip(c, 0, w - 1)],
                           0.0)
        # 割线坡度: 上一进入点 -> 本组(含侧格, 保守取组内逐格) Δs>=1m 才定义
        grade_ok = np.ones_like(vv_any)
        ds = t * L - prev_s
        if not first and ds >= 1.0:
            for rr, cc in grp:
                rg = s_i[:, None] + sr * rr
                cg = keep_j[None, :] + sc * cc
                inb_g = (rg >= 0) & (rg < h) & (cg >= 0) & (cg < w)
                zg = np.where(inb_g, z[np.clip(rg, 0, h - 1),
                                       np.clip(cg, 0, w - 1)], 0.0)
                grade_ok &= np.where(
                    inb_g,
                    np.abs(zg - prev_z) / ds <= G_MAX * tol_mult, True)
        if first:
            ok = vv_any.copy()
            first = False
        else:
            ok &= vv_any & grade_ok
        prev_z, prev_s = zz_last, t * L
    return ok


L_of = {(dx, dy): math.hypot(dx * MXs, dy * MYs) for dx, dy in OFFSETS}
for dx, dy in OFFSETS:
    cells = supercover_signed(dx, dy)
    L = L_of[(dx, dy)]
    for rr, cc, t in cells:
        for kind in ("nodata", "ridge", "valley"):
            if kind in ("ridge", "valley") and t in (0.0,) :
                continue  # 进入点无"上一格", 坡度未定义; 终点格有割线, 保留
            z = np.full((13, 13), 500.0)
            valid = np.ones_like(z, bool)
            if kind == "nodata":
                valid[6 + rr, 6 + cc] = False
            else:
                z[6 + rr, 6 + cc] += (25.0 if kind == "ridge" else -25.0)
            ok = edge_ok_true(z, valid, np.array([6]), np.array([6]),
                              dx, dy, L, 1.0)
            edge_tests["n_tests"] += 1
            if bool(np.asarray(ok).flatten()[0]):
                edge_tests["failures"].append(
                    dict(offset=[dx, dy], cell=[rr, cc], t=t, kind=kind))

report_head = {
    "oracle": dict(n=test_offsets and oracle_report["n_offsets_tested"],
                   mismatches=oracle_report["mismatches"][:10],
                   n_mismatch=len(oracle_report["mismatches"])),
    "cell_counterexamples": edge_tests,
}
with open(OUT + "w3g_tests.json", "w", encoding="utf-8") as f:
    json.dump(report_head, f, ensure_ascii=False, indent=2)
print(json.dumps({"oracle_mismatches": len(oracle_report["mismatches"]),
                  "cell_tests": edge_tests["n_tests"],
                  "cell_test_failures": len(edge_tests["failures"])},
                 ensure_ascii=False))
if oracle_report["mismatches"] or edge_tests["failures"]:
    print("TESTS FAILED - aborting validation")
    raise SystemExit(3)


def solve_window(z, start_rc, end_rc, cost_mode, MX, MY, tol_mult,
                 want_path=False):
    h, w = z.shape
    fx = np.gradient(np.nan_to_num(z), MX, axis=1)
    fy = np.gradient(np.nan_to_num(z), MY, axis=0)
    valid = np.isfinite(z)
    rows, cols, vals, lens = [], [], [], []
    for dx, dy in OFFSETS:
        L = math.hypot(dx * MX, dy * MY)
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
    cells_walk = [e_idx]
    while cur != s_idx and pred[cur] >= 0:
        plen += Lm[pred[cur], cur]
        cur = pred[cur]
        cells_walk.append(cur)
    path = ([(int(c) // w, int(c) % w) for c in cells_walk[::-1]]
            if want_path else None)
    return float(d[e_idx]), float(plen), path


# ---------- 验证(同 w3f 流程) ----------
dem = rasterio.open(ROI + "pingshan_dem.tif")
Z = dem.read(1)
T = dem.transform
MX = abs(T.a) * 111320.0 * math.cos(math.radians(28.645))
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
for f in roads:
    hw = f["properties"].get("highway")
    if hw not in MOTORABLE:
        continue
    line = LineString(f["geometry"]["coordinates"])
    if not line.intersects(county):
        continue
    inter = line.intersection(county)
    parts = [inter] if isinstance(inter, LineString) else (
        [g for g in inter.geoms if isinstance(g, LineString)]
        if hasattr(inter, "geoms") else [])
    for g in parts:
        c = [[x, y] for x, y in g.coords]
        if len(c) >= 2:
            for ch in chunks(c):
                segs.append((hw, ch))

np.random.seed(11)
np.random.shuffle(segs)
segs = segs[:250]
print(f"segments picked={len(segs)}", flush=True)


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
                ykm=ykm, cost_overflow_pending=bool(ykm > 50000)))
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
                                      cost_yuan=round(cost, 0), profile=prc),
                    L_actual=L_actual, d_straight=d_straight))
        except Exception as e:
            rows.append(dict(highway=hw, status=f"error:{e}"))
    ok = [r for r in rows if r["status"] == "ok" and not r["cost_overflow_pending"]]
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
        "n_ok_sane": len(ok),
        "n_cost_overflow_pending": sum(
            1 for r in rows if r.get("cost_overflow_pending")),
        "L_len_over_actual": {"p25": q("ratio_len", 25),
                              "p50": q("ratio_len", 50),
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
    "version": "w3g: 中心到中心参数化supercover(Fraction同刻, 角点=侧格+对角格), "
               "oracle穷举通过后重验证",
    "conventions": {
        "nodes": "格中心; 边连接两格中心",
        "events": "格边界 t=(k+0.5)/n (非角到角的 k/n)",
        "corner": "闭区域约定: 角点侧格(零长接触)计入经过, 仅验有效性; "
                  "对角格为真实进入",
        "slope": "高程=格中心值; 相邻进入点割线 |Δz|/Δs, Δs=(t2-t1)·L≥1m 才定义; "
                 "同t组内不做坡度检查; 这是离散约定, 非连续地形插值",
        "hard_constraint_claim": "strict10 仅表示上述离散约定下的10%, "
                                 "非工程级连续地形保证(FABDEM前不升级)",
    },
    "tests": {"oracle": "全部偏移×四象限×正反向 vs 线段-闭格盒求交, 集合相等",
              "cell_counterexamples": "每偏移×每经过格 NoData/±25m峰谷 反例",
              "result": report_head},
    "tolerance_runs": results,
    "funnel_note": "solve_fail = 该容差下模型无解, 不等于工程不可行",
    "pixel_scale": {"MX_m": round(MX, 3), "MY_m": round(MY, 3)},
    "scale_limits": [
        "样本=县界裁剪 OSM 机动化道路 2.5km 切段(屏山县内)",
        "OSM vs 30m DEM 配准 ±1像元; 冠层噪声高尾待 FABDEM 复算",
        "30m 尺度; 单弯道/挡墙不可分辨",
    ],
}
with open(OUT + "w3g_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
with open(OUT + "w3g_segments.json", "w", encoding="utf-8") as f:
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
              "meta": {"version": "w3g exact-supercover cc-convention",
                       "tol_mode": tol_name, "case": i,
                       "d_straight_m": round(cs["d_straight"], 1),
                       "crs": "EPSG:4326"}}
        with open(OUT + f"cases/{tol_name}_case_{i:02d}.geojson", "w",
                  encoding="utf-8") as f:
            json.dump(gj, f, ensure_ascii=False)
print(json.dumps({k: results[k]["funnel"] for k in results},
                 ensure_ascii=False))
