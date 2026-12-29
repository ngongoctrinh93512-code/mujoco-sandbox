# -*- coding: utf-8 -*-
"""W3i(FABDEM对照): 坡度检查重写(响应五轮复核: 平面坡翻倍bug)。
修复: 旧割线用"格中心高程差 ÷ 进入点间距", 首段距离=半格 → 坡度×2。
新方案: 有效性(supercover经过格全有效) 与 坡度(沿线双线性插值) 分离;
  采样点 = 事件t(格边界) + 相邻事件中点 + 端点, 位置一致(插值),
  坡度 = |z(t2)-z(t1)| / ((t2-t1)·L)。
解析验证(先于一切): 全偏移×正反向, 平面坡 0/4/5/7/9% 必过, 11% 必拒,
  横向坡(垂直于边, 大到80%)不误杀; 单格尖峰/沟谷/角点NoData/分辨率测试。
然后双容差重跑。输出: /data/bamboo_econ_20261103/out/w3i/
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
OUT = "/data/bamboo_econ_20261103/out/w3i/"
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


# ---------------- supercover(有效性用, 与 w3g 相同, oracle已验) ----------------
def supercover_cc(adx, ady):
    ev = ([ (Fraction(2 * k + 1, 2 * ady), 'r') for k in range(ady) ]
          + [ (Fraction(2 * m + 1, 2 * adx), 'c') for m in range(adx) ])
    ev.sort()
    cells = [(0, 0, 0.0)]
    rr = cc = 0
    i = 0
    while i < len(ev):
        t, kind = ev[i]
        if (i + 1 < len(ev) and ev[i][0] == ev[i + 1][0]
                and {ev[i][1], ev[i + 1][1]} == {'r', 'c'}):
            tf = float(t)
            cells += [(rr, cc + 1, tf), (rr + 1, cc, tf), (rr + 1, cc + 1, tf)]
            rr += 1; cc += 1
            i += 2
        else:
            rr += kind == 'r'
            cc += kind == 'c'
            cells.append((rr, cc, float(t)))
            i += 1
    return cells


OFFSETS = [(dx, dy) for dx in range(-R_PIX, R_PIX + 1)
           for dy in range(-R_PIX, R_PIX + 1)
           if (dx, dy) != (0, 0) and dx * dx + dy * dy <= R_PIX * R_PIX]
SUPER = {(dx, dy): supercover_cc(abs(dx), abs(dy)) for dx, dy in OFFSETS}
# 坡度采样点: 0, 1, 事件t, 相邻事件中点
SLOPE_T = {}
for dx, dy in OFFSETS:
    ts = sorted({0.0, 1.0} | {t for _, _, t in SUPER[(dx, dy)]})
    mids = [(ts[i] + ts[i + 1]) / 2 for i in range(len(ts) - 1)]
    SLOPE_T[(dx, dy)] = sorted(set(ts + mids))


def bilinear(z, valid, r_f, c_f):
    """中心约定下 (r_f,c_f) 处双线性插值; 权重为0的格不要求有效。"""
    h, w = z.shape
    i0 = np.clip(np.floor(r_f).astype(int), 0, h - 1)
    j0 = np.clip(np.floor(c_f).astype(int), 0, w - 1)
    i1 = np.clip(i0 + 1, 0, h - 1)
    j1 = np.clip(j0 + 1, 0, w - 1)
    fr = np.clip(r_f - np.floor(r_f), 0.0, 1.0)
    fc = np.clip(c_f - np.floor(c_f), 0.0, 1.0)
    w00 = (1 - fr) * (1 - fc); w01 = (1 - fr) * fc
    w10 = fr * (1 - fc); w11 = fr * fc
    z00 = z[i0, j0]; z01 = z[i0, j1]; z10 = z[i1, j0]; z11 = z[i1, j1]
    v00 = valid[i0, j0]
    v01 = np.where(w01 == 0, True, valid[i0, j1])
    v10 = np.where(w10 == 0, True, valid[i1, j0])
    v11 = np.where(w11 == 0, True, valid[i1, j1])
    zv = (w00 * z00 + w01 * z01 + w10 * z10 + w11 * z11)
    ok = v00 & v01 & v10 & v11
    return np.where(ok, zv, 0.0), ok


def edge_ok(z, valid, s_i, keep_j, dx, dy, L, tol_mult, MX, MY):
    """v3: 有效性=supercover经过格全valid; 坡度=双线性插值一致位置割线。"""
    h, w = z.shape
    sr, sc = (1 if dy >= 0 else -1), (1 if dx >= 0 else -1)
    # ---- 有效性: 经过格(含角点侧格零长接触) ----
    okv = None
    for rr, cc, _ in SUPER[(dx, dy)]:
        rg = s_i[:, None] + sr * rr
        cg = keep_j[None, :] + sc * cc
        inb = (rg >= 0) & (rg < h) & (cg >= 0) & (cg < w)
        vv = np.where(inb, valid[np.clip(rg, 0, h - 1),
                                 np.clip(cg, 0, w - 1)], False)
        okv = vv if okv is None else (okv & vv)
    # ---- 坡度: 插值采样割线 ----
    oks = None
    prev_z = prev_t = None
    for t in SLOPE_T[(dx, dy)]:
        r_f = s_i[:, None] + dy * t
        c_f = keep_j[None, :] + dx * t
        zv, sok = bilinear(z, valid, r_f, c_f)
        if prev_t is None:
            prev_z, prev_t = zv, t
            oks = sok.copy()
            continue
        ds = (t - prev_t) * L
        g = np.abs(zv - prev_z) / ds
        oks &= sok & (g <= G_MAX * tol_mult)
        prev_z, prev_t = zv, t
    return okv & oks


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
        ok &= edge_ok(z, valid, s_i, keep_j, dx, dy, L, tol_mult, MX, MY)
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
    walk = [e_idx]
    while cur != s_idx and pred[cur] >= 0:
        plen += Lm[pred[cur], cur]
        cur = pred[cur]
        walk.append(cur)
    path = ([(int(c) // w, int(c) % w) for c in walk[::-1]]
            if want_path else None)
    return float(d[e_idx]), float(plen), path


# ================= 解析测试(先于验证, 失败即止) =================
MXs, MYs = 27.138, 30.715
tests = {"plane": [], "plane_failures": 0, "cross": [], "cross_failures": 0,
         "spike": {"n": 0, "fail": 0}, "corner_nodata": {"n": 0, "fail": 0},
         "resolution": {"n": 0, "fail": 0}}
N = 13
R, C = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")


def plane_grid(gx, gy):
    return 500.0 + gx * (C - 6) * MXs + gy * (R - 6) * MYs


def run_edge(z, valid, dx, dy, tol=1.0):
    L = math.hypot(dx * MXs, dy * MYs)
    ok = edge_ok(z, valid, np.array([6]), np.array([6]), dx, dy, L, tol,
                 MXs, MYs)
    return bool(np.asarray(ok).flatten()[0])


all_dirs = OFFSETS + [(-a, -b) for a, b in OFFSETS]
for dx, dy in all_dirs:
    L = math.hypot(dx * MXs, dy * MYs)
    ux, uy = dx * MXs / L, dy * MYs / L
    valid = np.ones((N, N), bool)
    for s in (0.0, 0.04, 0.05, 0.07, 0.09):
        z = plane_grid(s * ux, s * uy)      # 沿边方向坡 s
        ok = run_edge(z, valid, dx, dy, 1.0)
        tests["plane"].append(ok)
        if not ok:
            tests["plane_failures"] += 1
            if tests["plane_failures"] <= 5:
                print(f"PLANE FAIL dx={dx} dy={dy} s={s}")
    z = plane_grid(0.11 * ux, 0.11 * uy)    # 11% 必拒
    ok = run_edge(z, valid, dx, dy, 1.0)
    if ok:
        tests["plane_failures"] += 1
        print(f"PLANE(11%) SHOULD-REJECT PASSED dx={dx} dy={dy}")
    # 横向坡(垂直边)80%: 不应因横坡误杀
    z = plane_grid(-0.8 * uy, 0.8 * ux)
    ok = run_edge(z, valid, dx, dy, 1.0)
    tests["cross"].append(ok)
    if not ok:
        tests["cross_failures"] += 1
        print(f"CROSS FAIL dx={dx} dy={dy}")

# 单格尖峰/沟谷: 每偏移×每个经过格(符号映射: 规范象限→实际方向)
for dx, dy in OFFSETS:
    valid = np.ones((N, N), bool)
    sr = 1 if dy >= 0 else -1
    sc = 1 if dx >= 0 else -1
    for rr, cc, t in SUPER[(dx, dy)]:
        dr, dc = sr * rr, sc * cc
        if not (0 <= 6 + dr < N and 0 <= 6 + dc < N):
            continue
        for sign in (+1, -1):
            z = np.full((N, N), 500.0)
            z[6 + dr, 6 + dc] += sign * 8.0   # 8m@~27m间距≈30%
            ok = run_edge(z, valid, dx, dy, 1.0)
            tests["spike"]["n"] += 1
            if ok:
                tests["spike"]["fail"] += 1
                if tests["spike"]["fail"] <= 5:
                    print(f"SPIKE ESCAPE dx={dx} dy={dy} cell=({dr},{dc}) t={t}")
# 角点NoData(含侧格与对角格): dx=dy=2
z = np.full((N, N), 500.0)
for cell in ((1, 1), (0, 1), (1, 0), (1, 2), (2, 1), (2, 2)):
    valid = np.ones((N, N), bool)
    valid[6 + cell[0], 6 + cell[1]] = False
    ok = run_edge(z, valid, 2, 2, 1.0)
    tests["corner_nodata"]["n"] += 1
    if ok:
        tests["corner_nodata"]["fail"] += 1
        print(f"CORNER NODATA ESCAPE cell={cell}")
# 分辨率: 单格宽横沟切断边(dx=4)
z = np.full((N, N), 500.0)
z[:, 8] -= 12.0
ok = run_edge(z, np.ones((N, N), bool), 4, 0, 1.0)
tests["resolution"]["n"] = 1
if ok:
    tests["resolution"]["fail"] = 1
    print("RESOLUTION ESCAPE: 1-cell ditch not caught")

n_fail = (tests["plane_failures"] + tests["cross_failures"]
          + tests["spike"]["fail"] + tests["corner_nodata"]["fail"]
          + tests["resolution"]["fail"])
with open(OUT + "w3h_tests.json", "w", encoding="utf-8") as f:
    json.dump(tests, f, ensure_ascii=False, indent=2)
print(json.dumps({"plane_tests": len(tests["plane"]), "plane_fail": tests["plane_failures"],
                  "cross_fail": tests["cross_failures"], "spike": tests["spike"],
                  "corner": tests["corner_nodata"], "resolution": tests["resolution"],
                  "total_fail": n_fail}, ensure_ascii=False))
if n_fail:
    print("TESTS FAILED - abort")
    raise SystemExit(3)


# ================= 验证(同流程) =================
dem = rasterio.open(ROI + "FABDEM_pingshan.tif")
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
    "version": "w3h: 有效性(supercover经过格)与坡度(沿线双线性插值一致采样)分离; "
               "平面坡解析验证通过后重验证",
    "fix": "w3g割线用格中心高程差÷半格首段距离→平面坡×2(监督五轮复核复现); "
           "w3h插值采样修复, 平面0-9%全过/11%拒/横向80%不误杀",
    "conventions": {
        "validity": "supercover经过格(闭区域, 角点侧格零长接触)全部有效",
        "slope": "沿线双线性插值; 采样=事件t+中点+端点; 割线|Δz|/((t2-t1)L); "
                 "权重0的stencil格不要求有效",
        "hard_constraint_claim": "strict10=上述离散-插值约定下的10%",
    },
    "tests": tests,
    "tolerance_runs": results,
    "funnel_note": "solve_fail=该容差下模型无解, 不等于工程不可行",
    "band_note": "两容差差异=容差设定敏感性; 归因(冠层噪声/路网-DEM配准/"
                 "模型严格度)待FABDEM对照实验区分, 此前'冠层噪声影响量'表述作废",
    "pixel_scale": {"MX_m": round(MX, 3), "MY_m": round(MY, 3)},
    "scale_limits": [
        "样本=县界裁剪 OSM 机动化道路 2.5km 切段(屏山县内)",
        "OSM vs 30m DEM 配准 ±1像元",
        "30m 尺度; 单弯道/挡墙不可分辨",
    ],
}
with open(OUT + "w3h_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
with open(OUT + "w3h_segments.json", "w", encoding="utf-8") as f:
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
              "meta": {"version": "w3h interpolated-slope", "tol_mode": tol_name,
                       "case": i, "d_straight_m": round(cs["d_straight"], 1),
                       "crs": "EPSG:4326"}}
        with open(OUT + f"cases/{tol_name}_case_{i:02d}.geojson", "w",
                  encoding="utf-8") as f:
            json.dump(gj, f, ensure_ascii=False)
print(json.dumps({k: results[k]["funnel"] for k in results},
                 ensure_ascii=False))

