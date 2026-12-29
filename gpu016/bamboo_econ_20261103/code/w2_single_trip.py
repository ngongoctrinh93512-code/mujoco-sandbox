# -*- coding: utf-8 -*-
"""W2 载货单程还原 v3: 修 to_polylines 标量判断bug + 全向量化拆趟 + 进度日志。
parts=[段][点][lon,lat]; 锚=起点 vs 主折线最远点; A/B簇心留诊断列。
输出: /data/bamboo_econ_20261103/out/w2/
"""
import json
import os
import sys
import time
import numpy as np
import pyarrow.parquet as pq
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/data/sc_diaoyun_23acct_20261102/trajectory/"
OUT = "/data/bamboo_econ_20261103/out/w2/"
os.makedirs(OUT, exist_ok=True)

R_EARTH = 6371000.0


def hav(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = (np.radians(np.asarray(x, dtype=float))
                              for x in (lon1, lat1, lon2, lat2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _pts(x):
    """把 段/子段 转成 (N,2) float 数组; 不行返回 None。
    实测: 段是对象dtype一维数组, 元素为各点 array([lon,lat]) → 逐点 vstack。"""
    try:
        arr = np.asarray(x, dtype=float)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, :2]
    except (ValueError, TypeError):
        pass
    try:
        arr = np.vstack([np.asarray(pt, dtype=float) for pt in x])
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, :2]
    except Exception:
        return None
    return None


def to_polylines(parts):
    for seg in parts:
        a = _pts(seg)
        if a is not None and len(a) >= 3:
            yield a
            continue
        # 段里还有子段的情况
        try:
            for sub in seg:
                b = _pts(sub)
                if b is not None and len(b) >= 3:
                    yield b
        except TypeError:
            pass


def legs_from_poly(arr, anchors, thr, min_leg=30.0):
    """向量化拆趟: 锚点状态序列 → 锚切换处截断累计里程。"""
    if len(arr) < 3:
        return []
    d0 = hav(arr[:, 0], arr[:, 1], anchors[0][0], anchors[0][1])
    d1 = hav(arr[:, 0], arr[:, 1], anchors[1][0], anchors[1][1])
    near0, near1 = d0 < thr, d1 < thr
    st = np.where(near0 & near1, 0, np.where(near0, 1, np.where(near1, 2, 0)))
    nz = np.nonzero(st)[0]
    if len(nz) < 2:
        return []
    vals = st[nz]
    keep = np.concatenate(([True], np.diff(vals) != 0))   # 连续同名锚只留首个
    ti, tv = nz[keep], vals[keep]
    if len(ti) < 2:
        return []
    seglen = hav(arr[:-1, 0], arr[:-1, 1], arr[1:, 0], arr[1:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seglen)))
    switch = tv[1:] != tv[:-1]                            # A->B / B->A 过渡
    L = cum[ti[1:][switch]] - cum[ti[:-1][switch]]
    return L[L >= min_leg].tolist()


def main():
    t0 = time.time()
    g = pq.read_table(
        BASE + "geometry_all_sources.parquet",
        columns=["R", "parts", "n_parts", "coordinate_valid",
                 "lonc", "latc", "lon0", "lat0",
                 "Alon", "Alat", "nA", "Blon", "Blat", "nB",
                 "axis_m", "path_m", "max_r_m"],
    ).to_pandas()
    g = g.drop_duplicates(subset=["R"])
    g = g[g["parts"].map(lambda p: p is not None and len(p) > 0)]
    g = g[g["coordinate_valid"].astype(bool)]
    g = g[(g.lonc.between(97, 110.5)) & (g.latc.between(26, 34.5))]
    n0 = len(g)
    print(f"filtered {n0} unique R, {time.time()-t0:.0f}s", flush=True)

    j = pq.read_table(
        BASE + "joined_unique_r.parquet",
        columns=["R", "dur_s", "kg", "api_delivery_work_lap", "mode", "date"],
    ).to_pandas()
    g = g.merge(j, on="R", how="left")

    rows, bad = [], 0
    for k, r in enumerate(g.itertuples(index=False)):
        try:
            polys = [p for p in to_polylines(r.parts) if len(p) >= 3]
            if not polys:
                bad += 1
                continue
            main_poly = max(polys, key=len)
            start = main_poly[0]
            dfar = hav(main_poly[:, 0], main_poly[:, 1], start[0], start[1])
            far_pt = main_poly[int(np.argmax(dfar))]
            d_anchor = float(dfar.max())
            if d_anchor < 5.0:
                bad += 1
                continue
            anchors = ((start[0], start[1]), (far_pt[0], far_pt[1]))
            thr = max(12.0, 0.10 * d_anchor)
            all_legs = []
            for poly in polys:
                all_legs.extend(legs_from_poly(poly, anchors, thr))
            dAB = (float(hav(r.Alon, r.Alat, r.Blon, r.Blat))
                   if (np.isfinite(r.Alon) and np.isfinite(r.Blon)) else np.nan)
            L = np.array(all_legs) if all_legs else np.array([])
            rows.append(dict(
                R=r.R, d_anchor_m=d_anchor, dAB_cluster=dAB,
                n_legs=int(len(L)),
                leg_med=float(np.median(L)) if len(L) else np.nan,
                leg_max=float(L.max()) if len(L) else np.nan,
                nA=r.nA, nB=r.nB,
                axis_m=r.axis_m, path_m=r.path_m, max_r_m=r.max_r_m,
                dur_s=r.dur_s, kg=r.kg,
                laps_api=r.api_delivery_work_lap, mode=r.mode,
            ))
        except Exception:
            bad += 1
        if (k + 1) % 20000 == 0:
            print(f"{k+1}/{n0} rows={len(rows)} bad={bad} "
                  f"{time.time()-t0:.0f}s", flush=True)

    if not rows:
        print("FATAL: no rows parsed", flush=True)
        sys.exit(3)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT + "w2_per_R.parquet", index=False)
    ok = df[df.n_legs > 0].copy()
    ratio = (ok.leg_med / ok.d_anchor_m.replace(0, np.nan)).dropna()
    both = ok.dropna(subset=["laps_api"])
    lap_ratio = (both.n_legs / both.laps_api.replace(0, np.nan)).dropna()
    cyc = both[both.dur_s.notna() & (both.laps_api > 0)].copy()
    cyc["cycle_s"] = cyc.dur_s / cyc.laps_api
    summary = {
        "input_unique_R_chuan_yu": int(n0),
        "R_with_legs": int(len(ok)),
        "R_no_legs_or_bad": int(n0 - len(ok)),
        "d_anchor_m_q": {q: float(ok.d_anchor_m.quantile(q))
                         for q in (.1, .25, .5, .75, .9, .99)},
        "leg_med_m_q": {q: float(ok.leg_med.quantile(q))
                        for q in (.1, .25, .5, .75, .9, .99)},
        "leg_max_m_q": {q: float(ok.leg_max.quantile(q)) for q in (.5, .9, .99)},
        "n_legs_per_R_q": {q: float(ok.n_legs.quantile(q))
                           for q in (.25, .5, .75, .95)},
        "leg_med_over_d_anchor": {p: float(ratio.quantile(p))
                                  for p in (.25, .5, .75)},
        "n_legs_over_laps_api": {p: float(lap_ratio.quantile(p))
                                 for p in (.25, .5, .75)},
        "n_with_laps_api": int(len(lap_ratio)),
        "cycle_s_per_api_lap_q": {q: float(cyc.cycle_s.quantile(q))
                                  for q in (.1, .5, .9)},
        "axis_m_median": float(ok.axis_m.median()),
        "path_m_median": float(ok.path_m.median()),
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(OUT + "w2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), dpi=150)
    axes[0].hist(ok.d_anchor_m.clip(upper=3000), bins=np.logspace(1, 3.5, 60),
                 color="#1f6fb4", alpha=.85)
    axes[0].set_xscale("log"); axes[0].set_title("锚间直线距离(起点-最远点)")
    axes[0].set_xlabel("m")
    axes[1].hist(ok.leg_med.dropna().clip(upper=3000),
                 bins=np.logspace(1, 3.5, 60), color="#2e8b57", alpha=.85)
    axes[1].set_xscale("log"); axes[1].set_title("单趟长度中位(每R)")
    axes[1].set_xlabel("m")
    s = ok.dropna(subset=["leg_med"]).sample(min(20000, len(ok)), random_state=1)
    axes[2].scatter(s.d_anchor_m, s.leg_med, s=2, alpha=.15, color="#444")
    lim = [10, 3000]
    axes[2].plot(lim, lim, "r--", lw=1, label="y=x")
    axes[2].set_xscale("log"); axes[2].set_yscale("log")
    axes[2].set_xlim(lim); axes[2].set_ylim(lim)
    axes[2].set_xlabel("锚间直线 (m)"); axes[2].set_ylabel("单趟中位 (m)")
    axes[2].set_title("单趟 vs 直线"); axes[2].legend()
    plt.tight_layout()
    plt.savefig(OUT + "w2_hist.png", bbox_inches="tight")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
