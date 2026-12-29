# -*- coding: utf-8 -*-
"""诊断端点簇语义 v2: 与 W2 相同过滤 + 异常显形"""
import math
import traceback
import numpy as np
import pyarrow.parquet as pq

g = pq.read_table(
    "/data/sc_diaoyun_23acct_20261102/trajectory/geometry_all_sources.parquet",
    columns=["R", "parts", "n_parts", "coordinate_valid", "lonc", "latc",
             "Alon", "Alat", "nA", "Blon", "Blat", "nB",
             "axis_m", "path_m", "max_r_m", "rt"],
).to_pandas()
print("raw rows:", len(g))
g = g.drop_duplicates(subset=["R"])
g = g[g["parts"].map(lambda p: p is not None and len(p) > 0)]
g = g[g["coordinate_valid"].astype(bool)]
g = g[(g.lonc.between(97, 110.5)) & (g.latc.between(26, 34.5))]
print("after filters:", len(g))
print("Alon NaN rate:", round(float(g.Alon.isna().mean()), 4),
      "| Blon NaN rate:", round(float(g.Blon.isna().mean()), 4))
print("parts[0] type sample:", type(g.parts.iloc[0]),
      "| inner type:", type(g.parts.iloc[0][0]) if g.parts.iloc[0] else None)

R_E = 6371000.0


def hav(lo1, la1, lo2, la2):
    lo1, la1, lo2, la2 = map(math.radians, (lo1, la1, lo2, la2))
    a = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * R_E * math.asin(math.sqrt(a))


dabs, far = [], []
err_printed = 0
for r in g.head(5000).itertuples(index=False):
    try:
        dabs.append(hav(r.Alon, r.Alat, r.Blon, r.Blat)
                    if np.isfinite(r.Alon) and np.isfinite(r.Blon) else np.nan)
        pts = np.asarray(r.parts[0][0], dtype=float)
        lo0, la0 = pts[0]
        d = np.array([hav(lo0, la0, p[0], p[1]) for p in pts])
        far.append(d.max())
    except Exception:
        if err_printed < 2:
            traceback.print_exc()
            print("parts structure:", type(r.parts), len(r.parts),
                  "| first elem:", type(r.parts[0]), len(r.parts[0]),
                  "| first seg first 3:", r.parts[0][0][:3] if r.parts[0] else None)
        err_printed += 1

dabs = np.array(dabs)
far = np.array(far)
q = lambda a: np.round(np.percentile(a, [5, 25, 50, 75, 95]), 1)
print("n_sample:", len(dabs), "| exceptions:", err_printed)
print("dAB q:", q(dabs), "| dAB<5m 占比:", round(float((dabs < 5).mean()), 3))
print("far q:", q(far))
print("axis_m q:", q(g.axis_m.dropna()))
print("max_r_m q:", q(g.max_r_m.dropna()))
for r in g.head(3).itertuples(index=False):
    pts = np.asarray(r.parts[0][0], dtype=float)
    print("R", r.R, "npts", len(pts),
          "start", pts[0].round(5).tolist(), "end", pts[-1].round(5).tolist(),
          "A", [round(r.Alon, 5), round(r.Alat, 5)] if np.isfinite(r.Alon) else None,
          "B", [round(r.Blon, 5), round(r.Blat, 5)] if np.isfinite(r.Blon) else None)
