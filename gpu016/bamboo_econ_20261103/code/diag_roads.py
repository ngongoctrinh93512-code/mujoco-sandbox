# -*- coding: utf-8 -*-
import json
import math
import numpy as np

roads = json.load(open("/data/bamboo_econ_20261103/roi/pingshan_roads.geojson",
                       encoding="utf-8"))["features"]
xs, ys = [], []
for f in roads:
    c = f["geometry"]["coordinates"]
    xs.extend([p[0] for p in c])
    ys.extend([p[1] for p in c])
x = np.array(xs, dtype=float)
y = np.array(ys, dtype=float)
print("n =", len(x))
print("nan:", np.isnan(x).sum(), np.isnan(y).sum())
print("inf:", np.isinf(x).sum(), np.isinf(y).sum())
fin = np.isfinite(x) & np.isfinite(y)
print("finite:", fin.sum())
if fin.sum():
    print("x range:", x[fin].min(), x[fin].max())
    print("y range:", y[fin].min(), y[fin].max())
kx = math.cos(math.radians(28.6))
z = x[fin] * kx * 111320.0
print("z finite:", bool(np.isfinite(z).all()), "z max:", float(np.abs(z).max()))
bad = np.where(~np.isfinite(x) | ~np.isfinite(y))[0][:5]
print("bad idx:", bad.tolist())
