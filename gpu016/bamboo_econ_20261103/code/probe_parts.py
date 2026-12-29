# -*- coding: utf-8 -*-
"""单记录结构探针: 逐步打印 parts 的真实形状/类型/异常"""
import traceback
import numpy as np
import pyarrow.parquet as pq

g = pq.read_table(
    "/data/sc_diaoyun_23acct_20261102/trajectory/geometry_all_sources.parquet",
    columns=["R", "parts", "n_parts", "coordinate_valid", "lonc", "latc"],
).to_pandas()
g = g.drop_duplicates(subset=["R"])
g = g[g["parts"].map(lambda p: p is not None and len(p) > 0)]
g = g[g["coordinate_valid"].astype(bool)]
g = g[(g.lonc.between(97, 110.5)) & (g.latc.between(26, 34.5))]

r = g.iloc[0]
p = r["parts"]
print("type(p):", type(p), "| len:", len(p), "| n_parts:", r["n_parts"])
print("type(p[0]):", type(p[0]))
try:
    print("len(p[0]):", len(p[0]))
except Exception:
    print("len(p[0]) failed"); traceback.print_exc()
print("repr(p[0])[:200]:", repr(p[0])[:200])
try:
    print("repr(p[0][0])[:120]:", repr(p[0][0])[:120])
except Exception:
    print("p[0][0] failed"); traceback.print_exc()

# 逐级 asarray
try:
    a0 = np.asarray(p[0], dtype=float)
    print("asarray(p[0]) shape:", a0.shape, "dtype:", a0.dtype, "ndim:", a0.ndim)
except Exception:
    print("asarray(p[0]) FAILED:")
    traceback.print_exc()

# 完整 v3 的 to_polylines 路径
try:
    def to_polylines(parts):
        for seg in parts:
            arr = np.asarray(seg, dtype=float)
            print("  seg -> ndim", arr.ndim, "shape", arr.shape)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                yield arr[:, :2]
            elif arr.ndim == 3 and arr.shape[2] >= 2:
                for sub in arr:
                    s = np.asarray(sub, dtype=float)
                    if s.ndim == 2 and s.shape[1] >= 2 and len(s) >= 2:
                        yield s[:, :2]
    out = list(to_polylines(p))
    print("to_polylines yielded:", len(out),
          [x.shape for x in out[:3]])
except Exception:
    print("to_polylines FAILED:")
    traceback.print_exc()

# itertuples 属性路径
try:
    for it in g.head(2).itertuples(index=False):
        print("itertuples parts type:", type(it.parts), "len:", len(it.parts))
        arr = np.asarray(it.parts[0], dtype=float)
        print("  itertuples asarray shape:", arr.shape)
        break
except Exception:
    print("itertuples path FAILED:")
    traceback.print_exc()
