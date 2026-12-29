# -*- coding: utf-8 -*-
"""W2b: 每循环时间 ~ 单程距离 回归(M6 生产函数第一步, 无高差版)。
cycle = dur_s/laps_api; 模型 cycle = t_fixed + 2*d/v  → 截距=固定开销(挂卸),
斜率=2/巡航速度。输出 regression.json + 散点图。
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/data/bamboo_econ_20261103/out/w2/"

df = pd.read_parquet(OUT + "w2_per_R.parquet")
c = df[(df.dur_s.notna()) & (df.laps_api.notna()) & (df.laps_api > 0)].copy()
c["cycle_s"] = c.dur_s / c.laps_api
c = c[(c.cycle_s.between(30, 900)) & (c.d_anchor_m.between(30, 2500))]
c = c[(c["mode"] == "吊运")] if "mode" in c.columns and c["mode"].notna().all() else c

x, y = c.d_anchor_m.values, c.cycle_s.values
A = np.vstack([np.ones_like(x), x]).T
beta, *_ = np.linalg.lstsq(A, y, rcond=None)
t_fixed, slope = float(beta[0]), float(beta[1])
v_cruise = 2.0 / slope if slope > 0 else np.nan
r2 = 1 - ((y - A @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()

# 分位数回归(中位)更稳: 简单迭代重赋权
w = np.ones_like(x)
for _ in range(50):
    b, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
    r = y - A @ b
    w = np.minimum(1.0 / (np.abs(r) + 10), 1.0)
t_fixed_q, slope_q = float(b[0]), float(b[1])
v_cruise_q = 2.0 / slope_q if slope_q > 0 else np.nan

bins = [30, 80, 120, 160, 200, 250, 300, 350, 400, 500, 600, 800, 1200, 2500]
lab = (np.arange(len(bins) - 1))
c["bin"] = pd.cut(c.d_anchor_m, bins)
tab = c.groupby("bin", observed=True).agg(
    n=("cycle_s", "size"),
    d_med=("d_anchor_m", "median"),
    cyc_med=("cycle_s", "median"),
    cyc_p25=("cycle_s", lambda s: s.quantile(.25)),
    cyc_p75=("cycle_s", lambda s: s.quantile(.75)),
)
out = {
    "n": int(len(c)),
    "OLS": {"t_fixed_s": round(t_fixed, 1), "v_cruise_ms": round(v_cruise, 2),
            "R2": round(float(r2), 3)},
    "robust_median": {"t_fixed_s": round(t_fixed_q, 1),
                      "v_cruise_ms": round(v_cruise_q, 2)},
    "binned": tab.reset_index().assign(
        bin=lambda t: t["bin"].astype(str)).to_dict("records"),
    "load_kg_median": float(c.kg.median()) if c.kg.notna().any() else None,
    "load_kg_by_dist": {str(k): float(v) for k, v in
                        c.groupby(pd.cut(c.d_anchor_m, [0, 200, 400, 800, 2500]),
                                  observed=True).kg.median().items()},
}
with open(OUT + "w2b_regression.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2, default=str)

fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
s = c.sample(min(30000, len(c)), random_state=1)
ax.scatter(s.d_anchor_m, s.cycle_s, s=2, alpha=.12, color="#888", label="记录")
ax.plot(tab.d_med, tab.cyc_med, "o-", color="#d62728", lw=2, ms=5,
        label="分箱中位")
ax.plot(tab.d_med, tab.cyc_p25, "--", color="#d62728", lw=.8, alpha=.5)
ax.plot(tab.d_med, tab.cyc_p75, "--", color="#d62728", lw=.8, alpha=.5)
xx = np.array([0, 2500])
ax.plot(xx, t_fixed_q + slope_q * xx, "-", color="#1f6fb4", lw=1.5,
        label=f"稳健拟合: t0={t_fixed_q:.0f}s, v={v_cruise_q:.1f}m/s")
ax.set_xlabel("单程直线距离 (m)"); ax.set_ylabel("每循环时长 (s)")
ax.set_title(f"每循环时长 ~ 距离 (n={len(c):,})")
ax.legend(); ax.grid(alpha=.3)
plt.tight_layout()
plt.savefig(OUT + "w2b_regression.png", bbox_inches="tight")
print(json.dumps({k: out[k] for k in ("n", "OLS", "robust_median",
                                      "load_kg_median", "load_kg_by_dist")},
                 ensure_ascii=False, indent=2))
