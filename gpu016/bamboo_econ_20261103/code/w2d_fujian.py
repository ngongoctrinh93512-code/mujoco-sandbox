# -*- coding: utf-8 -*-
"""W2d: 福建标注轨迹 vs 四川台账 跨产区对比(M6外部效度首检)。
福建: 载荷/运输_m(单程)/往返比/两端坡度/高差 (人工标注, T100, 南平建瓯)
四川: w2_per_R (kg/laps_api=每趟载重, d_anchor, leg_med/d_anchor=绕行)
对比: 载重-距离曲线, 绕行比分布, 坡度包络, 高差。
输出: /data/bamboo_econ_20261103/out/w2d/
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/data/bamboo_econ_20261103/out/w2d/"
os.makedirs(OUT, exist_ok=True)

for enc in ("utf-8-sig", "gbk", "utf-8"):
    try:
        fj = pd.read_csv("/data/bamboo_econ_20261103/inputs/fujian_annotated.csv",
                         encoding=enc)
        print("encoding:", enc)
        break
    except UnicodeDecodeError:
        continue
print("cols:", fj.columns.tolist())
print("n =", len(fj))
print(fj.head(2).to_string())

sc = pd.read_parquet("/data/bamboo_econ_20261103/out/w2/w2_per_R.parquet")
sc = sc[(sc["mode"] == "吊运") & (sc.n_legs > 0)].copy()
sc["kg_per_lap"] = sc.kg / sc.laps_api.replace(0, np.nan)
sc["detour"] = sc.leg_med / sc.d_anchor_m.replace(0, np.nan)
sc = sc[sc.detour.between(0.5, 3.0)]

# 列名自适应
c_load = [c for c in fj.columns if "载荷" in c or "载重" in c][0]
c_dist = [c for c in fj.columns if "运距" in c][0]
c_det = [c for c in fj.columns if "迂回" in c or "往返" in c][0]
c_dh = [c for c in fj.columns if "高差" in c][0]
slope_cols = [c for c in fj.columns if "坡度" in c]

q = lambda a, p: round(float(np.nanpercentile(a, p)), 1)
# 福建: 载荷=每作业组总量, 迂回比=轨迹长/运距≈趟数×2 → 单趟=载荷/(迂回比/2)
fj["laps_est"] = (fj[c_det] / 2.0).clip(lower=1)
fj["load_per_lap"] = fj[c_load] / fj["laps_est"]
bins = [0, 100, 200, 300, 450, 700, 2000]
fj["bin"] = pd.cut(fj[c_dist], bins)
sc["bin"] = pd.cut(sc.d_anchor_m, bins)
tb = pd.DataFrame({
    "fj_n": fj.groupby("bin", observed=True)[c_load].size(),
    "fj_laps_med": fj.groupby("bin", observed=True)["laps_est"].median(),
    "fj_groupload_med": fj.groupby("bin", observed=True)[c_load].median(),
    "fj_perlap_med": fj.groupby("bin", observed=True)["load_per_lap"].median(),
    "sc_n": sc.groupby("bin", observed=True)["kg_per_lap"].size(),
    "sc_perlap_med": sc.groupby("bin", observed=True)["kg_per_lap"].median(),
}).round(1)
print(tb.to_string())

summary = {
    "fujian_n": int(len(fj)),
    "fujian_load_q": {"p25": q(fj[c_load], 25), "p50": q(fj[c_load], 50),
                      "p75": q(fj[c_load], 75)},
    "fujian_dist_m_q": {"p25": q(fj[c_dist], 25), "p50": q(fj[c_dist], 50),
                        "p75": q(fj[c_dist], 75)},
    "fujian_detour_q": {"p25": q(fj[c_det], 25), "p50": q(fj[c_det], 50),
                        "p75": q(fj[c_det], 75)},
    "fujian_dh_m_q": {"p50": q(fj[c_dh], 50), "p90": q(fj[c_dh], 90)},
    "sichuan_detour_q": {"p25": q(sc.detour, 25), "p50": q(sc.detour, 50),
                         "p75": q(sc.detour, 75)},
    "sichuan_kgperlap_q": {"p25": q(sc.kg_per_lap, 25),
                           "p50": q(sc.kg_per_lap, 50)},
    "load_by_dist_bin": tb.reset_index().assign(
        bin=lambda t: t["bin"].astype(str)).to_dict("records"),
}
for c in slope_cols:
    summary[f"fujian_{c}_q"] = {"p50": q(fj[c], 50), "p90": q(fj[c], 90)}

with open(OUT + "w2d_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150)
x = np.arange(len(tb))
axes[0].bar(x - 0.2, tb.fj_perlap_med, 0.4, label="Fujian(annotated)", color="#2e8b57")
axes[0].bar(x + 0.2, tb.sc_perlap_med, 0.4, label="Sichuan(ledger)", color="#1f6fb4")
axes[0].set_xticks(x)
axes[0].set_xticklabels([str(i) for i in tb.index], rotation=30)
axes[0].set_ylabel("load per lap (kg)"); axes[0].legend()
axes[0].set_title("Load ~ one-way distance")
d_fj = fj[c_det].dropna()
d_sc = sc.detour.dropna()
axes[1].hist(d_fj[d_fj < 4], bins=40, alpha=.6, label="Fujian", color="#2e8b57", density=True)
axes[1].hist(d_sc[d_sc < 4], bins=40, alpha=.6, label="Sichuan", color="#1f6fb4", density=True)
axes[1].axvline(1.0, color="r", ls="--")
axes[1].set_title("Detour ratio (len/straight)"); axes[1].legend()
plt.tight_layout()
plt.savefig(OUT + "w2d_compare.png", bbox_inches="tight")
print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))

