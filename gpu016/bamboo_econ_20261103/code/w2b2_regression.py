# -*- coding: utf-8 -*-
"""W2b2: 生产函数回归加固版(响应监督意见)。
① 仅 mode=吊运; ② statsmodels 标准中位数回归(QuantReg q=.5);
③ 留出检验: 场地(0.05°网格)分组 与 日期分组, 报 MAE;
④ 73s 截距改称"有效固定开销", 非挂卸实测;
⑤ 载货/空返不可分(无逐点时间戳)声明。
输出: /data/bamboo_econ_20261103/out/w2/w2b2_results.json + w2b2_binned.csv
"""
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.formula.api as smf

BASE = "/data/sc_diaoyun_23acct_20261102/trajectory/"
OUT = "/data/bamboo_econ_20261103/out/w2/"

df = pd.read_parquet(OUT + "w2_per_R.parquet")
mode_mix = df["mode"].value_counts().to_dict() if "mode" in df else {}

geo = pq.read_table(BASE + "geometry_all_sources.parquet",
                    columns=["R", "lonc", "latc"]).to_pandas()
geo = geo.drop_duplicates(subset=["R"])[["R", "lonc", "latc"]]
jd = pq.read_table(BASE + "joined_unique_r.parquet",
                   columns=["R", "date"]).to_pandas()
df = df.merge(geo, on="R", how="left").merge(jd, on="R", how="left")

c = df[(df["mode"] == "吊运") & df.dur_s.notna()
       & df.laps_api.notna() & (df.laps_api > 0)].copy()
c["cycle_s"] = c.dur_s / c.laps_api
c = c[(c.cycle_s.between(30, 900)) & (c.d_anchor_m.between(30, 2500))]
c["date"] = pd.to_datetime(c["date"], errors="coerce")

# ---- 全样本: OLS + QuantReg ----
ols = smf.ols("cycle_s ~ d_anchor_m", c).fit()
qreg = smf.quantreg("cycle_s ~ d_anchor_m", c).fit(q=0.5)
t0_q, slope_q = float(qreg.params["Intercept"]), float(qreg.params["d_anchor_m"])
v_q = 2.0 / slope_q if slope_q > 0 else None


def mae(y, yhat):
    return float(np.mean(np.abs(y - yhat)))


# ---- 留出A: 场地分组(0.05°网格单元) ----
c["site"] = (np.floor(c.lonc / 0.05) * 0.05).astype(str) + "_" + \
            (np.floor(c.latc / 0.05) * 0.05).astype(str)
sites = [s for s, n in c.site.value_counts().items() if n >= 100]
rng = np.random.default_rng(42)
test_sites = set(rng.permutation(sites)[: max(1, len(sites) // 5)])
tr, te = c[~c.site.isin(test_sites)], c[c.site.isin(test_sites)]
fitA = smf.quantreg("cycle_s ~ d_anchor_m", tr).fit(q=0.5)
predA = fitA.params["Intercept"] + fitA.params["d_anchor_m"] * te.d_anchor_m
site_hold = {"n_train": int(len(tr)), "n_test": int(len(te)),
             "n_test_sites": len(test_sites),
             "MAE_model_s": round(mae(te.cycle_s, predA), 1),
             "MAE_median_baseline_s": round(mae(te.cycle_s, [tr.cycle_s.median()] * len(te)), 1),
             "slope": round(float(fitA.params["d_anchor_m"]), 4),
             "intercept_s": round(float(fitA.params["Intercept"]), 1)}

# ---- 留出B: 日期分组(后20%日期) ----
cut = c.date.quantile(0.8)
tr2, te2 = c[c.date < cut], c[c.date >= cut]
fitB = smf.quantreg("cycle_s ~ d_anchor_m", tr2).fit(q=0.5)
predB = fitB.params["Intercept"] + fitB.params["d_anchor_m"] * te2.d_anchor_m
date_hold = {"cut_date": str(cut.date()), "n_train": int(len(tr2)),
             "n_test": int(len(te2)),
             "MAE_model_s": round(mae(te2.cycle_s, predB), 1),
             "MAE_median_baseline_s": round(mae(te2.cycle_s, [tr2.cycle_s.median()] * len(te2)), 1),
             "slope": round(float(fitB.params["d_anchor_m"]), 4),
             "intercept_s": round(float(fitB.params["Intercept"]), 1)}

# ---- 分箱表 ----
bins = [30, 80, 120, 160, 200, 250, 300, 350, 400, 500, 600, 800, 1200, 2500]
c["bin"] = pd.cut(c.d_anchor_m, bins)
tab = c.groupby("bin", observed=True).agg(
    n=("cycle_s", "size"), d_med=("d_anchor_m", "median"),
    cyc_med=("cycle_s", "median"),
    cyc_p25=("cycle_s", lambda s: s.quantile(.25)),
    cyc_p75=("cycle_s", lambda s: s.quantile(.75)),
    kg_per_lap_med=("kg", lambda s: (s / 1).median()),
)
tab = tab.reset_index()
tab["bin"] = tab["bin"].astype(str)
tab.to_csv(OUT + "w2b2_binned.csv", index=False)

result = {
    "mode_mix_in_w2perR": mode_mix,
    "n_diaoyun_used": int(len(c)),
    "OLS": {"R2": round(float(ols.rsquared), 3),
            "intercept_s": round(float(ols.params["Intercept"]), 1),
            "v_cruise_ms": round(2.0 / float(ols.params["d_anchor_m"]), 2)},
    "QuantReg_median": {"intercept_s": round(t0_q, 1),
                        "v_cruise_ms": round(v_q, 2) if v_q else None,
                        "note": "截距=有效固定开销(含挂卸/起降/加减速), 非挂卸实测"},
    "holdout_by_site": site_hold,
    "holdout_by_date": date_hold,
    "caveats": [
        "单趟无逐点时间戳, 载货去程与空载回程不可区分; 每趟载重用官方口径 kg/laps_api",
        "cycle=dur_s/laps_api; dur_s 语义(整R时长/单趟)以台账为准, 已与path_m自洽检验一致",
        "回归只用于中位结构参数, 个别预测MAE见留出; R2低属预期",
    ],
}
with open(OUT + "w2b2_results.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print(json.dumps(result, ensure_ascii=False, indent=2))
