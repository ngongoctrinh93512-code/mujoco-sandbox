# -*- coding: utf-8 -*-
"""机型分层: w2_per_R 并 52机身码对照表, 分机型的单程距离/趟载/吨位。"""
import json
import numpy as np
import pandas as pd

W2 = "/data/bamboo_econ_20261103/out/w2/w2_per_R.parquet"
MAP = "/data/sc_diaoyun_23acct_20261102/trajectory/table_机型对照_52机身码.csv"
BASE = "/data/sc_diaoyun_23acct_20261102/trajectory/"

df = pd.read_parquet(W2)
mp = pd.read_csv(MAP, encoding="utf-8")
print("map cols:", mp.columns.tolist()[:6], "rows:", len(mp))

# 机身码在 joined_unique_r 侧? w2_per_R 只有 R。从 records_with_model 拿 R→机型
rm = pd.read_parquet(BASE + "records_with_model.parquet")
print("records_with_model cols:", rm.columns.tolist())
r2m = rm[["R"] + [c for c in rm.columns if "机身" in c or "机型" in c
                  or "model" in c.lower() or "device" in c.lower()]].drop_duplicates("R")
df = df.merge(r2m, on="R", how="left")
mcol = next((c for c in df.columns if "机型" in c or "model" in c.lower()), None)
print("model col:", mcol, "| mapped rate:",
      round(float(df[mcol].notna().mean()), 3) if mcol else None)

if mcol:
    ok = df[(df.n_legs > 0) & df[mcol].notna()].copy()
    ok["kg_per_lap"] = ok.kg / ok.laps_api.replace(0, np.nan)
    g = ok.groupby(mcol).agg(
        n=("R", "size"),
        d_anchor_med=("d_anchor_m", "median"),
        d_anchor_p90=("d_anchor_m", lambda s: s.quantile(.9)),
        leg_med=("leg_med", "median"),
        kg_per_lap_med=("kg_per_lap", "median"),
        tons_sum=("kg", lambda s: s.sum() / 1000),
        cycle_med=("dur_s", "median"),
    ).sort_values("n", ascending=False)
    g = g.round(2)
    print(g.to_string())
    g.reset_index().to_csv("/data/bamboo_econ_20261103/out/w2/w2_by_model.csv",
                           index=False)
