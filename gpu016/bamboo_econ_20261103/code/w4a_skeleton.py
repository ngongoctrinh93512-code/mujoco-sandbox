# -*- coding: utf-8 -*-
"""W4a: V* 分级管线骨架 v0(几何审查版)。
竹斑代理 = w2c 锚点簇(按吨位top500, 含屏山bbox内距路信息);
μ/L_road 用 M3.1 下界公式: μ>=max(1, S/g_max), S=直线剖面平均坡度(纵坡下界);
V* = (κ·CRF_plus_m·L + F)/Δc, CRF_plus_m=0.189(8%/10年+养护4%);
情景: κ∈{5000,10000} × F∈{0,5000}, Δc=25元/吨(资源成本口径);
实际年吨 V_i = 簇吨位/1.667年(观测期20个月);
判决: V_i<V* → 无人机区; V_i>=V* → 修路区; 沿线逐段坡>40% → 陡坡标记。
⚠️ v0 限制: 竹斑=锚点代理非CBF10; L=下界非LCP; Δc仅资源成本口径。
输出: /data/bamboo_econ_20261103/out/w4/
"""
import json
import math
import os
import numpy as np
import rasterio
import sys

sys.path.insert(0, "/data/bamboo_econ_20261103/code")
from bamboo_common import line_profile

ROI = "/data/bamboo_econ_20261103/roi/"
OUT = "/data/bamboo_econ_20261103/out/w4/"
os.makedirs(OUT, exist_ok=True)
G_MAX = 0.10
CRF_M = 0.189          # CRF(8%,10y)=0.149 + 养护4%
DC = 25.0              # Δc 资源成本口径(元/吨)
OBS_YEARS = 20 / 12

dem = rasterio.open(ROI + "pingshan_dem.tif")
Z = dem.read(1)
T = dem.transform

gj = json.load(open("/data/bamboo_econ_20261103/out/w2c/anchor_clusters.geojson",
                    encoding="utf-8"))
feats = [f for f in gj["features"] if f["properties"]["road_dist_m"] is not None]
print(f"clusters with road info: {len(feats)}", flush=True)

rows = []
for f in feats:
    p = f["properties"]
    lon, lat = f["geometry"]["coordinates"]
    d = p["road_dist_m"]
    tons_obs = p["tons"]
    if d < 80:
        continue  # 已在路边, 不构成连接问题
    # 方向未知: 用四方向探针取剖面最缓方向的下界(对无路网真值的代理)
    # v0: 直接用东西南北4向+实际点到最近路的方位不可得(无目标点), 用四方向最小μ
    mus, maxg = [], []
    for ang in range(0, 360, 30):
        p1 = (lon + d / 111320.0 / math.cos(math.radians(lat)) * math.cos(math.radians(ang)),
              lat + d / 110574.0 * math.sin(math.radians(ang)))
        try:
            s, z, g = line_profile(Z, T, (lon, lat), p1)
            if len(g) < 3:
                continue
            S = float(np.abs(np.diff(z)).sum() / max(s[-1] - s[0], 1e-6))
            mus.append(max(1.0, S / G_MAX))
            maxg.append(float(np.nanmax(g)))
        except Exception:
            continue
    if not mus:
        continue
    mu = float(np.median(mus))          # 下界口径: 中位方向
    steep = any(m > 0.40 for m in maxg)
    L = mu * d
    Vi = tons_obs / OBS_YEARS
    v = {}
    for kappa in (5000, 10000):
        for F in (0, 5000):
            v[f"k{kappa}_F{F}"] = round((kappa * CRF_M * (L / 1000.0) + F) / DC, 1)
    Vstar_mid = v["k5000_F5000"]
    verdict = ("road" if Vi >= Vstar_mid else "drone")
    rows.append(dict(lon=round(lon, 5), lat=round(lat, 5),
                     d_road=d, mu=round(mu, 2), L_road=round(L, 0),
                     tons_obs=round(tons_obs, 1), Vi_t_yr=round(Vi, 1),
                     Vstar=v, verdict_mid=verdict, steep40=bool(steep),
                     in_pingshan=p.get("in_pingshan", False)))

ok = [r for r in rows if r["mu"] < 50]
q = lambda key, p_: (round(float(np.percentile([r[key] for r in ok], p_)), 2)
                     if ok else None)
cnt = {}
for r in rows:
    cnt[r["verdict_mid"]] = cnt.get(r["verdict_mid"], 0) + 1
summary = {
    "version": "w4a-v0-skeleton (geometric review)",
    "n_clusters_evaluated": len(rows),
    "mu_q": {"p25": q("mu", 25), "p50": q("mu", 50), "p75": q("mu", 75),
             "p90": q("mu", 90)},
    "L_road_q": {"p50": q("L_road", 50), "p90": q("L_road", 90)},
    "Vi_t_yr_q": {"p50": q("Vi_t_yr", 50), "p90": q("Vi_t_yr", 90)},
    "Vstar_mid_scenario_q": {
        "p50": round(float(np.percentile(
            [r["Vstar"]["k5000_F5000"] for r in ok], 50)), 1) if ok else None,
        "p90": round(float(np.percentile(
            [r["Vstar"]["k5000_F5000"] for r in ok], 90)), 1) if ok else None},
    "verdict_counts_k5000_F5000": cnt,
    "steep40_share": round(sum(1 for r in rows if r["steep40"]) / max(len(rows), 1), 3),
    "limitations": [
        "竹斑=锚点簇代理(CBF10未到); L=μ下界×d 非LCP(偏短,对修路有利)",
        "Δc=25元/吨资源成本口径; 实付价口径待四川访谈",
        "距路=OSM可见路口径(漏标土路, 距离偏高)",
        "四方向探针取中位μ, 非真实连接方位",
    ],
}
with open(OUT + "w4a_skeleton_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
with open(OUT + "w4a_skeleton_rows.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, default=str)

feats_out = [{"type": "Feature",
              "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]},
              "properties": {k: v for k, v in r.items() if k not in ("lon", "lat")}}
             for r in rows]
with open(OUT + "w4a_skeleton.geojson", "w", encoding="utf-8") as f:
    json.dump({"type": "FeatureCollection", "features": feats_out,
               "meta": {"version": "w4a-v0", "crs": "EPSG:4326",
                        "verdict_scenario": "kappa=5000,F=5000,dc=25"}}, f,
              ensure_ascii=False)
print(json.dumps(summary, ensure_ascii=False, indent=2))
