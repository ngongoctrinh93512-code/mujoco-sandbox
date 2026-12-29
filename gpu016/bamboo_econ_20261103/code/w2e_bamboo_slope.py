# -*- coding: utf-8 -*-
"""吊运 x 竹山 x 坡度: 主簇 80,782 条记录 A/B 端点全量统计(本地)。
输入: endpoint_road_dist.csv(协作者主簇端点表) + 全国竹林10m2024 + FABDEM_pingshan。
输出: 竹林命中率(条数/吨位两口径) + FABDEM坡度(竹端vs路端分侧, 覆盖率口径)。
"""
import json
import numpy as np
import rasterio

EP = r"D:\sc_bamboo_tiles\endpoint_road_dist.csv"
BAM = r"D:\fujian_unzip\网盘发送包\全国竹林分布_10m_2024.tif"
DEM = r"C:\Users\20777\.zcode\workspace\draft-f03edb74-be8c-4d81-baf8-8b2145c8c073\FABDEM_pingshan.tif"

# ---- 端点表 ----
recs = np.genfromtxt(EP, delimiter=",", names=True,
                     dtype=None, encoding="utf-8")
n = len(recs)
kg = np.asarray(recs["kg"], dtype=float)
Alo, Ala = np.asarray(recs["Alon"], float), np.asarray(recs["Alat"], float)
Blo, Bla = np.asarray(recs["Blon"], float), np.asarray(recs["Blat"], float)
print("records", n, "kg_sum", round(kg.sum() / 1000.0, 1), "t")

# ---- 竹林采样(全国10m) ----
bs = rasterio.open(BAM)
print("bamboo", bs.crs, bs.shape, bs.dtypes[0], "nodata", bs.nodata)


def sample_masked(ds, lon, lat):
    idx = ~np.isnan(lon)
    out = np.full(len(lon), np.nan)
    if idx.sum():
        vals = np.array(list(ds.sample(np.column_stack(
            [lon[idx], lat[idx]])))).ravel()
        out[idx] = vals
    return out

ba = sample_masked(bs, Alo, Ala)
bb = sample_masked(bs, Blo, Bla)
print("bamboo value set A:", np.unique(ba[~np.isnan(ba)])[:10])
bamA = ba >= 1
bamB = bb >= 1
hit = {
    "A_in_bamboo": float(np.nansum(bamA)) / n,
    "B_in_bamboo": float(np.nansum(bamB)) / n,
    "either": float(np.nansum(bamA | bamB)) / n,
    "both": float(np.nansum(bamA & bamB)) / n,
    "exactly_one": float(np.nansum(bamA != bamB)) / n,
}
kg_either = float(kg[np.nanmax(np.column_stack([bamA, bamB]), axis=1)].sum())
hit["either_kg_share"] = kg_either / kg.sum()
print("hit rates:", json.dumps({k: round(v, 4) for k, v in hit.items()}))

# ---- FABDEM 坡度 ----
ds = rasterio.open(DEM)
Z = ds.read(1).astype(np.float64)
T = ds.transform
H, W = Z.shape
KX = np.cos(np.radians(28.65))
cell_ew = abs(T.a) * 111320.0 * KX
cell_ns = abs(T.e) * 110574.0
gz, gx = np.gradient(Z, cell_ns, cell_ew)
slope = np.degrees(np.arctan(np.hypot(gx, gz)))
fin = np.isfinite(Z)


def in_bounds_sample(lon, lat):
    col = ((lon - T.c) / T.a).astype(int)
    row = ((lat - T.f) / T.e).astype(int)
    ok = (row >= 1) & (row < H - 1) & (col >= 1) & (col < W - 1)
    val = np.full(len(lon), np.nan)
    val[ok] = slope[row[ok], col[ok]]
    valid = ok & fin[row.clip(0, H - 1), col.clip(0, W - 1)]
    return val, ok


sA, okA = in_bounds_sample(Alo, Ala)
sB, okB = in_bounds_sample(Blo, Bla)
cov = float((okA & okB).mean())
print(f"FABDEM coverage (both ends in window): {cov:.3f}")

q = lambda x, p: round(float(np.nanpercentile(x, p)), 1) if np.sum(~np.isnan(x)) else None
either = bamA | bamB
slope_stats = {
    "A_q50": q(sA, 50), "A_p90": q(sA, 90),
    "B_q50": q(sB, 50), "B_p90": q(sB, 90),
    "either_end_q50": q(np.where(either, sA, np.nan), 50),
}
# 分侧: 恰一端竹林的记录 → 竹端坡度 vs 非竹端坡度
one = (bamA != bamB) & okA & okB
s_bam = np.where(bamA[one], sA[one], sB[one])
s_non = np.where(bamA[one], sB[one], sA[one])
slope_stats["bamboo_side"] = {"n": int(one.sum()),
                              "q50": q(s_bam, 50), "p90": q(s_bam, 90)}
slope_stats["nonbamboo_side"] = {"q50": q(s_non, 50), "p90": q(s_non, 90)}
slope_stats["steep_bamboo_side_ge30deg_pct"] = round(
    float((s_bam >= 30).mean() * 100), 1)
print("slope:", json.dumps(slope_stats, ensure_ascii=False))

out = {"n_records": int(n), "kg_sum_t": round(kg.sum() / 1000.0, 1),
       "bamboo_hit": {k: round(v, 4) for k, v in hit.items()},
       "bamboo_layer": "figshare 10.6084/m9.figshare.32345244 10m2024",
       "fabdem_coverage_both_ends": round(cov, 4),
       "slope_deg_FABDEM30m": slope_stats,
       "caveats": ["主簇口径(80,782条, 宜宾核心); 非全川",
                   "坡度仅 FABDEM 窗内端点(覆盖率见字段), 窗外未算",
                   "竹林10m单像元判定; M1定标用30m邻域>0.5口径得69.1%, 两者口径不同"]}
p = r"C:\Users\20777\.zcode\workspace\draft-f03edb74-be8c-4d81-baf8-8b2145c8c073\visualization_bundle\w2\w2e_bamboo_slope_stats.json"
import os
os.makedirs(os.path.dirname(p), exist_ok=True)
json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("saved", p)
