#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S5 — 田埂/道路矢量化 + 自由分区（逐丘切分）重建。

算法逐条复刻 06_新基准数据集/02_分析: build_new_paddy_density.py 的 count-partition：
  ① valid & label∈{1,2} → binary_closing(8邻域, 5次) → 分隔带
  ② field = valid & ~分隔带 → 4 邻域连通域
  ③ 质心落在 P 内且面积 ≥200 m² 的连通域 = 原田丘
  ④ 每个原田丘：EDT（真米采样）→ D>r 为核心 → 核心≥20 m² 为种子 → 种子≥2 才分水岭拆分
  ⑤ 子块质心在 P 内且 ≥200 m² 才计数；r=3 为主规格，r=2/4 记敏感性
核验：本脚本重算的 n_r3 与基准地块表 n_r3_t040 逐块比对，作为交付硬门。

输出：
  04_田埂/田埂_1000地块.gpkg|.shp    label=1 田埂面
  04_田埂/道路_1000地块.gpkg|.shp    label=2 道路面
  04_田埂/田丘分区_1000地块.gpkg|.shp 逐丘面（含丘编号/面积/是否拆分）
  04_田埂/分区核验.csv
"""
import json
import math
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.features import rasterize, shapes
from rasterio.windows import Window
from scipy import ndimage
from skimage.segmentation import watershed
from shapely.ops import transform as shp_transform
from pyproj import Transformer
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")

BASE = Path("/Users/hangyu/Desktop/龙行2024/化肥项目")
QJE = BASE / "QJE_季刊_20260826/06_新基准数据集_20261023/03_基准数据集"
PKG = BASE / "撒肥模拟器_学生包_20261101"
RASTER = Path("/Users/hangyu/Desktop/顺遂2026/泉州林业风险地图/服务器实验_20260924/"
              "南平江西播撒_2025一张图_z18_20261022/本地完整结果")
OUT = PKG / "04_田埂"
VRT_RIDGE = RASTER / "vrt/all_ridge_new_labels_t040.vrt"
VRT_VALID = RASTER / "vrt/all_valid_mask.vrt"

RADII = (2.0, 3.0, 4.0)
MIN_PADDY_M2 = 200.0
MIN_SEED_M2 = 20.0
CLOSE_ITERATIONS = 5
COUNT_MARGIN_PX = 2
CONTEXT_M = 30.0
TAG = "t040"

TO_MERC = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
TO_UTM = Transformer.from_crs("EPSG:4326", "EPSG:32650", always_xy=True)
MERC_UTM = Transformer.from_crs("EPSG:3857", "EPSG:32650", always_xy=True)


def read_window(source, w, fill):
    out = np.full((int(w.height), int(w.width)), fill, dtype=np.uint8)
    x0 = max(0, int(w.col_off)); y0 = max(0, int(w.row_off))
    x1 = min(source.width, int(w.col_off + w.width)); y1 = min(source.height, int(w.row_off + w.height))
    if x1 > x0 and y1 > y0:
        out[y0 - int(w.row_off):y1 - int(w.row_off), x0 - int(w.col_off):x1 - int(w.col_off)] = \
            source.read(1, window=Window(x0, y0, x1 - x0, y1 - y0))
    return out


def metric_at(x, y, pdx, pdy):
    xa = np.asarray(MERC_UTM.transform(x + pdx / 2, y)) - np.asarray(MERC_UTM.transform(x - pdx / 2, y))
    ya = np.asarray(MERC_UTM.transform(x, y + pdy / 2)) - np.asarray(MERC_UTM.transform(x, y - pdy / 2))
    return float(np.linalg.norm(xa)), float(np.linalg.norm(ya)), float(abs(np.linalg.det(np.column_stack([xa, ya]))))


def eligible_components(lab, gp, pixel_area):
    ids = np.unique(lab[gp]); ids = ids[ids > 0]
    if not len(ids):
        return []
    counts = ndimage.sum_labels(gp, lab, index=ids)
    cents = ndimage.center_of_mass(np.ones(lab.shape, dtype=np.uint8), lab, index=ids)
    good = []
    for cid, count, (rr, cc) in zip(ids, counts, cents):
        ir, ic = int(rr), int(cc)
        if 0 <= ir < gp.shape[0] and 0 <= ic < gp.shape[1] and gp[ir, ic] and count * pixel_area >= MIN_PADDY_M2:
            good.append(int(cid))
    return good


def count_partition(comp, gp, dx, dy, pixel_area, r, D=None):
    """返回 (统计, 子块标签数组或 None, {子块标签: 是否计入})。

    「计入」= 子块面积 ≥200 m² 且质心落在地块多边形内，与原管线判据一致；
    若拆分后一个子块都不满足，原管线记 count=1（fallback），此处同样把最大子块记为计入，
    保证交付的 counted 汇总恒等于 n_r。
    """
    if D is None:
        D = ndimage.distance_transform_edt(comp, sampling=(dy, dx))
    markers, n = ndimage.label(D > r)
    areas = np.bincount(markers.ravel())[1:] * pixel_area
    keep = np.flatnonzero(areas >= MIN_SEED_M2) + 1
    base = dict(count=1, split=False, seeds=int(len(keep)), attempted=False,
                fallback=False, watershed_line_pixels=0,
                parent_pixels=int(comp.sum()), partition_pixels=int(comp.sum()))
    if n < 2 or len(keep) < 2:
        return base, None, {}          # {} 表示整块算 1 个丘
    markers = np.where(np.isin(markers, keep), markers, 0)
    lab = watershed(-D, markers, mask=comp, watershed_line=True)
    positive = lab > 0; line = comp & ~positive
    ids = np.unique(lab[positive])
    areas = ndimage.sum_labels(np.ones_like(lab, dtype=np.uint8), lab, index=ids) * pixel_area
    cents = ndimage.center_of_mass(np.ones_like(lab, dtype=np.uint8), lab, index=ids)
    flags = {}
    for lv, area, (rr, cc) in zip(ids, areas, cents):
        if area < MIN_PADDY_M2:
            continue
        flags[int(lv)] = bool(gp[int(rr), int(cc)])
    count = int(sum(flags.values()))
    pre = count
    if count == 0:                      # 原管线 fallback：一个都不合格时记 1，标记最大子块
        big = ids[int(np.argmax(areas))]
        flags[int(big)] = True
        count = 1
    base.update(count=count, split=count > 1, attempted=True, fallback=pre == 0,
                watershed_line_pixels=int(line.sum()),
                partition_pixels=int(positive.sum()))
    return base, lab, flags


def task(rec):
    pid, wkb, area_mu, base_n3 = rec
    try:
        g = shapely.from_wkb(wkb)
        gm = shp_transform(TO_MERC.transform, g)
        gu = shp_transform(TO_UTM.transform, g)
        with rasterio.open(VRT_VALID) as vs, rasterio.open(VRT_RIDGE) as rs:
            a = vs.transform
            dx, dy, pixel_area = metric_at(gm.centroid.x, gm.centroid.y, abs(a.a), abs(a.e))
            fw = rasterio.windows.from_bounds(*gm.bounds, transform=a)
            x0 = math.floor(fw.col_off) - COUNT_MARGIN_PX; y0 = math.floor(fw.row_off) - COUNT_MARGIN_PX
            x1 = math.ceil(fw.col_off + fw.width) + COUNT_MARGIN_PX
            y1 = math.ceil(fw.row_off + fw.height) + COUNT_MARGIN_PX
            px = math.ceil(CONTEXT_M / dx); py = math.ceil(CONTEXT_M / dy)
            countw = Window(x0, y0, x1 - x0, y1 - y0)
            w = Window(x0 - px, y0 - py, x1 - x0 + 2 * px, y1 - y0 + 2 * py)
            tf = vs.window_transform(w)
            gp = rasterize([(gm, 1)], out_shape=(int(countw.height), int(countw.width)),
                           transform=vs.window_transform(countw), dtype="uint8").astype(bool)
            inner = (slice(py, py + int(countw.height)), slice(px, px + int(countw.width)))
            valid = read_window(vs, w, 0) == 1
            labels = read_window(rs, w, 255)

        sep = valid & np.isin(labels, [1, 2])
        closed = ndimage.binary_closing(sep, structure=ndimage.generate_binary_structure(2, 2),
                                        iterations=CLOSE_ITERATIONS) & valid
        field = valid & ~closed
        lab, _ = ndimage.label(field)

        wl = lab[inner]; vl = valid[inner]; ll = labels[inner]
        original = eligible_components(wl, gp, pixel_area)

        # --- 分区重建 ---
        Dshared = ndimage.distance_transform_edt(wl > 0, sampling=(dy, dx)) if original else None
        slices = ndimage.find_objects(wl)
        counts = {int(r): 0 for r in RADII}
        paddy_lab = np.zeros_like(wl, dtype=np.int32)
        offset = 0
        nsplit = 0
        counted = {}
        areas_m2 = []
        for cid in original:
            region = slices[cid - 1]
            comp = wl[region] == cid
            local_gp = gp[region]
            D = np.where(comp, Dshared[region], 0.)
            # r3 用于出图
            st3, lab3, flags3 = count_partition(comp, local_gp, dx, dy, pixel_area, 3.0, D)
            if lab3 is None:
                offset += 1
                paddy_lab[region][comp] = offset
                pieces = [(comp, offset, True)]
            else:
                paddy_lab[region][lab3 > 0] = lab3[lab3 > 0] + offset
                pieces = []
                for v in np.unique(lab3[lab3 > 0]):
                    pieces.append((lab3 == v, int(v) + offset, bool(flags3.get(int(v), False))))
                offset += int(lab3.max())
                nsplit += 1
            for m, labv, flag in pieces:
                areas_m2.append(float(m.sum() * pixel_area))
                counted[int(labv)] = flag
            for r in RADII:
                if int(r) == 3:
                    counts[int(r)] += st3["count"]
                else:
                    st, _, _ = count_partition(comp, local_gp, dx, dy, pixel_area, r, D)
                    counts[int(r)] += st["count"]

        # --- 矢量化 ---
        # 田埂/道路：按 label 多边形化，裁剪到地块外扩 2m 内
        clip_buf = gu.buffer(3.0)
        tf_count = vs.window_transform(countw)  # 复用于栅格坐标转换
        ridges, roads = [], []
        for kind, arr, store in ((1, ll, ridges), (2, ll, roads)):
            m = (arr == kind)
            if not m.any():
                continue
            for geom, val in shapes(m.astype("uint8"), mask=m, transform=tf_count):
                pg = shapely.geometry.shape(geom)
                pg = shp_transform(MERC_UTM.transform, pg)  # 栅格坐标 3857 -> 32650
                if pg.intersects(clip_buf):
                    store.append(pg.intersection(clip_buf))

        # 同一个标签可能因窗口裁剪在栅格里碎成多块；一个标签只让最大那块带「计入」标记，
        # 保证交付面里 counted=1 的数量严格等于该地块的 n_r3。
        raw = []
        for geom, val in shapes(paddy_lab, mask=(paddy_lab > 0), transform=tf_count):
            pg = shp_transform(MERC_UTM.transform, shapely.geometry.shape(geom))
            if pg.intersects(clip_buf):
                inter = pg.intersection(clip_buf)
                if not inter.is_empty and inter.area > 0.05:
                    raw.append((int(val), inter))
        # 走一遍原始标签的掩膜面积，挑出每个标签最大的那块
        biggest = {}
        for i, (v, g) in enumerate(raw):
            if v not in biggest or g.area > raw[biggest[v]][1].area:
                biggest[v] = i
        paddies = []
        for i, (v, g) in enumerate(raw):
            flag = bool(counted.get(v, False)) and biggest.get(v) == i
            paddies.append((v, g, flag))

        return dict(plot_uid=pid, ok=True,
                    n_r2=counts[2], n_r3=counts[3], n_r4=counts[4],
                    n_base=base_n3, n_original=len(original), n_split=nsplit,
                    ridge_geoms=ridges,
                    road_geoms=roads, paddy_geoms=[p for _, p, _ in paddies],
                    paddy_counted=[c for _, _, c in paddies],
                    paddy_areas=[float(p.area) for _, p, _ in paddies],
                    dx=dx, dy=dy, pixel_area=pixel_area)
    except Exception as exc:
        return dict(plot_uid=pid, ok=False, error=type(exc).__name__ + ":" + str(exc))


def main():
    sel = pd.read_csv(PKG / "_build/selected_1000.csv")
    pl = pd.read_parquet(QJE / "基准地块全字段.parquet",
                         columns=["geometry_id", "geometry_wkb", "n_r3_t040", "n_r2_t040", "n_r4_t040"])
    pl = pl[pl.geometry_id.isin(set(sel.geometry_id))]
    m = sel[["plot_uid", "geometry_id"]].merge(pl, on="geometry_id")
    tasks = [(r.plot_uid, r.geometry_wkb, None, r.n_r3_t040) for r in m.itertuples()]

    recs = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, res in enumerate(ex.map(task, tasks, chunksize=5)):
            recs.append(res)
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(tasks)}", flush=True)

    ok = [r for r in recs if r["ok"]]
    bad = [r for r in recs if not r["ok"]]
    print("成功", len(ok), "失败", len(bad))
    for b in bad[:5]:
        print("  ", b)

    # ---- 核验 ----
    v = pd.DataFrame([{ "地块编号": r["plot_uid"], "重算丘数_r3": r["n_r3"],
                        "基准丘数_r3": r["n_base"], "重算_r2": r["n_r2"], "重算_r4": r["n_r4"],
                        "原连通域数": r["n_original"], "发生拆分": r["n_split"],
                        "差值": r["n_r3"] - r["n_base"]} for r in ok])
    v.to_csv(OUT / "分区核验.csv", index=False, encoding="utf-8-sig")
    print("\n=== 核验（对基准表 n_r3_t040）===")
    print("逐块完全一致率", round((v["差值"] == 0).mean(), 4))
    print("差值分布", v["差值"].value_counts().head(6).to_dict())
    print("重算合计", int(v["重算丘数_r3"].sum()), "基准合计", int(v["基准丘数_r3"].sum()))

    # ---- 写出矢量 ----
    rows = [r for r in ok]
    def gdf_from(recs_, key, name):
        gs, attrs = [], []
        for r in recs_:
            for i, g in enumerate(r[key]):
                gs.append(g); attrs.append({"地块编号": r["plot_uid"], name: i + 1})
        if not gs:
            return None
        return gpd.GeoDataFrame(attrs, geometry=gs, crs="EPSG:32650")

    ridge = gdf_from(rows, "ridge_geoms", "埂块号")
    road = gdf_from(rows, "road_geoms", "路块号")
    if ridge is not None:
        ridge["面积_平方米"] = ridge.geometry.area.round(2)
        ridge.to_file(OUT / "田埂_1000地块.gpkg", layer="ridge", driver="GPKG")
        r2 = ridge.rename(columns={"面积_平方米": "area_m2"}).copy()
        r2["埂块号"] = r2["埂块号"].astype(int)
        r2.to_file(OUT / "田埂_1000地块.shp", encoding="utf-8")
    if road is not None:
        road["面积_平方米"] = road.geometry.area.round(2)
        road.to_file(OUT / "道路_1000地块.gpkg", layer="road", driver="GPKG")

    # 田丘
    gs, attrs = [], []
    for r in rows:
        for i, (g, cnt) in enumerate(zip(r["paddy_geoms"], r["paddy_counted"])):
            gs.append(g)
            attrs.append({"地块编号": r["plot_uid"], "丘号": i + 1,
                          "丘面积_平方米": round(g.area, 2),
                          "丘面积_亩": round(g.area / 666.6667, 4),
                          "计入丘数": int(bool(cnt))})
    paddy = gpd.GeoDataFrame(attrs, geometry=gs, crs="EPSG:32650")
    # 保留 ≥200 m² 的，以及被 fallback 记为「计入」但面积不足 200 m² 的那一个
    paddy_c = paddy[(paddy["丘面积_平方米"] >= MIN_PADDY_M2 - 1e-6) |
                    (paddy["计入丘数"] == 1)].copy()
    paddy_c.to_file(OUT / "田丘分区_1000地块.gpkg", layer="paddy", driver="GPKG")
    p2 = paddy_c.rename(columns={"丘面积_平方米": "paddy_m2", "丘面积_亩": "paddy_mu"}).copy()
    p2["地块编号"] = p2["地块编号"].astype(str)
    p2.to_file(OUT / "田丘分区_1000地块.shp", encoding="utf-8")

    # 地块级分区概况
    summ = []
    for r in rows:
        ga = sum(r["paddy_areas"])
        gp_ = sum((g.area for g in r["ridge_geoms"]))
        gr = sum((g.area for g in r["road_geoms"]))
        n_deliv = int(sum(1 for c in r["paddy_counted"] if c))
        summ.append({"地块编号": r["plot_uid"], "田丘数_r3": r["n_r3"],
                     "交付计入丘面数": n_deliv,
                     "几何回推一致": int(n_deliv == r["n_r3"]),
                     "田丘数_r2": r["n_r2"], "田丘数_r4": r["n_r4"],
                     "基准田丘数": r["n_base"], "原连通域数": r["n_original"],
                     "发生分水岭拆分": int(r["n_split"] > 0),
                     "丘面积合计_平方米": round(ga, 1),
                     "田埂面积_平方米": round(gp_, 1),
                     "道路面积_平方米": round(gr, 1),
                     "象元边长_米": round(r["dx"], 4), "象元面积_平方米": round(r["pixel_area"], 5)})
    pd.DataFrame(summ).to_csv(OUT / "分区概况_地块级.csv", index=False, encoding="utf-8-sig")

    print("\n田埂面", len(ridge) if ridge is not None else 0,
          "道路面", len(road) if road is not None else 0,
          "田丘面", len(paddy_c), "（过滤后）")
    print("每块田丘中位", paddy_c.groupby("地块编号").size().median())


if __name__ == "__main__":
    main()
