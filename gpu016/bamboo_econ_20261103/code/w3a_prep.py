# -*- coding: utf-8 -*-
"""W3a 屏山数据底座: 县界(DataV) + OSM路网(Overpass) + DEM合并裁剪 + 坡度底图。
输出: /data/bamboo_econ_20261103/roi/
容错: 每阶段独立 try, 失败不阻塞后续。
"""
import json
import os
import subprocess
import numpy as np

ROI = "/data/bamboo_econ_20261103/roi/"
DEM = "/data/bamboo_econ_20261103/dem/"
os.makedirs(ROI, exist_ok=True)

# 屏山县(宜宾) bbox(略放大)与行政区码
BBOX = (103.80, 28.32, 104.58, 28.97)      # minlon, minlat, maxlon, maxlat
COUNTY_CODE = "511529"

report = {}

# ---------- 1) 县界 ----------
try:
    p = ROI + "pingshan_boundary.json"
    subprocess.run(["curl", "-s", "--max-time", "60", "-o", p,
                    f"http://geo.datav.aliyun.com/areas_v3/bound/{COUNTY_CODE}.json"],
                   check=True)
    with open(p, encoding="utf-8") as f:
        bj = json.load(f)
    ring = bj["features"][0]["geometry"]["coordinates"]
    report["boundary"] = f"ok vertices~{sum(len(r[0]) if isinstance(r[0][0][0], list) else len(r) for r in (ring if isinstance(ring[0][0][0], list) else [ring]))}"
except Exception as e:
    report["boundary"] = f"FAIL {e}"

# ---------- 2) OSM 路网 (Overpass, 主站+镜像) ----------
query = ('[out:json][timeout:180];'
         f'way["highway"]({BBOX[1]},{BBOX[0]},{BBOX[3]},{BBOX[2]});'
         'out geom;')
ok_roads = False
for endpoint in ("https://overpass.kumi.systems/api/interpreter",
                 "https://overpass-api.de/api/interpreter"):
    try:
        r = subprocess.run(["curl", "-s", "--max-time", "300", "--data-urlencode",
                            f"data={query}", endpoint],
                           capture_output=True, text=True, timeout=320)
        data = json.loads(r.stdout)
        feats = []
        for e in data.get("elements", []):
            if e.get("type") == "way" and "geometry" in e:
                feats.append({
                    "type": "Feature",
                    "geometry": {"type": "LineString",
                                 "coordinates": [[g["lon"], g["lat"]]
                                                 for g in e["geometry"]]},
                    "properties": {"highway": e.get("tags", {}).get("highway"),
                                   "surface": e.get("tags", {}).get("surface"),
                                   "name": e.get("tags", {}).get("name")},
                })
        with open(ROI + "pingshan_roads.geojson", "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": feats}, f,
                      ensure_ascii=False)
        from collections import Counter
        cnt = Counter(f["properties"]["highway"] for f in feats)
        report["roads"] = {"endpoint": endpoint.split("/")[2], "n_ways": len(feats),
                           "top": dict(cnt.most_common(12))}
        ok_roads = True
        break
    except Exception as e:
        report["roads"] = f"FAIL {endpoint}: {e}"
if not ok_roads:
    report["roads"] += " (all endpoints failed)"

# ---------- 3) DEM 合并 + 裁剪 ----------
import rasterio
from rasterio.merge import merge
from rasterio.features import geometry_mask
from rasterio.transform import from_bounds
from rasterio.warp import transform_bounds
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    srcs = [rasterio.open(DEM + f"Cop30_{t}.tif")
            for t in ("N28_00_E103_00", "N28_00_E104_00",
                      "N29_00_E103_00", "N29_00_E104_00")]
    arr, tfm = merge(srcs)          # (1, H, W)
    prof = srcs[0].profile
    for s in srcs:
        s.close()
    z = arr[0].astype(np.float32)
    # 像元对应经纬度网格(COG 30m, 近似规则) → 用 transform 取窗口
    inv = ~tfm
    (col0, row0) = map(int, inv * (BBOX[0], BBOX[3]))
    (col1, row1) = map(int, inv * (BBOX[2], BBOX[1]))
    row0, row1 = max(row0, 0), min(row1, z.shape[0])
    col0, col1 = max(col0, 0), min(col1, z.shape[1])
    zc = z[row0:row1, col0:col1]
    tfc = tfm * rasterio.Affine.translation(col0, row0)

    # 县界掩膜(拿到 polygon 坐标就用)
    try:
        coords = bj["features"][0]["geometry"]["coordinates"]
        if isinstance(coords[0][0][0], list):
            polys = coords
        else:
            polys = [coords]
        from shapely.geometry import shape
        geom = shape(bj["features"][0]["geometry"])
        mask = geometry_mask([geom], out_shape=zc.shape,
                             transform=tfc, invert=True)
    except Exception:
        mask = np.ones(zc.shape, bool)
        report["boundary_mask"] = "skipped (bbox only)"
    zc = np.where(mask, zc, np.nan)

    with rasterio.open(ROI + "pingshan_dem.tif", "w", **{
            "driver": "GTiff", "height": zc.shape[0], "width": zc.shape[1],
            "count": 1, "dtype": "float32", "transform": tfc,
            "crs": srcs[0].crs, "nodata": np.nan, "compress": "lzw",
    }) as dst:
        dst.write(zc, 1)

    # 坡度(%)
    import math
    px = 30.0
    lat_c = (BBOX[1] + BBOX[3]) / 2
    fx = np.gradient(np.nan_to_num(zc), px, axis=1)
    fy = np.gradient(np.nan_to_num(zc), px * math.cos(math.radians(lat_c)),
                     axis=0)
    slope = np.hypot(fx, fy) * 100.0
    slope[~mask] = np.nan
    q = lambda p: float(np.nanpercentile(slope, p))
    report["dem"] = {
        "shape": list(zc.shape),
        "elev_m": {"min": float(np.nanmin(zc)), "med": float(np.nanmedian(zc)),
                   "max": float(np.nanmax(zc))},
        "slope_pct": {"p50": round(q(50), 1), "p75": round(q(75), 1),
                      "p90": round(q(90), 1)},
        "slope_gt40_pct_share": round(float(np.nanmean(slope > 40)), 3),
    }
    np.save(ROI + "pingshan_slope.npy", slope.astype(np.float32))

    # 图: 山体阴影+路网 / 坡度直方图 (英文标签避免容器缺中文字体)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=150)
    zn = np.nan_to_num(zc, nan=np.nanmedian(zc))
    gy, gx = np.gradient(zn, px)
    shade = np.hypot(gx - gy, gx + gy)
    axes[0].imshow(shade, cmap="gray", extent=[BBOX[0], BBOX[2], BBOX[1], BBOX[3]])
    if ok_roads:
        import random
        random.seed(1)
        for f in json.load(open(ROI + "pingshan_roads.geojson",
                                encoding="utf-8"))["features"]:
            c = np.array(f["geometry"]["coordinates"])
            if len(c) > 1:
                axes[0].plot(c[:, 0], c[:, 1], lw=.4, alpha=.55,
                             color="#e377c2")
    axes[0].set_title("Pingshan hillshade + OSM roads (pink)")
    axes[0].set_xlabel("lon"); axes[0].set_ylabel("lat")
    sv = slope[np.isfinite(slope)]
    axes[1].hist(sv[sv < 120], bins=80, color="#1f6fb4", alpha=.85)
    axes[1].axvline(40, color="r", ls="--", lw=1,
                    label="40% (g_max for haul roads)")
    axes[1].set_title("Slope distribution (%)")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(ROI + "w3a_overview.png", bbox_inches="tight")
except Exception as e:
    import traceback
    report["dem"] = "FAIL " + traceback.format_exc()[-500:]

print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
