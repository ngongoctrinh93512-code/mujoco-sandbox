# -*- coding: utf-8 -*-
"""Day13 走廊探针: 6009轨迹走廊双端点 → 158竹斑匹配 + 统一分级尺子量测。
与 day12c 同一把尺子: CLS 1=OSM可通车 2=OSM track∪DINOv3土路 0=无路,
边权 1.0/1.6/12×(1+max(0,slope-15)/10), 8邻域, min_only=True。
主口径未过滤(与 chain_segments_unfiltered 一致); 全域距离场(无窗口截断)。
竹斑匹配: 重现 w4b-v2 配准标注(reproject+64格+cos28.65), 质心→P-id。
只读 roi/ inputs/bamboo/ out/sc_roads_dinov3/masks_clean/; 新输出 out/day13_corridor/。
"""
import json, math, os, time
import numpy as np, rasterio
from rasterio.warp import reproject
from rasterio.enums import Resampling
from PIL import Image
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
Image.MAX_IMAGE_PIXELS = None
ROI = "/data/bamboo_econ_20261103/roi/"
MASKS = "/data/bamboo_econ_20261103/out/sc_roads_dinov3/masks_clean/"
OUT = "/data/bamboo_econ_20261103/out/day13_corridor/"
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
fab = rasterio.open(ROI + "FABDEM_pingshan.tif")
Z = fab.read(1).astype(np.float64)
T = fab.transform
H, W = Z.shape
nod = fab.nodata
if nod is not None:
    Z[Z == nod] = np.nan
KX = math.cos(math.radians(28.65))
CELL_EW = abs(T.a) * 111320.0 * KX
CELL_NS = abs(T.e) * 110574.0
gy, gx = np.gradient(Z, CELL_NS, CELL_EW)
SL = np.degrees(np.arctan(np.hypot(gx, gy)))
del gy, gx
print("FABDEM", H, W, "cell_m %.1f %.1f" % (CELL_EW, CELL_NS), flush=True)

# ---- CLS (未过滤主口径, 同 day12c) ----
G1 = set(); G2 = set()
MOTOR = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
         "residential", "service", "living_street", "road", "motorway_link",
         "trunk_link", "primary_link", "secondary_link", "tertiary_link"}
SKIP = {"construction", "proposed", "footway", "path", "steps", "pedestrian",
        "cycleway", "busway", "escape", "services"}
roads = json.load(open(ROI + "pingshan_roads.geojson", encoding="utf-8"))["features"]
for f in roads:
    hw = (f.get("properties") or {}).get("highway", "")
    if hw in SKIP:
        continue
    tgt = G1 if hw in MOTOR else G2
    c = np.array(f["geometry"]["coordinates"], dtype=float)
    if c.ndim == 3:
        c = c[0]
    dlon = np.diff(c[:, 0]) * 111320.0 * KX
    dlat = np.diff(c[:, 1]) * 110574.0
    for k in range(len(c) - 1):
        segm = math.hypot(dlon[k], dlat[k])
        nsub = max(1, int(math.ceil(segm / 25.0)))
        for j in range(nsub + 1):
            tt = j / nsub
            lo = c[k, 0] + (c[k + 1, 0] - c[k, 0]) * tt
            la = c[k, 1] + (c[k + 1, 1] - c[k, 1]) * tt
            col = int((lo - T.c) / T.a); row = int((la - T.f) / T.e)
            if 0 <= row < H and 0 <= col < W and np.isfinite(Z[row, col]):
                tgt.add(row * W + col)
print("G1", len(G1), "G2_osm", len(G2), flush=True)
ZOOM, MSIZE = 17, 512
WORLD = 40075016.686
TS = WORLD / 2 ** ZOOM
HALF = WORLD / 2
def ytile(lat):
    return int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * 2 ** ZOOM)
x0 = int((T.c + 180) / 360 * 2 ** ZOOM) - 1
x1 = int((T.c + T.a * W + 180) / 360 * 2 ** ZOOM) + 2
y0 = ytile(T.f) - 1
y1 = ytile(T.f + T.e * H) + 2
ntile = 0
for tx in range(x0, x1):
    xm = -HALF + tx * TS
    for ty in range(y0, y1):
        fn = MASKS + "%d_%d.png" % (tx, ty)
        if not os.path.exists(fn):
            continue
        a = np.asarray(Image.open(fn))
        if a.ndim == 3:
            a = a[:, :, 0]
        ry, rx = np.nonzero(a > 0)
        if len(ry) == 0:
            continue
        ntile += 1
        ym = HALF - ty * TS
        mx = xm + (rx + 0.5) * (TS / MSIZE)
        my = ym - (ry + 0.5) * (TS / MSIZE)
        lon = mx / HALF * 180.0
        lat = np.degrees(np.arctan(np.sinh(my / HALF * math.pi)))
        col = ((lon - T.c) / T.a).astype(np.int64)
        row = ((lat - T.f) / T.e).astype(np.int64)
        ok = (row >= 0) & (row < H) & (col >= 0) & (col < W)
        for r_, c_ in zip(row[ok], col[ok]):
            if np.isfinite(Z[r_, c_]):
                G2.add(int(r_) * W + int(c_))
print("dinov3 tiles", ntile, "G2_total", len(G2), round(time.time() - t0), "s", flush=True)
CLS = np.zeros((H, W), dtype=np.uint8)
for c_ in G2:
    CLS[c_ // W, c_ % W] = 2
for c_ in G1:
    CLS[c_ // W, c_ % W] = 1
del G1, G2
print("class counts", np.bincount(CLS.ravel(), minlength=3), flush=True)

# ---- w4b-v2 竹斑标注重现 → lab → P-id ----
bam_src = rasterio.open("/data/bamboo_econ_20261103/inputs/bamboo/bamboo_pingshan_10m.tif")
src_share = (bam_src.read(1) >= 1).astype(np.float32)
share = np.zeros((H, W), dtype=np.float32)
reproject(source=src_share, destination=share,
          src_transform=bam_src.transform, src_crs=bam_src.crs,
          dst_transform=T, dst_crs=fab.crs, resampling=Resampling.average)
bam = (share >= 0.5).astype(np.uint8)
bam &= np.isfinite(Z).astype(np.uint8)
CELL_M2 = CELL_EW * CELL_NS
MIN_PATCH_CELLS = int(math.ceil(5.0 * 10000.0 / CELL_M2))
lab, nlab = ndimage.label(bam, structure=np.ones((3, 3)))
sizes = ndimage.sum(bam, lab, range(1, nlab + 1))
big_ids = np.where(sizes >= MIN_PATCH_CELLS)[0] + 1
centroids = ndimage.center_of_mass(bam, lab, big_ids)
print("bamboo patches>=%dcells: %d" % (MIN_PATCH_CELLS, len(big_ids)), flush=True)
PTS = json.load(open(OUT + "pts158.json", encoding="utf-8"))
lab2pid = {}
cen_rc = {}
for cid, cen in zip(big_ids, centroids):
    r, c = int(cen[0]), int(cen[1])
    cen_rc[int(cid)] = (r, c)
for pid, lo, la in PTS:
    r = int((la - T.f) / T.e); c = int((lo - T.c) / T.a)
    best, bd = None, 1e18
    for cid, (cr, cc) in cen_rc.items():
        d2 = (cr - r) ** 2 + (cc - c) ** 2
        if d2 < bd:
            bd, best = d2, cid
    if best is not None and bd <= 4:
        lab2pid[best] = pid
print("matched P-ids:", len(lab2pid), "/ 158", flush=True)
pid_of_lab = np.zeros(nlab + 1, dtype=object)
for cid, pid in lab2pid.items():
    pid_of_lab[cid] = pid

# ---- 全域图 + 三次多源 dijkstra ----
SH = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
LN = {(dr, dc): math.hypot(dr * CELL_NS, dc * CELL_EW) for dr, dc in SH}
node = np.arange(H * W, dtype=np.int32).reshape(H, W)
clr = CLS.ravel()
src_any = np.nonzero(clr >= 1)[0]
src_mot = np.nonzero(clr == 1)[0]
us, vs, ws, ur, vr, wr = [], [], [], [], [], []
for dr, dc in SH:
    rl, rh = max(0, -dr), H - max(0, dr)
    cl_, ch = max(0, -dc), W - max(0, dc)
    u = node[rl:rh, cl_:ch].ravel()
    v = node[rl + dr:rh + dr, cl_ + dc:ch + dc].ravel()
    cv = CLS[rl + dr:rh + dr, cl_ + dc:ch + dc].ravel()
    sv = SL[rl + dr:rh + dr, cl_ + dc:ch + dc].ravel()
    zu = Z[rl:rh, cl_:ch].ravel()
    zv = Z[rl + dr:rh + dr, cl_ + dc:ch + dc].ravel()
    ok = np.isfinite(zu) & np.isfinite(zv)
    wc = np.where(cv == 1, 1.0, np.where(cv == 2, 1.6, 12.0 * (1 + np.maximum(0, sv - 15) / 10.0)))
    us.append(u[ok]); vs.append(v[ok]); ws.append((LN[(dr, dc)] * wc)[ok])
    both = ok & (clr[u] >= 1) & (cv >= 1)
    ur.append(u[both]); vr.append(v[both]); wr.append(np.full(both.sum(), LN[(dr, dc)]))
g = coo_matrix((np.concatenate(ws), (np.concatenate(us), np.concatenate(vs))),
               shape=(H * W, H * W)).tocsr()
del us, vs, ws
print("full graph built %.0fs" % (time.time() - t0), flush=True)
dist_any = dijkstra(g, directed=False, indices=src_any, min_only=True)
print("dist_any done %.0fs" % (time.time() - t0), flush=True)
dist_mot = dijkstra(g, directed=False, indices=src_mot, min_only=True)
print("dist_mot done %.0fs" % (time.time() - t0), flush=True)
del g
gr = coo_matrix((np.concatenate(wr), (np.concatenate(ur), np.concatenate(vr))),
                shape=(H * W, H * W)).tocsr()
del ur, vr, wr
dist_road = dijkstra(gr, directed=False, indices=src_mot, min_only=True)
del gr
print("dist_road done %.0fs" % (time.time() - t0), flush=True)

def descent(start, dist, want_mot):
    if not np.isfinite(dist[start]):
        return None
    cur = start; d0 = dtot = 0.0; gapsl = []; n = 1
    for _ in range(200000):
        cr, cc = cur // W, cur % W
        k0 = CLS[cr, cc]
        if (k0 == 1) if want_mot else (k0 >= 1):
            break
        best, bd = None, dist[cur]
        for dr, dc in SH:
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < H and 0 <= nc < W:
                nv = nr * W + nc
                if dist[nv] < bd - 1e-9:
                    bd, best = dist[nv], nv
        if best is None:
            break
        nr, nc = best // W, best % W
        ln = LN[(nr - cr, nc - cc)]
        dtot += ln
        if CLS[nr, nc] == 0:
            d0 += ln; gapsl.append(float(SL[nr, nc]))
        cur = best; n += 1
    return cur, d0, dtot, gapsl, n

def measure(lo, la):
    r = int((la - T.f) / T.e); c = int((lo - T.c) / T.a)
    if not (0 <= r < H and 0 <= c < W) or not np.isfinite(Z[r, c]):
        return None
    start = r * W + c
    da = descent(start, dist_any, False)
    if da is None:
        return None
    cur, d_air, _, gapsl, ncell = da
    dm = descent(start, dist_mot, True)
    d_air_mot = dm[2] if dm is not None else None
    d_ground = float(dist_road[cur]) if np.isfinite(dist_road[cur]) else 0.0
    er, ec = cur // W, cur % W
    elo, ela = T * (ec + 0.5, er + 0.5)
    lb = int(lab[r, c])
    pid = pid_of_lab[lb] if lb > 0 else None
    return dict(d_air_m=round(d_air, 1),
                d_air_mot_m=round(d_air_mot, 1) if d_air_mot is not None else None,
                d_ground_m=round(d_ground, 1),
                gap_slope_p50=round(float(np.median(gapsl)), 1) if gapsl else 0.0,
                n_cells=ncell, load_lon=round(float(elo), 5), load_lat=round(float(ela), 5),
                elev=round(float(Z[r, c]), 1), patch=pid,
                cls=int(CLS[r, c]), key="%d_%d" % (r, c))

EPS = json.load(open(OUT + "endpoints_in.json", encoding="utf-8"))
seen = {}
res = []
for i, (tag, lo, la) in enumerate(EPS):
    r = int((la - T.f) / T.e); c = int((lo - T.c) / T.a)
    key = "%d_%d" % (r, c)
    if key in seen:
        continue
    m = measure(lo, la)
    if m is None:
        m = dict(key=key, d_air_m=None)
    seen[key] = m
    res.append(m)
    if i % 1000 == 0:
        print("[%d/%d] unique=%d %.0fs" % (i, len(EPS), len(res), time.time() - t0), flush=True)
json.dump(res, open(OUT + "endpoints.json", "w"), ensure_ascii=False)
print("endpoints done unique=%d %.0fs" % (len(res), time.time() - t0), flush=True)

# ---- 158斑质心同尺子复测(校准对照 day12c) ----
pres = []
for pid, lo, la in PTS:
    m = measure(lo, la)
    if m is None:
        m = dict(d_air_m=None)
    m["id"] = pid
    pres.append(m)
json.dump(pres, open(OUT + "patches_global.json", "w"), ensure_ascii=False)
ok = [x for x in pres if x["d_air_m"] is not None]
a = np.array([x["d_air_m"] for x in ok])
print("PATCH CALIB global d_air p50=%.0f p90=%.0f p99=%.0f (day12c窗口 225/682?)" % (
    np.percentile(a, 50), np.percentile(a, 90), np.percentile(a, 99)), flush=True)
json.dump(dict(a=T.a, c=T.c, e=T.e, f=T.f, H=H, W=W),
          open(OUT + "meta.json", "w"))
print("done %d" % len(res), flush=True)