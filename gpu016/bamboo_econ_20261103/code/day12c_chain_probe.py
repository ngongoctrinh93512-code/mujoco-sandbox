# -*- coding: utf-8 -*-
import json, math, os, time
import numpy as np, rasterio
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.ndimage import label
Image.MAX_IMAGE_PIXELS = None
PTS = [('P001', 104.31583, 28.80372), ('P002', 104.08649, 28.71317), ('P003', 104.33981, 28.66061), ('P004', 104.07275, 28.70778), ('P005', 104.36811, 28.67867), ('P006', 104.06816, 28.72044), ('P007', 104.24441, 28.78674), ('P008', 103.98462, 28.73311), ('P009', 103.98489, 28.78081), ('P010', 104.37242, 28.67139), ('P011', 104.03178, 28.76518), ('P012', 104.06628, 28.73392), ('P013', 103.82589, 28.61911), ('P014', 104.04795, 28.82851), ('P015', 103.81538, 28.77569), ('P016', 104.07814, 28.72422), ('P017', 104.3541, 28.66654), ('P018', 104.23444, 28.72772), ('P019', 103.81834, 28.59162), ('P020', 104.01453, 28.73823), ('P021', 104.07948, 28.69134), ('P022', 104.06682, 28.69322), ('P023', 104.04337, 28.74362), ('P024', 104.32418, 28.67517), ('P025', 103.81861, 28.58543), ('P026', 104.06116, 28.74065), ('P027', 104.0687, 28.742), ('P028', 104.059, 28.76114), ('P029', 104.27918, 28.66439), ('P030', 104.26004, 28.78485), ('P031', 104.021, 28.63663), ('P032', 104.10482, 28.66034), ('P033', 104.05469, 28.74254), ('P034', 104.23741, 28.70831), ('P035', 104.24091, 28.72125), ('P036', 104.29508, 28.83417), ('P037', 104.01453, 28.72125), ('P038', 104.08514, 28.6943), ('P039', 104.07948, 28.73392), ('P040', 103.8081, 28.58327), ('P041', 104.07975, 28.71694), ('P042', 104.25358, 28.70293), ('P043', 104.23687, 28.71559), ('P044', 103.82804, 28.76706), ('P045', 103.81376, 28.62154), ('P046', 104.23363, 28.7199), ('P047', 104.24549, 28.74254), ('P048', 104.35841, 28.67112), ('P049', 104.07544, 28.69322), ('P050', 104.07733, 28.7668), ('P051', 104.02639, 28.65819), ('P052', 104.3355, 28.6908), ('P053', 104.05927, 28.7358), ('P054', 104.04202, 28.79024), ('P055', 103.97842, 28.75925), ('P056', 103.80945, 28.81207), ('P057', 103.81322, 28.80075), ('P058', 104.23875, 28.75467), ('P059', 104.35545, 28.69646), ('P060', 104.31664, 28.69915), ('P061', 104.36191, 28.67301), ('P062', 104.28672, 28.73715), ('P063', 104.07598, 28.74065), ('P064', 104.29157, 28.67571), ('P065', 104.0493, 28.72341), ('P066', 104.03097, 28.742), ('P067', 104.02747, 28.80318), ('P068', 104.03636, 28.66331), ('P069', 103.83748, 28.77461), ('P070', 104.33954, 28.70751), ('P071', 104.25816, 28.70751), ('P072', 104.00941, 28.75278), ('P073', 103.96468, 28.70481), ('P074', 104.04337, 28.80399), ('P075', 104.38617, 28.68487), ('P076', 103.95498, 28.70131), ('P077', 104.25331, 28.77731), ('P078', 103.80568, 28.62181), ('P079', 104.07328, 28.69727), ('P080', 104.17731, 28.66304), ('P081', 104.05792, 28.77973), ('P082', 103.82697, 28.82339), ('P083', 104.22393, 28.75494), ('P084', 104.33335, 28.70454), ('P085', 103.98166, 28.75036), ('P086', 103.98246, 28.75548), ('P087', 104.34925, 28.67651), ('P088', 104.3196, 28.66142), ('P089', 104.05065, 28.76733), ('P090', 104.0555, 28.77245), ('P091', 104.15279, 28.76518), ('P092', 103.84799, 28.75844), ('P093', 104.30721, 28.68056), ('P094', 104.32634, 28.70185), ('P095', 104.06116, 28.7544), ('P096', 104.02801, 28.79725), ('P097', 103.92237, 28.73931), ('P098', 104.35113, 28.69754), ('P099', 104.30936, 28.69673), ('P100', 103.81538, 28.65711), ('P101', 104.29723, 28.67651), ('P102', 103.99648, 28.74389), ('P103', 104.06574, 28.64552), ('P104', 104.34682, 28.68029), ('P105', 103.88652, 28.80021), ('P106', 104.06816, 28.7544), ('P107', 104.05711, 28.72475), ('P108', 104.11344, 28.71694), ('P109', 103.96818, 28.65792), ('P110', 104.31933, 28.67948), ('P111', 104.09835, 28.72125), ('P112', 104.02397, 28.7738), ('P113', 103.98893, 28.75063), ('P114', 104.0431, 28.64498), ('P115', 103.9989, 28.68217), ('P116', 104.07921, 28.75871), ('P117', 104.03259, 28.80102), ('P118', 104.04984, 28.78431), ('P119', 104.06116, 28.72017), ('P120', 103.94662, 28.72395), ('P121', 104.06897, 28.78647), ('P122', 104.04876, 28.7994), ('P123', 104.1191, 28.7164), ('P124', 104.0458, 28.72718), ('P125', 104.06358, 28.78431), ('P126', 104.01507, 28.76006), ('P127', 103.94608, 28.65873), ('P128', 104.31125, 28.68514), ('P129', 104.02936, 28.80964), ('P130', 103.99244, 28.73095), ('P131', 104.04714, 28.73661), ('P132', 103.99001, 28.66924), ('P133', 104.06197, 28.78997), ('P134', 103.8108, 28.7288), ('P135', 103.98004, 28.67059), ('P136', 104.0431, 28.67166), ('P137', 104.24307, 28.7668), ('P138', 104.05172, 28.71856), ('P139', 103.98139, 28.71263), ('P140', 103.97195, 28.66762), ('P141', 104.05307, 28.78997), ('P142', 104.10374, 28.72556), ('P143', 103.96225, 28.77811), ('P144', 104.00537, 28.70805), ('P145', 104.0873, 28.76302), ('P146', 103.9989, 28.75763), ('P147', 104.2366, 28.77003), ('P148', 103.9733, 28.67193), ('P149', 104.04768, 28.71667), ('P150', 104.0714, 28.80183), ('P151', 104.05685, 28.76518), ('P152', 104.01426, 28.70885), ('P153', 104.0625, 28.7959), ('P154', 104.0555, 28.80452), ('P155', 103.85688, 28.82689), ('P156', 103.95848, 28.7738), ('P157', 104.00214, 28.84684), ('P158', 104.06304, 28.80129)]
ROI = "/data/bamboo_econ_20261103/roi/"
MASKS = "/data/bamboo_econ_20261103/out/sc_roads_dinov3/masks_clean/"
OUT = "/data/bamboo_econ_20261103/out/day12c_chain/"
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

G1 = set(); G2 = set()
MOTOR = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
         "residential", "service", "living_street", "road", "motorway_link",
         "trunk_link", "primary_link", "secondary_link", "tertiary_link"}
SKIP = {"construction", "proposed", "footway", "path", "steps", "pedestrian",
        "cycleway", "busway", "escape", "services"}
roads = json.load(open(ROI + "pingshan_roads.geojson", encoding="utf-8"))["features"]
nhw = {}
for f in roads:
    hw = (f.get("properties") or {}).get("highway", "")
    nhw[hw] = nhw.get(hw, 0) + 1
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
print("osm highway types", nhw, flush=True)
print("G1", len(G1), "G2_osm", len(G2), flush=True)

ZOOM, MSIZE = 17, 512
WORLD = 40075016.686
TS = WORLD / 2 ** ZOOM
HALF = WORLD / 2
lon0, lat0 = T.c, T.f
lon1 = T.c + T.a * W
lat1 = T.f + T.e * H
def ytile(lat):
    return int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * 2 ** ZOOM)
x0 = int((lon0 + 180) / 360 * 2 ** ZOOM) - 1
x1 = int((lon1 + 180) / 360 * 2 ** ZOOM) + 2
y0 = ytile(lat0) - 1
y1 = ytile(lat1) + 2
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

# 方向1: 通行性过滤 (不重训) — 孤立土路(未连到可通车网) + 陡坡土路(>30°, 溜竹槽/人走毛路) 降为不可达
SLOPE_CAP = 30.0
road = CLS >= 1
lab, ncomp = label(road, structure=np.ones((3, 3)))
has1 = np.zeros(ncomp + 1, dtype=bool)
has1[lab[CLS == 1]] = True
iso = (CLS == 2) & ~has1[lab]
steep = (CLS == 2) & (SL > SLOPE_CAP) & ~iso
n_iso, n_steep = int(iso.sum()), int(steep.sum())
CLS[iso | steep] = 0
print("FILTER 孤立土路=%d 陡坡土路(>%.0f°)=%d 连通分量=%d -> class counts %s" % (
    n_iso, n_steep, SLOPE_CAP, ncomp, np.bincount(CLS.ravel(), minlength=3)), flush=True)

SH = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
LN = {(dr, dc): math.hypot(dr * CELL_NS, dc * CELL_EW) for dr, dc in SH}

def chain(pid, lo, la, R):
    r = int((la - T.f) / T.e); c = int((lo - T.c) / T.a)
    r0, r1 = max(0, r - R), min(H, r + R + 1)
    c0, c1 = max(0, c - R), min(W, c + R + 1)
    h, w = r1 - r0, c1 - c0
    cl = CLS[r0:r1, c0:c1]
    sl = SL[r0:r1, c0:c1]
    zz = Z[r0:r1, c0:c1]
    src_any = np.nonzero(cl.ravel() >= 1)[0]
    src_mot = np.nonzero(cl.ravel() == 1)[0]
    if len(src_any) == 0:
        return None
    node = np.arange(h * w, dtype=np.int32).reshape(h, w)
    clr = cl.ravel()
    us, vs, ws = [], [], []
    ur, vr, wr = [], [], []
    for dr, dc in SH:
        rl, rh = max(0, -dr), h - max(0, dr)
        cl_, ch = max(0, -dc), w - max(0, dc)
        u = node[rl:rh, cl_:ch].ravel()
        v = node[rl + dr:rh + dr, cl_ + dc:ch + dc].ravel()
        cv = cl[rl + dr:rh + dr, cl_ + dc:ch + dc].ravel()
        sv = sl[rl + dr:rh + dr, cl_ + dc:ch + dc].ravel()
        zu = zz[rl:rh, cl_:ch].ravel()
        zv = zz[rl + dr:rh + dr, cl_ + dc:ch + dc].ravel()
        ok = np.isfinite(zu) & np.isfinite(zv)
        wc = np.where(cv == 1, 1.0, np.where(cv == 2, 1.6, 12.0 * (1 + np.maximum(0, sv - 15) / 10.0)))
        us.append(u[ok]); vs.append(v[ok]); ws.append((LN[(dr, dc)] * wc)[ok])
        both = ok & (clr[u] >= 1) & (cv >= 1)
        ur.append(u[both]); vr.append(v[both]); wr.append(np.full(both.sum(), LN[(dr, dc)]))
    g = coo_matrix((np.concatenate(ws), (np.concatenate(us), np.concatenate(vs))),
                   shape=(h * w, h * w)).tocsr()
    start = (r - r0) * w + (c - c0)
    dist_any = dijkstra(g, directed=False, indices=src_any, min_only=True)
    dist_mot = dijkstra(g, directed=False, indices=src_mot, min_only=True) if len(src_mot) else None

    def descent(dist, any_road):
        if dist is None or not np.isfinite(dist[start]):
            return None
        cur = start; d0 = dtot = 0.0; gapsl = []; n = 1
        for _ in range(20000):
            cr, cc = cur // w, cur % w
            k0 = cl[cr, cc]
            if (k0 >= 1) if any_road else (k0 == 1):
                break
            best, bd = None, dist[cur]
            for dr, dc in SH:
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < h and 0 <= nc < w:
                    nv = nr * w + nc
                    if dist[nv] < bd - 1e-9:
                        bd, best = dist[nv], nv
            if best is None:
                break
            nr, nc = best // w, best % w
            ln = LN[(nr - cr, nc - cc)]
            k = cl[nr, nc]
            dtot += ln
            if k == 0:
                d0 += ln; gapsl.append(float(sl[nr, nc]))
            cur = best; n += 1
        return cur, d0, dtot, gapsl, n

    da = descent(dist_any, True)
    dm = descent(dist_mot, False)
    if da is None:
        return None
    cur_any, d_air_any, _, gapsl, ncell = da
    d_air_mot = dm[2] if dm is not None else None
    gr = coo_matrix((np.concatenate(wr), (np.concatenate(ur), np.concatenate(vr))),
                    shape=(h * w, h * w)).tocsr()
    dist_road = dijkstra(gr, directed=False, indices=src_mot, min_only=True) if len(src_mot) else None
    d_ground_any = float(dist_road[cur_any]) if (dist_road is not None and np.isfinite(dist_road[cur_any])) else 0.0
    er, ec = cur_any // w, cur_any % w
    elo, ela = T * (c0 + ec + 0.5, r0 + er + 0.5)
    return dict(id=pid, d_air_m=round(d_air_any, 1), d_air_mot_m=round(d_air_mot, 1) if d_air_mot is not None else None,
                d_ground_m=round(d_ground_any, 1),
                gap_slope_p50=round(float(np.median(gapsl)), 1) if gapsl else 0.0,
                n_cells=ncell, load_lon=round(float(elo), 5), load_lat=round(float(ela), 5),
                window_R=R)

res = []
for i, (pid, lo, la) in enumerate(PTS):
    out = chain(pid, lo, la, 220)
    if out is None:
        out = chain(pid, lo, la, 440)
    if out is None:
        out = dict(id=pid, d_air_m=None, d_air_mot_m=None, d_ground_m=None,
                   gap_slope_p50=None, n_cells=0, load_lon=None, load_lat=None, window_R=440)
    res.append(out)
    if i % 20 == 0:
        print("[%d/%d] %s air=%s mot=%s ground=%s  %.0fs" % (i, len(PTS), pid, out["d_air_m"], out["d_air_mot_m"], out["d_ground_m"], time.time() - t0), flush=True)
ok = [x for x in res if x["d_air_m"] is not None]
a = np.array([x["d_air_m"] for x in ok]); gg = np.array([x["d_ground_m"] for x in ok])
am = np.array([x["d_air_mot_m"] for x in ok if x["d_air_mot_m"] is not None])
print("CALIB any-road d_air p50=%.0f p90=%.0f p99=%.0f max=%.0f (台账 252/682/2162)" % (
    np.percentile(a, 50), np.percentile(a, 90), np.percentile(a, 99), a.max()), flush=True)
print("CALIB motorable d_air p50=%.0f p90=%.0f p99=%.0f max=%.0f" % (
    np.percentile(am, 50), np.percentile(am, 90), np.percentile(am, 99), am.max()), flush=True)
print("d_ground(road head→装车点) p50=%.0f p90=%.0f max=%.0f" % (np.percentile(gg, 50), np.percentile(gg, 90), gg.max()), flush=True)
print("d_air<=800m %d/%d; 无解 %d" % ((a <= 800).sum(), len(ok), len(res) - len(ok)), flush=True)
json.dump(res, open(OUT + "chain_segments.json", "w"), ensure_ascii=False)
print("done %d" % len(res), flush=True)
