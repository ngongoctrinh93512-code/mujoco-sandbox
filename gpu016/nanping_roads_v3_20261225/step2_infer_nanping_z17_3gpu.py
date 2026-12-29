#!/usr/bin/env python3
"""
Full-Nanping 2025 (26,280 km^2) Seamless 3-GPU Universal v3 Road Type + Width Inference!
- Reads /data/jl1_nanping_z16_20260929/mosaics/nanping_2025_87ef_z16.tif (106,240 x 108,800, 2.389 m/px EPSG:3857)
- Zero-seam geometry: 192x192 z16 core + 32px halo = 256x256 z16 -> GPU 2x bilinear -> exact 512x512 z17 (~1.06 m/px)!
- Filters strictly to cores intersecting 1km-buffered Nanping boundary (10 counties) + valid imagery.
- Computes hysteresis road mask + unbiased medial-axis width (decimeters uint8) inside 512x512 padded window,
  crops inner 384x384 z17 core, streams zlib-compressed cores into shard binary archive + per-core stats JSONL.
"""
import argparse, json, math, os, sys, time, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy import ndimage
from shapely.geometry import shape, box
from shapely.ops import unary_union
from shapely.prepared import prep
from skimage.morphology import skeletonize
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, "/data/city_head3_20261005/model/code")
sys.path.insert(0, "/data/forest_benchmark_20260924/scripts")
sys.path.insert(0, "/data/sam3_lora/work")
sys.path.insert(0, "/data/sam3_lora/dinov3")

import dinov3_linear as dino
from inference_runtime import load_backbone
from candidates import CandidateHead

NP_Z16   = Path("/data/jl1_nanping_z16_20260929/mosaics/nanping_2025_87ef_z16.tif")
NP_GJ    = Path("/data/nanping_tea_v2_20261206/admin/nanping_counties.geojson")
MODEL_PT = Path("/data/quanzhou_roads_v3_20261225/model/best.pt")
OUT_ROOT = Path("/data/nanping_roads_v3_20261225")
SHARD_DIR = OUT_ROOT / "shards"

CORE_Z16 = 192
HALO_Z16 = 32
WIN_Z16  = CORE_Z16 + 2 * HALO_Z16  # 256
CORE_Z17 = CORE_Z16 * 2             # 384
HALO_Z17 = HALO_Z16 * 2             # 64
WIN_Z17  = WIN_Z16 * 2              # 512 exact!

ORIGIN = 20037508.342789244


def norm_kind(k):
    return "rgb_detail" if "rgb_detail" in k else ("progressive" if "progressive" in k else "dense")


def merc_to_lonlat(x, y):
    lon = x / ORIGIN * 180.0
    lat = math.degrees(2.0 * math.atan(math.exp(y / ORIGIN * math.pi)) - math.pi / 2.0)
    return lon, lat


def lonlat_to_merc(lon, lat):
    x = lon / 180.0 * ORIGIN
    y = math.log(math.tan((90.0 + lat) * math.pi / 360.0)) / math.pi * ORIGIN
    return x, y


def build_nanping_cores():
    with rasterio.open(NP_Z16) as src:
        W16, H16 = src.width, src.height
        tr16 = src.transform

    gj = json.loads(NP_GJ.read_text())
    # Reproject county polygons from WGS84 to EPSG:3857 directly
    def reproj_ring(ring):
        return [lonlat_to_merc(p[0], p[1]) for p in ring]

    def reproj_geom(g):
        t = g["type"]
        if t == "Polygon":
            return {"type": "Polygon", "coordinates": [reproj_ring(r) for r in g["coordinates"]]}
        if t == "MultiPolygon":
            return {"type": "MultiPolygon", "coordinates": [[reproj_ring(r) for r in poly] for poly in g["coordinates"]]}
        return g

    polys_3857 = [shape(reproj_geom(ft["geometry"])) for ft in gj["features"]]
    np_union = unary_union(polys_3857).buffer(1200.0)  # 1.2 km buffer for clean edges
    np_prep = prep(np_union)

    cores = []
    px_sz16 = abs(tr16.a)
    for cy16 in range(0, H16, CORE_Z16):
        ch16 = min(CORE_Z16, H16 - cy16)
        y_top = tr16.f - cy16 * px_sz16
        y_bot = tr16.f - (cy16 + ch16) * px_sz16
        for cx16 in range(0, W16, CORE_Z16):
            cw16 = min(CORE_Z16, W16 - cx16)
            x_left = tr16.c + cx16 * px_sz16
            x_right = tr16.c + (cx16 + cw16) * px_sz16
            if np_prep.intersects(box(x_left, y_bot, x_right, y_top)):
                cores.append((cx16, cy16, cw16, ch16))
    return cores, W16, H16, tr16


class NanpingZ16CoreDataset(Dataset):
    def __init__(self, cores):
        self.cores = cores
        self._src = None

    def _get_src(self):
        if self._src is None:
            self._src = rasterio.open(NP_Z16)
        return self._src

    def __len__(self):
        return len(self.cores)

    def __getitem__(self, i):
        cx16, cy16, cw16, ch16 = self.cores[i]
        src = self._get_src()
        win = Window(cx16 - HALO_Z16, cy16 - HALO_Z16, WIN_Z16, WIN_Z16)
        arr = src.read([1, 2, 3], window=win, boundless=True, fill_value=0)  # (3, 256, 256) uint8
        # Valid core mask at z16 (fixed CORE_Z16 x CORE_Z16 for safe DataLoader collation)
        core_rgb = arr[:, HALO_Z16:HALO_Z16 + ch16, HALO_Z16:HALO_Z16 + cw16]
        valid16 = np.zeros((CORE_Z16, CORE_Z16), dtype=np.uint8)
        valid16[:ch16, :cw16] = (core_rgb.sum(axis=0) > 0).astype(np.uint8)
        tens = torch.from_numpy(arr.astype(np.float32) / 255.0)
        return tens, valid16, cx16, cy16, cw16, ch16


def postprocess_core(any_u8, hrd_u8, valid16_full, cx16, cy16, cw16, ch16, tr16):
    cx = cx16 * 2
    cy = cy16 * 2
    cw = cw16 * 2
    ch = ch16 * 2
    valid_core = np.repeat(np.repeat(valid16_full[:ch16, :cw16], 2, axis=0), 2, axis=1)

    px_sz16 = abs(tr16.a)
    px_sz17 = px_sz16 * 0.5
    xm = tr16.c + (cx16 + cw16 * 0.5) * px_sz16
    ym = tr16.f - (cy16 + ch16 * 0.5) * px_sz16
    lon_c, lat_c = merc_to_lonlat(xm, ym)
    m_per_px = px_sz17 * math.cos(math.radians(lat_c))

    valid_sum = int(valid_core.sum())
    hi = any_u8 >= 115  # 0.45 * 255
    if valid_sum == 0 or not hi.any():
        t_core = np.where(valid_core > 0, 0, 255).astype(np.uint8)
        w_core = np.zeros((ch, cw), dtype=np.uint8)
        stats = {
            "cx": cx, "cy": cy, "cw": cw, "ch": ch,
            "lat": round(lat_c, 5), "lon": round(lon_c, 5), "mpp": round(m_per_px, 4),
            "valid_px": valid_sum, "unp_px": 0, "hrd_px": 0,
            "unp_km": 0.0, "hrd_km": 0.0,
            "unp_w_hist": [0] * 26, "hrd_w_hist": [0] * 26,
        }
        return t_core, w_core, stats

    lo = any_u8 >= 64  # 0.25 * 255
    lab_lo, n_lo = ndimage.label(lo, structure=np.ones((3, 3)))
    hit = np.unique(lab_lo[hi])
    hit = hit[hit > 0]
    lut = np.zeros(n_lo + 1, dtype=bool)
    lut[hit] = True
    road_any = lut[lab_lo]
    road_any = ndimage.binary_closing(road_any, structure=np.ones((3, 3)), iterations=1)
    lab, n = ndimage.label(road_any, structure=np.ones((3, 3)))
    if n > 0:
        sz = np.bincount(lab.ravel())
        keep = sz >= 40
        keep[0] = False
        road_any = keep[lab]

    if not road_any.any():
        t_core = np.where(valid_core > 0, 0, 255).astype(np.uint8)
        w_core = np.zeros((ch, cw), dtype=np.uint8)
        stats = {
            "cx": cx, "cy": cy, "cw": cw, "ch": ch,
            "lat": round(lat_c, 5), "lon": round(lon_c, 5), "mpp": round(m_per_px, 4),
            "valid_px": valid_sum, "unp_px": 0, "hrd_px": 0,
            "unp_km": 0.0, "hrd_km": 0.0,
            "unp_w_hist": [0] * 26, "hrd_w_hist": [0] * 26,
        }
        return t_core, w_core, stats

    road_hard = road_any & (hrd_u8 >= np.maximum(64, (any_u8.astype(np.int32) * 48) // 100))
    if road_hard.any():
        lh, nh = ndimage.label(road_hard, structure=np.ones((3, 3)))
        sz_h = np.bincount(lh.ravel())
        kh = sz_h >= 20
        kh[0] = False
        road_hard = kh[lh]

    m_pad = np.zeros((WIN_Z17, WIN_Z17), dtype=np.uint8)
    m_pad[road_any] = 1
    m_pad[road_hard] = 2

    r_in = ndimage.distance_transform_edt(road_any).astype(np.float32)
    skel_pad = skeletonize(road_any)
    if skel_pad.any():
        w_skel_pad = np.clip((2.0 * r_in - 0.75) * m_per_px, 1.0, 25.0).astype(np.float32)
        _, (iy, ix) = ndimage.distance_transform_edt(~skel_pad, return_indices=True)
        w_map_pad = np.where(road_any, w_skel_pad[iy, ix], 0.0)
    else:
        w_map_pad = np.zeros((WIN_Z17, WIN_Z17), dtype=np.float32)

    t_core = m_pad[HALO_Z17:HALO_Z17 + ch, HALO_Z17:HALO_Z17 + cw].copy()
    w_core_f = w_map_pad[HALO_Z17:HALO_Z17 + ch, HALO_Z17:HALO_Z17 + cw]
    sk_core = skel_pad[HALO_Z17:HALO_Z17 + ch, HALO_Z17:HALO_Z17 + cw] & (valid_core > 0)

    t_core[valid_core == 0] = 255
    w_core = np.where((valid_core > 0) & (t_core > 0), np.clip(np.rint(w_core_f * 10.0), 10, 250), 0).astype(np.uint8)

    seg_km = 1.12 * m_per_px / 1000.0
    sk_u = sk_core & (t_core == 1)
    sk_h = sk_core & (t_core == 2)
    u_hist = np.bincount(np.clip(np.rint(w_core_f[sk_u]).astype(np.int32), 0, 25), minlength=26).tolist() if sk_u.any() else [0] * 26
    h_hist = np.bincount(np.clip(np.rint(w_core_f[sk_h]).astype(np.int32), 0, 25), minlength=26).tolist() if sk_h.any() else [0] * 26

    stats = {
        "cx": cx, "cy": cy, "cw": cw, "ch": ch,
        "lat": round(lat_c, 5), "lon": round(lon_c, 5), "mpp": round(m_per_px, 4),
        "valid_px": valid_sum,
        "unp_px": int((t_core == 1).sum()),
        "hrd_px": int((t_core == 2).sum()),
        "unp_km": round(float(sk_u.sum()) * seg_km, 5),
        "hrd_km": round(float(sk_h.sum()) * seg_km, 5),
        "unp_w_hist": u_hist,
        "hrd_w_hist": h_hist,
    }
    return t_core, w_core, stats


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--num-shards", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=12)
    args = ap.parse_args()

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    all_cores, W16, H16, tr16 = build_nanping_cores()
    my_cores = [c for i, c in enumerate(all_cores) if i % args.num_shards == args.shard]
    print(f"[NP-z17 shard {args.shard}/{args.num_shards}] Active cores={len(my_cores)} / {len(all_cores)} total (z16={W16}x{H16} -> z17={W16*2}x{H16*2})", flush=True)

    device = "cuda"
    backbone = load_backbone(device, backend="torch", precision="bf16")
    ck = torch.load(MODEL_PT, map_location="cpu", weights_only=True)
    head = CandidateHead(norm_kind(ck["kind"]), len(ck["class_names"])).to(device).eval()
    head.load_state_dict(ck["model"], strict=True)
    mean = torch.tensor(dino.MEAN, device=device).view(1, 3, 1, 1)
    std  = torch.tensor(dino.STD, device=device).view(1, 3, 1, 1)

    ds = NanpingZ16CoreDataset(my_cores)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, prefetch_factor=2)

    bin_path = SHARD_DIR / f"shard_{args.shard}.bin"
    idx_path = SHARD_DIR / f"shard_{args.shard}.jsonl"
    done_blocks = 0
    unp_km_tot = 0.0
    hrd_km_tot = 0.0

    pool = ThreadPoolExecutor(max_workers=6)
    pending_futs = []

    def flush_futs(bf, jf, max_keep=0):
        nonlocal done_blocks, unp_km_tot, hrd_km_tot
        while len(pending_futs) > max_keep:
            fut = pending_futs.pop(0)
            t_core, w_core, st = fut.result()
            t_comp = zlib.compress(t_core.tobytes(), level=1)
            w_comp = zlib.compress(w_core.tobytes(), level=1)
            t_off = bf.tell(); bf.write(t_comp)
            w_off = bf.tell(); bf.write(w_comp)
            st["t_off"] = t_off; st["t_len"] = len(t_comp)
            st["w_off"] = w_off; st["w_len"] = len(w_comp)
            jf.write(json.dumps(st) + "\n")
            done_blocks += 1
            unp_km_tot += st["unp_km"]
            hrd_km_tot += st["hrd_km"]

    with open(bin_path, "wb") as bf, open(idx_path, "w") as jf:
        for bi, (pix256, valid16_b, cx16s, cy16s, cw16s, ch16s) in enumerate(dl):
            pix256 = pix256.to(device, non_blocking=True)
            # GPU 2x bilinear upsample 256x256 (z16) -> 512x512 (z17 ~1.06 m/px)
            pixels = F.interpolate(pix256, scale_factor=2.0, mode="bilinear", align_corners=False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                feats = torch.cat(backbone.get_intermediate_layers((pixels - mean) / std, n=(5, 11, 17, 23), reshape=True, norm=True), 1).float()
                probs = torch.softmax(head(feats, pixels).float(), dim=1)
            any_u8_b = (probs[:, 1] + probs[:, 2]).mul(255.0).clamp(0, 255).to(torch.uint8).cpu().numpy()
            hrd_u8_b = probs[:, 2].mul(255.0).clamp(0, 255).to(torch.uint8).cpu().numpy()
            v16_np = valid16_b.numpy()
            for j in range(len(cx16s)):
                pending_futs.append(pool.submit(
                    postprocess_core, any_u8_b[j], hrd_u8_b[j], v16_np[j],
                    int(cx16s[j]), int(cy16s[j]), int(cw16s[j]), int(ch16s[j]), tr16
                ))
            flush_futs(bf, jf, max_keep=24)
            if bi % 250 == 0 or bi == len(dl) - 1:
                el = time.time() - t_start
                rate = done_blocks / max(el, 1e-3)
                eta = (len(my_cores) - done_blocks) / max(rate, 1e-3) / 60.0
                print(
                    f"[NP shard {args.shard}] {done_blocks}/{len(my_cores)} ({done_blocks/len(my_cores)*100:.1f}%) "
                    f"| {rate:.1f} cores/s | ETA={eta:.1f}m | unp={unp_km_tot:.0f}km hrd={hrd_km_tot:.0f}km",
                    flush=True,
                )
        flush_futs(bf, jf, max_keep=0)
    pool.shutdown(wait=True)
    print(f"[NP shard {args.shard}] DONE in {(time.time()-t_start)/60.0:.2f}m | unp={unp_km_tot:.1f}km | hrd={hrd_km_tot:.1f}km", flush=True)


if __name__ == "__main__":
    main()
