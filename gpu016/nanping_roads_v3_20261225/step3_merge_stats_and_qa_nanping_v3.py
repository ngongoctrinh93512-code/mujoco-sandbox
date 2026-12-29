#!/usr/bin/env python3
"""
Step 3 (Full-Nanping 2025): Merge 3-GPU Z17 Shards into BigTIFF GeoTIFFs, Compute 10-County
Road Type & Calibrated Width Statistics, and Render Visual QA Comparisons:
  1) nanping_2025_roads_type_z17_v3.tif      (EPSG:3857, 212,480 x 217,600, uint8)
  2) nanping_2025_roads_width_dm_z17_v3.tif  (EPSG:3857, 212,480 x 217,600, uint8, decimeters)
  3) nanping_v3_city_county_summary.json & nanping_v3_county_table.csv
  4) qa_visuals/nanping_v3_full_city_overview.jpg
  5) qa_visuals/nanping_old_vs_v3_4scenes.jpg
  6) qa_visuals/nanping_dongyou_uav_v3_proof.jpg
"""
import csv, json, math, sys, time, zlib
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.windows import Window
from scipy import ndimage
from skimage.morphology import skeletonize
from shapely.geometry import shape, Point
from shapely.strtree import STRtree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, "/data/city_head3_20261005/model/code")
sys.path.insert(0, "/data/forest_benchmark_20260924/scripts")
sys.path.insert(0, "/data/sam3_lora/work")
sys.path.insert(0, "/data/sam3_lora/dinov3")

import dinov3_linear as dino
from inference_runtime import load_backbone
from candidates import CandidateHead

NP_Z16   = Path("/data/jl1_nanping_z16_20260929/mosaics/nanping_2025_87ef_z16.tif")
OLD_TIF  = Path("/data/city_head3_20261005/predictions/nanping_2025_87ef/roads_labels.tif")
NP_GJ    = Path("/data/nanping_tea_v2_20261206/admin/nanping_counties.geojson")
UAV_TIF  = Path("/data/dongyou_dec2026_uav/ortho_1m/dongyou_dec2026_full_1m_ortho.tif")
MODEL_PT = Path("/data/quanzhou_roads_v3_20261225/model/best.pt")
OUT_ROOT = Path("/data/nanping_roads_v3_20261225")
SHARD_DIR = OUT_ROOT / "shards"
QA_DIR   = OUT_ROOT / "qa_visuals"
QA_DIR.mkdir(parents=True, exist_ok=True)


def norm_kind(k):
    return "rgb_detail" if "rgb_detail" in k else ("progressive" if "progressive" in k else "dense")


def hist_stats(hist):
    h = np.asarray(hist, dtype=np.int64)
    tot = int(h.sum())
    if tot == 0:
        return {"n": 0}
    vals = np.arange(len(h), dtype=np.float64)
    mean = float((vals * h).sum() / tot)
    cdf = np.cumsum(h) / tot
    def q(p):
        idx = int(np.searchsorted(cdf, p))
        return round(float(min(idx, len(h) - 1)), 2)
    return {
        "n": tot, "mean": round(mean, 2),
        "p10": q(0.10), "p25": q(0.25), "median": q(0.50), "p75": q(0.75), "p90": q(0.90),
        "lt_3m_pct": round(float(h[:3].sum() / tot * 100.0), 1),
        "3_to_5m_pct": round(float(h[3:5].sum() / tot * 100.0), 1),
        "5_to_8m_pct": round(float(h[5:8].sum() / tot * 100.0), 1),
        "ge_8m_pct": round(float(h[8:].sum() / tot * 100.0), 1),
    }


def merge_shards_and_build_overview():
    t0 = time.time()
    with rasterio.open(NP_Z16) as src:
        W17, H17 = src.width * 2, src.height * 2
        tr17 = src.transform * Affine.scale(0.5, 0.5)
        crs = src.crs

    type_tif = OUT_ROOT / "nanping_2025_roads_type_z17_v3.tif"
    wid_tif  = OUT_ROOT / "nanping_2025_roads_width_dm_z17_v3.tif"

    profile = {
        "driver": "GTiff", "count": 1, "dtype": "uint8",
        "width": W17, "height": H17,
        "crs": crs, "transform": tr17,
        "tiled": True, "blockxsize": 512, "blockysize": 512,
        "compress": "deflate", "BIGTIFF": "YES", "SPARSE_OK": "TRUE",
    }
    p_type = dict(profile, nodata=255)
    p_wid  = dict(profile, nodata=0)

    DS = 48  # 4427 x 4534 overview
    ov_h = (H17 + DS - 1) // DS
    ov_w = (W17 + DS - 1) // DS
    ov_valid = np.zeros((ov_h, ov_w), dtype=np.uint8)
    ov_tier  = np.zeros((ov_h, ov_w), dtype=np.uint8)

    all_records = []
    shard_idxs = sorted(SHARD_DIR.glob("shard_*.jsonl"))
    print(f"[Step3-NP] Merging {len(shard_idxs)} shards into full-Nanping BigTIFFs ({W17}x{H17})...", flush=True)

    with rasterio.open(type_tif, "w", **p_type) as dst_t, rasterio.open(wid_tif, "w", **p_wid) as dst_w:
        written = 0
        for jp in shard_idxs:
            bp = jp.with_suffix(".bin")
            with open(bp, "rb") as bf, open(jp, "r") as jf:
                for line in jf:
                    st = json.loads(line)
                    cx, cy, cw, ch = st["cx"], st["cy"], st["cw"], st["ch"]
                    bf.seek(st["t_off"])
                    t_arr = np.frombuffer(zlib.decompress(bf.read(st["t_len"])), dtype=np.uint8).reshape(ch, cw)
                    bf.seek(st["w_off"])
                    w_arr = np.frombuffer(zlib.decompress(bf.read(st["w_len"])), dtype=np.uint8).reshape(ch, cw)

                    win = Window(cx, cy, cw, ch)
                    dst_t.write(t_arr, 1, window=win)
                    dst_w.write(w_arr, 1, window=win)

                    oy0, oy1 = cy // DS, (cy + ch) // DS
                    ox0, ox1 = cx // DS, (cx + cw) // DS
                    hh, ww = (oy1 - oy0) * DS, (ox1 - ox0) * DS
                    if hh > 0 and ww > 0:
                        tc = t_arr[:hh, :ww]
                        wc = w_arr[:hh, :ww]
                        tier = np.zeros_like(tc)
                        tier[(tc == 1) & (wc < 35)] = 1
                        tier[(tc == 1) & (wc >= 35)] = 2
                        tier[tc == 2] = 3
                        val_b = (tc != 255).reshape(oy1 - oy0, DS, ox1 - ox0, DS).any(axis=(1, 3)).astype(np.uint8)
                        tie_b = tier.reshape(oy1 - oy0, DS, ox1 - ox0, DS).max(axis=(1, 3))
                        ov_valid[oy0:oy1, ox0:ox1] = np.maximum(ov_valid[oy0:oy1, ox0:ox1], val_b)
                        ov_tier[oy0:oy1, ox0:ox1]  = np.maximum(ov_tier[oy0:oy1, ox0:ox1], tie_b)

                    st.pop("t_off", None); st.pop("t_len", None); st.pop("w_off", None); st.pop("w_len", None)
                    all_records.append(st)
                    written += 1
                    if written % 20000 == 0:
                        print(f"  Merged {written} cores ({time.time()-t0:.1f}s)", flush=True)

    print(f"[Step3-NP] Merged {written} cores in {time.time()-t0:.1f}s -> {type_tif.name} ({type_tif.stat().st_size/1e6:.1f}MB), {wid_tif.name} ({wid_tif.stat().st_size/1e6:.1f}MB)", flush=True)
    return all_records, ov_valid, ov_tier, W17, H17, tr17


def compute_city_county_stats(records, W17, H17):
    gj = json.loads(NP_GJ.read_text())
    polys, names = [], []
    for ft in gj["features"]:
        polys.append(shape(ft["geometry"]))
        names.append(str(ft["properties"].get("name", "其他")))
    tree = STRtree(polys)

    county_agg = defaultdict(lambda: {
        "n_cores": 0, "valid_area_km2": 0.0,
        "unp_km": 0.0, "hrd_km": 0.0,
        "unp_px": 0, "hrd_px": 0, "valid_px": 0,
        "unp_w_hist": np.zeros(26, dtype=np.int64),
        "hrd_w_hist": np.zeros(26, dtype=np.int64),
    })

    for r in records:
        pt = Point(r["lon"], r["lat"])
        hits = tree.query(pt)
        cname = "市域外缘缓冲"
        for idx in hits:
            if polys[idx].contains(pt):
                cname = names[idx]
                break
        r["county"] = cname
        a = county_agg[cname]
        a["n_cores"] += 1
        a["valid_px"] += r["valid_px"]
        a["valid_area_km2"] += r["valid_px"] * (r["mpp"] ** 2) / 1e6
        a["unp_px"] += r["unp_px"]
        a["hrd_px"] += r["hrd_px"]
        a["unp_km"] += r["unp_km"]
        a["hrd_km"] += r["hrd_km"]
        a["unp_w_hist"] += np.asarray(r["unp_w_hist"], dtype=np.int64)
        a["hrd_w_hist"] += np.asarray(r["hrd_w_hist"], dtype=np.int64)

    tot_unp_km = sum(v["unp_km"] for k, v in county_agg.items() if k != "市域外缘缓冲")
    tot_hrd_km = sum(v["hrd_km"] for k, v in county_agg.items() if k != "市域外缘缓冲")
    tot_area   = sum(v["valid_area_km2"] for k, v in county_agg.items() if k != "市域外缘缓冲")
    tot_unp_h  = sum((v["unp_w_hist"] for k, v in county_agg.items() if k != "市域外缘缓冲"), np.zeros(26, np.int64))
    tot_hrd_h  = sum((v["hrd_w_hist"] for k, v in county_agg.items() if k != "市域外缘缓冲"), np.zeros(26, np.int64))

    county_rows = []
    for cname, v in sorted(county_agg.items(), key=lambda kv: kv[1]["unp_km"] + kv[1]["hrd_km"], reverse=True):
        if cname == "市域外缘缓冲" or (v["unp_km"] + v["hrd_km"]) < 1.0:
            continue
        tkm = v["unp_km"] + v["hrd_km"]
        county_rows.append({
            "county": cname,
            "area_km2": round(v["valid_area_km2"], 1),
            "total_km": round(tkm, 1),
            "hard_km": round(v["hrd_km"], 1),
            "unpaved_km": round(v["unp_km"], 1),
            "hard_share_pct": round(v["hrd_km"] / max(tkm, 1e-6) * 100.0, 1),
            "road_density_km_per_km2": round(tkm / max(v["valid_area_km2"], 1e-6), 2),
            "any_width_m": hist_stats(v["unp_w_hist"] + v["hrd_w_hist"]),
            "unpaved_width_m": hist_stats(v["unp_w_hist"]),
            "hard_width_m": hist_stats(v["hrd_w_hist"]),
        })

    summary = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "version": "nanping_universal_5sensor_roads_v3_z17_scale",
        "input_imagery": "JL1 2025 (87ef) z16 upsampled 2x -> z17 scale (~1.06 m/px)",
        "canvas_px": [W17, H17],
        "active_cores_384": len(records),
        "nanping_municipality_total": {
            "area_km2": round(tot_area, 1),
            "total_centerline_km": round(tot_unp_km + tot_hrd_km, 1),
            "hard_centerline_km": round(tot_hrd_km, 1),
            "unpaved_centerline_km": round(tot_unp_km, 1),
            "hard_share_pct": round(tot_hrd_km / max(tot_unp_km + tot_hrd_km, 1e-6) * 100.0, 1),
            "unpaved_share_pct": round(tot_unp_km / max(tot_unp_km + tot_hrd_km, 1e-6) * 100.0, 1),
            "road_density_km_per_km2": round((tot_unp_km + tot_hrd_km) / max(tot_area, 1e-6), 2),
            "any_width_m": hist_stats(tot_unp_h + tot_hrd_h),
            "unpaved_width_m": hist_stats(tot_unp_h),
            "hard_width_m": hist_stats(tot_hrd_h),
        },
        "per_county": county_rows,
    }
    (OUT_ROOT / "nanping_v3_city_county_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    with open(OUT_ROOT / "nanping_v3_county_table.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["county", "area_km2", "total_km", "hard_km", "unpaved_km", "hard_share_pct", "density_km_km2", "unpaved_med_w_m", "hard_med_w_m", "any_med_w_m"])
        for row in county_rows:
            wr.writerow([
                row["county"], row["area_km2"], row["total_km"], row["hard_km"], row["unpaved_km"],
                row["hard_share_pct"], row["road_density_km_per_km2"],
                row["unpaved_width_m"].get("median"), row["hard_width_m"].get("median"), row["any_width_m"].get("median"),
            ])
    tot = summary["nanping_municipality_total"]
    print(f"[Step3-NP] Nanping City Total: {tot['total_centerline_km']} km (Hard={tot['hard_centerline_km']} km/{tot['hard_share_pct']}% med_w={tot['hard_width_m'].get('median')}m | Unpaved={tot['unpaved_centerline_km']} km/{tot['unpaved_share_pct']}% med_w={tot['unpaved_width_m'].get('median')}m)", flush=True)
    for row in county_rows:
        print(f"  {row['county']:6s} | area={row['area_km2']:6.1f}km2 | tot={row['total_km']:7.1f}km (hrd={row['hard_km']:6.1f}/{row['hard_share_pct']:4.1f}% w={row['hard_width_m'].get('median')}m | unp={row['unpaved_km']:6.1f} w={row['unpaved_width_m'].get('median')}m)", flush=True)
    return summary


def blend_rgb(rgb, mask, colors, alpha=0.65):
    out = rgb.astype(np.float32).copy()
    for cid, col in colors.items():
        m = mask == cid
        if m.any():
            out[m] = out[m] * (1.0 - alpha) + np.array(col, dtype=np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def render_city_overview(ov_valid, ov_tier, summary):
    h, w = ov_tier.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :] = (11, 18, 32)
    rgb[ov_valid > 0] = (24, 34, 52)
    rgb[ov_tier == 1] = (250, 204, 21)
    rgb[ov_tier == 2] = (249, 115, 22)
    rgb[ov_tier == 3] = (6, 182, 212)

    tot = summary["nanping_municipality_total"]
    fig, ax = plt.subplots(figsize=(12.0, 12.2), dpi=180)
    fig.patch.set_facecolor("#0b1220")
    ax.imshow(rgb)
    ax.axis("off")
    ax.set_title(
        f"Full-Nanping 2025 (26,280 km2, Z17 1.06 m/px) Universal v3 Road Network\n"
        f"Total={tot['total_centerline_km']:,.0f} km  |  Cyan=Hard Concrete/Asphalt ({tot['hard_centerline_km']:,.0f} km, {tot['hard_share_pct']}%, med={tot['hard_width_m'].get('median')}m)\n"
        f"Orange=Wide Unpaved >=3.5m  |  Yellow=Narrow Unpaved <3.5m (Total Unpaved={tot['unpaved_centerline_km']:,.0f} km, {tot['unpaved_share_pct']}%, med={tot['unpaved_width_m'].get('median')}m)",
        color="#f8fafc", fontsize=10.5, fontweight="bold", pad=12,
    )
    plt.tight_layout()
    out_p = QA_DIR / "nanping_v3_full_city_overview.jpg"
    plt.savefig(out_p, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_p}", flush=True)


def render_old_vs_v3_4scenes(records, W17, H17, tr17):
    def pick(cond, score_fn):
        cands = [r for r in records if cond(r) and r["valid_px"] >= 384 * 384 * 0.95]
        return max(cands if cands else records, key=score_fn)

    s1 = pick(lambda r: r["county"] in ("建阳区", "延平区"), lambda r: r["hrd_km"] * 2.0 + r["unp_km"])
    s2 = pick(lambda r: r["county"] == "武夷山市", lambda r: min(r["hrd_km"], r["unp_km"]) * 4.0 + r["unp_km"])
    s3 = pick(lambda r: r["county"] == "建瓯市", lambda r: r["unp_km"] * 2.5 + min(r["hrd_km"], 0.8) * 2.0)
    s4 = pick(lambda r: r["county"] == "政和县", lambda r: r["unp_km"] * 2.5 + min(r["hrd_km"], 0.8) * 2.0)

    en_map = {"延平区": "Yanping", "建阳区": "Jianyang", "武夷山市": "Wuyishan", "建瓯市": "Jianou",
              "政和县": "Zhenghe", "邵武市": "Shaowu", "浦城县": "Pucheng", "顺昌县": "Shunchang", "光泽县": "Guangze", "松溪县": "Songxi"}
    scenes = [s1, s2, s3, s4]
    SZ = 1024
    type_tif = OUT_ROOT / "nanping_2025_roads_type_z17_v3.tif"
    wid_tif  = OUT_ROOT / "nanping_2025_roads_width_dm_z17_v3.tif"

    fig, axes = plt.subplots(4, 4, figsize=(16.5, 16.5), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    for c, ct in enumerate([
        "JL1 2025 Z17-Scale RGB (1.06 m/px)",
        "Old 2026-10-05 (z16->z18)\nOrange=Unp  Cyan=Hard",
        "New v3 Universal (Z17 Scale)\nCyan=Hard  Org>=3.5m  Yel<3.5m",
        "New v3 Calibrated Width Map\n(1.06 m/px, 1-12 m)",
    ]):
        axes[0, c].set_title(ct, color="#38bdf8", fontsize=10.5, fontweight="bold", pad=8)

    with rasterio.open(NP_Z16) as ds_rgb, rasterio.open(type_tif) as ds_t, rasterio.open(wid_tif) as ds_w, rasterio.open(OLD_TIF) as ds_old:
        for ri, rec in enumerate(scenes):
            cx = max(0, min(W17 - SZ, rec["cx"] - 320))
            cy = max(0, min(H17 - SZ, rec["cy"] - 320))
            rgb = np.moveaxis(ds_rgb.read([1, 2, 3], window=Window(cx // 2, cy // 2, SZ // 2, SZ // 2),
                                          out_shape=(3, SZ, SZ), resampling=Resampling.bilinear), 0, 2)
            v3_t = ds_t.read(1, window=Window(cx, cy, SZ, SZ))
            v3_w = ds_w.read(1, window=Window(cx, cy, SZ, SZ)).astype(np.float32) / 10.0

            left_x, top_y = tr17 * (cx, cy)
            right_x, bot_y = tr17 * (cx + SZ, cy + SZ)
            old_win = rasterio.windows.from_bounds(left_x, bot_y, right_x, top_y, transform=ds_old.transform)
            old_t = ds_old.read(1, window=old_win, out_shape=(SZ, SZ), boundless=True, fill_value=0)

            v3_tier = np.zeros_like(v3_t)
            v3_tier[(v3_t == 1) & (v3_w < 3.5)] = 1
            v3_tier[(v3_t == 1) & (v3_w >= 3.5)] = 2
            v3_tier[v3_t == 2] = 3

            old_vis = blend_rgb(rgb, old_t, {1: (249, 115, 22), 2: (6, 182, 212)}, 0.65)
            v3_vis  = blend_rgb(rgb, v3_tier, {1: (250, 204, 21), 2: (249, 115, 22), 3: (6, 182, 212)}, 0.68)

            dark = (rgb.astype(np.float32) * 0.42).astype(np.uint8)
            cmap = plt.get_cmap("turbo")
            w_rgb = (cmap(np.clip((v3_w - 1.5) / 10.5, 0.0, 1.0))[:, :, :3] * 255).astype(np.uint8)
            w_vis = dark.copy()
            rm = (v3_t == 1) | (v3_t == 2)
            w_vis[rm] = (dark[rm].astype(np.float32) * 0.18 + w_rgb[rm].astype(np.float32) * 0.82).astype(np.uint8)

            en_c = en_map.get(rec["county"], "Nanping")
            row_lbl = f"Scene {ri+1}: {en_c}\n({rec['lat']:.3f}N, {rec['lon']:.3f}E)"
            for c, im in enumerate((rgb, old_vis, v3_vis, w_vis)):
                axes[ri, c].imshow(im)
                axes[ri, c].set_xticks([]); axes[ri, c].set_yticks([])
            axes[ri, 0].set_ylabel(row_lbl, color="#f8fafc", fontsize=10, fontweight="bold")

    fig.suptitle(
        "Full-Nanping Road Upgrade: Old 2026-10-05 vs New Universal v3 (Type + Calibrated Width)",
        color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_p = QA_DIR / "nanping_old_vs_v3_4scenes.jpg"
    plt.savefig(out_p, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_p}", flush=True)


@torch.inference_mode()
def render_dongyou_uav_proof():
    if not UAV_TIF.exists():
        return
    device = "cuda"
    backbone = load_backbone(device, backend="torch", precision="bf16")
    ck = torch.load(MODEL_PT, map_location="cpu", weights_only=True)
    head = CandidateHead(norm_kind(ck["kind"]), len(ck["class_names"])).to(device).eval()
    head.load_state_dict(ck["model"], strict=True)
    mean = torch.tensor(dino.MEAN, device=device).view(1, 3, 1, 1)
    std  = torch.tensor(dino.STD, device=device).view(1, 3, 1, 1)

    cands = []
    with rasterio.open(UAV_TIF) as ds:
        for y in range(256, ds.height - 512, 512):
            for x in range(256, ds.width - 512, 512):
                arr = ds.read([1, 2, 3], window=Window(x, y, 512, 512))
                rgb = np.moveaxis(arr, 0, 2)
                if (rgb.sum(axis=2) > 15).mean() < 0.85:
                    continue
                px = torch.from_numpy(rgb.astype(np.float32).transpose(2, 0, 1) / 255.0).unsqueeze(0).to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    f = torch.cat(backbone.get_intermediate_layers((px - mean) / std, n=(5, 11, 17, 23), reshape=True, norm=True), 1).float()
                    probs = torch.softmax(head(f, px).float(), dim=1)[0].cpu().numpy()
                any_p = probs[1] + probs[2]
                rm = any_p >= 0.42
                m = np.zeros((512, 512), dtype=np.uint8)
                m[rm & (probs[1] >= probs[2])] = 1
                m[rm & (probs[2] > probs[1])] = 2
                sc = float((m == 1).mean() + (m == 2).mean() * 2.5 + min((m == 1).mean(), (m == 2).mean()) * 6.0)
                cands.append((sc, x, y, rgb, m))

    cands.sort(key=lambda t: t[0], reverse=True)
    picked = []
    for item in cands:
        if all(abs(item[1] - p[1]) + abs(item[2] - p[2]) >= 1024 for p in picked):
            picked.append(item)
        if len(picked) == 3:
            break
    if not picked:
        return

    fig, axes = plt.subplots(len(picked), 3, figsize=(12.5, 4.2 * len(picked)), dpi=140)
    if len(picked) == 1:
        axes = axes[None, :]
    fig.patch.set_facecolor("#0f172a")
    for c, ct in enumerate(["Nanping Dongyou UAV 1m Ortho", "v3 Universal Type Pred (Org=Dirt, Cyn=Hard)", "v3 Estimated Road Width Map (m)"]):
        axes[0, c].set_title(ct, color="#38bdf8", fontsize=10.5, fontweight="bold", pad=8)

    cmap = plt.get_cmap("turbo")
    for ri, (sc, x, y, rgb, m) in enumerate(picked):
        rm = m > 0
        w = np.zeros((512, 512), dtype=np.float32)
        if rm.any():
            r_in = ndimage.distance_transform_edt(rm).astype(np.float32)
            sk = skeletonize(rm)
            if sk.any():
                ws = np.clip(2.0 * r_in - 0.75, 1.0, 20.0)
                _, (iy, ix) = ndimage.distance_transform_edt(~sk, return_indices=True)
                w = np.where(rm, ws[iy, ix], 0.0)
        vis_t = blend_rgb(rgb, m, {1: (249, 115, 22), 2: (6, 182, 212)}, 0.65)
        dark = (rgb.astype(np.float32) * 0.42).astype(np.uint8)
        w_rgb = (cmap(np.clip((w - 1.5) / 8.5, 0.0, 1.0))[:, :, :3] * 255).astype(np.uint8)
        vis_w = dark.copy()
        vis_w[rm] = (dark[rm].astype(np.float32) * 0.18 + w_rgb[rm].astype(np.float32) * 0.82).astype(np.uint8)
        axes[ri, 0].imshow(rgb); axes[ri, 0].set_ylabel(f"Dongyou UAV #{ri+1}\n(x={x}, y={y})", color="#f8fafc", fontsize=9.5, fontweight="bold")
        axes[ri, 1].imshow(vis_t)
        axes[ri, 2].imshow(vis_w)
        for c in range(3):
            axes[ri, c].set_xticks([]); axes[ri, c].set_yticks([])

    fig.suptitle(
        "Cross-Sensor Proof: Same Single v3 Model Zero-Shot on Nanping Dongyou DJI UAV 1m Orthomosaic",
        color="#f8fafc", fontsize=12.5, fontweight="bold", y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    out_p = QA_DIR / "nanping_dongyou_uav_v3_proof.jpg"
    plt.savefig(out_p, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_p}", flush=True)


def main():
    records, ov_valid, ov_tier, W17, H17, tr17 = merge_shards_and_build_overview()
    summary = compute_city_county_stats(records, W17, H17)
    render_city_overview(ov_valid, ov_tier, summary)
    render_old_vs_v3_4scenes(records, W17, H17, tr17)
    render_dongyou_uav_proof()
    print("ALL FULL-NANPING V3 DELIVERABLES COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
