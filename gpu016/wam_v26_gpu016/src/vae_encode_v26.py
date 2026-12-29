#!/usr/bin/env python3
"""Official Wan2.2 VAE QA Verification & Multi-GPU Parallel Latent Encoder for v2.6 1080p@10Hz Flights.

Geometry convention (ZERO stretching, exact OpenWAM canonical 128x256 -> 8x16 latent grid):
  1920x1080 (16:9) -> center-crop vertical to 1920x960 (2:1, trims 60px sky/bottom border) -> cv2.INTER_AREA resize to 256x128!
  BGR -> RGB -> float32 in [0, 1] -> Wan2.2 OfficialWanVAE normalized latents [B, 48, Tl, 8, 16].
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

VAE_DIR = Path("/wam/assets/work/paper/upstream/assets/front/vae")
FLIGHTS_DIR = Path("/v26vid/flights")
MANIFEST_JSONL = Path("/wam/data/pilot_50/pilot50_windows.jsonl")
OUT_LAT_DIR = Path("/wam/data/pilot_50/latents")
QA_DIR = Path("/wam/out/stage0")

TARGET_H, TARGET_W = 128, 256  # exact OpenWAM canonical_height=128, canonical_width=256 (8x16 latents)


def preprocess_frame_bgr(frame_bgr: np.ndarray) -> np.ndarray:
    """1920x1080 BGR -> aspect-preserving center-cropped 256x128 RGB uint8."""
    h, w = frame_bgr.shape[:2]
    # Center-crop to exact 2:1 aspect ratio before resizing to 256x128 (zero stretching!)
    target_h_crop = w // 2
    if h > target_h_crop:
        top = (h - target_h_crop) // 2
        frame_bgr = frame_bgr[top : top + target_h_crop, :, :]
    resized = cv2.resize(frame_bgr, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def read_frames_at_indices(mp4_path: Path, indices: List[int]) -> Dict[int, np.ndarray]:
    """Read required frame indices in a single sequential pass (super fast & exact!)."""
    needed = sorted(set(int(i) for i in indices))
    if not needed:
        return {}
    max_idx = needed[-1]
    need_set = set(needed)
    cap = cv2.VideoCapture(str(mp4_path))
    assert cap.isOpened(), f"Cannot open {mp4_path}"
    out: Dict[int, np.ndarray] = {}
    cur = 0
    while cur <= max_idx:
        if cur in need_set:
            ok, frame = cap.read()
            if not ok:
                break
            out[cur] = preprocess_frame_bgr(frame)
        else:
            ok = cap.grab()
            if not ok:
                break
        cur += 1
    cap.release()
    return out


class CleanWanVAE:
    """Self-contained Official Wan2.2 VAE wrapper (identical normalization to openwam_lib21.OfficialWanVAE)."""

    def __init__(self, device: str = "cuda:0", dtype: torch.dtype = torch.bfloat16) -> None:
        from diffusers.models import AutoencoderKLWan  # type: ignore

        self.device = device
        self.dtype = dtype
        self.vae = AutoencoderKLWan.from_pretrained(str(VAE_DIR), torch_dtype=dtype).to(device=device, dtype=dtype).eval()
        self.mean = torch.tensor(self.vae.config.latents_mean, dtype=torch.float32, device=device).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(self.vae.config.latents_std, dtype=torch.float32, device=device).view(1, -1, 1, 1, 1)

    @torch.no_grad()
    def encode(self, frames01: torch.Tensor) -> torch.Tensor:
        """frames01: [B, T, H, W, 3] or [T, H, W, 3] in [0, 1] -> [B, 48, Tl, 8, 16]."""
        x = frames01.float()
        if x.ndim == 4:
            x = x.unsqueeze(0)
        x = x.permute(0, 4, 1, 2, 3)  # [B, 3, T, H, W]
        x = (x * 2.0 - 1.0).to(device=self.device, dtype=self.dtype)
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
            lat = self.vae.encode(x).latent_dist.mode()
        lat = (lat.float() - self.mean) * (1.0 / self.std)
        return lat.to(dtype=self.dtype)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """[B, 48, Tl, 8, 16] -> [B, T, H, W, 3] float32 in [0, 1]."""
        lat = latents.to(device=self.device, dtype=self.dtype).float()
        lat = lat * self.std + self.mean
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
            out = self.vae.decode(lat.to(dtype=self.dtype)).sample
        out = ((out.float().clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)
        return out.permute(0, 2, 3, 4, 1).contiguous()


def run_qa_verification(vae: CleanWanVAE) -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True)
    with manifest_jsonl.open("r", encoding="utf-8") as f:
        first_w = json.loads(f.readline())
    rid = first_w["rid"]
    idxs = first_w["hist_idxs"]  # 17 frames
    mp4 = FLIGHTS_DIR / rid / "forward_10hz.mp4"
    frames_map = read_frames_at_indices(mp4, idxs)
    rgb = np.stack([frames_map[i] for i in idxs], axis=0)  # [17, 128, 256, 3]
    x01 = torch.from_numpy(rgb).float() / 255.0

    t0 = time.monotonic()
    lat = vae.encode(x01)
    recon = vae.decode(lat)[0].cpu().numpy()  # [17, 128, 256, 3]
    dt = time.monotonic() - t0

    gt = x01.numpy()
    mse = float(np.mean((gt - recon) ** 2))
    psnr = float(10.0 * math.log10(1.0 / max(mse, 1e-10)))
    mae = float(np.mean(np.abs(gt - recon)))
    rgb_mean_diff = [round(float(np.mean(recon[..., c] - gt[..., c])), 5) for c in range(3)]

    # Save side-by-side 4-frame comparison PNG (top=GT, bottom=WanVAE recon)
    pick = [0, 5, 11, 16]
    top_row = np.concatenate([rgb[i] for i in pick], axis=1)
    bot_row = np.concatenate([(np.clip(recon[i], 0, 1) * 255.0).round().astype(np.uint8) for i in pick], axis=1)
    canvas = np.concatenate([top_row, bot_row], axis=0)
    Image.fromarray(canvas).save(QA_DIR / "vae_recon_qa.png")

    qa = {
        "rid": rid,
        "wid": first_w["wid"],
        "input_shape": list(rgb.shape),
        "latent_shape": list(lat.shape),
        "recon_shape": list(recon.shape),
        "psnr_db": round(psnr, 2),
        "mae": round(mae, 5),
        "rgb_channel_bias": rgb_mean_diff,
        "elapsed_s": round(dt, 2),
        "qa_pass": bool(psnr >= 24.0 and max(abs(b) for b in rgb_mean_diff) < 0.03 and list(lat.shape) == [1, 48, 5, 8, 16]),
    }
    (QA_DIR / "vae_recon_qa.json").write_text(json.dumps(qa, indent=2) + "\n", encoding="utf-8")
    print("STAGE0_VAE_QA", json.dumps(qa), flush=True)
    assert qa["qa_pass"], f"VAE QA FAILED: {qa}"


def encode_shard(vae: CleanWanVAE, shard_idx: int, num_shards: int, batch_size: int = 8, out_dir: Path = OUT_LAT_DIR, keep_all_hist: bool = False, manifest_jsonl: Path = MANIFEST_JSONL) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_rid: Dict[str, List[dict]] = defaultdict(list)
    with manifest_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            w = json.loads(line)
            by_rid[w["rid"]].append(w)

    rids = sorted(by_rid.keys())
    my_rids = [r for i, r in enumerate(rids) if i % num_shards == shard_idx]
    print(f"[VAE_SHARD {shard_idx}/{num_shards}] Encoding {len(my_rids)}/{len(rids)} flights...", flush=True)

    for fi, rid in enumerate(my_rids, 1):
        out_pt = out_dir / f"{rid}.pt"
        if out_pt.is_file():
            continue
        t0 = time.monotonic()
        ws = by_rid[rid]
        all_idxs: List[int] = []
        for w in ws:
            all_idxs.extend(w["hist_idxs"])
            all_idxs.extend(w["fut_idxs"])
        mp4 = FLIGHTS_DIR / rid / "forward_10hz.mp4"
        fmap = read_frames_at_indices(mp4, all_idxs)

        # Keep only windows whose frames all decoded cleanly
        valid_ws = [w for w in ws if all(i in fmap for i in w["hist_idxs"]) and all(i in fmap for i in w["fut_idxs"])]
        if not valid_ws:
            continue

        wids: List[str] = []
        hist17_list: List[torch.Tensor] = []
        rgb1_list: List[torch.Tensor] = []
        fut16_list: List[torch.Tensor] = []

        for b0 in range(0, len(valid_ws), batch_size):
            batch = valid_ws[b0 : b0 + batch_size]
            # 1) 17-frame causal history [B, 17, 128, 256, 3] -> last causal latent [B, 48, 1, 8, 16]
            h_arr = np.stack([np.stack([fmap[i] for i in w["hist_idxs"]], axis=0) for w in batch], axis=0)
            h_lat_full = vae.encode(torch.from_numpy(h_arr).float() / 255.0).cpu().half()
            h_lat = h_lat_full if keep_all_hist else h_lat_full[:, :, -1:]

            # 2) Single-frame RGB I_t [B, 1, 128, 256, 3] -> [B, 48, 1, 8, 16]
            s_arr = h_arr[:, -1:, :, :, :]
            s_lat = vae.encode(torch.from_numpy(s_arr).float() / 255.0).cpu().half()

            # 3) Causal 17-frame future clip (t0 + 16 future frames) -> take [:, :, 1:] = 4 future latents [B, 48, 4, 8, 16]
            f_arr = np.stack(
                [np.stack([fmap[w["t0_idx"]]] + [fmap[i] for i in w["fut_idxs"]], axis=0) for w in batch],
                axis=0,
            )
            f_lat = vae.encode(torch.from_numpy(f_arr).float() / 255.0)[:, :, 1:].cpu().half()
            assert f_lat.shape[2] == 4, f_lat.shape

            wids.extend(w["wid"] for w in batch)
            hist17_list.append(h_lat)
            rgb1_list.append(s_lat)
            fut16_list.append(f_lat)

        payload = {
            "rid": rid,
            "wids": wids,
            "hist17_lat": torch.cat(hist17_list, dim=0),
            "rgb1_lat": torch.cat(rgb1_list, dim=0),
            "fut16_lat": torch.cat(fut16_list, dim=0),
        }
        tmp = out_pt.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(out_pt)
        print(
            f"[VAE_SHARD {shard_idx}/{num_shards}] {fi}/{len(my_rids)} {rid}: n={len(wids)} "
            f"dt={time.monotonic()-t0:.1f}s size={out_pt.stat().st_size/1e6:.1f}MB",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa-only", action="store_true")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out-dir", default=str(OUT_LAT_DIR))
    ap.add_argument("--keep-all-hist-steps", action="store_true")
    ap.add_argument("--manifest", default=str(MANIFEST_JSONL))
    args = ap.parse_args()

    vae = CleanWanVAE(device="cuda:0", dtype=torch.bfloat16)
    if args.qa_only:
        run_qa_verification(vae)
    else:
        encode_shard(vae, args.shard_idx, args.num_shards, args.batch_size, out_dir=Path(args.out_dir), keep_all_hist=bool(args.keep_all_hist_steps), manifest_jsonl=Path(args.manifest))


if __name__ == "__main__":
    main()
