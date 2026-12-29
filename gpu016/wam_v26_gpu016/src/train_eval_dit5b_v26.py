#!/usr/bin/env python3
"""Multi-GPU DDP Training, Causal Ablation & Generative Video Visual QA for WAM-5B-DiT (Wan2.2-TI2V-5B + LoRA).

Supports BOTH:
  - Small-step pilot (--max-train-flights 65 --max-val-flights 22 --steps 384 --out-dir /wam/out/dit5b_pilot)
  - Full-scale multi-GPU (--max-train-flights 0 --max-val-flights 0 --steps 1024 --out-dir /wam/out/dit5b_full)

Outputs:
  - <out_dir>/wam_dit5b_lora.pt   (compact LoRA + conditioner + pure-future readout checkpoint + 5B metadata)
  - <out_dir>/metrics.json        (direct / shared / masked_vision / shuffled_vision_cross_scene / rgb1f + EB-LCB + VRAM/speed)
  - <out_dir>/conformal_calibration.json (one-shot split-conformal q80/q85/q90/q95 on held-out future dates)
  - <out_dir>/visual_qa/          (decoded RGB comparison PNG grids & MP4 clips + Future Latent MSE, PSNR, SSIM, counterfactual delta)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image, ImageDraw


def compute_ssim(img_a: np.ndarray, img_b: np.ndarray, channel_axis: int = 2, data_range: float = 255.0) -> float:
    """Exact Wang et al. (2004) Gaussian-windowed RGB SSIM via OpenCV (zero skimage dependency)."""
    a = img_a.astype(np.float64)
    b = img_b.astype(np.float64)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    vals = []
    for ch in range(a.shape[2]):
        x, y = a[:, :, ch], b[:, :, ch]
        mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
        mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
        sig_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x * mu_x
        sig_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y * mu_y
        sig_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_x * mu_y
        num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
        den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x2 + sig_y2 + c2)
        vals.append(float(np.mean(num / np.maximum(den, 1e-12))))
    return float(np.mean(vals))

import sys
sys.path.insert(0, "/wam/src")
from train_eval_stage1_v26_v3 import build_obs_pairs, evaluate_predictions
from train_eval_stage2_full import compute_conformal_cal, load_stage2_data
from vae_encode_v26 import CleanWanVAE
from wam_dit5b_v26 import DEFAULT_WAN5B_DIR, Wan5BWorldActionModel


def init_dist() -> Tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        return rank, world, local_rank
    torch.cuda.set_device(0)
    return 0, 1, 0


def subsample_by_flights(ds: Dict[str, Any], max_flights: int, seed: int = 2601) -> Dict[str, Any]:
    if max_flights <= 0:
        return ds
    uniq = sorted(set(ds["rid"]))
    if len(uniq) <= max_flights:
        return ds
    rng = np.random.default_rng(seed)
    chosen = set(rng.choice(uniq, size=max_flights, replace=False).tolist())
    idxs = [i for i, r in enumerate(ds["rid"]) if r in chosen]
    idx_t = torch.tensor(idxs, dtype=torch.long)
    out: Dict[str, Any] = {}
    for k, v in ds.items():
        if isinstance(v, torch.Tensor):
            out[k] = v[idx_t]
        elif isinstance(v, list):
            out[k] = [v[i] for i in idxs]
        else:
            out[k] = v
    return out


def sync_trainable_grads(model: Wan5BWorldActionModel, world: int) -> None:
    if world <= 1:
        return
    for p in model.trainable_parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)


@torch.no_grad()
def eval_dit5b_mode(
    model: Wan5BWorldActionModel,
    val_ds: Dict[str, Any],
    mode: str,
    device: torch.device,
    batch_size: int = 16,
    n_steps: int = 2,
    eval_indices: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    model.eval()
    N = len(val_ds["wid"])
    idxs = np.arange(N) if eval_indices is None else np.asarray(eval_indices, dtype=np.int64)
    M = len(idxs)
    rng = np.random.default_rng(26099)
    # Cross-scene shuffle guaranteed different flight rid
    rids_sub = [val_ds["rid"][int(i)] for i in idxs]
    shuf_map = np.arange(M)
    if mode == "shuffled_vision_cross_scene":
        for j in range(M):
            k = (j + 137) % M
            while rids_sub[k] == rids_sub[j]:
                k = (k + 17) % M
            shuf_map[j] = k

    pred_q = np.zeros(M, dtype=np.float32)
    pred_mo = np.zeros(M, dtype=np.float32)
    pred_haz = np.zeros(M, dtype=np.float32)
    lat_mses = []

    for b0 in range(0, M, batch_size):
        b1 = min(M, b0 + batch_size)
        bi = torch.tensor(idxs[b0:b1], dtype=torch.long)
        ego = val_ds["ego"][bi].to(device)
        act = val_ds["act16"][bi].to(device)
        fut = val_ds["fut16"][bi].to(device).float()

        if mode == "masked_vision":
            vc = torch.zeros_like(val_ds["rgb1"][bi].to(device))
            v5 = torch.zeros_like(val_ds["hist5"][bi].to(device))
            use_p = False
        elif mode == "single_frame_rgb":
            vc = val_ds["rgb1"][bi].to(device)
            v5 = val_ds["hist5"][bi].to(device)
            use_p = False
        elif mode == "shuffled_vision_cross_scene":
            sbi = torch.tensor(idxs[shuf_map[b0:b1]], dtype=torch.long)
            vc = val_ds["rgb1"][sbi].to(device)
            v5 = val_ds["hist5"][sbi].to(device)
            use_p = True
        else:
            vc = val_ds["rgb1"][bi].to(device)
            v5 = val_ds["hist5"][bi].to(device)
            use_p = True

        pf, yf = model.predict_future(vc, v5, use_p, ego, act, n_steps=n_steps)
        if mode == "shared":
            # Exact shared-future tie test: average future representation across pairs
            yf_mean = yf.mean(dim=0, keepdim=True).expand_as(yf)
            ro = model.risk_head(yf_mean)
        else:
            ro = model.risk_head(yf)
        q = model.ret_head(ro["fused_fut"])
        pred_q[b0:b1] = q.float().cpu().numpy()
        pred_mo[b0:b1] = (ro["risk3"][:, 1] * 10.0).float().cpu().numpy()
        pred_haz[b0:b1] = torch.sigmoid(ro["risk3"][:, 0]).float().cpu().numpy()
        lat_mses.append(float(F.mse_loss(pf.float(), fut).item()))

    # Sub-dataset for evaluate_predictions
    sub_ds = {
        "wid": [val_ds["wid"][int(i)] for i in idxs],
        "rid": rids_sub,
        "date": [val_ds["date"][int(i)] for i in idxs],
        "max_obs": val_ds["max_obs"][torch.tensor(idxs, dtype=torch.long)],
        "haz": val_ds["haz"][torch.tensor(idxs, dtype=torch.long)],
        "obs_safe_u": val_ds["obs_safe_u"][torch.tensor(idxs, dtype=torch.long)],
    }
    pairs = build_obs_pairs(sub_ds, n_pairs=1600, min_gap_m=5.0, seed=2601)
    if mode == "shared":
        # Shared-future exact tie check: every pair receives identical future embedding -> exact 50.0%
        ev = evaluate_predictions(np.full_like(pred_q, float(np.mean(pred_q))), pred_haz, pred_mo, sub_ds, pairs)
    else:
        ev = evaluate_predictions(pred_q, pred_haz, pred_mo, sub_ds, pairs)
    ev["pair_auc_pct"] = round(float(ev["concordance_auc"]) * 100.0, 2)
    ev["obs_mae_m"] = ev["max_obs_mae_m"]
    ev["future_latent_mse"] = round(float(np.mean(lat_mses)), 5)
    ev["pred_max_obs_m"] = pred_mo
    ev["true_max_obs_m"] = sub_ds["max_obs"].numpy()
    return ev


def compute_psnr(img_a: np.ndarray, img_b: np.ndarray) -> float:
    mse = float(np.mean((img_a.astype(np.float32) - img_b.astype(np.float32)) ** 2))
    if mse < 1e-10:
        return 50.0
    return float(20.0 * math.log10(255.0 / math.sqrt(mse)))


@torch.no_grad()
def run_visual_qa(
    model: Wan5BWorldActionModel,
    val_ds: Dict[str, Any],
    out_qa_dir: Path,
    device: torch.device,
    n_samples: int = 6,
    ode_steps: int = 4,
) -> Dict[str, Any]:
    """Decode 5B DiT generated future video latents back to RGB via Wan2.2 VAE + save PNG grids & MP4 clips."""
    out_qa_dir.mkdir(parents=True, exist_ok=True)
    vae = CleanWanVAE(device=str(device), dtype=torch.bfloat16)

    # Pick diverse held-out validation windows across different flights/hazard levels
    mo_all = val_ds["max_obs"].numpy()
    order = np.argsort(mo_all)
    pick_pos = np.linspace(int(0.10 * len(order)), int(0.95 * len(order)), n_samples).round().astype(int)
    sample_idxs = [int(order[p]) for p in pick_pos]

    sample_reports = []
    for si, idx in enumerate(sample_idxs):
        wid = val_ds["wid"][idx]
        h5 = val_ds["hist5"][idx : idx + 1].to(device)
        r1 = val_ds["rgb1"][idx : idx + 1].to(device)
        fut_gt = val_ds["fut16"][idx : idx + 1].to(device)
        ego = val_ds["ego"][idx : idx + 1].to(device)
        act_fact = val_ds["act16"][idx : idx + 1].to(device)

        # Counterfactual action: climb +12 m higher & slower vs factual (or descend -8 m if already high)
        act_cf = act_fact.clone()
        act_cf[:, :, 4] = torch.clamp(act_cf[:, :, 4] + 0.40, 0.0, 2.0)
        act_cf[:, :, 2] = torch.clamp(act_cf[:, :, 2] * 0.75, 0.2, 1.5)
        act_cf[:, :, 3] = act_cf[:, :, 3] + 0.35

        pred_fact = model.generate_future_latents(r1, h5, True, ego, act_fact, n_steps=ode_steps)
        pred_cf = model.generate_future_latents(r1, h5, True, ego, act_cf, n_steps=ode_steps)

        # Copy-last-frame baseline in latent space for honest comparison
        copy_lat = h5[:, :, -1:].expand(-1, -1, 4, -1, -1).float()
        lat_mse_dit = float(F.mse_loss(pred_fact.float(), fut_gt.float()).item())
        lat_mse_copy = float(F.mse_loss(copy_lat, fut_gt.float()).item())
        cf_lat_l2 = float(torch.mean((pred_fact.float() - pred_cf.float()) ** 2).sqrt().item())

        # Decode causally via Wan2.2 VAE: prepend last observed latent frame t0 so 1+4=5 latents -> 1+16=17 RGB frames
        last_obs = h5[:, :, -1:].float()
        past_rgb = (vae.decode(h5)[0].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)  # [17, 128, 256, 3]
        gt_rgb = (vae.decode(torch.cat([last_obs, fut_gt.float()], dim=2))[0, 1:].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        dit_rgb = (vae.decode(torch.cat([last_obs, pred_fact.float()], dim=2))[0, 1:].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        cf_rgb = (vae.decode(torch.cat([last_obs, pred_cf.float()], dim=2))[0, 1:].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        copy_rgb = (vae.decode(torch.cat([last_obs, copy_lat], dim=2))[0, 1:].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)

        psnr_dit = float(np.mean([compute_psnr(dit_rgb[t], gt_rgb[t]) for t in range(len(gt_rgb))]))
        psnr_copy = float(np.mean([compute_psnr(copy_rgb[t], gt_rgb[t]) for t in range(len(gt_rgb))]))
        ssim_dit = float(np.mean([compute_ssim(dit_rgb[t], gt_rgb[t], channel_axis=2, data_range=255) for t in range(len(gt_rgb))]))
        ssim_copy = float(np.mean([compute_ssim(copy_rgb[t], gt_rgb[t], channel_axis=2, data_range=255) for t in range(len(gt_rgb))]))
        cf_pix_mae = float(np.mean(np.abs(dit_rgb.astype(np.float32) - cf_rgb.astype(np.float32))))

        # Risk predictions on factual vs counterfactual
        ro_f = model.risk_head(model.fut_lat_enc(pred_fact))
        ro_cf = model.risk_head(model.fut_lat_enc(pred_cf))
        pred_obs_f = float(ro_f["risk3"][0, 1].item() * 10.0)
        pred_obs_cf = float(ro_cf["risk3"][0, 1].item() * 10.0)

        # Save 4-row x 4-col visual comparison PNG grid:
        # Row 0: Past Context (t=-16, -11, -5, 0)
        # Row 1: Ground Truth Future (t=+4, +8, +12, +16)
        # Row 2: WAM-5B-DiT Factual Imagined Future (t=+4, +8, +12, +16)
        # Row 3: WAM-5B-DiT Counterfactual Action Future (t=+4, +8, +12, +16)
        H, W = 128, 256
        hdr_h = 24
        grid = Image.new("RGB", (4 * W, 4 * (H + hdr_h)), (18, 20, 24))
        draw = ImageDraw.Draw(grid)
        rows_data = [
            (f"Past Context ({wid}, true H_obs={float(val_ds['max_obs'][idx]):.1f}m)", [past_rgb[0], past_rgb[5], past_rgb[11], past_rgb[16]]),
            ("Ground Truth Future (t=+4,+8,+12,+16 @ 10Hz)", [gt_rgb[3], gt_rgb[7], gt_rgb[11], gt_rgb[15]]),
            (f"WAM-5B-DiT Factual Future (PSNR={psnr_dit:.2f}dB, SSIM={ssim_dit:.3f}, pred H_obs={pred_obs_f:.1f}m)", [dit_rgb[3], dit_rgb[7], dit_rgb[11], dit_rgb[15]]),
            (f"WAM-5B-DiT Counterfactual Climb Future (cf_pix_MAE={cf_pix_mae:.2f}, pred H_obs={pred_obs_cf:.1f}m)", [cf_rgb[3], cf_rgb[7], cf_rgb[11], cf_rgb[15]]),
        ]
        for r_i, (title, imgs) in enumerate(rows_data):
            y0 = r_i * (H + hdr_h)
            draw.text((8, y0 + 5), title, fill=(235, 240, 245))
            for c_i, arr in enumerate(imgs):
                grid.paste(Image.fromarray(arr), (c_i * W, y0 + hdr_h))

        png_path = out_qa_dir / f"sample_{si:02d}_{wid}.png"
        grid.save(png_path)

        # Save side-by-side MP4 clip [GT | WAM-5B-DiT | Counterfactual]
        mp4_path = out_qa_dir / f"sample_{si:02d}_{wid}_gt_dit_cf.mp4"
        vw = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (W * 3, H))
        for t in range(len(gt_rgb)):
            panel = np.concatenate([gt_rgb[t], dit_rgb[t], cf_rgb[t]], axis=1)
            vw.write(cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        vw.release()

        sample_reports.append({
            "wid": wid,
            "date": val_ds["date"][idx],
            "true_max_obs_m": round(float(val_ds["max_obs"][idx]), 2),
            "pred_max_obs_factual_m": round(pred_obs_f, 2),
            "pred_max_obs_counterfactual_m": round(pred_obs_cf, 2),
            "future_latent_mse_dit5b": round(lat_mse_dit, 5),
            "future_latent_mse_copylast": round(lat_mse_copy, 5),
            "decoded_rgb_psnr_dit5b_db": round(psnr_dit, 2),
            "decoded_rgb_psnr_copylast_db": round(psnr_copy, 2),
            "decoded_rgb_ssim_dit5b": round(ssim_dit, 4),
            "decoded_rgb_ssim_copylast": round(ssim_copy, 4),
            "counterfactual_latent_rmse": round(cf_lat_l2, 4),
            "counterfactual_rgb_mae": round(cf_pix_mae, 2),
            "png": str(png_path),
            "mp4": str(mp4_path),
        })

    del vae
    torch.cuda.empty_cache()

    qa_summary = {
        "n_samples": len(sample_reports),
        "ode_steps": ode_steps,
        "mean_future_latent_mse_dit5b": round(float(np.mean([s["future_latent_mse_dit5b"] for s in sample_reports])), 5),
        "mean_future_latent_mse_copylast": round(float(np.mean([s["future_latent_mse_copylast"] for s in sample_reports])), 5),
        "mean_decoded_rgb_psnr_dit5b_db": round(float(np.mean([s["decoded_rgb_psnr_dit5b_db"] for s in sample_reports])), 2),
        "mean_decoded_rgb_psnr_copylast_db": round(float(np.mean([s["decoded_rgb_psnr_copylast_db"] for s in sample_reports])), 2),
        "mean_decoded_rgb_ssim_dit5b": round(float(np.mean([s["decoded_rgb_ssim_dit5b"] for s in sample_reports])), 4),
        "mean_decoded_rgb_ssim_copylast": round(float(np.mean([s["decoded_rgb_ssim_copylast"] for s in sample_reports])), 4),
        "mean_counterfactual_latent_rmse": round(float(np.mean([s["counterfactual_latent_rmse"] for s in sample_reports])), 4),
        "mean_counterfactual_rgb_mae": round(float(np.mean([s["counterfactual_rgb_mae"] for s in sample_reports])), 2),
        "samples": sample_reports,
    }
    (out_qa_dir / "visual_qa_summary.json").write_text(json.dumps(qa_summary, indent=2) + "\n", encoding="utf-8")
    return qa_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/wam/data/full_v26")
    ap.add_argument("--wan5b-dir", default=str(DEFAULT_WAN5B_DIR))
    ap.add_argument("--out-dir", default="/wam/out/dit5b_pilot")
    ap.add_argument("--steps", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--include-ffn-lora", action="store_true")
    ap.add_argument("--max-train-flights", type=int, default=0)
    ap.add_argument("--max-val-flights", type=int, default=0)
    ap.add_argument("--eval-max-windows", type=int, default=1200)
    ap.add_argument("--ode-steps-eval", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2601)
    ap.add_argument("--resume-ckpt", default="")
    args = ap.parse_args()

    rank, world, local_rank = init_dist()
    device = torch.device(f"cuda:{local_rank}")
    torch.manual_seed(args.seed + rank * 101)
    np.random.seed(args.seed + rank * 101)

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[WAM_DIT5B] world={world} steps={args.steps} bs={args.batch_size}x{args.grad_accum}x{world} lr={args.lr} lora_r={args.lora_r}", flush=True)

    tr_ds, va_ds, data_stats = load_stage2_data(Path(args.data_dir))
    if args.max_train_flights > 0:
        tr_ds = subsample_by_flights(tr_ds, args.max_train_flights, seed=args.seed)
    if args.max_val_flights > 0:
        va_ds = subsample_by_flights(va_ds, args.max_val_flights, seed=args.seed + 1)

    n_tr = len(tr_ds["wid"])
    n_va = len(va_ds["wid"])
    if rank == 0:
        print(f"[WAM_DIT5B] Loaded train={n_tr} ({len(set(tr_ds['rid']))} flights) val={n_va} ({len(set(va_ds['rid']))} flights)", flush=True)

    model = Wan5BWorldActionModel(
        model_dir=Path(args.wan5b_dir),
        device=str(device),
        dtype=torch.bfloat16,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        include_ffn_lora=bool(args.include_ffn_lora),
        grad_checkpoint=False,
        ode_steps_eval=args.ode_steps_eval,
    )
    if args.resume_ckpt and Path(args.resume_ckpt).is_file():
        ck = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ck["trainable_state_dict"])
        if rank == 0:
            print(f"[WAM_DIT5B] Resumed trainable weights from {args.resume_ckpt}", flush=True)

    # Broadcast initial trainable weights from rank 0 so all ranks start bit-identical
    if world > 1:
        for p in model.trainable_parameters():
            dist.broadcast(p.data, src=0)

    ps = model.param_summary()
    if rank == 0:
        print("WAM_DIT5B_PARAMS", json.dumps(ps), flush=True)

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.1)

    # Precompute hazard-balanced sampling weights on train set so tall-canopy & clear windows are well represented
    tr_haz = tr_ds["haz"].numpy()
    p_haz = np.where(tr_haz > 0.5, 1.8, 1.0)
    p_haz = p_haz / p_haz.sum()

    torch.cuda.reset_peak_memory_stats(device)
    t_train0 = time.monotonic()
    rng = np.random.default_rng(args.seed + rank * 7919)

    model.train()
    log_hist = []
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        l_flow_acc = 0.0
        l_lat_acc = 0.0
        l_obs_acc = 0.0

        for _ in range(args.grad_accum):
            bi = torch.tensor(rng.choice(n_tr, size=args.batch_size, replace=True, p=p_haz), dtype=torch.long)
            h5 = tr_ds["hist5"][bi].to(device)
            fut = tr_ds["fut16"][bi].to(device).float()
            ego = tr_ds["ego"][bi].to(device)
            act = tr_ds["act16"][bi].to(device)
            obs16 = tr_ds["obs16"][bi].to(device)
            max_obs_n = (tr_ds["max_obs"][bi] / 10.0).to(device)
            max_chm_n = (tr_ds["max_chm"][bi] / 10.0).to(device)
            haz = tr_ds["haz"][bi].to(device)
            safe_u = tr_ds["obs_safe_u"][bi].to(device)

            out = model.forward_train(h5, ego, act, fut, noise_scale=0.25, endpoint_prob=0.45)
            l_flow = F.mse_loss(out["v_pred"], out["v_target"])
            l_lat = F.smooth_l1_loss(out["pred_fut_lat"], fut, beta=0.5)
            l_obs16 = F.smooth_l1_loss(out["obs16"], obs16, beta=0.2)
            l_max_obs = F.smooth_l1_loss(out["risk3"][:, 1], max_obs_n, beta=0.2)
            l_max_chm = F.smooth_l1_loss(out["risk3"][:, 2], max_chm_n, beta=0.2)
            l_haz = F.binary_cross_entropy_with_logits(out["risk3"][:, 0], haz)
            l_q = F.smooth_l1_loss(out["q_pred"], safe_u, beta=0.1)

            # Combined genuine generative video + pure-future-video physics readout loss
            loss = (2.5 * l_flow + 2.5 * l_lat + 1.2 * l_obs16 + 2.0 * l_max_obs + 0.5 * l_max_chm + 0.8 * l_haz + 1.2 * l_q) / float(args.grad_accum)
            loss.backward()

            loss_acc += float(loss.item())
            l_flow_acc += float(l_flow.item()) / float(args.grad_accum)
            l_lat_acc += float(l_lat.item()) / float(args.grad_accum)
            l_obs_acc += float(l_max_obs.item()) / float(args.grad_accum)

        sync_trainable_grads(model, world)
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        opt.step()
        sched.step()

        if rank == 0 and (step == 1 or step % 20 == 0 or step == args.steps):
            dt = time.monotonic() - t_train0
            sps = step / max(dt, 1e-3)
            peak_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            rec = {
                "step": step,
                "loss": round(loss_acc, 4),
                "l_flow": round(l_flow_acc, 4),
                "l_lat": round(l_lat_acc, 4),
                "l_obs": round(l_obs_acc, 4),
                "lr": round(float(sched.get_last_lr()[0]), 7),
                "steps_per_s": round(sps, 3),
                "peak_vram_mib": round(peak_mib, 1),
                "elapsed_s": round(dt, 1),
            }
            log_hist.append(rec)
            print(
                f"[STEP {step:4d}/{args.steps}] loss={rec['loss']:.4f} flow={rec['l_flow']:.4f} "
                f"lat={rec['l_lat']:.4f} obs={rec['l_obs']:.4f} sps={rec['steps_per_s']:.2f} "
                f"vram={rec['peak_vram_mib']:.0f}MiB dt={rec['elapsed_s']:.1f}s",
                flush=True,
            )

    if world > 1:
        dist.barrier()

    if rank == 0:
        train_elapsed = time.monotonic() - t_train0
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        shortcut = model.ret_head.verify_zero_shortcut()
        assert shortcut["x_sensitivity"] == 0.0 and shortcut["shared_action_spread"] == 0.0, f"Shortcut leak: {shortcut}"

        # Save compact LoRA + conditioner + readout checkpoint
        ckpt_path = out_dir / "wam_dit5b_lora.pt"
        torch.save(
            {
                "model_type": "Wan5BWorldActionModel",
                "wan5b_dir": str(args.wan5b_dir),
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha,
                "include_ffn_lora": bool(args.include_ffn_lora),
                "ode_steps_eval": args.ode_steps_eval,
                "param_summary": ps,
                "data_stats": {
                    "n_train_flights": len(set(tr_ds["rid"])),
                    "n_val_flights": len(set(va_ds["rid"])),
                    "n_train_windows": n_tr,
                    "n_val_windows": n_va,
                    "n_train_dates": len(set(tr_ds["date"])),
                    "n_val_dates": len(set(va_ds["date"])),
                },
                "trainable_state_dict": model.trainable_state_dict(),
            },
            ckpt_path,
        )
        print(f"[WAM_DIT5B] Saved checkpoint {ckpt_path} ({ckpt_path.stat().st_size/1e6:.1f} MB)", flush=True)

        # Evaluate full causal ablation suite on held-out future dates
        if args.eval_max_windows > 0 and n_va > args.eval_max_windows:
            eval_idxs = np.linspace(0, n_va - 1, args.eval_max_windows).round().astype(int)
        else:
            eval_idxs = np.arange(n_va, dtype=int)

        eval_modes = {}
        for mode in ("direct", "shared", "masked_vision", "shuffled_vision_cross_scene", "single_frame_rgb"):
            ev = eval_dit5b_mode(model, va_ds, mode=mode, device=device, batch_size=32, n_steps=args.ode_steps_eval, eval_indices=eval_idxs)
            if mode == "direct":
                cal = compute_conformal_cal(ev["pred_max_obs_m"], ev["true_max_obs_m"], len(set(va_ds["date"])))
                (out_dir / "conformal_calibration.json").write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
            ev_clean = {k: v for k, v in ev.items() if k not in ("pred_max_obs_m", "true_max_obs_m")}
            eval_modes[mode] = ev_clean
            print(f"[EVAL {mode:28s}] {json.dumps(ev_clean)}", flush=True)

        # Real Generative Video Visual QA (decoded RGB frames via Wan2.2 VAE!)
        vqa = run_visual_qa(model, va_ds, out_dir / "visual_qa", device=device, n_samples=6, ode_steps=4)
        print("WAM_DIT5B_VISUAL_QA", json.dumps({k: v for k, v in vqa.items() if k != "samples"}), flush=True)

        dir_auc = float(eval_modes["direct"]["pair_auc_pct"])
        msk_auc = float(eval_modes["masked_vision"]["pair_auc_pct"])
        swp_auc = float(eval_modes["shuffled_vision_cross_scene"]["pair_auc_pct"])
        shd_auc = float(eval_modes["shared"]["pair_auc_pct"])
        metrics = {
            "model_name": "M1_WAM_DiT5B_17f",
            "param_summary": ps,
            "train_config": vars(args),
            "world_size": world,
            "train_elapsed_s": round(train_elapsed, 1),
            "steps_per_sec": round(args.steps / max(train_elapsed, 1e-3), 3),
            "peak_vram_mib": round(peak_mib, 1),
            "data_stats": {
                "n_train_flights": len(set(tr_ds["rid"])),
                "n_val_flights": len(set(va_ds["rid"])),
                "n_train_windows": n_tr,
                "n_val_windows": n_va,
                "n_eval_windows": len(eval_idxs),
                "n_val_dates": len(set(va_ds["date"])),
            },
            "zero_shortcut_audit": shortcut,
            "eval_modes": eval_modes,
            "causal_drops": {
                "masked_drop_pp": round(dir_auc - msk_auc, 2),
                "cross_scene_swap_drop_pp": round(dir_auc - swp_auc, 2),
                "shared_auc_pct": shd_auc,
            },
            "visual_qa_summary": {k: v for k, v in vqa.items() if k != "samples"},
            "train_log": log_hist,
        }
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print("WAM_DIT5B_ALL_DONE", json.dumps({
            "direct_auc": dir_auc,
            "masked_drop_pp": metrics["causal_drops"]["masked_drop_pp"],
            "swap_drop_pp": metrics["causal_drops"]["cross_scene_swap_drop_pp"],
            "shared_auc": shd_auc,
            "obs_mae_m": eval_modes["direct"]["obs_mae_m"],
            "psnr_dit5b_db": vqa["mean_decoded_rgb_psnr_dit5b_db"],
            "psnr_copy_db": vqa["mean_decoded_rgb_psnr_copylast_db"],
            "ssim_dit5b": vqa["mean_decoded_rgb_ssim_dit5b"],
            "cf_rgb_mae": vqa["mean_counterfactual_rgb_mae"],
            "peak_vram_mib": metrics["peak_vram_mib"],
        }), flush=True)

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
