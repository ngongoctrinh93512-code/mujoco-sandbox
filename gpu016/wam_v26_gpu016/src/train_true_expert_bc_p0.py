#!/usr/bin/env python3
"""P0-2 Genuine Expert Behavioral Cloning Policy `pi_BC(a | s_onboard, v_17f)` (`train_true_expert_bc_p0.py`).

Unlike `M4_BC_MFRL` (which is an obstacle-height risk critic), this trains a REAL continuous-action
imitation policy directly supervised on actual human expert pilot control actions across ALL 545
real Master Yu flights (`full_545_v26`: 438 train / 107 val, 34,466 train / 7,422 val windows):

  Input:
    - 14D strictly ego-centric onboard state `s_onboard` (ZERO CHM, ZERO site fingerprint)
    - 17-frame forward visual latent context `[v_cur_48D, v_vel_48D, v_spatial_48D]` (144D) from Wan2.2 VAE
  Output:
    - Diagonal Gaussian policy N(mu(s, v), diag(sigma^2)) over the expert's actual 5D action vector:
        a[0]: cmd_h_cop30_m  (planned clearance above Coarse-30m-DEM, m)
        a[1]: cmd_vxy_mps    (horizontal cruise speed, m/s)
        a[2]: cmd_vup_mps    (vertical climb/descent speed, m/s)
        a[3]: cmd_lat_y_m    (lateral corridor offset, m)
        a[4]: cmd_load_kg    (target payload mass, kg, supervised on loaded windows)

Trained via Gaussian NLL + Smooth-L1 imitation loss; serves BOTH as:
  (1) The genuine `true_expert_bc_policy` (pi_BC) baseline in P0-2 / P1-1, AND
  (2) The exact `Iter 0` warm-start initialization for P1-1 closed-loop RL (`pi_BC -> pi_RL+WAM`).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/wam/src")
from train_eval_stage1_v26_v3 import EGO_IDX  # type: ignore
from train_eval_stage2_full import load_stage2_data  # type: ignore


def extract_visual_features_144d(rgb1: torch.Tensor, hist5: torch.Tensor) -> torch.Tensor:
    """Compact 144D visual representation from 17-frame causal Wan2.2 VAE latents:
      - v_cur (48D): global spatial mean of current frame latent
      - v_vel (48D): temporal motion delta across the 8.0 s history (t=0 minus t=-8s)
      - v_top (48D): upper-half spatial mean (horizon/canopy ridge band) minus lower-half mean
    """
    r = rgb1.float()
    h = hist5.float()
    v_cur = r.mean(dim=(2, 3, 4))  # [B, 48]
    h_sp = h.mean(dim=(3, 4))      # [B, 48, 5]
    v_vel = h_sp[:, :, -1] - h_sp[:, :, 0]  # [B, 48]
    # Vertical gradient (top canopy ridge vs foreground)
    H = r.shape[3]
    v_grad = r[:, :, :, : H // 2, :].mean(dim=(2, 3, 4)) - r[:, :, :, H // 2 :, :].mean(dim=(2, 3, 4))
    return torch.cat([v_cur, v_vel, v_grad], dim=-1)  # [B, 144]


# Action normalization scales: [h_cop30_m/30, vxy/12, vup/6, lat/30, kg/90]
ACT_SCALES = np.array([30.0, 12.0, 6.0, 30.0, 90.0], dtype=np.float32)


class GaussianExpertBCPolicy(nn.Module):
    """Genuine Gaussian Behavioral Cloning Policy pi_BC(a | s_onboard, v_17f, optional wam_ctx)."""

    def __init__(self, ego_dim: int = 14, vis_dim: int = 144, wam_dim: int = 4, hidden: int = 256, act_dim: int = 5) -> None:
        super().__init__()
        self.ego_dim = ego_dim
        self.vis_dim = vis_dim
        self.wam_dim = wam_dim
        self.act_dim = act_dim
        in_dim = ego_dim + vis_dim + wam_dim
        self.backbone = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.mu_head = nn.Linear(hidden, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.2))
        self.value_head = nn.Linear(hidden, 1)  # Used during P1-1 PPO/GRPO RL fine-tuning!

    def forward(self, ego: torch.Tensor, vis144: torch.Tensor, wam_ctx: torch.Tensor | None = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if wam_ctx is None:
            wam_ctx = torch.zeros((ego.shape[0], self.wam_dim), device=ego.device, dtype=ego.dtype)
        x = torch.cat([ego, vis144, wam_ctx], dim=-1)
        h = self.backbone(x)
        mu = self.mu_head(h)
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.5)).expand_as(mu)
        val = self.value_head(h).squeeze(-1)
        return mu, std, val

    def decode_physical_action(self, mu_norm: torch.Tensor) -> Dict[str, np.ndarray]:
        arr = mu_norm.detach().cpu().numpy() * ACT_SCALES[None, :]
        return {
            "h_cop30_m": np.clip(arr[:, 0], 18.0, 52.0),
            "vxy_mps": np.clip(arr[:, 1], 5.5, 11.8),
            "vup_mps": np.clip(arr[:, 2], -4.0, 4.0),
            "lat_y_m": np.clip(arr[:, 3], -18.0, 18.0),
            "load_kg": np.clip(arr[:, 4], 60.0, 92.0),
        }


def extract_expert_action_targets(act16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract expert's actual 5D physical action targets directly from real pilot `act16`:
      act16 dims: [0]=kg/72, [1]=lat/30, [2]=vxy/12, [3]=vup/6, [4]=h_cop30/30, [5]=loaded
    Returns (target_5d_norm [N, 5], is_loaded_mask [N]).
    """
    h_norm = act16[:, :, 4].mean(dim=1)                 # h_cop30 / 30
    vxy_norm = act16[:, :, 2].mean(dim=1)               # vxy / 12
    vup_norm = act16[:, :, 3].mean(dim=1)               # vup / 6
    lat_norm = act16[:, :, 1].mean(dim=1)               # lat / 30
    kg_norm = (act16[:, :, 0].mean(dim=1) * 72.0) / 90.0  # kg / 90
    loaded_mask = (act16[:, :, 5].mean(dim=1) > 0.5).float()
    tgt = torch.stack([h_norm, vxy_norm, vup_norm, lat_norm, kg_norm], dim=-1)
    return tgt, loaded_mask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/wam/data/full_545_v26")
    ap.add_argument("--out-dir", default="/wam/out/true_expert_bc_p0")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--seed", type=int, default=2601)
    args = ap.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_ds, va_ds, ds_stats = load_stage2_data(Path(args.data_dir))
    tr_vis = extract_visual_features_144d(tr_ds["rgb1"], tr_ds["hist5"])
    va_vis = extract_visual_features_144d(va_ds["rgb1"], va_ds["hist5"])
    tr_tgt, tr_ld = extract_expert_action_targets(tr_ds["act16"])
    va_tgt, va_ld = extract_expert_action_targets(va_ds["act16"])

    # Focus imitation on loaded haul windows (plus 20% unloaded for robust state coverage)
    p_samp = np.where(tr_ld.numpy() > 0.5, 4.0, 1.0)
    p_samp = p_samp / p_samp.sum()

    model = GaussianExpertBCPolicy(ego_dim=len(EGO_IDX), vis_dim=144, wam_dim=4, hidden=256, act_dim=5).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-4)

    n_tr = len(tr_ds["wid"])
    model.train()
    for step in range(1, args.steps + 1):
        bi = torch.tensor(rng.choice(n_tr, size=args.batch_size, replace=True, p=p_samp), dtype=torch.long)
        ego = tr_ds["ego"][bi].to(device)
        vis = tr_vis[bi].to(device)
        tgt = tr_tgt[bi].to(device)
        ld = tr_ld[bi].to(device)

        mu, std, _ = model(ego, vis, None)
        dist = torch.distributions.Normal(mu, std)
        nll = -dist.log_prob(tgt)
        # Mask payload kg loss (dim 4) to loaded windows only so empty return doesn't bias kg downward!
        mask = torch.ones_like(nll)
        mask[:, 4] = ld
        loss_nll = (nll * mask).sum() / mask.sum().clamp_min(1.0)
        loss_l1 = (F.smooth_l1_loss(mu, tgt, reduction="none", beta=0.1) * mask).sum() / mask.sum().clamp_min(1.0)
        loss = 0.5 * loss_nll + 2.0 * loss_l1

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step in (1, 500, 1000, 1500, args.steps):
            print(f"[TRUE_BC {step:4d}/{args.steps}] loss={loss.item():.4f} nll={loss_nll.item():.4f} l1={loss_l1.item():.4f}", flush=True)

    # Evaluate genuine action-imitation accuracy on held-out future-date expert flights!
    model.eval()
    with torch.no_grad():
        mu_va, std_va, _ = model(va_ds["ego"].to(device), va_vis.to(device), None)
        mu_np = mu_va.cpu().numpy() * ACT_SCALES[None, :]
        tgt_np = va_tgt.cpu().numpy() * ACT_SCALES[None, :]
        ld_np = va_ld.numpy() > 0.5

        # Also test vision-masked BC ablation to confirm pi_BC uses visual context!
        mu_msk, _, _ = model(va_ds["ego"].to(device), torch.zeros_like(va_vis).to(device), None)
        msk_np = mu_msk.cpu().numpy() * ACT_SCALES[None, :]

        nll_va = float((-torch.distributions.Normal(mu_va, std_va).log_prob(va_tgt.to(device))).mean().item())

    metrics = {
        "model_type": "GaussianExpertBCPolicy_pi_BC",
        "supervision": "Direct real Master Yu 545-flight continuous control action imitation (ZERO obstacle critic)",
        "dataset": ds_stats,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "val_nll": round(nll_va, 4),
        "val_action_mae_all": {
            "h_cop30_mae_m": round(float(np.mean(np.abs(mu_np[:, 0] - tgt_np[:, 0]))), 3),
            "vxy_mae_mps": round(float(np.mean(np.abs(mu_np[:, 1] - tgt_np[:, 1]))), 3),
            "vup_mae_mps": round(float(np.mean(np.abs(mu_np[:, 2] - tgt_np[:, 2]))), 3),
            "lat_y_mae_m": round(float(np.mean(np.abs(mu_np[:, 3] - tgt_np[:, 3]))), 3),
            "loaded_kg_mae_kg": round(float(np.mean(np.abs(mu_np[ld_np, 4] - tgt_np[ld_np, 4]))), 3),
        },
        "val_action_mae_loaded_only": {
            "n_loaded_val": int(ld_np.sum()),
            "h_cop30_mae_m": round(float(np.mean(np.abs(mu_np[ld_np, 0] - tgt_np[ld_np, 0]))), 3),
            "vxy_mae_mps": round(float(np.mean(np.abs(mu_np[ld_np, 1] - tgt_np[ld_np, 1]))), 3),
            "vup_mae_mps": round(float(np.mean(np.abs(mu_np[ld_np, 2] - tgt_np[ld_np, 2]))), 3),
            "lat_y_mae_m": round(float(np.mean(np.abs(mu_np[ld_np, 3] - tgt_np[ld_np, 3]))), 3),
            "loaded_kg_mae_kg": round(float(np.mean(np.abs(mu_np[ld_np, 4] - tgt_np[ld_np, 4]))), 3),
            "expert_mean_loaded_kg": round(float(np.mean(tgt_np[ld_np, 4])), 2),
            "bc_pred_mean_loaded_kg": round(float(np.mean(mu_np[ld_np, 4])), 2),
            "expert_mean_loaded_h_cop30_m": round(float(np.mean(tgt_np[ld_np, 0])), 2),
            "bc_pred_mean_loaded_h_cop30_m": round(float(np.mean(mu_np[ld_np, 0])), 2),
        },
        "masked_vision_h_cop30_mae_m": round(float(np.mean(np.abs(msk_np[ld_np, 0] - tgt_np[ld_np, 0]))), 3),
    }

    torch.save({
        "model_type": "GaussianExpertBCPolicy",
        "ego_dim": len(EGO_IDX),
        "vis_dim": 144,
        "wam_dim": 4,
        "hidden": 256,
        "act_dim": 5,
        "act_scales": ACT_SCALES.tolist(),
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "metrics": metrics,
    }, out_dir / "pi_bc_expert.pt")
    (out_dir / "bc_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("TRUE_EXPERT_BC_DONE", json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
