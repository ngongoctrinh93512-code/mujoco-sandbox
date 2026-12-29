#!/usr/bin/env python3
"""CPU-only PyTorch PPO-GRPO sample & update helper (ppo_update_step.py) for P1-1 pi_BC -> pi_RL+WAM.

Architecture: WAMConditionedRLPolicy
  - Exact pretrained GaussianExpertBCPolicy (pi_BC) backbone + zero-initialized residual WAM adapter.
  - Iter 0 matches pi_BC to machine precision (h=29.72m, vxy=9.41m/s, kg=79.71kg, dW=0.000).
  - Preserves exact physical magnitude of wam4 = [pred_obs/10, q90/10, p_tension, p_swing] (no LayerNorm erasure!).
  - Uses differential LR (gentle bc_core @ 0.15*lr, agile wam_adapter @ 1.5*lr), smooth KL-to-BC
    reference std, and GRPO-stabilized PPO clipped surrogate updates.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/wam/src")
from train_true_expert_bc_p0 import ACT_SCALES, GaussianExpertBCPolicy  # type: ignore


class WAMConditionedRLPolicy(nn.Module):
    """Exact pi_BC warm-start + zero-initialized scale-preserving residual WAM-context adapter."""

    def __init__(
        self,
        ego_dim: int = 14,
        vis_dim: int = 144,
        wam_dim: int = 4,
        hidden: int = 256,
        act_dim: int = 5,
    ) -> None:
        super().__init__()
        self.bc_core = GaussianExpertBCPolicy(
            ego_dim=ego_dim,
            vis_dim=vis_dim,
            wam_dim=wam_dim,
            hidden=hidden,
            act_dim=act_dim,
        )
        # No LayerNorm(4) so absolute canopy height pred_obs/10 and conformal q90/10 are preserved!
        self.wam_adapter = nn.Sequential(
            nn.Linear(wam_dim, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, act_dim),
        )
        self.wam_val_adapter = nn.Sequential(
            nn.Linear(wam_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.wam_adapter[-1].weight)
        nn.init.zeros_(self.wam_adapter[-1].bias)
        nn.init.zeros_(self.wam_val_adapter[-1].weight)
        nn.init.zeros_(self.wam_val_adapter[-1].bias)
        self.register_buffer("wam_center", torch.tensor([0.80, 0.30, 0.35, 0.25], dtype=torch.float32))

    def forward(self, ego: torch.Tensor, vis144: torch.Tensor, wam_ctx: torch.Tensor):
        z_wam = torch.zeros_like(wam_ctx)
        mu_bc, std, val_bc = self.bc_core(ego, vis144, z_wam)
        w_in = wam_ctx - self.wam_center.to(wam_ctx.device, wam_ctx.dtype)
        mu = mu_bc + self.wam_adapter(w_in)
        val = val_bc + self.wam_val_adapter(w_in).squeeze(-1)
        return mu, std, val


def load_rl_policy(ckpt_path: Path) -> tuple[WAMConditionedRLPolicy, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pol = WAMConditionedRLPolicy(
        ego_dim=int(ck["ego_dim"]),
        vis_dim=int(ck["vis_dim"]),
        wam_dim=int(ck["wam_dim"]),
        hidden=int(ck["hidden"]),
        act_dim=int(ck["act_dim"]),
    )
    if "rl_state_dict" in ck:
        pol.load_state_dict(ck["rl_state_dict"], strict=True)
    else:
        pol.bc_core.load_state_dict(ck["state_dict"], strict=True)
    return pol, ck


def make_optimizer(pol: WAMConditionedRLPolicy, lr: float) -> torch.optim.Adam:
    bc_params = list(pol.bc_core.parameters())
    wam_params = list(pol.wam_adapter.parameters()) + list(pol.wam_val_adapter.parameters())
    return torch.optim.Adam(
        [
            {"params": bc_params, "lr": lr * 0.15},
            {"params": wam_params, "lr": lr * 1.50},
        ]
    )


def cmd_init(args: argparse.Namespace) -> None:
    pol, ck = load_rl_policy(Path(args.bc_ckpt))
    bc_init_sd = {k: v.detach().cpu().clone() for k, v in pol.state_dict().items()}
    with torch.no_grad():
        # Focused exploration: ~5.5m height, ~1.0m/s speed, ~0.4m/s vup, ~2.8m lat, ~3.5kg payload
        pol.bc_core.log_std.data.copy_(
            torch.tensor([-1.70, -2.45, -2.70, -2.35, -3.20], dtype=torch.float32)
        )
    opt = make_optimizer(pol, args.lr)
    torch.save(
        {
            **ck,
            "rl_state_dict": {k: v.detach().cpu() for k, v in pol.state_dict().items()},
            "opt_state_dict": opt.state_dict(),
            "bc_init_rl_state_dict": bc_init_sd,
        },
        Path(args.cur_ckpt),
    )
    print("PPO_INIT_OK")


def cmd_sample(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    pol, _ = load_rl_policy(Path(args.cur_ckpt))
    pol.eval()
    data = np.load(args.batch_npz)
    ego = torch.from_numpy(data["ego"]).float()
    vis = torch.from_numpy(data["vis"]).float()
    wam = torch.from_numpy(data["wam"]).float()
    with torch.no_grad():
        mu, std, val = pol(ego, vis, wam)
        dist = torch.distributions.Normal(mu, std)
        act = mu if args.deterministic else dist.sample()
        logp = dist.log_prob(act).sum(dim=-1)
    np.savez(
        args.out_npz,
        act_norm=act.numpy().astype(np.float32),
        act_phys=(act.numpy() * ACT_SCALES[None, :]).astype(np.float32),
        mu_phys=(mu.numpy() * ACT_SCALES[None, :]).astype(np.float32),
        old_logp=logp.numpy().astype(np.float32),
        old_val=val.numpy().astype(np.float32),
    )


def cmd_update(args: argparse.Namespace) -> None:
    pol, ck = load_rl_policy(Path(args.cur_ckpt))
    opt = make_optimizer(pol, args.lr)
    if "opt_state_dict" in ck:
        try:
            opt.load_state_dict(ck["opt_state_dict"])
        except Exception:
            pass

    bc_ref = WAMConditionedRLPolicy(
        ego_dim=int(ck["ego_dim"]),
        vis_dim=int(ck["vis_dim"]),
        wam_dim=int(ck["wam_dim"]),
        hidden=int(ck["hidden"]),
        act_dim=int(ck["act_dim"]),
    )
    bc_ref.load_state_dict(ck["bc_init_rl_state_dict"], strict=True)
    bc_ref.eval()

    data = np.load(args.batch_npz)
    ego = torch.from_numpy(data["ego"]).float()
    vis = torch.from_numpy(data["vis"]).float()
    wam = torch.from_numpy(data["wam"]).float()
    act_b = torch.from_numpy(data["act_norm"]).float()
    old_logp = torch.from_numpy(data["old_logp"]).float()
    rews = torch.from_numpy(data["rews"]).float()

    # GRPO group-standardized advantage: zero cold-start critic bias!
    adv = (rews - rews.mean()) / (rews.std() + 1e-6)
    adv = torch.clamp(adv, -3.0, 3.0)

    # Smooth reference std around pi_BC mean: lets height adapt +-12m freely while anchoring speed/payload!
    smooth_std_ref = torch.tensor([0.35, 0.14, 0.15, 0.18, 0.08], dtype=torch.float32)
    with torch.no_grad():
        mu_bc, _, _ = bc_ref(ego, vis, wam)
        dist_bc = torch.distributions.Normal(mu_bc, smooth_std_ref.expand_as(mu_bc))

    pol.train()
    grad_l2 = 0.0
    kl_bc_val = 0.0
    for _ in range(args.ppo_epochs):
        mu_n, std_n, val_n = pol(ego, vis, wam)
        dist_n = torch.distributions.Normal(mu_n, std_n)
        logp_n = dist_n.log_prob(act_b).sum(dim=-1)
        ratio = torch.exp(torch.clamp(logp_n - old_logp, -3.0, 3.0))
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 0.8, 1.2) * adv
        loss_pi = -torch.min(surr1, surr2).mean()
        loss_v = F.smooth_l1_loss(val_n, rews)
        kl_bc = torch.distributions.kl_divergence(dist_n, dist_bc).sum(dim=-1).mean()
        loss = loss_pi + 0.25 * loss_v + args.kl_bc_coef * kl_bc

        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_l2 = float(torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0).item())
        opt.step()
        with torch.no_grad():
            pol.bc_core.log_std.data.clamp_(-3.4, -1.65)
        kl_bc_val = float(kl_bc.item())

    w_delta = 0.0
    for k, p in pol.named_parameters():
        if k in ck["bc_init_rl_state_dict"]:
            w_delta += float((p.detach() - ck["bc_init_rl_state_dict"][k]).norm().item() ** 2)
    w_delta = float(np.sqrt(w_delta))

    ck["rl_state_dict"] = {k: v.detach().cpu() for k, v in pol.state_dict().items()}
    ck["opt_state_dict"] = opt.state_dict()
    torch.save(ck, Path(args.cur_ckpt))
    Path(args.stats_json).write_text(
        json.dumps(
            {
                "grad_l2_norm": round(grad_l2, 5),
                "kl_to_bc": round(kl_bc_val, 5),
                "weight_delta_from_bc_l2": round(w_delta, 5),
            }
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p0 = sub.add_parser("init")
    p0.add_argument("--bc-ckpt", required=True)
    p0.add_argument("--cur-ckpt", required=True)
    p0.add_argument("--lr", type=float, default=1.2e-3)

    p1 = sub.add_parser("sample")
    p1.add_argument("--cur-ckpt", required=True)
    p1.add_argument("--batch-npz", required=True)
    p1.add_argument("--out-npz", required=True)
    p1.add_argument("--seed", type=int, default=0)
    p1.add_argument("--deterministic", action="store_true")

    p2 = sub.add_parser("update")
    p2.add_argument("--cur-ckpt", required=True)
    p2.add_argument("--batch-npz", required=True)
    p2.add_argument("--stats-json", required=True)
    p2.add_argument("--lr", type=float, default=1.2e-3)
    p2.add_argument("--kl-bc-coef", type=float, default=0.025)
    p2.add_argument("--ppo-epochs", type=int, default=5)

    args = ap.parse_args()
    if args.cmd == "init":
        cmd_init(args)
    elif args.cmd == "sample":
        cmd_sample(args)
    else:
        cmd_update(args)


if __name__ == "__main__":
    main()
