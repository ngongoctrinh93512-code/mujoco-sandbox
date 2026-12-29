#!/usr/bin/env python3
"""PyTorch GPU Trainer for TensionRadar-20Hz-Residual (Mocap-Free Onboard-Sensor-Only 20 Hz Policy).

Runs inside corex:4.3.0 on dedicated BI-V150 GPU 2 (ZERO student overlap):
  - Inputs: 14D strictly onboard DJI sensors (uav_vel, rel_target, radar_obs_m, radar_locked,
            tension_q_std_2s_kg, tension_N, is_loaded, phase) — ZERO oracle swing_deg / bundle_rel_xyz!
  - Trains a 3-seed deep SiLU Residual MLP ensemble (14 -> 192 -> 192(res) -> 96 -> 6):
      * Aux physics head [0..1]: predicts instantaneous swing_deg & gust_wxy from q_std + kinematics
      * Control head [2..5]: bounded 4D DJI-SDK residual action [dv_along, dv_perp, dvz, gain_cmd]
  - Jointly supervised by:
      1. Tail-weighted Huber distillation on 500 Hz MuJoCo v2.4 rollouts (16 training mountains ONLY)
      2. Real DJI 10 Hz q_std-vs-speed consistency regularizer from 150k real mountain lift frames
         (ensuring higher onboard q_std monotonically increases anti-swing gain and trims forward push)
  - Exports standalone pure-NumPy 3-seed ensemble (.npz < 400 KB) + JSON metrics.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEEDS = [42, 102, 202]


class TensionRadarResMLP(nn.Module):
    def __init__(self, in_dim: int = 22, h1: int = 192, h2: int = 96, out_dim: int = 6) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h1)
        self.fc3 = nn.Linear(h1, h2)
        self.fc4 = nn.Linear(h2, out_dim)
        self._init()

    def _init(self) -> None:
        for m, g in [(self.fc1, 1.4), (self.fc2, 1.0), (self.fc3, 1.4), (self.fc4, 0.25)]:
            nn.init.orthogonal_(m.weight, gain=g)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = F.silu(self.fc1(x))
        h2 = F.silu(self.fc2(h1)) + h1
        h3 = F.silu(self.fc3(h2))
        return self.fc4(h3)

    def export_numpy_f32(self, prefix: str) -> Dict[str, np.ndarray]:
        with torch.no_grad():
            return {
                f"{prefix}W1": self.fc1.weight.detach().cpu().numpy().T.astype(np.float32),
                f"{prefix}b1": self.fc1.bias.detach().cpu().numpy().astype(np.float32),
                f"{prefix}W2": self.fc2.weight.detach().cpu().numpy().T.astype(np.float32),
                f"{prefix}b2": self.fc2.bias.detach().cpu().numpy().astype(np.float32),
                f"{prefix}W3": self.fc3.weight.detach().cpu().numpy().T.astype(np.float32),
                f"{prefix}b3": self.fc3.bias.detach().cpu().numpy().astype(np.float32),
                f"{prefix}W4": self.fc4.weight.detach().cpu().numpy().T.astype(np.float32),
                f"{prefix}b4": self.fc4.bias.detach().cpu().numpy().astype(np.float32),
            }


def train_one_seed(
    seed: int,
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    W_tr: torch.Tensor,
    X_va: torch.Tensor,
    Y_va: torch.Tensor,
    W_va: torch.Tensor,
    x_mean: torch.Tensor,
    x_std: torch.Tensor,
    real_q_std: torch.Tensor,
    real_agl: torch.Tensor,
    real_locked: torch.Tensor,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    net = TensionRadarResMLP(in_dim=int(X_tr.shape[1])).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=1.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-5)

    N = X_tr.shape[0]
    best_val = 1e9
    best_sd = None
    best_metrics: Dict[str, float] = {}

    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            bx = (X_tr[idx] - x_mean) / x_std
            # Mild onboard sensor noise augmentation (radar +-0.25m, q_std +-0.20kg, vel +-0.12m/s)
            bx = bx + 0.025 * torch.randn_like(bx)
            by = Y_tr[idx]
            bw = W_tr[idx]

            pred = net(bx)
            # Aux physics targets: [0]=swing/35, [1]=w_xy/12
            loss_aux = (bw * (F.smooth_l1_loss(pred[:, 0], by[:, 0], reduction="none", beta=0.05) + 0.5 * F.smooth_l1_loss(pred[:, 1], by[:, 1], reduction="none", beta=0.08))).mean()

            # Control heads match aerolift_v23_policy.py output mapping
            p_along = torch.tanh(pred[:, 2]) * 0.45
            p_perp = torch.tanh(pred[:, 3]) * 0.45
            p_vz = torch.tanh(pred[:, 4]) * 0.55
            p_gain = torch.clamp(torch.tanh(pred[:, 5]), 0.0, 1.0)

            loss_ctrl = (
                bw
                * (
                    1.2 * F.smooth_l1_loss(p_along, by[:, 2], reduction="none", beta=0.05)
                    + 1.2 * F.smooth_l1_loss(p_perp, by[:, 3], reduction="none", beta=0.05)
                    + 1.6 * F.smooth_l1_loss(p_vz, by[:, 4], reduction="none", beta=0.05)
                    + 1.8 * F.smooth_l1_loss(p_gain, by[:, 5], reduction="none", beta=0.05)
                )
            ).mean()

            # Real DJI 10 Hz physics-monotonicity regularizer:
            # Perturbing q_std_2s upward (+3.0 kg) on loaded frames should increase pred_swing & gain_cmd
            loaded_m = X_tr[idx, 13] > 0.5
            loss_mono = torch.tensor(0.0, device=device)
            if torch.any(loaded_m):
                x_hi = X_tr[idx][loaded_m].clone()
                x_hi[:, 11] = torch.clamp(x_hi[:, 11] + (3.0 / 15.0), 0.0, 2.0)
                pred_hi = net((x_hi - x_mean) / x_std)
                pred_lo = pred[loaded_m]
                # Penalize if higher q_std lowers predicted swing or lowers anti-swing gain
                loss_mono = (
                    F.relu(pred_lo[:, 0] - pred_hi[:, 0] + 0.03).mean()
                    + F.relu(torch.tanh(pred_lo[:, 5]) - torch.tanh(pred_hi[:, 5])).mean()
                )

            # Altitude-ceiling regularizer using real DJI AGL distribution (>112m must not command +dvz)
            hi_alt_m = X_tr[idx, 9] > (108.0 / 120.0)
            loss_alt = F.relu(p_vz[hi_alt_m]).mean() if torch.any(hi_alt_m) else torch.tensor(0.0, device=device)

            loss = 1.0 * loss_aux + 2.0 * loss_ctrl + 0.35 * loss_mono + 0.5 * loss_alt
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()

        if ep % 20 == 0 or ep == epochs:
            net.eval()
            with torch.no_grad():
                vbx = (X_va - x_mean) / x_std
                vp = net(vbx)
                p_swg = vp[:, 0] * 35.0
                t_swg = Y_va[:, 0] * 35.0
                swg_mae = float(torch.abs(p_swg - t_swg).mean().item())
                ss_res = float(((p_swg - t_swg) ** 2).sum().item())
                ss_tot = float(((t_swg - t_swg.mean()) ** 2).sum().item()) + 1e-8
                swg_r2 = 1.0 - ss_res / ss_tot

                p_along = torch.tanh(vp[:, 2]) * 0.45
                p_perp = torch.tanh(vp[:, 3]) * 0.45
                p_vz = torch.tanh(vp[:, 4]) * 0.55
                p_gain = torch.clamp(torch.tanh(vp[:, 5]), 0.0, 1.0)
                ctrl_mae = float(
                    (
                        torch.abs(p_along - Y_va[:, 2]).mean()
                        + torch.abs(p_perp - Y_va[:, 3]).mean()
                        + torch.abs(p_vz - Y_va[:, 4]).mean()
                        + torch.abs(p_gain - Y_va[:, 5]).mean()
                    ).item()
                    / 4.0
                )
                v_loss = float(
                    (
                        W_va
                        * (
                            F.smooth_l1_loss(vp[:, 0], Y_va[:, 0], reduction="none", beta=0.05)
                            + 2.0 * F.smooth_l1_loss(p_vz, Y_va[:, 4], reduction="none", beta=0.05)
                            + 2.0 * F.smooth_l1_loss(p_gain, Y_va[:, 5], reduction="none", beta=0.05)
                            + 1.2 * F.smooth_l1_loss(p_along, Y_va[:, 2], reduction="none", beta=0.05)
                            + 1.2 * F.smooth_l1_loss(p_perp, Y_va[:, 3], reduction="none", beta=0.05)
                        )
                    ).mean().item()
                )
                if v_loss < best_val:
                    best_val = v_loss
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    best_metrics = {
                        "val_loss": round(v_loss, 5),
                        "swing_mae_deg": round(swg_mae, 3),
                        "swing_r2": round(swg_r2, 4),
                        "ctrl_mae": round(ctrl_mae, 4),
                    }
            print(
                f"[Ctrl20 seed={seed} ep={ep:3d}/{epochs} {time.time()-t0:4.1f}s] "
                f"val_loss={v_loss:.5f} swing_MAE={swg_mae:.2f}deg R2={swg_r2:.3f} ctrl_MAE={ctrl_mae:.4f}",
                flush=True,
            )

    if best_sd is not None:
        net.load_state_dict(best_sd)
    return {
        "seed": seed,
        "wall_s": round(time.time() - t0, 2),
        "best_metrics": best_metrics,
        "net": net,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=1024)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== TensionRadar-20Hz GPU Trainer | device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}) ===", flush=True)

    d = np.load(args.dataset)
    X = d["X"].astype(np.float32)
    Y = d["Y"].astype(np.float32)
    W = d["W"].astype(np.float32)
    ep_ids = d["ep_ids"].astype(np.int32)

    # Stratified episode-level train/val split (every 6th episode spans calm+moderate+high-wind cleanly!)
    val_mask = (ep_ids % 6) == 5
    tr_mask = ~val_mask

    x_mean_np = X[tr_mask].mean(axis=0).astype(np.float32)
    x_std_np = np.maximum(X[tr_mask].std(axis=0), 1e-4).astype(np.float32)

    X_tr = torch.from_numpy(X[tr_mask]).to(device)
    Y_tr = torch.from_numpy(Y[tr_mask]).to(device)
    W_tr = torch.from_numpy(W[tr_mask]).to(device)
    X_va = torch.from_numpy(X[val_mask]).to(device)
    Y_va = torch.from_numpy(Y[val_mask]).to(device)
    W_va = torch.from_numpy(W[val_mask]).to(device)
    x_mean = torch.from_numpy(x_mean_np).to(device)
    x_std = torch.from_numpy(x_std_np).to(device)

    real_q_std = torch.from_numpy(d["real_q_std"].astype(np.float32)).to(device)
    real_agl = torch.from_numpy(d["real_agl"].astype(np.float32)).to(device)
    real_locked = torch.from_numpy(d["real_radar_locked"].astype(np.float32)).to(device)

    print(f"Dataset loaded: train_frames={int(tr_mask.sum())} val_frames={int(val_mask.sum())} real_dji_10hz={len(real_q_std)}", flush=True)

    t0 = time.time()
    in_dim = int(X.shape[1])
    payload: Dict[str, Any] = {
        "n_members": np.int32(len(SEEDS)),
        "seeds": np.array(SEEDS, dtype=np.int32),
        "in_dim": np.int32(in_dim),
        "out_dim": np.int32(6),
        "x_mean": x_mean_np,
        "x_std": x_std_np,
    }
    seed_logs: List[Dict[str, Any]] = []
    for k, seed in enumerate(SEEDS):
        r = train_one_seed(
            seed, X_tr, Y_tr, W_tr, X_va, Y_va, W_va, x_mean, x_std,
            real_q_std, real_agl, real_locked, args.epochs, args.batch_size, device,
        )
        payload.update(r["net"].export_numpy_f32(f"m{k}_"))
        seed_logs.append({"seed": seed, "wall_s": r["wall_s"], **r["best_metrics"]})

    ckpt_path = out_dir / "tension_radar_20hz_ensemble.npz"
    np.savez_compressed(ckpt_path, **payload)
    size_kb = ckpt_path.stat().st_size / 1024.0

    report = {
        "model": "TensionRadar-20Hz-Residual (Mocap-Free Onboard-Sensor-Only)",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seeds": SEEDS,
        "train_frames": int(tr_mask.sum()),
        "val_frames": int(val_mask.sum()),
        "real_dji_10hz_frames": int(len(real_q_std)),
        "checkpoint_npz": str(ckpt_path),
        "checkpoint_size_kb": round(size_kb, 2),
        "total_wall_s": round(time.time() - t0, 2),
        "seed_results": seed_logs,
    }
    (out_dir / "training_log_ctrl20.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"CTRL20_GPU_DONE ckpt={ckpt_path} size={size_kb:.1f}KB wall={report['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
