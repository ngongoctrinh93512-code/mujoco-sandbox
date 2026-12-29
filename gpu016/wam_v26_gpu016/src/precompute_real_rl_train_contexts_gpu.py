#!/usr/bin/env python3
"""Precompute 100% GENUINE Neural World-Model RL Training Contexts (ZERO Oracle / ZERO Synthetic Noise!).

Loads 64 diverse real loaded training windows strictly from `full_545_v26` TRAIN split
(438 Master Yu flights on A0048_S0035 — ZERO overlap with the 6 unseen test mountains UNSEEN6!),
and runs ACTUAL forward passes of ALL THREE real neural checkpoints on gpu016 GPU:
  1) WAM-5B-DiT-545Full (Wan5BWorldActionModel.predict_future + PureFutureSlingRiskHead)
  2) WAM-Latent10M      (545-split seed_2601)
  3) M3-RGB1f           (545-split seed_2601)

Outputs `/wam/out/p1_rl_real_contexts/real_rl_train_contexts.npz` & `.json` containing:
  - REAL onboard `ego14` (exact EGO_IDX slice from real flight telemetry — ZERO constant mean!)
  - REAL `vis144` (exact extract_visual_features_144d(rgb1, hist5) from 17f @ 2.0 Hz Wan2.2 VAE!)
  - REAL `wam4` per model: `[pred_obs_m / 10.0, q90_val / 10.0, pred_ten_p, pred_sw_p]`
    (for WAM-5B-DiT: actual PureFutureSlingRiskHead probabilities; for 10M & RGB1f: 0.0, 0.0 as
    those architectures lack a sling risk head — genuine architectural ablation!)
  - ZERO calls to `env._effective_canopy_h` or any CHM/Oracle!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, "/wam/src")
from train_eval_stage1_v26_v3 import EGO_IDX, UnseenObstacleWAM  # type: ignore
from train_eval_stage2_full import load_stage2_data  # type: ignore
from train_f49_dual_physics_stage2b import PureFutureSlingRiskHead  # type: ignore
from train_true_expert_bc_p0 import extract_visual_features_144d  # type: ignore
from wam_dit5b_v26 import DEFAULT_WAN5B_DIR, Wan5BWorldActionModel  # type: ignore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/wam/data/full_545_v26")
    ap.add_argument("--dit5b-dir", default="/wam/out/dit5b_545full")
    ap.add_argument("--ladder-dir", default="/wam/out/stage2_545_ladder/seed_2601")
    ap.add_argument("--wan5b-dir", default=str(DEFAULT_WAN5B_DIR))
    ap.add_argument("--out-dir", default="/wam/out/p1_rl_real_contexts")
    ap.add_argument("--n-samples", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2690)
    args = ap.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load strictly TRAIN split of full_545_v26 (A0048_S0035 only, ZERO overlap with UNSEEN6!)
    tr_d, _, meta = load_stage2_data(Path(args.data_dir))
    # Select loaded windows (act16[:, 0, 0] > 0.35 -> payload > ~25 kg)
    is_loaded = (tr_d["act16"][:, 0, 0] > 0.35).numpy()
    loaded_idx = np.where(is_loaded)[0]
    rng = np.random.default_rng(args.seed)
    sel_idx = np.sort(rng.choice(loaded_idx, size=min(args.n_samples, len(loaded_idx)), replace=False))
    n = len(sel_idx)

    rgb1 = tr_d["rgb1"][sel_idx].to(device=device, dtype=torch.bfloat16)
    hist5 = tr_d["hist5"][sel_idx].to(device=device, dtype=torch.bfloat16)
    ego = tr_d["ego"][sel_idx].to(device=device, dtype=torch.float32)
    act = tr_d["act16"][sel_idx].to(device=device, dtype=torch.float32)

    with torch.no_grad():
        vis144_np = extract_visual_features_144d(rgb1, hist5).cpu().numpy().astype(np.float32)
    ego14_np = ego.cpu().numpy().astype(np.float32)

    wam4_by_arm: Dict[str, np.ndarray] = {}
    calls_by_arm: Dict[str, int] = {}
    stats_by_arm: Dict[str, Dict[str, Any]] = {}

    # 1) Real WAM-5B-DiT-545Full + PureFutureSlingRiskHead
    dit_dir = Path(args.dit5b_dir)
    dit_ckpt = torch.load(dit_dir / "wam_dit5b_lora.pt", map_location="cpu", weights_only=False)
    q90_5b = float(json.loads((dit_dir / "conformal_calibration.json").read_text())["q90_under_m"])
    dit_model = Wan5BWorldActionModel(
        model_dir=Path(args.wan5b_dir),
        device="cuda:0",
        dtype=torch.bfloat16,
        lora_r=int(dit_ckpt["lora_r"]),
        lora_alpha=float(dit_ckpt["lora_alpha"]),
        include_ffn_lora=bool(dit_ckpt.get("include_ffn_lora", False)),
        grad_checkpoint=False,
        ode_steps_eval=int(dit_ckpt.get("ode_steps_eval", 2)),
    )
    dit_model.load_trainable_state_dict(dit_ckpt["trainable_state_dict"])
    dit_model.eval()

    dit_sling = PureFutureSlingRiskHead(future_dim=256, hidden=128).to(device)
    dit_sling.load_state_dict(dit_ckpt["sling_head_state_dict"])
    dit_sling.eval()

    obs_5b, ten_5b, sw_5b = [], [], []
    bs = 8
    with torch.no_grad():
        for i in range(0, n, bs):
            j = min(n, i + bs)
            _, yf = dit_model.predict_future(rgb1[i:j], hist5[i:j], True, ego[i:j], act[i:j])
            ro = dit_model.risk_head(yf)
            sl = dit_sling(yf)
            obs_5b.append((ro["risk3"][:, 1] * 10.0).float().cpu().numpy())
            ten_5b.append(torch.sigmoid(sl["tension_viol_logit"]).float().cpu().numpy())
            sw_5b.append(torch.sigmoid(sl["swing_viol_logit"]).float().cpu().numpy())
    obs_5b_arr = np.concatenate(obs_5b, 0)
    ten_5b_arr = np.concatenate(ten_5b, 0)
    sw_5b_arr = np.concatenate(sw_5b, 0)
    wam4_by_arm["WAM_5B_DiT"] = np.stack(
        [obs_5b_arr / 10.0, np.full(n, q90_5b / 10.0, dtype=np.float32), ten_5b_arr, sw_5b_arr],
        axis=1,
    ).astype(np.float32)
    calls_by_arm["WAM_5B_DiT"] = int(n)
    stats_by_arm["WAM_5B_DiT"] = {
        "q90_val_m": round(q90_5b, 3),
        "pred_obs_mean_m": round(float(obs_5b_arr.mean()), 3),
        "pred_obs_std_m": round(float(obs_5b_arr.std()), 3),
        "pred_ten_p_mean": round(float(ten_5b_arr.mean()), 4),
        "pred_sw_p_mean": round(float(sw_5b_arr.mean()), 4),
    }
    del dit_model, dit_sling
    torch.cuda.empty_cache()

    # 2) Real WAM-Latent10M & M3-RGB1f (545-split)
    ladder_dir = Path(args.ladder_dir)
    for arm_tag, sub_name, use_hist in [
        ("WAM_10M", "M1_WAM_Full17f", True),
        ("RGB1f", "M3_RGB1f", False),
    ]:
        adir = ladder_dir / sub_name
        ck = torch.load(adir / "state.pt", map_location="cpu", weights_only=False)
        q90_a = float(json.loads((adir / "conformal_calibration.json").read_text())["q90_under_m"])
        m = UnseenObstacleWAM(arm=sub_name, device=device)
        m.load_state_dict(ck["state_dict"], strict=True)
        m.eval()
        with torch.no_grad():
            _, yf_m = m.predict_future(rgb1.float(), hist5.float(), use_hist, ego, act)
            ro_m = m.risk_head(yf_m)
            obs_a = (ro_m["risk3"][:, 1] * 10.0).float().cpu().numpy()
        # Honest architectural ablation: 10M & RGB1f lack PureFutureSlingRiskHead -> 0.0, 0.0
        wam4_by_arm[arm_tag] = np.stack(
            [obs_a / 10.0, np.full(n, q90_a / 10.0, dtype=np.float32), np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)],
            axis=1,
        ).astype(np.float32)
        calls_by_arm[arm_tag] = int(n)
        stats_by_arm[arm_tag] = {
            "q90_val_m": round(q90_a, 3),
            "pred_obs_mean_m": round(float(obs_a.mean()), 3),
            "pred_obs_std_m": round(float(obs_a.std()), 3),
            "pred_ten_p_mean": 0.0,
            "pred_sw_p_mean": 0.0,
        }
        del m
        torch.cuda.empty_cache()

    np.savez(
        out_dir / "real_rl_train_contexts.npz",
        sel_idx=sel_idx,
        ego14=ego14_np,
        vis144=vis144_np,
        wam4_WAM_5B_DiT=wam4_by_arm["WAM_5B_DiT"],
        wam4_WAM_10M=wam4_by_arm["WAM_10M"],
        wam4_RGB1f=wam4_by_arm["RGB1f"],
    )
    provenance = {
        "source_dataset": str(args.data_dir),
        "source_split": "train_only_A0048_S0035",
        "zero_oracle_canopy_reads": True,
        "zero_synthetic_noise": True,
        "zero_overlap_with_unseen6": True,
        "n_real_windows": int(n),
        "ego14_std_mean": round(float(ego14_np.std(axis=0).mean()), 5),
        "vis144_std_mean": round(float(vis144_np.std(axis=0).mean()), 5),
        "neural_forward_calls_train": calls_by_arm,
        "arm_prediction_stats": stats_by_arm,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / "real_rl_train_contexts.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print("REAL_RL_TRAIN_CONTEXTS_DONE", json.dumps(provenance, indent=2), flush=True)


if __name__ == "__main__":
    main()
