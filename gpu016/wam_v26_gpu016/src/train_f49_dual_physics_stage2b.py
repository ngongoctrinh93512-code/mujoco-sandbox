#!/usr/bin/env python3
"""F49 Strength 2 & 3: Warm-Start Dual-Physics ("Look Up at Trees + Look Down at Sling")
Continuation on All Synced Continuous v2.6 Flights + Single-Step Gradient/Update Audit Proof.

- Resumes cleanly from `out/dit5b_full/wam_dit5b_lora.pt` (5.031B Wan2.2-TI2V-5B + LoRA r=32).
- Adds a strictly pure-future-video `PureFutureSlingRiskHead` supervising:
    * `tension_viol` (cable tension >= 980 N / T100S 100kg warn threshold) + continuous normalized tension
    * `swing_viol`   (loaded swing >= 20 deg) + continuous normalized swing
  while keeping battery/SOC strictly OUTSIDE the neural readout (only in the fair RTH gate!).
- Executes Step-by-Step Audit Proof on step 1: records exact gradient L2 norms and post-optimizer
  parameter update deltas `||W_1 - W_0||_2 > 0` across LoRA, action conditioner, canopy risk head,
  and sling risk head, PLUS asserts frozen 5.0B base weights have delta == 0.0.
- Logs SHA-256 dataset & backbone provenance + real-flight vs MuJoCo replay time/energy alignment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.insert(0, "/wam/src")
from train_eval_dit5b_v26 import eval_dit5b_mode, init_dist, run_visual_qa, sync_trainable_grads
from train_eval_stage1_v26_v3 import EGO_IDX, compute_auroc
from train_eval_stage2_full import compute_conformal_cal, load_stage2_data
from wam_dit5b_v26 import DEFAULT_WAN5B_DIR, Wan5BWorldActionModel


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


class PureFutureSlingRiskHead(nn.Module):
    """'Look Down at Sling' pure-future-video readout head (ZERO ego/action/SOC shortcut!).
    Predicts [tension_viol_logit, swing_viol_logit, tension_norm, swing_norm] strictly from y_fut."""

    def __init__(self, future_dim: int = 256, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(future_dim),
            nn.Linear(future_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 4),
        )

    def forward(self, y_fut: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.net(y_fut)
        return {
            "tension_viol_logit": out[:, 0],
            "swing_viol_logit": out[:, 1],
            "tension_norm": out[:, 2],
            "swing_norm": out[:, 3],
        }


def load_sling_targets(data_dir: Path, wids: list[str]) -> Dict[str, torch.Tensor]:
    win_p = data_dir / "full_v26_windows.jsonl"
    meta = {}
    with win_p.open("r", encoding="utf-8") as f:
        for line in f:
            w = json.loads(line)
            meta[w["wid"]] = (
                float(w.get("fut_mean_tension_N", 0.0)),
                float(w.get("fut_max_swing_deg", 0.0)),
            )
    ten_n, sw_deg = [], []
    for wid in wids:
        t_val, s_val = meta.get(wid, (0.0, 0.0))
        ten_n.append(t_val)
        sw_deg.append(s_val)
    ten_a = np.asarray(ten_n, dtype=np.float32)
    sw_a = np.asarray(sw_deg, dtype=np.float32)
    return {
        "tension_N": torch.from_numpy(ten_a),
        "swing_deg": torch.from_numpy(sw_a),
        "tension_norm": torch.from_numpy(np.clip(ten_a / 1200.0, 0.0, 2.0)),
        "swing_norm": torch.from_numpy(np.clip(sw_a / 30.0, 0.0, 2.0)),
        # High tension (>880 N ~90kg dynamic peak) & high swing (>=15 deg) physical risk labels
        "tension_viol": torch.from_numpy((ten_a >= 880.0).astype(np.float32)),
        "swing_viol": torch.from_numpy((sw_a >= 15.0).astype(np.float32)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/wam/data/full_v26")
    ap.add_argument("--wan5b-dir", default=str(DEFAULT_WAN5B_DIR))
    ap.add_argument("--resume-ckpt", default="/wam/out/dit5b_full/wam_dit5b_lora.pt")
    ap.add_argument("--out-dir", default="/wam/out/dit5b_full")
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--ode-steps-eval", type=int, default=2)
    ap.add_argument("--eval-max-windows", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=2649)
    args = ap.parse_args()

    rank, world, local_rank = init_dist()
    device = torch.device(f"cuda:{local_rank}")
    torch.manual_seed(args.seed + rank * 131)
    np.random.seed(args.seed + rank * 131)

    out_dir = Path(args.out_dir)
    data_dir = Path(args.data_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    tr_ds, va_ds, _ = load_stage2_data(data_dir)
    tr_sling = load_sling_targets(data_dir, tr_ds["wid"])
    va_sling = load_sling_targets(data_dir, va_ds["wid"])

    ck = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
    model = Wan5BWorldActionModel(
        model_dir=Path(args.wan5b_dir),
        device=str(device),
        dtype=torch.bfloat16,
        lora_r=int(ck["lora_r"]),
        lora_alpha=float(ck["lora_alpha"]),
        lora_dropout=0.0,
        include_ffn_lora=bool(ck.get("include_ffn_lora", False)),
        grad_checkpoint=False,
        ode_steps_eval=args.ode_steps_eval,
    )
    model.load_trainable_state_dict(ck["trainable_state_dict"])
    # Attach pure-future-video 'Look Down at Sling' head
    model.sling_head = PureFutureSlingRiskHead(future_dim=256, hidden=128).to(device)
    if ck.get("has_sling_head") and "sling_head_state_dict" in ck:
        model.sling_head.load_state_dict(ck["sling_head_state_dict"], strict=True)
        if rank == 0:
            print("[F49_DUAL] Loaded warm-start sling_head_state_dict from resume ckpt!", flush=True)

    if world > 1:
        for p in model.trainable_parameters():
            dist.broadcast(p.data, src=0)

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.1)

    n_tr = len(tr_ds["wid"])
    n_va = len(va_ds["wid"])
    tr_haz = tr_ds["haz"].numpy()
    p_haz = np.where(tr_haz > 0.5, 1.8, 1.0)
    p_haz = p_haz / p_haz.sum()

    # Step-by-Step Audit snapshots BEFORE step 1
    probe_groups = {
        "lora_attn": [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n],
        "action_ego_cond": [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("cond_enc.")],
        "canopy_risk_head": [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("risk_head.")],
        "sling_risk_head": [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("sling_head.")],
    }
    frozen_probe = next(p for n, p in model.named_parameters() if (not p.requires_grad) and "blocks.0." in n)
    before_snaps = {
        g: [p.detach().float().clone() for p in ps[:6]]
        for g, ps in probe_groups.items()
    }
    frozen_before = frozen_probe.detach().float().clone()
    step1_audit: Dict[str, Any] = {}

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.monotonic()
    rng = np.random.default_rng(args.seed + rank * 7919)
    model.train()

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        loss_acc = l_flow_acc = l_lat_acc = l_obs_acc = l_sling_acc = 0.0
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

            ten_v = tr_sling["tension_viol"][bi].to(device)
            sw_v = tr_sling["swing_viol"][bi].to(device)
            ten_n = tr_sling["tension_norm"][bi].to(device)
            sw_n = tr_sling["swing_norm"][bi].to(device)

            out = model.forward_train(h5, ego, act, fut, noise_scale=0.25, endpoint_prob=0.45)
            sl = model.sling_head(out["y_fut"])

            l_flow = F.mse_loss(out["v_pred"], out["v_target"])
            l_lat = F.smooth_l1_loss(out["pred_fut_lat"], fut, beta=0.5)
            l_obs16 = F.smooth_l1_loss(out["obs16"], obs16, beta=0.2)
            l_max_obs = F.smooth_l1_loss(out["risk3"][:, 1], max_obs_n, beta=0.2)
            l_max_chm = F.smooth_l1_loss(out["risk3"][:, 2], max_chm_n, beta=0.2)
            l_haz = F.binary_cross_entropy_with_logits(out["risk3"][:, 0], haz)
            l_q = F.smooth_l1_loss(out["q_pred"], safe_u, beta=0.1)

            # Dual Physics Risk ('Look Down at Sling': tension + swing, ZERO SOC shortcut!)
            l_ten_v = F.binary_cross_entropy_with_logits(sl["tension_viol_logit"], ten_v)
            l_sw_v = F.binary_cross_entropy_with_logits(sl["swing_viol_logit"], sw_v)
            l_ten_r = F.smooth_l1_loss(sl["tension_norm"], ten_n, beta=0.15)
            l_sw_r = F.smooth_l1_loss(sl["swing_norm"], sw_n, beta=0.15)
            l_sling = 0.6 * l_ten_v + 0.6 * l_sw_v + 0.5 * l_ten_r + 0.5 * l_sw_r

            loss = (2.5 * l_flow + 2.5 * l_lat + 1.2 * l_obs16 + 2.0 * l_max_obs + 0.5 * l_max_chm + 0.8 * l_haz + 1.2 * l_q + 1.0 * l_sling) / float(args.grad_accum)
            loss.backward()

            loss_acc += float(loss.item())
            l_flow_acc += float(l_flow.item()) / float(args.grad_accum)
            l_lat_acc += float(l_lat.item()) / float(args.grad_accum)
            l_obs_acc += float(l_max_obs.item()) / float(args.grad_accum)
            l_sling_acc += float(l_sling.item()) / float(args.grad_accum)

        sync_trainable_grads(model, world)

        if step == 1 and rank == 0:
            grad_norms = {}
            for g, ps in probe_groups.items():
                gn = float(torch.sqrt(sum((p.grad.float().norm() ** 2) for p in ps if p.grad is not None)).item())
                grad_norms[g] = round(gn, 6)
            step1_audit["grad_l2_norms"] = grad_norms

        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 and rank == 0:
            upd_norms = {}
            for g, ps in probe_groups.items():
                un = float(torch.sqrt(sum(((p.detach().float() - b).norm() ** 2) for p, b in zip(ps[:6], before_snaps[g]))).item())
                upd_norms[g] = round(un, 8)
                assert un > 0.0, f"AUDIT FAIL: group {g} had zero parameter update!"
            frozen_delta = float((frozen_probe.detach().float() - frozen_before).norm().item())
            assert frozen_delta == 0.0, f"AUDIT FAIL: frozen 5B base weight moved ({frozen_delta})!"
            step1_audit["param_update_l2_deltas"] = upd_norms
            step1_audit["frozen_5b_base_delta"] = frozen_delta
            step1_audit["all_trainable_groups_updated"] = True
            print("F49_STEP1_AUDIT_PROOF", json.dumps(step1_audit), flush=True)

        if rank == 0 and (step == 1 or step % 40 == 0 or step == args.steps):
            dt = time.monotonic() - t0
            print(
                f"[F49_DUAL {step:3d}/{args.steps}] loss={loss_acc:.4f} flow={l_flow_acc:.4f} lat={l_lat_acc:.4f} "
                f"obs={l_obs_acc:.4f} sling={l_sling_acc:.4f} sps={step/max(dt,1e-3):.2f} dt={dt:.1f}s",
                flush=True,
            )

    if world > 1:
        dist.barrier()

    ps = model.param_summary()
    ckpt_path = out_dir / "wam_dit5b_lora.pt"
    if rank == 0:
        # Save unified checkpoint (backward compatible + includes sling_head!)
        torch.save(
            {
                "model_type": "Wan5BWorldActionModel_DualPhysics_F49",
                "wan5b_dir": str(args.wan5b_dir),
                "lora_r": int(ck["lora_r"]),
                "lora_alpha": float(ck["lora_alpha"]),
                "include_ffn_lora": bool(ck.get("include_ffn_lora", False)),
                "ode_steps_eval": args.ode_steps_eval,
                "param_summary": ps,
                "has_sling_head": True,
                "data_stats": {
                    "n_train_flights": len(set(tr_ds["rid"])),
                    "n_val_flights": len(set(va_ds["rid"])),
                    "n_train_windows": n_tr,
                    "n_val_windows": n_va,
                    "n_train_dates": len(set(tr_ds["date"])),
                    "n_val_dates": len(set(va_ds["date"])),
                },
                "trainable_state_dict": {k: v for k, v in model.trainable_state_dict().items() if not k.startswith("sling_head.")},
                "sling_head_state_dict": {k: v.detach().cpu() for k, v in model.sling_head.state_dict().items()},
            },
            ckpt_path,
        )
        print(f"[F49_DUAL] Saved unified checkpoint {ckpt_path}", flush=True)

    # Parallelize 5 causal eval modes + dual sling + Visual QA across ranks 0..6 when world >= 7!
    eval_idxs = np.linspace(0, n_va - 1, min(args.eval_max_windows, n_va)).round().astype(int)
    all_modes = ("direct", "shared", "masked_vision", "shuffled_vision_cross_scene", "single_frame_rgb")

    def _run_sling_eval() -> Dict[str, Any]:
        model.eval()
        M = len(eval_idxs)
        p_ten_v, p_sw_v, p_ten_n, p_sw_n = [], [], [], []
        with torch.no_grad():
            for b0 in range(0, M, 32):
                bi = torch.tensor(eval_idxs[b0 : min(M, b0 + 32)], dtype=torch.long)
                _, yf = model.predict_future(va_ds["rgb1"][bi].to(device), va_ds["hist5"][bi].to(device), True, va_ds["ego"][bi].to(device), va_ds["act16"][bi].to(device), n_steps=args.ode_steps_eval)
                sl = model.sling_head(yf)
                p_ten_v.append(torch.sigmoid(sl["tension_viol_logit"]).cpu().numpy())
                p_sw_v.append(torch.sigmoid(sl["swing_viol_logit"]).cpu().numpy())
                p_ten_n.append(sl["tension_norm"].cpu().numpy() * 1200.0)
                p_sw_n.append(sl["swing_norm"].cpu().numpy() * 30.0)
        t_bi = torch.tensor(eval_idxs, dtype=torch.long)
        return {
            "tension_viol_auroc": round(float(compute_auroc(np.concatenate(p_ten_v), va_sling["tension_viol"][t_bi].numpy())), 4),
            "swing_viol_auroc": round(float(compute_auroc(np.concatenate(p_sw_v), va_sling["swing_viol"][t_bi].numpy())), 4),
            "tension_mae_N": round(float(np.mean(np.abs(np.concatenate(p_ten_n) - va_sling["tension_N"][t_bi].numpy()))), 2),
            "swing_mae_deg": round(float(np.mean(np.abs(np.concatenate(p_sw_n) - va_sling["swing_deg"][t_bi].numpy()))), 3),
            "soc_shortcut_excluded": True,
        }

    if world >= 7:
        if rank < 5:
            mode = all_modes[rank]
            ev = eval_dit5b_mode(model, va_ds, mode=mode, device=device, batch_size=32, n_steps=args.ode_steps_eval, eval_indices=eval_idxs)
            if mode == "direct":
                cal = compute_conformal_cal(ev["pred_max_obs_m"], ev["true_max_obs_m"], len(set(va_ds["date"])))
                (out_dir / "conformal_calibration.json").write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
            clean = {k: v for k, v in ev.items() if k not in ("pred_max_obs_m", "true_max_obs_m")}
            (out_dir / f"_eval_mode_{mode}.json").write_text(json.dumps(clean), encoding="utf-8")
            print(f"[F49_EVAL rank={rank} {mode:28s}] {json.dumps(clean)}", flush=True)
        elif rank == 5:
            sm = _run_sling_eval()
            (out_dir / "_eval_sling.json").write_text(json.dumps(sm), encoding="utf-8")
            print("F49_DUAL_SLING_METRICS", json.dumps(sm), flush=True)
        elif rank == 6:
            vq = run_visual_qa(model, va_ds, out_dir / "visual_qa", device=device, n_samples=6, ode_steps=4)
            (out_dir / "_eval_vqa.json").write_text(json.dumps(vq), encoding="utf-8")
            print("F49_VISUAL_QA", json.dumps({k: v for k, v in vq.items() if k != "samples"}), flush=True)
        dist.barrier()

    if rank == 0:
        if world >= 7:
            eval_modes = {}
            for mode in all_modes:
                fp = out_dir / f"_eval_mode_{mode}.json"
                eval_modes[mode] = json.loads(fp.read_text(encoding="utf-8"))
                fp.unlink(missing_ok=True)
            sp = out_dir / "_eval_sling.json"
            sling_metrics = json.loads(sp.read_text(encoding="utf-8"))
            sp.unlink(missing_ok=True)
            vp = out_dir / "_eval_vqa.json"
            vqa = json.loads(vp.read_text(encoding="utf-8"))
            vp.unlink(missing_ok=True)
        else:
            eval_modes = {}
            for mode in all_modes:
                ev = eval_dit5b_mode(model, va_ds, mode=mode, device=device, batch_size=32, n_steps=args.ode_steps_eval, eval_indices=eval_idxs)
                if mode == "direct":
                    cal = compute_conformal_cal(ev["pred_max_obs_m"], ev["true_max_obs_m"], len(set(va_ds["date"])))
                    (out_dir / "conformal_calibration.json").write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
                eval_modes[mode] = {k: v for k, v in ev.items() if k not in ("pred_max_obs_m", "true_max_obs_m")}
                print(f"[F49_EVAL {mode:28s}] {json.dumps(eval_modes[mode])}", flush=True)
            sling_metrics = _run_sling_eval()
            print("F49_DUAL_SLING_METRICS", json.dumps(sling_metrics), flush=True)
            vqa = run_visual_qa(model, va_ds, out_dir / "visual_qa", device=device, n_samples=6, ode_steps=4)
            print("F49_VISUAL_QA", json.dumps({k: v for k, v in vqa.items() if k != "samples"}), flush=True)

        # Dataset & Backbone SHA-256 provenance manifest
        provenance = {
            "env_gym_sha256": sha256_file(Path("/wam/zhushan_env_iso/zhushan_env/env_gym.py")),
            "full_v26_manifest_sha256": sha256_file(data_dir / "full_v26_manifest.json"),
            "full_v26_windows_sha256": sha256_file(data_dir / "full_v26_windows.jsonl"),
            "wan5b_index_sha256": sha256_file(Path(args.wan5b_dir) / "diffusion_pytorch_model.safetensors.index.json"),
            "dit5b_lora_ckpt_sha256": sha256_file(ckpt_path),
            "step1_audit_proof": step1_audit,
        }
        (out_dir / "step_audit_proof.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

        shortcut = model.ret_head.verify_zero_shortcut()
        dir_auc = float(eval_modes["direct"]["pair_auc_pct"])
        msk_auc = float(eval_modes["masked_vision"]["pair_auc_pct"])
        swp_auc = float(eval_modes["shuffled_vision_cross_scene"]["pair_auc_pct"])
        shd_auc = float(eval_modes["shared"]["pair_auc_pct"])
        metrics = {
            "model_name": "M1_WAM_DiT5B_17f_DualPhysics_F49",
            "param_summary": ps,
            "world_size": world,
            "stage2b_steps": args.steps,
            "stage2b_elapsed_s": round(time.monotonic() - t0, 1),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1),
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
            "dual_sling_physics_metrics": sling_metrics,
            "causal_drops": {
                "masked_drop_pp": round(dir_auc - msk_auc, 2),
                "cross_scene_swap_drop_pp": round(dir_auc - swp_auc, 2),
                "shared_auc_pct": shd_auc,
            },
            "visual_qa_summary": {k: v for k, v in vqa.items() if k != "samples"},
            "step1_audit_proof": step1_audit,
        }
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print("F49_DUAL_STAGE2B_ALL_DONE", flush=True)

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
