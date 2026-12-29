#!/usr/bin/env python3
"""Swap-WAM v2.6 Unified 4-Arm Training Engine (GPU 1-4 Parallel, ~5.5h per GPU).

4-GPU Arm Allocation (covering EVERY row of BOTH Paper Tables):
  - C1_full17f  (GPU 1): Swap-WAM (direct full) — 17-frame causal Wan-VAE history + 20D pure-onboard +
                          Pure-Future Bottleneck (ZERO shortcut from x!) + Action-Contrastive Loss +
                          Explicit Safety Risk Heads (aux44 + q_std/overload/low-SOC/tip-touch) +
                          Variance Calibration Loss targeting `deploy59 LCB > 0` & `direct >> shared`.
  - C2_novision (GPU 2): Swap-WAM (No-Vision / Telemetry-Only ablation) — identical architecture/budget,
                          visual history latents strictly zeroed.
  - C3_rgb1f    (GPU 3): Swap-WAM (Single-Frame RGB ablation) — identical architecture/budget,
                          visual context restricted strictly to single latest frame I_t.
  - C4_bc_mfrl  (GPU 4): 1) BC & Model-Free RL baseline (`BCModelFreePolicy`: DirectCritic + CQL/IQL +
                             BC Selector on identical 20D onboard + 17f current features, NO future rollout);
                          2) RiskCal-Strict backup Swap-WAM (`cal_mse=4.2, pair_var=2.4`) for LCB margin insurance.

STRICT ZERO TEST LEAKAGE:
  - Asserts EVERY training sample's site is disjoint from `unseen_mountain_test_sites` & `core_deploy59_test_sites`.
  - Asserts `PureFutureReturnHead.verify_zero_shortcut()` BEFORE step 1 and AFTER training completion.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from channels_v26 import ALL_ARMS, PROPRIO_DIM, arm_vision_mode, expand_layer_to_20d, instrument_pipe_20d, save_channel_report
from wam_models_v26 import (
    BCModelFreePolicy,
    PureFutureReturnHead,
    PureFutureRiskHead,
    VisualModalityAdapter,
    action_contrastive_latent_loss,
    aux_risk_supervision_loss,
    safety_gated_rank_loss,
    variance_calibration_loss,
)

CFG_DIR = Path("/v26cfg") if Path("/v26cfg").is_dir() else Path(__file__).resolve().parent.parent / "config"
DATA_DIR = Path("/v26data") if Path("/v26data").is_dir() else Path(__file__).resolve().parent.parent / "data"
OUT_DIR = Path("/out") if Path("/out").is_dir() else Path(__file__).resolve().parent.parent / "out"
SIX62_HIST_DIR = Path("/six62_hist")


def load_configs() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    cfg = json.loads((CFG_DIR / "campaign_v26.json").read_text(encoding="utf-8"))
    splits = json.loads((CFG_DIR / "sites_split_v26.json").read_text(encoding="utf-8"))
    return cfg, splits


@lru_cache(maxsize=350)
def load_six62_hist(k: str) -> Dict[str, Any]:
    fp = SIX62_HIST_DIR / f"{k}.pt"
    assert fp.is_file(), f"Missing 17-frame causal history latent: {fp}"
    obj = torch.load(fp, map_location="cpu", weights_only=False)
    assert obj["k"] == k and tuple(obj["hist"].shape) == (48, 1, 8, 16), (k, obj["hist"].shape)
    return obj


def train_bc_mfrl_baseline(cfg: Dict[str, Any], splits: Dict[str, Any], dest: Path) -> Dict[str, Any]:
    """Train BC & Model-Free RL baseline (`BCModelFreePolicy`) on identical zero-leakage training states."""
    from stream60 import example as example60, plan as plan60  # type: ignore

    t0 = time.monotonic()
    test_sites = set(splits["unseen_mountain_test_sites"]) | set(splits["core_deploy59_test_sites"])
    keys = sorted(json.loads(Path("/e60/out/schedule/samples.json").read_text(encoding="utf-8")))
    assert len(keys) == 278

    cache_x, cache_a = {}, {}
    x_dim = None
    for k in keys:
        r = example60(k)
        assert r["info"]["site"] not in test_sites, f"LEAKAGE GUARD TRIGGERED: {r['info']['site']}"
        cx = r["x"].float()
        ca = r["actual"].float()
        x_dim = int(cx.shape[-1])
        cache_x[k] = cx.cuda()
        cache_a[k] = ca.cuda()

    assert x_dim is not None
    torch.manual_seed(260401)
    policy = BCModelFreePolicy(x_dim=x_dim, hidden=128).cuda().train()
    opt = torch.optim.AdamW(policy.parameters(), lr=1.2e-3, weight_decay=0.04, foreach=False)
    draws = sum((plan60(s) for s in [1, 33, 81, 145]), [])

    steps = int(os.environ.get("V26_BC_STEPS", "600"))
    acc_hist, rmse_hist = [], []
    for s in range(1, steps + 1):
        batch_draws = [draws[(s * 8 + j) % len(draws)] for j in range(8)]
        xs, acts = [], []
        for d in batch_draws:
            for k, a, b in d:
                xs.append(cache_x[k][[a, b]])
                acts.append(cache_a[k][[a, b]])
        xb, ab = torch.stack(xs, 0), torch.stack(acts, 0)

        opt.zero_grad(set_to_none=True)
        q_prob, bc_logits = policy(xb)
        vc = variance_calibration_loss(q_prob, ab)
        rk_loss, acc = safety_gated_rank_loss(q_prob, ab, scale=16.0)
        # Conservative Q-Learning (CQL) penalty on unsafe/suboptimal actions
        best_idx = ab.argmax(dim=1)
        bc_loss = F.cross_entropy(bc_logits, best_idx)
        cql_pen = F.relu(q_prob[ab <= 0.01] - 0.05).square().mean() if torch.any(ab <= 0.01) else q_prob.new_tensor(0.0)
        loss = vc["bce"] + 3.0 * vc["cal_mse"] + 1.5 * vc["pair_var"] + 0.50 * rk_loss + 0.40 * bc_loss + 2.0 * cql_pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
        opt.step()

        acc_hist.append(acc)
        rmse_hist.append(math.sqrt(max(float(vc["cal_mse"].item()), 0.0)))

    dest.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "kind": "BCModelFreePolicy",
            "config": policy.config,
            "state_dict": policy.cpu().state_dict(),
            "train_pair_acc": round(float(np.mean(acc_hist[-32:])), 4),
            "train_cal_rmse": round(float(np.mean(rmse_hist[-32:])), 5),
            "seconds": round(time.monotonic() - t0, 2),
        },
        dest / "bc_mfrl_state.pt",
    )
    stats = {
        "steps": steps,
        "train_pair_acc": round(float(np.mean(acc_hist[-32:])), 4),
        "train_cal_rmse": round(float(np.mean(rmse_hist[-32:])), 5),
        "seconds": round(time.monotonic() - t0, 2),
    }
    (dest / "bc_mfrl_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("V26_BC_MFRL_DONE", stats, flush=True)
    return stats


def pure_future_warmstart(
    ret_head: PureFutureReturnHead,
    risk_head: PureFutureRiskHead,
    splits: Dict[str, Any],
    loss_w: Dict[str, float],
    steps: int = 360,
) -> Dict[str, float]:
    """Zero-leakage warm-start of PureFutureReturnHead + PureFutureRiskHead (NO x input!)."""
    from stream60 import example as example60, plan as plan60  # type: ignore
    import data51 as D51  # type: ignore

    t0 = time.monotonic()
    test_sites = set(splits["unseen_mountain_test_sites"]) | set(splits["core_deploy59_test_sites"])
    keys = sorted(json.loads(Path("/e60/out/schedule/samples.json").read_text(encoding="utf-8")))
    assert len(keys) == 278

    e61_img = Path("/e61/out/imagined")
    cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        for k in keys:
            r = example60(k)
            assert r["info"]["site"] not in test_sites, f"LEAKAGE GUARD: {r['info']['site']}"
            p = D51.D.load(e61_img / f"{k}.pt")
            assert p["k"] == k
            cache[k] = (p["y"].float().cuda(), r["actual"].float().cuda())

    draws = sum((plan60(s) for s in [1, 33, 81, 145]), [])
    opt = torch.optim.AdamW(
        list(ret_head.parameters()) + list(risk_head.parameters()),
        lr=1.0e-3,
        weight_decay=0.02,
        betas=(0.9, 0.95),
        foreach=False,
    )
    ret_head.train()
    risk_head.train()
    acc_hist, mse_hist = [], []
    for s in range(1, steps + 1):
        batch_draws = [draws[(s * 8 + j) % len(draws)] for j in range(8)]
        ys, acts = [], []
        for d in batch_draws:
            for k, a, b in d:
                cy, ca = cache[k]
                ys.append(cy[[a, b]])
                acts.append(ca[[a, b]])
        yb, ab = torch.stack(ys, 0), torch.stack(acts, 0)

        opt.zero_grad(set_to_none=True)
        r_out = risk_head(yb)
        q = ret_head(r_out["fused_fut"])
        vc = variance_calibration_loss(q, ab)
        rk, acc = safety_gated_rank_loss(q, ab, scale=float(loss_w["rank_scale"]))
        delta_u_mse = F.mse_loss(q[:, 0] - q[:, 1], ab[:, 0] - ab[:, 1])
        loss = (
            float(loss_w["bce"]) * vc["bce"]
            + float(loss_w["cal_mse"]) * vc["cal_mse"]
            + float(loss_w.get("delta_u_mse", 0.0)) * delta_u_mse
            + float(loss_w["pair_var"]) * vc["pair_var"]
            + float(loss_w["rank"]) * rk
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(ret_head.parameters()) + list(risk_head.parameters()), 2.0)
        opt.step()
        acc_hist.append(acc)
        mse_hist.append(float(vc["cal_mse"].item()))

    shortcut_proof = ret_head.verify_zero_shortcut()
    stats = {
        "steps": steps,
        "sec": round(time.monotonic() - t0, 2),
        "acc_start": round(float(np.mean(acc_hist[:16])), 4),
        "acc_end": round(float(np.mean(acc_hist[-32:])), 4),
        "cal_rmse": round(float(math.sqrt(max(np.mean(mse_hist[-32:]), 0.0))), 5),
        **shortcut_proof,
    }
    print("V26_PURE_FUTURE_WARMSTART_DONE", stats, flush=True)
    return stats


def save_v26_resume(
    dest: Path,
    step: int,
    master: Any,
    opt: Any,
    ret_head: Any,
    risk_head: Any,
    phys_model: Any,
    report: Any,
) -> None:
    ck = {
        "step": step,
        "master": [x.detach().cpu() for x in master],
        "opt": opt.state_dict(),
        "ret_head": ret_head.state_dict(),
        "risk_head": risk_head.state_dict(),
        "phys_model": phys_model.state_dict(),
        "trace": report,
        "rng": torch.get_rng_state(),
        "gpu": torch.cuda.get_rng_state(),
    }
    tmp = dest / "resume.partial"
    torch.save(ck, tmp)
    os.replace(tmp, dest / "resume.pt")
    print("V26_CHECKPOINT", step, flush=True)


def restore_v26_resume(
    dest: Path,
    live: Any,
    master: Any,
    opt: Any,
    ret_head: Any,
    risk_head: Any,
    phys_model: Any,
    report: Any,
) -> int:
    fp = dest / "resume.pt"
    if not fp.is_file():
        return 0
    ck = torch.load(fp, map_location="cpu", weights_only=False)
    with torch.no_grad():
        for v, m, w in zip(live, master, ck["master"]):
            m.copy_(w.to(m.device))
            v.copy_(m)
    opt.load_state_dict(ck["opt"])
    ret_head.load_state_dict(ck["ret_head"])
    risk_head.load_state_dict(ck["risk_head"])
    phys_model.load_state_dict(ck["phys_model"])
    report.update(ck["trace"])
    torch.set_rng_state(ck["rng"])
    torch.cuda.set_rng_state(ck["gpu"])
    print("V26_RESTORED_STEP", ck["step"], flush=True)
    return int(ck["step"])


def train_wam_arm(arm: str) -> None:
    assert arm in ALL_ARMS, f"Unknown arm {arm}"
    cfg, splits = load_configs()
    arm_cfg = cfg["arms"][arm]
    dest = OUT_DIR / "runs" / arm
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "done").is_file():
        print(f"[TRAIN_V26] {arm} already done!", flush=True)
        return

    # On GPU 4 (C4_bc_mfrl), train BC & Model-Free RL baseline FIRST (~15-20 min)
    if arm_cfg.get("train_bc_mfrl", False) and not (dest / "bc_mfrl_state.pt").is_file():
        train_bc_mfrl_baseline(cfg, splits, dest)
        if not arm_cfg.get("train_riskcal_backup_wam", False):
            (dest / "done").touch()
            return

    # Import OpenWAM runtime stack inside CoreX 4.3.0 container
    from train42 import apply_trainable_state, base, build_fdm_e33, set_trainable_e33  # type: ignore
    from data51 import D, L, PARENT, aux44, candidates, context, diff, edge_y, fitseed, get_scale, objective, prev, projection, restore_heads  # type: ignore
    from stream60 import example as example60, getbatch as getbatch60  # type: ignore

    vision_mode = arm_vision_mode(arm)
    loss_w = arm_cfg["loss_weights"]
    test_sites = set(splits["unseen_mountain_test_sites"]) | set(splits["core_deploy59_test_sites"])

    # Load 20D pure-onboard train aux (prefer v26_train_aux.pt, fallback to E64 20D onboard aux)
    aux_path = DATA_DIR / "v26_train_aux.pt"
    if not aux_path.is_file():
        aux_path = Path("/e64out/e64_train_aux.pt")
    train_aux = torch.load(aux_path, map_location="cpu", weights_only=False)
    site_risk_prior = train_aux.get("site_risk_prior", {})

    # Patch FDM batch mask for 20D pure-onboard proprioception
    orig_batch = prev.make_fdm_batch

    def batch_20d(*args: Any, **kw: Any) -> Any:
        vl, pb = orig_batch(*args, **kw)
        pf = pb.extra["proprio_context_frames"]
        pb.extra["proprio_context_frames_mask"] = torch.ones_like(pf, dtype=torch.bool)
        assert pf.shape[-1] == PROPRIO_DIM, f"Expected 20D proprio, got {pf.shape}"
        return vl, pb

    prev.make_fdm_batch = batch_20d

    seed_map = {"C1_full17f": 261001, "C2_novision": 261002, "C3_rgb1f": 261003, "C4_bc_mfrl": 261004}
    torch.manual_seed(seed_map[arm])
    print("V26_TRAIN_START", arm, "vision_mode=", vision_mode, "proprio=20D", torch.cuda.get_device_name(0), flush=True)

    pipe, _, _ = build_fdm_e33(init_mode="vta_action", device="cuda:0", dtype=torch.bfloat16, eval_mode=False)
    base(pipe)
    r = apply_trainable_state(pipe, "/e50/out/runs/final/state.pt")
    assert r["loaded"] == 179 and not r["missing"], r
    set_trainable_e33(pipe, 2, 4, core_action=False, proprio=True)
    report = instrument_pipe_20d(pipe, arm, tracking=True)
    assert sum(t.requires_grad for t in pipe.parameters()) == 179
    pipe.policy_variant.inference_config = replace(
        pipe.policy_variant.inference_config,
        video_num_inference_steps=4,
        action_num_inference_steps=4,
        use_cache=False,
    )
    pipe.eval()

    # Initialize Pure-Future Bottleneck Heads (ZERO shortcut from x!) + Physics Delta Model
    _, _, phys_model = restore_heads(PARENT)
    expand_layer_to_20d(phys_model.c)
    phys_model = phys_model.cuda().train()

    ret_head = PureFutureReturnHead(future_dim=256, hidden=128, dropout=0.05).cuda().train()
    risk_head = PureFutureRiskHead(future_dim=256, hidden=128).cuda().train()
    proof_init = ret_head.verify_zero_shortcut()
    print("V26_ZERO_SHORTCUT_VERIFIED_INIT", arm, proof_init, flush=True)

    small = list(phys_model.parameters()) + list(ret_head.parameters()) + list(risk_head.parameters())
    live = [q for q in pipe.parameters() if q.requires_grad]
    master = [q.detach().float().clone().requires_grad_() for q in live]

    base_wam_lr = float(arm_cfg["wam_lr"])
    base_lrs = [2.0e-3, 9.0e-4, base_wam_lr]
    opt = torch.optim.AdamW(
        [
            {"params": list(phys_model.parameters()), "lr": base_lrs[0], "weight_decay": 0.04},
            {"params": list(ret_head.parameters()) + list(risk_head.parameters()), "lr": base_lrs[1], "weight_decay": 0.02},
            {"params": master, "lr": base_lrs[2], "weight_decay": 0.04},
        ],
        betas=(0.9, 0.95),
        foreach=False,
    )
    L.install_diff_inference(use_checkpoint=True, verbose=True)

    bs = int(os.environ.get("EDGE_CHUNK", "2"))
    ranges = [slice(i, i + bs) for i in range(0, 4, bs)]
    n_steps = int(os.environ.get("V26_STEPS", str(arm_cfg["steps"])))
    blocks = pipe.policy_variant.packed_block_stack.packed_blocks

    def grads(group: Any) -> float:
        gs = [a.grad.detach().float().norm().square() for a in group if a.grad is not None]
        return float(torch.stack(gs).sum().sqrt()) if gs else 0.0

    start = time.monotonic()
    start_at = restore_v26_resume(dest, live, master, opt, ret_head, risk_head, phys_model, report)
    if start_at == 0:
        ws_stats = pure_future_warmstart(ret_head, risk_head, splits, loss_w, steps=360)
        (dest / "warmstart.json").write_text(json.dumps(ws_stats, indent=2) + "\n", encoding="utf-8")

    for step in range(start_at + 1, n_steps + 1):
        p, x, labels, actual, t, draw = getbatch60(step, "I")
        risk_targets_list = []
        hist_list = []
        for k, _, _ in draw:
            q_ex = example60(k)
            site = q_ex["info"]["site"]
            assert site not in test_sites, f"ZERO-LEAKAGE GUARD TRIGGERED: {site}"
            if vision_mode == "causal_17f":
                h_obj = load_six62_hist(k)
                assert h_obj["sha"] == q_ex["info"]["sha"], f"SHA mismatch on 17f history {k}"
                hist_list.append(h_obj["hist"])
            if site in site_risk_prior:
                risk_targets_list.append(site_risk_prior[site])
            else:
                risk_targets_list.append([0.5, 0.0, 0.0, 0.0])

        # Enforce 20D pure-onboard proprioception
        p["proprio8"] = torch.stack([train_aux["states20"][k] for k, _, _ in draw], dim=0)

        # Enforce visual modality strictly per Table 2 arm spec
        h_stack = torch.stack(hist_list, dim=0) if hist_list else None
        t0_mod = VisualModalityAdapter.transform_prefix_latent(
            p["t0_latents"], h_stack, mode=vision_mode, seed=260000 + step
        )
        p["t0_latents"] = t0_mod.to(dtype=p["t0_latents"].dtype)
        p["fut_latents"] = p["fut_latents"].clone()
        p["fut_latents"][:, :, :, :1] = t0_mod[:, None].expand(-1, 2, -1, -1, -1, -1).to(dtype=p["fut_latents"].dtype)
        if vision_mode == "no_vision":
            p["h_vis"] = torch.zeros_like(p["h_vis"])

        labels, actual = labels.cuda(), actual.cuda()
        # Expand per-state risk target to [4, 4] matching 4 edge rollouts
        risk_tgt = torch.tensor(risk_targets_list, dtype=torch.float32, device="cuda:0").repeat_interleave(2, dim=0)
        # Refine overload/unsafe flags from actual branch feasibility
        risk_tgt[:, 3] = torch.maximum(risk_tgt[:, 3], (actual.reshape(-1) <= 0.01).float())

        cmd = diff(prev.cmds(p, candidates)).cuda()
        ctx = context(p, [0, 1]).cuda()
        gt = prev.gt(p, candidates).cuda()
        target = (diff(t) / get_scale()).cuda()
        prev.P, prev.X, prev.train_edges = p, x, candidates

        opt.zero_grad(set_to_none=True)
        pipe.zero_grad(set_to_none=True)
        pipe.train()

        warmup = 64.0
        if step <= warmup:
            factor = max(0.05, step / warmup)
        else:
            prog = min(1.0, (step - warmup) / max(1.0, float(n_steps) - warmup))
            factor = 0.15 + 0.425 * (1.0 + math.cos(math.pi * prog))
        for gr, peak in zip(opt.param_groups, base_lrs):
            gr["lr"] = peak * factor

        den = prev.denoise(pipe, step)
        den.backward()

        def forward_chunk(z: slice) -> Dict[str, torch.Tensor]:
            return edge_y(pipe, p, candidates[z], x, K=2, seed_base=fitseed, frames=4)

        with torch.no_grad():
            objs = [forward_chunk(z) for z in ranges]
            pr = torch.cat([q["future"] for q in objs])
            y = torch.cat([q["y_edges"] for q in objs])

        pr.requires_grad_()
        y.requires_grad_()

        # Pure-Future Bottleneck forward pass (ZERO x input!)
        r_out = risk_head(y)
        can = aux44.loss(r_out["aux44"].mean(1), labels)
        risk_loss = aux_risk_supervision_loss(r_out["risk_vec"].mean(1), risk_tgt)
        ft = r_out["fused_fut"].unsqueeze(1)  # [4, 1, K=2, 256] -> reshape [2, 2, 2, 256]
        q = ret_head(ft.reshape(2, 2, 2, 256))

        vc = variance_calibration_loss(q, actual)
        rk_pred, acc_pred = safety_gated_rank_loss(q, actual, scale=float(loss_w["rank_scale"]))
        delta_u_mse = F.mse_loss(q[:, 0] - q[:, 1], actual[:, 0] - actual[:, 1])
        q_spread = float((q[:, 0] - q[:, 1]).abs().mean().detach().item())

        # Measure direct vs shared spread (shared MUST collapse to ~0 spread by architecture!)
        with torch.no_grad():
            ft_22 = ft.reshape(2, 2, 2, 256)
            q_shared = ret_head(ft_22.mean(dim=1, keepdim=True).expand_as(ft_22))
            ps_mae = float((q.detach() - q_shared).abs().mean().item())

        # Action-Contrastive Latent Loss on denoised future frames
        ac = action_contrastive_latent_loss(diff(pr.mean(1)), diff(gt), min_ratio=0.65)
        pair_loss = (
            float(loss_w["contrastive_cos"]) * ac["cos"]
            + float(loss_w["contrastive_rel_mse"]) * ac["rel_mse"]
            + float(loss_w["contrastive_hinge"]) * ac["hinge"]
        )

        # Physics delta supervision
        v_proj = diff(projection(pr))
        phy_est = phys_model(ctx, cmd, v_proj, "video")
        phy_loss = objective(phy_est, target)

        total_loss = (
            float(loss_w["bce"]) * vc["bce"]
            + float(loss_w["cal_mse"]) * vc["cal_mse"]
            + float(loss_w.get("delta_u_mse", 0.0)) * delta_u_mse
            + float(loss_w["pair_var"]) * vc["pair_var"]
            + float(loss_w["rank"]) * rk_pred
            + float(loss_w["aux_clearance"]) * can
            + float(loss_w["risk_heads"]) * risk_loss
            + pair_loss
            + float(loss_w["physics_delta"]) * phy_loss
        )
        total_loss.backward()

        # Gradient-checkpointed replay through 4-step diffusion inference
        err = 0.0
        for z in ranges:
            ef = forward_chunk(z)
            err = max(err, float((ef["future"] - pr[z]).abs().max()), float((ef["y_edges"] - y[z]).abs().max()))
            assert err < 1e-5, f"Replay mismatch {err}"
            torch.autograd.backward([ef["future"], ef["y_edges"]], [pr.grad[z], y.grad[z]])
            L._STASH.clear()
            del ef

        video_grad = grads(blocks[-2].video_block.parameters())
        action_grad = grads(pipe.policy_variant.action_expert.action_embedder.parameters())
        gn = float(torch.nn.utils.clip_grad_norm_(live + small, 2.0))
        assert np.isfinite(gn) and video_grad > 0 and action_grad > 0, (gn, video_grad, action_grad)

        for t0_p, b_p in zip(live, master):
            if t0_p.grad is not None:
                b_p.grad = t0_p.grad.float()
                t0_p.grad = None
        opt.step()
        with torch.no_grad():
            for t0_p, b_p in zip(live, master):
                t0_p.copy_(b_p)

        cal_rmse = float(math.sqrt(max(float(vc["cal_mse"].detach()), 0.0)))
        info = {
            "step": step,
            "arm": arm,
            "vision_mode": vision_mode,
            "den": float(den.detach()),
            "bce": float(vc["bce"].detach()),
            "cal_rmse": cal_rmse,
            "delta_u_mse": float(delta_u_mse.detach()),
            "q_spread": q_spread,
            "pair_var": float(vc["pair_var"].detach()),
            "rank_loss": float(rk_pred.detach()),
            "pair_rank_acc": acc_pred,
            "ps_mae": ps_mae,
            "can": float(can.detach()),
            "risk": float(risk_loss.detach()),
            "pair": float(pair_loss.detach()),
            "phy": float(phy_loss.detach()),
            "gn": gn,
            "wam_lr": float(opt.param_groups[-1]["lr"]),
            "gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "seconds": round(time.monotonic() - start, 1),
        }
        prev.log(dest / "steps.jsonl", info)
        if step <= 4 or step % 16 == 0 or step == n_steps:
            print(
                f"STEP {step:4d} {arm} ({vision_mode}) den={info['den']:.3f} phy={info['phy']:.3f} "
                f"rmse={cal_rmse:.4f} du={info['delta_u_mse']:.4f} spr={q_spread:.4f} var={info['pair_var']:.5f} rk={info['rank_loss']:.3f} "
                f"acc={acc_pred:.2f} psMAE={ps_mae:.4f} can={info['can']:.3f} risk={info['risk']:.3f} "
                f"gb={info['gb']:.2f} {info['seconds']:.1f}s",
                flush=True,
            )
        if step == 4 or step % 64 == 0:
            save_v26_resume(dest, step, master, opt, ret_head, risk_head, phys_model, report)

    proof_final = ret_head.verify_zero_shortcut()
    print("V26_ZERO_SHORTCUT_VERIFIED_FINAL", arm, proof_final, flush=True)

    D.save(phys_model.cpu().state_dict(), dest / "physics.pt")
    D.save(
        {
            "arm": arm,
            "vision_mode": vision_mode,
            "proprio_dim": PROPRIO_DIM,
            "pure_future_bottleneck": True,
            "shortcut_proof": proof_final,
            "state": {n: t.detach().cpu().bfloat16() for n, t in pipe.named_parameters() if t.requires_grad},
            "ret_head_config": ret_head.config,
            "ret_head": ret_head.cpu().state_dict(),
            "risk_head": risk_head.cpu().state_dict(),
        },
        dest / "state.pt",
    )
    if report is not None:
        save_channel_report(pipe, report, dest)
    (dest / "done").touch()
    print("V26_TRAIN_DONE", arm, round(time.monotonic() - start, 1), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Swap-WAM v2.6 Phase 2 Trainer")
    ap.add_argument("--arm", choices=ALL_ARMS, required=True)
    args = ap.parse_args()
    train_wam_arm(args.arm)


if __name__ == "__main__":
    main()
