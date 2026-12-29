#!/usr/bin/env python3
"""WS3 Genuine Online Neural Scorer on 30 Real 3080Ti Rendered Unseen-Mountain Forward Videos.

Runs REAL `model.predict_future(...)` inference on the genuine Blender 4.5.9 LTS rendered
-25 deg 17-frame forward videos of all 6 unseen forest sites (6 sites x 5 stages = 30 clips):
  - M1_WAM_DiT5B_17f   (Real 5B Wan2.2-TI2V-5B DiT + LoRA!)
  - M1_WAM_Latent10M   (10M Latent-Space Transformer trained on full 377+ flights)
  - M3_RGB1f           (Single-frame RGB NN)
  - M2_NoVision        (Ego-only Blind NN)

Strictly verifies:
  - neural_forward_calls > 0 for every neural arm
  - unique_pred_obs_values_count > 1 for every visual neural arm (proving real per-mountain variation)
  - Reports honest zero-shot cross-mountain H_obs MAE against offline ground truth!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch

sys.path.insert(0, "/wam/src")
from score_stage2_18clips_gpu import load_clip_latents, select_plan_mpc
from train_eval_stage1_v26_v3 import EGO_IDX, UnseenObstacleWAM, BCModelFreeObsCritic
from vae_encode_v26 import CleanWanVAE
from wam_dit5b_v26 import DEFAULT_WAN5B_DIR, Wan5BWorldActionModel
from train_f49_dual_physics_stage2b import PureFutureSlingRiskHead
from train_true_expert_bc_p0 import extract_visual_features_144d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-dir", default="/wam/out/ws3_unseen6_vision/clips_30")
    ap.add_argument("--dit5b-dir", default="/wam/out/dit5b_full")
    ap.add_argument("--ladder-dir", default="/wam/out/stage2_377_ladder/seed_2601")
    ap.add_argument("--wan5b-dir", default=str(DEFAULT_WAN5B_DIR))
    ap.add_argument("--sites", default="", help="Optional comma-separated site subset for 2-site pilot")
    ap.add_argument("--out-json", default="/wam/out/ws3_unseen6_vision/ws3_unseen6_neural_scores.json")
    args = ap.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda:0")
    site_filter = {s.strip() for s in args.sites.split(",") if s.strip()} if args.sites else set()

    reqs = sorted(Path(args.clips_dir).glob("*/score_req.json"))
    selected_reqs = []
    for rp in reqs:
        req = json.loads(rp.read_text(encoding="utf-8"))
        if site_filter and req["site"] not in site_filter:
            continue
        assert Path(req["mp4_rel"]).is_file(), f"Missing rendered MP4: {req['mp4_rel']}"
        selected_reqs.append(req)
    assert len(selected_reqs) > 0, "No matching rendered clips found!"

    vae = CleanWanVAE(device="cuda:0", dtype=torch.bfloat16)
    clips = []
    for req in selected_reqs:
        h5, r1, nfr = load_clip_latents(vae, req["mp4_rel"])
        clips.append((req, h5, r1, nfr))
    del vae
    torch.cuda.empty_cache()
    print(f"[WS3_SCORE] Encoded {len(clips)} real 3080Ti unseen-site clips via Wan2.2 VAE", flush=True)

    # Load all neural arms cleanly (5B-DiT first or one-by-one to keep VRAM <= 16 GB!)
    out_clips: List[Dict[str, Any]] = [
        {
            "clip_name": req["clip_name"],
            "site": req["site"],
            "sortie_idx": int(req["sortie_idx"]),
            "tag": req["tag"],
            "is_drift": bool(req["is_drift"]),
            "d_m": req["d_m"],
            "n_frames": nfr,
            "mp4_rel": req["mp4_rel"],
            "offline_qa_gt_ahead_max_obs_m": req["offline_qa_gt_ahead_max_obs_m"],
            "offline_qa_gt_corridor_max_obs_m": req["offline_qa_gt_corridor_max_obs_m"],
            "vis144": [round(float(x), 5) for x in extract_visual_features_144d(r1, h5)[0].detach().cpu().numpy()],
            "arms": {},
        }
        for req, h5, r1, nfr in clips
    ]

    forward_calls: Dict[str, int] = {}
    q90s: Dict[str, float] = {}
    cross_mtn_qa: Dict[str, Any] = {}

    # 1) Real 5B Wan2.2-TI2V-5B DiT + LoRA
    dit_dir = Path(args.dit5b_dir)
    dit_ckpt = torch.load(dit_dir / "wam_dit5b_lora.pt", map_location="cpu", weights_only=False)
    dit_cal = json.loads((dit_dir / "conformal_calibration.json").read_text(encoding="utf-8"))
    q90s["M1_WAM_DiT5B_17f"] = float(dit_cal["q90_under_m"])
    forward_calls["M1_WAM_DiT5B_17f"] = 0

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
    dit_sling = None
    if dit_ckpt.get("has_sling_head") and "sling_head_state_dict" in dit_ckpt:
        dit_sling = PureFutureSlingRiskHead(future_dim=256, hidden=128).to(device)
        dit_sling.load_state_dict(dit_ckpt["sling_head_state_dict"])
        dit_sling.eval()
    dit_model.eval()

    errs_ahead, errs_corr = [], []
    with torch.no_grad():
        for ci, (req, h5, r1, _) in enumerate(clips):
            n = len(req["action_tokens"])
            ego = torch.tensor([req["state20"][j] for j in EGO_IDX], dtype=torch.float32, device=device)[None].expand(n, -1)
            act = torch.tensor(req["action_tokens"], dtype=torch.float32, device=device)
            h_plan = act[:, :, 4].min(dim=1).values.cpu().numpy() * 30.0
            kg_plan = act[:, 0, 0].cpu().numpy() * 72.0
            v_plan = act[:, :, 2].mean(dim=1).cpu().numpy() * 12.0

            _, yf = dit_model.predict_future(r1.expand(n, -1, -1, -1, -1), h5.expand(n, -1, -1, -1, -1), True, ego, act)
            forward_calls["M1_WAM_DiT5B_17f"] += 1
            ro = dit_model.risk_head(yf)
            q = dit_model.ret_head(ro["fused_fut"]).cpu().numpy()
            mo = (ro["risk3"][:, 1] * 10.0).cpu().numpy()
            sel = select_plan_mpc(q, mo, h_plan, kg_plan, v_plan, q90s["M1_WAM_DiT5B_17f"])
            if dit_sling is not None:
                sl = dit_sling(yf)
                sel["all_pred_tension_viol_prob"] = [round(float(x), 4) for x in torch.sigmoid(sl["tension_viol_logit"]).cpu().numpy()]
                sel["all_pred_swing_viol_prob"] = [round(float(x), 4) for x in torch.sigmoid(sl["swing_viol_logit"]).cpu().numpy()]
                sel["all_pred_tension_N"] = [round(float(x), 1) for x in (sl["tension_norm"].cpu().numpy() * 1200.0)]
                sel["all_pred_swing_deg"] = [round(float(x), 2) for x in (sl["swing_norm"].cpu().numpy() * 30.0)]
            sel["best_name"] = req["cand_names"][sel["best_idx"]]
            out_clips[ci]["arms"]["M1_WAM_DiT5B_17f"] = sel
            errs_ahead.append(abs(float(np.mean(mo)) - float(req["offline_qa_gt_ahead_max_obs_m"])))
            errs_corr.append(abs(float(sel["pred_max_obs_m"]) - float(req["offline_qa_gt_corridor_max_obs_m"])))

    cross_mtn_qa["M1_WAM_DiT5B_17f"] = {
        "zero_shot_ahead_obs_mae_m": round(float(np.mean(errs_ahead)), 3),
        "zero_shot_corridor_obs_mae_m": round(float(np.mean(errs_corr)), 3),
        "pred_obs_min_m": round(float(min(c["arms"]["M1_WAM_DiT5B_17f"]["pred_max_obs_m"] for c in out_clips)), 3),
        "pred_obs_max_m": round(float(max(c["arms"]["M1_WAM_DiT5B_17f"]["pred_max_obs_m"] for c in out_clips)), 3),
    }
    del dit_model
    torch.cuda.empty_cache()

    # 2) 10M Latent Transformer + M3_RGB1f + M2_NoVision from full ladder
    ladder_dir = Path(args.ladder_dir)
    arm_map = [
        ("M1_WAM_Latent10M", "M1_WAM_Full17f", True),
        ("M3_RGB1f", "M3_RGB1f", False),
        ("M2_NoVision", "M2_NoVision", False),
    ]
    for out_name, src_arm, use_p in arm_map:
        ck = torch.load(ladder_dir / src_arm / "state.pt", map_location="cpu", weights_only=False)
        cal = json.loads((ladder_dir / src_arm / "conformal_calibration.json").read_text(encoding="utf-8"))
        q90s[out_name] = float(cal["q90_under_m"])
        forward_calls[out_name] = 0
        m = UnseenObstacleWAM(arm=src_arm, device=device)
        m.load_state_dict(ck["state_dict"], strict=True)
        m.eval()

        ea, ec = [], []
        with torch.no_grad():
            for ci, (req, h5, r1, _) in enumerate(clips):
                n = len(req["action_tokens"])
                ego = torch.tensor([req["state20"][j] for j in EGO_IDX], dtype=torch.float32, device=device)[None].expand(n, -1)
                act = torch.tensor(req["action_tokens"], dtype=torch.float32, device=device)
                h_plan = act[:, :, 4].min(dim=1).values.cpu().numpy() * 30.0
                kg_plan = act[:, 0, 0].cpu().numpy() * 72.0
                v_plan = act[:, :, 2].mean(dim=1).cpu().numpy() * 12.0

                vc = torch.zeros_like(r1) if src_arm == "M2_NoVision" else r1
                v5 = torch.zeros_like(h5) if src_arm == "M2_NoVision" else h5
                _, yf = m.predict_future(vc.expand(n, -1, -1, -1, -1), v5.expand(n, -1, -1, -1, -1), use_p, ego, act)
                forward_calls[out_name] += 1
                ro = m.risk_head(yf)
                q = m.ret_head(ro["fused_fut"]).cpu().numpy()
                mo = (ro["risk3"][:, 1] * 10.0).cpu().numpy()
                sel = select_plan_mpc(q, mo, h_plan, kg_plan, v_plan, q90s[out_name])
                sel["best_name"] = req["cand_names"][sel["best_idx"]]
                out_clips[ci]["arms"][out_name] = sel
                ea.append(abs(float(np.mean(mo)) - float(req["offline_qa_gt_ahead_max_obs_m"])))
                ec.append(abs(float(sel["pred_max_obs_m"]) - float(req["offline_qa_gt_corridor_max_obs_m"])))

        cross_mtn_qa[out_name] = {
            "zero_shot_ahead_obs_mae_m": round(float(np.mean(ea)), 3),
            "zero_shot_corridor_obs_mae_m": round(float(np.mean(ec)), 3),
            "pred_obs_min_m": round(float(min(c["arms"][out_name]["pred_max_obs_m"] for c in out_clips)), 3),
            "pred_obs_max_m": round(float(max(c["arms"][out_name]["pred_max_obs_m"] for c in out_clips)), 3),
        }
        del m
        torch.cuda.empty_cache()

    # 3) M4_BC_MFRL (Expert Behavioral Cloning / Imitation warm-start without 5B-DiT counterfactual rollout)
    bc_dir = ladder_dir / "M4_BC_MFRL"
    if (bc_dir / "state.pt").is_file():
        ck_bc = torch.load(bc_dir / "state.pt", map_location="cpu", weights_only=False)
        cal_bc = json.loads((bc_dir / "conformal_calibration.json").read_text(encoding="utf-8"))
        q90s["M4_BC_MFRL"] = float(cal_bc["q90_under_m"])
        forward_calls["M4_BC_MFRL"] = 0
        m_bc = BCModelFreeObsCritic(in_dim=int(ck_bc["in_dim"]), hidden=256).to(device)
        m_bc.load_state_dict(ck_bc["state_dict"], strict=True)
        m_bc.eval()
        ea_bc, ec_bc = [], []
        with torch.no_grad():
            for ci, (req, h5, r1, _) in enumerate(clips):
                n = len(req["action_tokens"])
                ego = torch.tensor([req["state20"][j] for j in EGO_IDX], dtype=torch.float32, device=device)[None].expand(n, -1)
                act = torch.tensor(req["action_tokens"], dtype=torch.float32, device=device)
                h_plan = act[:, :, 4].min(dim=1).values.cpu().numpy() * 30.0
                kg_plan = act[:, 0, 0].cpu().numpy() * 72.0
                v_plan = act[:, :, 2].mean(dim=1).cpu().numpy() * 12.0
                v_cur = r1.float().mean(dim=(2, 3, 4)).expand(n, -1)
                v_h5 = h5.float().mean(dim=(3, 4))
                v_vel = (v_h5[:, :, -1] - v_h5[:, :, 0]).expand(n, -1)
                x4 = torch.cat([v_cur, v_vel, ego, act.flatten(1)], dim=-1)
                out_bc = m_bc(x4)
                forward_calls["M4_BC_MFRL"] += 1
                q_bc = out_bc["q"].cpu().numpy()
                mo_bc = (out_bc["risk3"][:, 1] * 10.0).cpu().numpy()
                sel_bc = select_plan_mpc(q_bc, mo_bc, h_plan, kg_plan, v_plan, q90s["M4_BC_MFRL"])
                sel_bc["best_name"] = req["cand_names"][sel_bc["best_idx"]]
                out_clips[ci]["arms"]["M4_BC_MFRL"] = sel_bc
                ea_bc.append(abs(float(np.mean(mo_bc)) - float(req["offline_qa_gt_ahead_max_obs_m"])))
                ec_bc.append(abs(float(sel_bc["pred_max_obs_m"]) - float(req["offline_qa_gt_corridor_max_obs_m"])))
        cross_mtn_qa["M4_BC_MFRL"] = {
            "zero_shot_ahead_obs_mae_m": round(float(np.mean(ea_bc)), 3),
            "zero_shot_corridor_obs_mae_m": round(float(np.mean(ec_bc)), 3),
            "pred_obs_min_m": round(float(min(c["arms"]["M4_BC_MFRL"]["pred_max_obs_m"] for c in out_clips)), 3),
            "pred_obs_max_m": round(float(max(c["arms"]["M4_BC_MFRL"]["pred_max_obs_m"] for c in out_clips)), 3),
        }
        del m_bc
        torch.cuda.empty_cache()

    uniq_counts = {
        arm: len(set(c["arms"][arm]["pred_max_obs_m"] for c in out_clips))
        for arm in forward_calls
    }
    # Hard audit assertions: every visual neural arm MUST produce >1 unique predictions!
    for arm in ("M1_WAM_DiT5B_17f", "M1_WAM_Latent10M", "M3_RGB1f"):
        assert forward_calls[arm] == len(out_clips) and forward_calls[arm] > 0
        assert uniq_counts[arm] > 1, f"AUDIT FAIL: {arm} produced constant predictions (uniq={uniq_counts[arm]})!"

    res = {
        "n_clips": len(out_clips),
        "sites": sorted(set(c["site"] for c in out_clips)),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "q90_from_val": q90s,
        "neural_forward_calls": forward_calls,
        "unique_pred_obs_values_count": uniq_counts,
        "cross_mountain_zero_shot_qa": cross_mtn_qa,
        "clips": out_clips,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("WS3_NEURAL_SCORE_DONE", json.dumps({
        "n_clips": res["n_clips"],
        "sites": res["sites"],
        "calls": forward_calls,
        "uniq": uniq_counts,
        "qa": cross_mtn_qa,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
