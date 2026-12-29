#!/usr/bin/env python3
"""Table 1 GPU Scorer (Updated with REAL 5.055B WAM-5B-DiT + LoRA!) for all 18 genuine 3080Ti clips.

Evaluates:
  - M1_WAM_DiT5B_17f (Real 5.055B Wan2.2-TI2V-5B DiT + LoRA direct)
  - M1_WAM_DiT5B_Masked (vis=0 causal ablation on 5B-DiT)
  - M1_WAM_DiT5B_Swap (cross-clip swap on 5B-DiT)
  - M1_WAM_Full17f (10M Latent Transformer trained on 377+ flights)
  - M1_Masked, M1_CrossSceneSwap
  - M3_RGB1f, M4_BC_MFRL, M2_NoVision
Uses strictly held-out future-date val conformal q90 (0 test-set tuning) and identical Safety-Constrained MPC!
"""
from __future__ import annotations
import argparse, json, sys, cv2, torch, numpy as np
from pathlib import Path

sys.path.insert(0, "/wam/src")
from score_stage2_18clips_gpu import load_clip_latents, select_plan_mpc
from train_eval_stage1_v26_v3 import UnseenObstacleWAM, BCModelFreeObsCritic, EGO_IDX
from vae_encode_v26 import CleanWanVAE
from wam_dit5b_v26 import DEFAULT_WAN5B_DIR, Wan5BWorldActionModel

CLIPS_DIR = Path("/wam/out/stage2_real_vision/clips_18")
DIT5B_DIR = Path("/wam/out/dit5b_full")
LADDER_DIR = Path("/wam/out/stage2_377_ladder/seed_2601")
OUT_JSON = Path("/wam/out/stage2_real_vision/scores_18clips_all_arms.json")


def main() -> None:
    global DIT5B_DIR, LADDER_DIR, OUT_JSON
    ap = argparse.ArgumentParser()
    ap.add_argument("--dit5b-dir", default=str(DIT5B_DIR))
    ap.add_argument("--ladder-dir", default=str(LADDER_DIR))
    ap.add_argument("--out-json", default=str(OUT_JSON))
    args = ap.parse_args()
    DIT5B_DIR = Path(args.dit5b_dir)
    LADDER_DIR = Path(args.ladder_dir)
    OUT_JSON = Path(args.out_json)
    device = torch.device("cuda:0")
    vae = CleanWanVAE(device="cuda:0", dtype=torch.bfloat16)

    reqs = sorted(CLIPS_DIR.glob("*/score_req.json"))
    clips = []
    for req_p in reqs:
        req = json.loads(req_p.read_text(encoding="utf-8"))
        h5, r1, nfr = load_clip_latents(vae, req["mp4_rel"])
        clips.append((req, h5, r1, nfr))
    del vae
    torch.cuda.empty_cache()
    print(f"[SCORE18_5B] Encoded {len(clips)} genuine 3080Ti clips via Wan2.2 VAE", flush=True)

    all_arm_names = (
        "M1_WAM_DiT5B_17f", "M1_WAM_DiT5B_Masked", "M1_WAM_DiT5B_Swap",
        "M1_WAM_Full17f", "M1_Masked", "M1_CrossSceneSwap",
        "M3_RGB1f", "M2_NoVision", "M4_BC_MFRL",
    )
    forward_calls = {k: 0 for k in all_arm_names}
    q90s = {}

    out_clips = [
        {
            "name": req["name"], "regime": req["regime"], "seed": req["seed"],
            "n_frames": nfr, "wind_ms": req["wind_ms"], "gust_amp_ms": req["gust_amp_ms"],
            "pad_b_shift_xy": req["pad_b_shift_xy"], "pad_b_shift_z": req["pad_b_shift_z"],
            "mass_sigma": req["mass_sigma"], "arms": {},
        }
        for req, _, _, nfr in clips
    ]

    # 1) Real 5.055B Wan2.2-TI2V-5B DiT + LoRA
    dit_ck = torch.load(DIT5B_DIR / "wam_dit5b_lora.pt", map_location="cpu", weights_only=False)
    dit_cal = json.loads((DIT5B_DIR / "conformal_calibration.json").read_text(encoding="utf-8"))
    q90s["M1_WAM_DiT5B_17f"] = float(dit_cal["q90_under_m"])
    dit_m = Wan5BWorldActionModel(
        model_dir=DEFAULT_WAN5B_DIR, device="cuda:0", dtype=torch.bfloat16,
        lora_r=int(dit_ck["lora_r"]), lora_alpha=float(dit_ck["lora_alpha"]),
        lora_dropout=0.0, include_ffn_lora=bool(dit_ck.get("include_ffn_lora", False)),
        grad_checkpoint=False, ode_steps_eval=int(dit_ck.get("ode_steps_eval", 2)),
    )
    dit_m.load_trainable_state_dict(dit_ck["trainable_state_dict"])
    dit_m.eval()

    with torch.no_grad():
        for ci, (req, h5, r1, _) in enumerate(clips):
            sw_idx = (ci + 7) % len(clips)
            _, h5_sw, r1_sw, _ = clips[sw_idx]
            n = len(req["action_tokens"])
            ego = torch.tensor([req["state20"][j] for j in EGO_IDX], dtype=torch.float32, device=device)[None].expand(n, -1)
            act = torch.tensor(req["action_tokens"], dtype=torch.float32, device=device)
            h_plan = act[:, :, 4].min(dim=1).values.cpu().numpy() * 30.0
            kg_plan = act[:, 0, 0].cpu().numpy() * 72.0
            v_plan = act[:, :, 2].mean(dim=1).cpu().numpy() * 12.0

            for sub, vc, v5, up in [
                ("M1_WAM_DiT5B_17f", r1, h5, True),
                ("M1_WAM_DiT5B_Masked", torch.zeros_like(r1), torch.zeros_like(h5), False),
                ("M1_WAM_DiT5B_Swap", r1_sw, h5_sw, True),
            ]:
                _, yf = dit_m.predict_future(vc.expand(n, -1, -1, -1, -1), v5.expand(n, -1, -1, -1, -1), up, ego, act)
                forward_calls[sub] += 1
                ro = dit_m.risk_head(yf)
                q = dit_m.ret_head(ro["fused_fut"]).cpu().numpy()
                mo = (ro["risk3"][:, 1] * 10.0).cpu().numpy()
                sel = select_plan_mpc(q, mo, h_plan, kg_plan, v_plan, q90s["M1_WAM_DiT5B_17f"], sling_len_m=17.0)
                sel["best_name"] = req["cand_names"][sel["best_idx"]]
                out_clips[ci]["arms"][sub] = sel
    del dit_m
    torch.cuda.empty_cache()

    # 2) Full 377-flight baseline ladder arms
    for arm in ("M1_WAM_Full17f", "M3_RGB1f", "M2_NoVision", "M4_BC_MFRL"):
        ck = torch.load(LADDER_DIR / arm / "state.pt", map_location="cpu", weights_only=False)
        cal = json.loads((LADDER_DIR / arm / "conformal_calibration.json").read_text(encoding="utf-8"))
        q90s[arm] = float(cal["q90_under_m"])
        if arm == "M4_BC_MFRL":
            m = BCModelFreeObsCritic(in_dim=int(ck["in_dim"]), hidden=256).to(device)
        else:
            m = UnseenObstacleWAM(arm=arm, device=device)
        m.load_state_dict(ck["state_dict"], strict=True)
        m.eval()

        with torch.no_grad():
            for ci, (req, h5, r1, _) in enumerate(clips):
                sw_idx = (ci + 7) % len(clips)
                _, h5_sw, r1_sw, _ = clips[sw_idx]
                n = len(req["action_tokens"])
                ego = torch.tensor([req["state20"][j] for j in EGO_IDX], dtype=torch.float32, device=device)[None].expand(n, -1)
                act = torch.tensor(req["action_tokens"], dtype=torch.float32, device=device)
                h_plan = act[:, :, 4].min(dim=1).values.cpu().numpy() * 30.0
                kg_plan = act[:, 0, 0].cpu().numpy() * 72.0
                v_plan = act[:, :, 2].mean(dim=1).cpu().numpy() * 12.0

                if arm == "M1_WAM_Full17f":
                    for sub, vc, v5, up in [
                        ("M1_WAM_Full17f", r1, h5, True),
                        ("M1_Masked", torch.zeros_like(r1), torch.zeros_like(h5), False),
                        ("M1_CrossSceneSwap", r1_sw, h5_sw, True),
                    ]:
                        _, yf = m.predict_future(vc.expand(n, -1, -1, -1, -1), v5.expand(n, -1, -1, -1, -1), up, ego, act)
                        forward_calls[sub] += 1
                        ro = m.risk_head(yf)
                        q = m.ret_head(ro["fused_fut"]).cpu().numpy()
                        mo = (ro["risk3"][:, 1] * 10.0).cpu().numpy()
                        sel = select_plan_mpc(q, mo, h_plan, kg_plan, v_plan, q90s[arm], sling_len_m=17.0)
                        sel["best_name"] = req["cand_names"][sel["best_idx"]]
                        out_clips[ci]["arms"][sub] = sel
                elif arm == "M4_BC_MFRL":
                    v_cur = r1.float().mean(dim=(2, 3, 4)).expand(n, -1)
                    v_h5 = h5.float().mean(dim=(3, 4))
                    v_vel = (v_h5[:, :, -1] - v_h5[:, :, 0]).expand(n, -1)
                    x4 = torch.cat([v_cur, v_vel, ego, act.flatten(1)], dim=-1)
                    o4 = m(x4)
                    forward_calls[arm] += 1
                    q4 = o4["q"].cpu().numpy()
                    mo4 = (o4["risk3"][:, 1] * 10.0).cpu().numpy()
                    sel = select_plan_mpc(q4, mo4, h_plan, kg_plan, v_plan, q90s[arm], sling_len_m=17.0)
                    sel["best_name"] = req["cand_names"][sel["best_idx"]]
                    out_clips[ci]["arms"][arm] = sel
                else:
                    vc = torch.zeros_like(r1) if arm == "M2_NoVision" else r1
                    v5 = torch.zeros_like(h5) if arm == "M2_NoVision" else h5
                    _, yf = m.predict_future(vc.expand(n, -1, -1, -1, -1), v5.expand(n, -1, -1, -1, -1), False, ego, act)
                    forward_calls[arm] += 1
                    ro = m.risk_head(yf)
                    q = m.ret_head(ro["fused_fut"]).cpu().numpy()
                    mo = (ro["risk3"][:, 1] * 10.0).cpu().numpy()
                    sel = select_plan_mpc(q, mo, h_plan, kg_plan, v_plan, q90s[arm], sling_len_m=17.0)
                    sel["best_name"] = req["cand_names"][sel["best_idx"]]
                    out_clips[ci]["arms"][arm] = sel
        del m
        torch.cuda.empty_cache()

    uniq_counts = {
        arm: len(set(c["arms"][arm]["pred_max_obs_m"] for c in out_clips))
        for arm in all_arm_names
    }
    out = {
        "n_clips": len(out_clips),
        "selector": "safety_constrained_mpc_v2_with_dit5b",
        "q90_from_stage2_val": q90s,
        "neural_forward_calls": forward_calls,
        "unique_pred_obs_values_count": uniq_counts,
        "clips": out_clips,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"SCORED_18_CLIPS_WITH_DIT5B_OK calls={forward_calls} uniq={uniq_counts}", flush=True)


if __name__ == "__main__":
    main()
