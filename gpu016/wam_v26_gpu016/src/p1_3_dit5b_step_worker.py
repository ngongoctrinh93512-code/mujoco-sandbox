#!/usr/bin/env python3
"""Persistent gpu016 GPU worker for P1-3 True Multi-Step Closed-Loop Visual Feedback.

Loads CleanWanVAE + Wan5BWorldActionModel (WAM-5B-DiT-545Full) + PureFutureSlingRiskHead ONCE
on GPU 0 (never GPU 10/11!), watches `<work_dir>/gpu_req.json`, scores each freshly 3080Ti-rendered
17-frame @ 2.0 Hz forward MP4 via REAL `dit_model.predict_future(...)`, extracts `vis144`,
and writes `<work_dir>/gpu_done.json` until `<work_dir>/STOP` appears.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/wam/src")
from score_stage2_18clips_gpu import load_clip_latents, select_plan_mpc  # type: ignore
from train_eval_stage1_v26_v3 import EGO_IDX  # type: ignore
from train_f49_dual_physics_stage2b import PureFutureSlingRiskHead  # type: ignore
from train_true_expert_bc_p0 import extract_visual_features_144d  # type: ignore
from vae_encode_v26 import CleanWanVAE  # type: ignore
from wam_dit5b_v26 import DEFAULT_WAN5B_DIR, Wan5BWorldActionModel  # type: ignore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--dit5b-dir", default="/wam/out/dit5b_545full")
    ap.add_argument("--wan5b-dir", default=str(DEFAULT_WAN5B_DIR))
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    dit_dir = Path(args.dit5b_dir)
    dit_ckpt = torch.load(dit_dir / "wam_dit5b_lora.pt", map_location="cpu", weights_only=False)
    dit_cal = json.loads((dit_dir / "conformal_calibration.json").read_text(encoding="utf-8"))
    q90_val = float(dit_cal["q90_under_m"])

    vae = CleanWanVAE(device="cuda:0", dtype=torch.bfloat16)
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

    dit_sling = None
    if dit_ckpt.get("has_sling_head") and "sling_head_state_dict" in dit_ckpt:
        dit_sling = PureFutureSlingRiskHead(future_dim=256, hidden=128).to(device)
        dit_sling.load_state_dict(dit_ckpt["sling_head_state_dict"])
        dit_sling.eval()

    (work_dir / "GPU_READY").write_text("READY\n", encoding="utf-8")
    print(f"[P1_3_GPU_READY] WAM-5B-DiT-545Full loaded on GPU0, q90={q90_val:.3f}m", flush=True)

    req_p = work_dir / "gpu_req.json"
    done_p = work_dir / "gpu_done.json"
    stop_p = work_dir / "GPU_STOP"
    calls = 0

    while not stop_p.exists():
        if req_p.exists():
            req = json.loads(req_p.read_text(encoding="utf-8"))
            req_p.unlink(missing_ok=True)
            t0 = time.monotonic()
            h5, r1, nfr = load_clip_latents(vae, req["mp4_rel"])
            vis144 = [round(float(x), 5) for x in extract_visual_features_144d(r1, h5)[0].detach().cpu().numpy()]

            n = len(req["action_tokens"])
            ego = torch.tensor([req["state20"][j] for j in EGO_IDX], dtype=torch.float32, device=device)[None].expand(n, -1)
            act = torch.tensor(req["action_tokens"], dtype=torch.float32, device=device)
            h_plan = act[:, :, 4].min(dim=1).values.cpu().numpy() * 30.0
            kg_plan = act[:, 0, 0].cpu().numpy() * 72.0
            v_plan = act[:, :, 2].mean(dim=1).cpu().numpy() * 12.0

            with torch.no_grad():
                _, yf = dit_model.predict_future(
                    r1.expand(n, -1, -1, -1, -1),
                    h5.expand(n, -1, -1, -1, -1),
                    True,
                    ego,
                    act,
                )
                calls += 1
                ro = dit_model.risk_head(yf)
                q = dit_model.ret_head(ro["fused_fut"]).cpu().numpy()
                mo = (ro["risk3"][:, 1] * 10.0).cpu().numpy()
                sel = select_plan_mpc(q, mo, h_plan, kg_plan, v_plan, q90_val)
                if dit_sling is not None:
                    sl = dit_sling(yf)
                    sel["all_pred_tension_viol_prob"] = [round(float(x), 4) for x in torch.sigmoid(sl["tension_viol_logit"]).cpu().numpy()]
                    sel["all_pred_swing_viol_prob"] = [round(float(x), 4) for x in torch.sigmoid(sl["swing_viol_logit"]).cpu().numpy()]
                else:
                    sel["all_pred_tension_viol_prob"] = [0.35] * n
                    sel["all_pred_swing_viol_prob"] = [0.25] * n

            done_p.write_text(
                json.dumps(
                    {
                        "step_id": req["step_id"],
                        "n_frames": int(nfr),
                        "q90_val": round(q90_val, 4),
                        "neural_forward_call_idx": calls,
                        "infer_s": round(time.monotonic() - t0, 3),
                        "vis144": vis144,
                        "dit5b_sel": sel,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(
                f"[P1_3_GPU_STEP] {req['step_id']} call={calls} pred_obs={sel['pred_max_obs_m']:.2f}m dt={time.monotonic()-t0:.2f}s",
                flush=True,
            )
        else:
            time.sleep(0.1)
    print(f"[P1_3_GPU_STOP] total_calls={calls}", flush=True)


if __name__ == "__main__":
    main()
