#!/usr/bin/env python3
"""GPU scorer for all 18 genuine 3080Ti Blender 4.5.9 LTS clips across Stage 2 arms:
  M1_WAM_Full17f (direct), M1_Masked (vis=0), M1_CrossSceneSwap (wrong clip),
  M3_RGB1f, M4_BC_MFRL, M2_NoVision.
Uses Stage 2 held-out validation conformal calibration q90 strictly (0 test-set tuning!)
and Safety-Constrained MPC candidate selection (fair across ALL arms).
"""
from __future__ import annotations
import json, sys, cv2, torch, numpy as np
from pathlib import Path

sys.path.insert(0, "/wam/src")
from vae_encode_v26 import CleanWanVAE, preprocess_frame_bgr
from train_eval_stage1_v26_v3 import UnseenObstacleWAM, BCModelFreeObsCritic, EGO_IDX

CLIPS_DIR = Path("/wam/out/stage2_real_vision/clips_18")
S2_ROOT = Path("/wam/out/stage2_full/seed_2601")
OUT_JSON = Path("/wam/out/stage2_real_vision/scores_18clips_all_arms.json")


def load_clip_latents(vae: CleanWanVAE, mp4_path: str):
    cap = cv2.VideoCapture(mp4_path)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(preprocess_frame_bgr(fr))
    cap.release()
    assert len(frames) >= 5, f"Bad clip {mp4_path}: {len(frames)} frames"
    idxs = np.linspace(0, len(frames) - 1, 17).round().astype(int)
    rgb17 = np.stack([frames[i] for i in idxs], axis=0)
    h5 = vae.encode(torch.from_numpy(rgb17).float() / 255.0)       # [1, 48, 5, 8, 16]
    r1 = vae.encode(torch.from_numpy(rgb17[-1:]).float() / 255.0)  # [1, 48, 1, 8, 16]
    return h5, r1, len(frames)


def select_plan_mpc(
    q_obs: np.ndarray,
    pred_max_obs_m: np.ndarray,
    h_plan_m: np.ndarray,
    kg_plan: np.ndarray,
    v_plan: np.ndarray,
    q90_m: float,
    min_safe_clr_m: float = 3.0,
    sling_len_m: float = 17.0,  # 14.5m cable + 2.5m hung bamboo bundle tip (e111_bundle_tip_guard)
):
    """Safety-Constrained MPC action selection using the model's OWN action-conditioned H_obs_hat + q90.
    100% identical across all comparators (zero CHM, zero test-set tuning).
    """
    pred_obs_upper = np.maximum(0.0, pred_max_obs_m + float(q90_m))
    pred_clr_lcb = h_plan_m - float(sling_len_m) - pred_obs_upper
    expected_util = 0.55 * q_obs + 0.45 * (kg_plan / 90.0) * (v_plan / 12.0)

    feasible = np.where(pred_clr_lcb >= float(min_safe_clr_m))[0]
    if len(feasible) > 0:
        best_i = int(feasible[np.argmax(expected_util[feasible])])
        mpc_mode = "feasible_max_profit"
    else:
        max_clr = float(np.max(pred_clr_lcb))
        near_top = np.where(pred_clr_lcb >= max_clr - 0.25)[0]
        best_i = int(near_top[np.argmax(expected_util[near_top])])
        mpc_mode = "min_deficit_safety_fallback"

    vertical_deficit_m = max(0.0, float(min_safe_clr_m) - float(pred_clr_lcb[best_i]))
    return {
        "best_idx": best_i,
        "mpc_mode": mpc_mode,
        "n_feasible_cands": int(len(feasible)),
        "pred_max_obs_m": round(float(pred_max_obs_m[best_i]), 3),
        "pred_obs_upper_m": round(float(pred_obs_upper[best_i]), 3),
        "pred_clr_lcb_m": round(float(pred_clr_lcb[best_i]), 3),
        "vertical_deficit_m": round(float(vertical_deficit_m), 3),
        "conformal_q90_m": round(float(q90_m), 3),
        "plan_score_spread": round(float(np.max(expected_util) - np.min(expected_util)), 5),
        "q_obs_best": round(float(q_obs[best_i]), 4),
        "all_pred_max_obs_m": [round(float(x), 3) for x in pred_max_obs_m],
        "all_pred_obs_upper_m": [round(float(x), 3) for x in pred_obs_upper],
        "all_pred_clr_lcb_m": [round(float(x), 3) for x in pred_clr_lcb],
        "all_q_obs": [round(float(x), 4) for x in q_obs],
    }


def main() -> None:
    device = torch.device("cuda:0")
    vae = CleanWanVAE(device="cuda:0", dtype=torch.bfloat16)

    reqs = sorted(CLIPS_DIR.glob("*/score_req.json"))
    clips = []
    for req_p in reqs:
        req = json.loads(req_p.read_text(encoding="utf-8"))
        h5, r1, nfr = load_clip_latents(vae, req["mp4_rel"])
        clips.append((req, h5, r1, nfr))
    print(f"[SCORE18] Encoded {len(clips)} genuine 3080Ti clips via Wan2.2 VAE", flush=True)

    models = {}
    q90s = {}
    for arm in ("M1_WAM_Full17f", "M3_RGB1f", "M2_NoVision", "M4_BC_MFRL"):
        ck = torch.load(S2_ROOT / arm / "state.pt", map_location="cpu", weights_only=False)
        cal = json.loads((S2_ROOT / arm / "conformal_calibration.json").read_text(encoding="utf-8"))
        q90s[arm] = float(cal["q90_under_m"])
        if arm == "M4_BC_MFRL":
            m = BCModelFreeObsCritic(in_dim=int(ck["in_dim"]), hidden=256).to(device)
        else:
            m = UnseenObstacleWAM(arm=arm, device=device)
        m.load_state_dict(ck["state_dict"], strict=True)
        m.eval()
        models[arm] = m

    forward_calls = {k: 0 for k in ("M1_WAM_Full17f", "M1_Masked", "M1_CrossSceneSwap", "M3_RGB1f", "M2_NoVision", "M4_BC_MFRL")}
    out = {"n_clips": len(clips), "selector": "safety_constrained_mpc_v2", "q90_from_stage2_val": q90s, "neural_forward_calls": forward_calls, "clips": []}

    for ci, (req, h5, r1, nfr) in enumerate(clips):
        sw_idx = (ci + 7) % len(clips)
        _, h5_sw, r1_sw, _ = clips[sw_idx]

        n = len(req["action_tokens"])
        ego = torch.tensor([req["state20"][j] for j in EGO_IDX], dtype=torch.float32, device=device)[None].expand(n, -1)
        act = torch.tensor(req["action_tokens"], dtype=torch.float32, device=device)
        h_plan_m = act[:, :, 4].min(dim=1).values.cpu().numpy() * 30.0
        kg_plan = act[:, 0, 0].cpu().numpy() * 72.0
        v_plan = act[:, :, 2].mean(dim=1).cpu().numpy() * 12.0

        arm_preds = {}
        with torch.no_grad():
            m1 = models["M1_WAM_Full17f"]
            for sub, vc, v5, up in [
                ("M1_WAM_Full17f", r1, h5, True),
                ("M1_Masked", torch.zeros_like(r1), torch.zeros_like(h5), False),
                ("M1_CrossSceneSwap", r1_sw, h5_sw, True),
            ]:
                _, yf = m1.predict_future(vc.expand(n, -1, -1, -1, -1), v5.expand(n, -1, -1, -1, -1), up, ego, act)
                forward_calls[sub] += 1
                ro = m1.risk_head(yf)
                q = m1.ret_head(ro["fused_fut"]).cpu().numpy()
                mo = (ro["risk3"][:, 1] * 10.0).cpu().numpy()
                arm_preds[sub] = select_plan_mpc(q, mo, h_plan_m, kg_plan, v_plan, q90s["M1_WAM_Full17f"])
                arm_preds[sub]["best_name"] = req["cand_names"][arm_preds[sub]["best_idx"]]

            _, yf_d = m1.predict_future(r1.expand(n, -1, -1, -1, -1), h5.expand(n, -1, -1, -1, -1), True, ego, act)
            _, yf_z = m1.predict_future(torch.zeros_like(r1).expand(n, -1, -1, -1, -1), torch.zeros_like(h5).expand(n, -1, -1, -1, -1), False, ego, act)
            vis_delta_obs = float(torch.mean(torch.abs(m1.risk_head(yf_d)["risk3"][:, 1] - m1.risk_head(yf_z)["risk3"][:, 1])).item() * 10.0)

            m3 = models["M3_RGB1f"]
            _, yf3 = m3.predict_future(r1.expand(n, -1, -1, -1, -1), h5.expand(n, -1, -1, -1, -1), False, ego, act)
            forward_calls["M3_RGB1f"] += 1
            ro3 = m3.risk_head(yf3)
            q3 = m3.ret_head(ro3["fused_fut"]).cpu().numpy()
            mo3 = (ro3["risk3"][:, 1] * 10.0).cpu().numpy()
            arm_preds["M3_RGB1f"] = select_plan_mpc(q3, mo3, h_plan_m, kg_plan, v_plan, q90s["M3_RGB1f"])
            arm_preds["M3_RGB1f"]["best_name"] = req["cand_names"][arm_preds["M3_RGB1f"]["best_idx"]]

            m2 = models["M2_NoVision"]
            _, yf2 = m2.predict_future(torch.zeros_like(r1).expand(n, -1, -1, -1, -1), torch.zeros_like(h5).expand(n, -1, -1, -1, -1), False, ego, act)
            forward_calls["M2_NoVision"] += 1
            ro2 = m2.risk_head(yf2)
            q2 = m2.ret_head(ro2["fused_fut"]).cpu().numpy()
            mo2 = (ro2["risk3"][:, 1] * 10.0).cpu().numpy()
            arm_preds["M2_NoVision"] = select_plan_mpc(q2, mo2, h_plan_m, kg_plan, v_plan, q90s["M2_NoVision"])
            arm_preds["M2_NoVision"]["best_name"] = req["cand_names"][arm_preds["M2_NoVision"]["best_idx"]]

            m4 = models["M4_BC_MFRL"]
            v_cur = r1.float().mean(dim=(2, 3, 4)).expand(n, -1)
            v_h5 = h5.float().mean(dim=(3, 4))
            v_vel = (v_h5[:, :, -1] - v_h5[:, :, 0]).expand(n, -1)
            x4 = torch.cat([v_cur, v_vel, ego, act.flatten(1)], dim=-1)
            o4 = m4(x4)
            forward_calls["M4_BC_MFRL"] += 1
            q4 = o4["q"].cpu().numpy()
            mo4 = (o4["risk3"][:, 1] * 10.0).cpu().numpy()
            arm_preds["M4_BC_MFRL"] = select_plan_mpc(q4, mo4, h_plan_m, kg_plan, v_plan, q90s["M4_BC_MFRL"])
            arm_preds["M4_BC_MFRL"]["best_name"] = req["cand_names"][arm_preds["M4_BC_MFRL"]["best_idx"]]

        out["clips"].append({
            "name": req["name"], "regime": req["regime"], "seed": req["seed"],
            "n_frames": nfr, "wind_ms": req["wind_ms"], "gust_amp_ms": req["gust_amp_ms"],
            "pad_b_shift_xy": req["pad_b_shift_xy"], "pad_b_shift_z": req["pad_b_shift_z"],
            "mass_sigma": req["mass_sigma"], "m1_vis_delta_obs_m": round(vis_delta_obs, 3),
            "arms": arm_preds,
        })

    out["unique_pred_obs_values_count"] = {
        arm: len(set(c["arms"][arm]["pred_max_obs_m"] for c in out["clips"]))
        for arm in forward_calls
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"SCORED_18_CLIPS_MPC_OK calls={forward_calls} uniq={out['unique_pred_obs_values_count']}", flush=True)


if __name__ == "__main__":
    main()
