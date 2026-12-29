
import json, sys, torch, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, "/wam/src")
from vae_encode_v26 import CleanWanVAE, preprocess_frame_bgr
from train_eval_stage1_v26_v3 import UnseenObstacleWAM, EGO_IDX

vae = CleanWanVAE(device="cuda:0", dtype=torch.bfloat16)
ck = torch.load("/wam/out/stage1_v3/M1_WAM_Full17f/state.pt", map_location="cpu", weights_only=False)
model = UnseenObstacleWAM(arm="M1_WAM_Full17f", device="cuda:0")
model.load_state_dict(ck["state_dict"], strict=True)
model.eval()

out_dir = Path("/wam/out/stage1/gate4_real_vision")
for req_p in sorted(out_dir.glob("trial_*/score_req.json")):
    req = json.loads(req_p.read_text())
    cap = cv2.VideoCapture(req["mp4_rel"])
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok: break
        frames.append(preprocess_frame_bgr(fr))
    cap.release()
    idxs = np.linspace(0, len(frames) - 1, 17).round().astype(int)
    rgb17 = np.stack([frames[i] for i in idxs], axis=0)
    h5 = vae.encode(torch.from_numpy(rgb17).float() / 255.0)       # [1, 48, 5, 8, 16]
    r1 = vae.encode(torch.from_numpy(rgb17[-1:]).float() / 255.0)  # [1, 48, 1, 8, 16]
    n = len(req["action_tokens"])
    ego = torch.tensor([req["state20"][j] for j in EGO_IDX], dtype=torch.float32, device="cuda:0")[None].expand(n, -1)
    act = torch.tensor(req["action_tokens"], dtype=torch.float32, device="cuda:0")
    # Also compute each candidate planned h_cop30 (col 4 * 30.0m) -> exact physical clearance margin = h_plan - pred_max_obs!
    h_plan_m = act[:, :, 4].min(dim=1).values.cpu().numpy() * 30.0
    kg_plan = act[:, 0, 0].cpu().numpy() * 72.0
    v_plan = act[:, :, 2].mean(dim=1).cpu().numpy() * 12.0

    with torch.no_grad():
        _, yf = model.predict_future(r1.expand(n, -1, -1, -1, -1), h5.expand(n, -1, -1, -1, -1), True, ego, act)
        ro = model.risk_head(yf)
        q_obs = model.ret_head(ro["fused_fut"]).cpu().numpy()
        p_haz = torch.sigmoid(ro["risk3"][:, 0]).cpu().numpy()
        pred_max_obs_m = ro["risk3"][:, 1].cpu().numpy() * 10.0

        # Exact physical bundle clearance: UAV h_plan_DEM30 - 14.5m (10m sling + 4.5m bamboo tip) - WAM predicted unseen obstacle H_obs!
        pred_clr_m = h_plan_m - 14.5 - pred_max_obs_m
        clr_gate = np.where(pred_clr_m >= 4.0, np.clip((pred_clr_m - 3.0) / 8.0, 0.3, 1.0), np.clip((pred_clr_m + 2.0) / 20.0, 0.0, 0.15))
        plan_score = clr_gate * (0.55 * q_obs + 0.45 * (kg_plan / 90.0) * (v_plan / 12.0))

        # Masked vision comparison on identical candidates
        _, yf_m = model.predict_future(torch.zeros_like(r1).expand(n, -1, -1, -1, -1), torch.zeros_like(h5).expand(n, -1, -1, -1, -1), False, ego, act)
        ro_m = model.risk_head(yf_m)
        q_msk = model.ret_head(ro_m["fused_fut"]).cpu().numpy()
        obs_msk = ro_m["risk3"][:, 1].cpu().numpy() * 10.0

    best_i = int(np.argmax(plan_score))
    req_p.with_name("score_ans_v3.json").write_text(json.dumps({
        "n_rendered_frames": len(frames),
        "best_idx": best_i,
        "best_name": req["cand_names"][best_i],
        "pred_max_obs_m_best": round(float(pred_max_obs_m[best_i]), 2),
        "pred_clr_m_best": round(float(pred_clr_m[best_i]), 2),
        "plan_score_spread": round(float(np.max(plan_score) - np.min(plan_score)), 5),
        "q_obs_visual_delta_mae": round(float(np.mean(np.abs(q_obs - q_msk))), 5),
        "obs_m_visual_delta_mae": round(float(np.mean(np.abs(pred_max_obs_m - obs_msk))), 3),
    }, indent=2))
    print("SCORED_V3", req_p.parent.name, "frames=", len(frames), "best=", req["cand_names"][best_i],
          "pred_obs=", round(float(pred_max_obs_m[best_i]), 2), "pred_clr=", round(float(pred_clr_m[best_i]), 2),
          "vis_delta_q=", round(float(np.mean(np.abs(q_obs - q_msk))), 4),
          "vis_delta_obs_m=", round(float(np.mean(np.abs(pred_max_obs_m - obs_msk))), 2), flush=True)
