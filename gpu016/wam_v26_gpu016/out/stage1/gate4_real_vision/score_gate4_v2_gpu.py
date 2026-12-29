
import json, sys, torch, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, "/wam/src")
from vae_encode_v26 import CleanWanVAE, preprocess_frame_bgr
from train_eval_stage1_v26_v2 import VisualParallaxWAMV26

vae = CleanWanVAE(device="cuda:0", dtype=torch.bfloat16)
ck = torch.load("/wam/out/stage1_v2/M1_WAM_Full17f/state.pt", map_location="cpu", weights_only=False)
model = VisualParallaxWAMV26(arm="M1_WAM_Full17f", device="cuda:0")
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
    h5 = vae.encode(torch.from_numpy(rgb17).float() / 255.0)  # [1, 48, 5, 8, 16] full 5-step causal parallax!
    n = len(req["action_tokens"])
    st20 = torch.tensor(req["state20"], dtype=torch.float32, device="cuda:0")[None].expand(n, -1)
    act = torch.tensor(req["action_tokens"], dtype=torch.float32, device="cuda:0")
    with torch.no_grad():
        _, yf = model.predict_future(h5.expand(n, -1, -1, -1, -1), st20, act)
        ro = model.risk_head(yf)
        q_dir = model.ret_head(ro["fused_fut"]).cpu().numpy()
        p_uns = torch.sigmoid(ro["risk4"][:, 0]).cpu().numpy()
        pred_clr = (ro["risk4"][:, 1].cpu().numpy()) * 25.0
        # Safety-gated selection score: expected utility * (1 - P_unsafe)
        safe_score = q_dir * (1.0 - p_uns)
        _, yf_m = model.predict_future(torch.zeros_like(h5).expand(n, -1, -1, -1, -1), st20, act)
        q_msk = model.ret_head(model.risk_head(yf_m)["fused_fut"]).cpu().numpy()
    best_i = int(np.argmax(safe_score))
    req_p.with_name("score_ans_v2.json").write_text(json.dumps({
        "n_rendered_frames": len(frames),
        "q_direct": [round(float(x), 5) for x in q_dir],
        "p_unsafe": [round(float(x), 5) for x in p_uns],
        "pred_min_clr_m": [round(float(x), 2) for x in pred_clr],
        "safe_score": [round(float(x), 5) for x in safe_score],
        "best_idx": best_i,
        "best_name": req["cand_names"][best_i],
        "direct_spread": round(float(np.max(safe_score) - np.min(safe_score)), 5),
        "visual_delta_mae": round(float(np.mean(np.abs(q_dir - q_msk))), 5),
    }, indent=2))
    print("SCORED_V2", req_p.parent.name, "frames=", len(frames), "best=", req["cand_names"][best_i],
          "pred_clr=", round(float(pred_clr[best_i]), 2), "spread=", round(float(np.max(safe_score)-np.min(safe_score)), 5),
          "vis_delta=", round(float(np.mean(np.abs(q_dir - q_msk))), 5), flush=True)
