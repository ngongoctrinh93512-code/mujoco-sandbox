
import json, sys, torch, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, "/wam/src")
from vae_encode_v26 import CleanWanVAE, preprocess_frame_bgr
from train_eval_stage1_v26 import CleanActionConditionedWAM

vae = CleanWanVAE(device="cuda:0", dtype=torch.bfloat16)
ck = torch.load("/wam/out/stage1/M1_WAM_Full17f/state.pt", map_location="cpu", weights_only=False)
model = CleanActionConditionedWAM(arm="M1_WAM_Full17f", device="cuda:0", backbone="fast_latent")
model.load_state_dict(ck["state_dict"], strict=False)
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
    assert len(frames) >= 5, f"Too few rendered frames: {len(frames)}"
    # Pad/sample to exactly 17 frames
    idxs = np.linspace(0, len(frames) - 1, 17).round().astype(int)
    rgb17 = np.stack([frames[i] for i in idxs], axis=0)
    h_lat = vae.encode(torch.from_numpy(rgb17).float() / 255.0)[:, :, -1:]  # [1, 48, 1, 8, 16]
    n = len(req["action_tokens"])
    st20 = torch.tensor(req["state20"], dtype=torch.float32, device="cuda:0")[None].expand(n, -1)
    act = torch.tensor(req["action_tokens"], dtype=torch.float32, device="cuda:0")
    with torch.no_grad():
        _, yf = model.predict_future(h_lat.expand(n, -1, -1, -1, -1), st20, act)
        ro = model.risk_head(yf)
        q_dir = model.ret_head(ro["fused_fut"]).cpu().tolist()
        p_uns = torch.sigmoid(ro["risk4"][:, 0]).cpu().tolist()
        # Masked vision comparison on exact same candidates
        _, yf_m = model.predict_future(torch.zeros_like(h_lat).expand(n, -1, -1, -1, -1), st20, act)
        q_msk = model.ret_head(model.risk_head(yf_m)["fused_fut"]).cpu().tolist()
    req_p.with_name("score_ans.json").write_text(json.dumps({
        "n_rendered_frames": len(frames),
        "q_direct": q_dir,
        "p_unsafe": p_uns,
        "q_masked": q_msk,
        "best_idx": int(np.argmax(q_dir)),
        "best_masked_idx": int(np.argmax(q_msk)),
        "direct_spread": round(float(max(q_dir) - min(q_dir)), 5),
        "visual_delta_mae": round(float(np.mean(np.abs(np.array(q_dir) - np.array(q_msk)))), 5),
    }, indent=2))
    print("SCORED", req_p.parent.name, "frames=", len(frames), "best=", req["cand_names"][int(np.argmax(q_dir))], "spread=", round(float(max(q_dir)-min(q_dir)), 5), flush=True)
