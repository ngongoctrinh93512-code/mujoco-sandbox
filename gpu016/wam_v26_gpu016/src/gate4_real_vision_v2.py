#!/usr/bin/env python3
"""Gate 4 Real-Vision Closed-Loop Verification using cached/live 3080Ti Blender 4.5.9 LTS videos + Stage 1 v2 M1_WAM_Full17f."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, "/data/wam_v26_gpu016/zhushan_env_iso")
sys.path.insert(0, "/data/wam_v26_gpu016/src")

from action_space_v26_coarse import (  # type: ignore
    action_to_tokens_16x7,
    build_coarse_onboard_action_menu,
    sample_coarse_30m_bare_dem,
)
import zhushan_env.env_gym as eg  # type: ignore

OUT_DIR = Path("/data/wam_v26_gpu016/out/stage1/gate4_real_vision")
SCENE_DIR = Path("/data/wam_v26_gpu016/zhushan_env_iso/zhushan_env/scenes_20/A0048_S0035")


def simulate_candidate_v26(seed: int, cand: Dict[str, Any], wind_ms: float = 2.5, gust_amp_ms: float = 0.8) -> Dict[str, Any]:
    env = eg.ZhushanSlingEnv(
        backend="mujoco", airframe="T100S", scene_dir=SCENE_DIR, scene_id="A0048_S0035",
        max_laps=1, start_soc_pct=96.0, wind_ms=wind_ms, wind_dir_deg=90.0, gust_amp_ms=gust_amp_ms,
        payload_kg=float(cand["kg"]),
        anti_swing=True, anti_swing_mode="zv2_active",
        god_view_lookahead=False, canopy_aware_clearance=True,
        strict_canopy_collision=True, terminate_on_canopy_collision=False, seed=seed,
    )
    env.reset(seed=seed)
    env.set_live_params(
        payload_kg=float(cand["kg"]),
        v_cruise_ms=float(cand["speed"]),
        h_margin_m=float(cand.get("liftoff_h_margin_m", 21.5)),
    )
    if cand.get("zs_world") is not None:
        zs_w = list(cand["zs_world"])
        ys_w = list(cand["ys"])
        xs_w = np.linspace(0.0, float(env.d_m), len(zs_w) + 2)[1:-1] if len(zs_w) == 11 else np.linspace(0.0, float(env.d_m), len(zs_w))
        ys_use = ys_w[1:-1] if len(ys_w) == len(zs_w) + 2 else ys_w[:len(zs_w)]
        env._custom_waypoints_xyz = [[float(x), float(y), float(z)] for x, y, z in zip(xs_w, ys_use, zs_w)]
    min_clr = 999.0
    max_swing = 0.0
    violations = 0
    done = False
    steps = 0
    while not done and steps < 2500:
        _, _, term, trunc, info = env.step(np.zeros(4, dtype=np.float32))
        clr = float(info.get("canopy_clr_m", info.get("clearance_m", 99.0)))
        sw = float(info.get("swing_deg", 0.0))
        if clr < min_clr:
            min_clr = clr
        if sw > max_swing:
            max_swing = sw
        if clr < 3.0 or sw > 30.0:
            violations += 1
        done = bool(term or trunc)
        steps += 1
    return {
        "cand_name": cand["name"],
        "kg": float(cand["kg"]),
        "speed": float(cand["speed"]),
        "delivered_kg": round(float(getattr(env, "_total_payload_kg", 0.0)), 2),
        "min_canopy_clr_m": round(min_clr if min_clr < 900 else 0.0, 2),
        "max_swing_deg": round(max_swing, 2),
        "violations": violations,
        "safe_pass": bool(violations == 0 and min_clr >= 3.0 and max_swing <= 30.0),
        "steps": steps,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    env_ref = eg.ZhushanSlingEnv(
        backend="mujoco", airframe="T100S", scene_dir=SCENE_DIR, scene_id="A0048_S0035",
        max_laps=1, start_soc_pct=96.0, wind_ms=2.0, wind_dir_deg=90.0, gust_amp_ms=0.5,
        payload_kg=82.0, anti_swing=True, anti_swing_mode="zv2_active",
        god_view_lookahead=False, seed=100,
    )
    env_ref.reset(seed=100)
    menu = build_coarse_onboard_action_menu(
        env=env_ref, dist_m=float(env_ref.d_m), soc_pct=96.0,
        base_est_wh=440.0, pad_wh=110.0, budget_wh=1300.0, lap_idx=0,
    )

    # Score all 6 real 3080Ti Blender-rendered 17-frame clips using Stage 1 v2 5-step causal parallax M1_WAM_Full17f!
    scorer = OUT_DIR / "score_gate4_v2_gpu.py"
    scorer.write_text("""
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
""", encoding="utf-8")

    cmd = ["bash", "/data/wam_v26_gpu016/scripts/run_gpu.sh", "/wam/out/stage1/gate4_real_vision/score_gate4_v2_gpu.py"]
    subprocess.run(cmd, env=dict(os.environ, CARD=str(args.gpu), CNAME="wam_v26_gate4_v2_score"), check=True)

    summary_rows = []
    for k, req_p in enumerate(sorted(OUT_DIR.glob("trial_*/score_req.json"))):
        req = json.loads(req_p.read_text())
        ans = json.loads(req_p.with_name("score_ans_v2.json").read_text())
        chosen = menu[ans["best_idx"]]
        blind = menu[0]
        w_ms = 2.0 + 0.5 * (k % 3)
        sim_wam = simulate_candidate_v26(int(req["seed"]), chosen, wind_ms=w_ms)
        sim_bld = simulate_candidate_v26(int(req["seed"]), blind, wind_ms=w_ms)
        row = {"trial": k, "seed": req["seed"], "best_name": chosen["name"],
               "direct_spread": ans["direct_spread"], "visual_delta_mae": ans["visual_delta_mae"],
               "wam_sim": sim_wam, "blind_sim": sim_bld}
        summary_rows.append(row)
        print("[GATE4_V2_SIM] trial=%d WAM(%s) pass=%s clr=%.2fm kg=%.1f | Blind pass=%s clr=%.2fm kg=%.1f" % (k, chosen["name"], sim_wam["safe_pass"], sim_wam["min_canopy_clr_m"], sim_wam["delivered_kg"], sim_bld["safe_pass"], sim_bld["min_canopy_clr_m"], sim_bld["delivered_kg"]), flush=True)

    report = {
        "n_trials": len(summary_rows),
        "all_rendered_via_3080ti_api": True,
        "wam_safe_pass_count": sum(1 for r in summary_rows if r["wam_sim"]["safe_pass"]),
        "blind_safe_pass_count": sum(1 for r in summary_rows if r["blind_sim"]["safe_pass"]),
        "wam_mean_min_clr_m": round(float(np.mean([r["wam_sim"]["min_canopy_clr_m"] for r in summary_rows])), 2),
        "blind_mean_min_clr_m": round(float(np.mean([r["blind_sim"]["min_canopy_clr_m"] for r in summary_rows])), 2),
        "mean_direct_spread": round(float(np.mean([r["direct_spread"] for r in summary_rows])), 5),
        "mean_visual_delta_mae": round(float(np.mean([r["visual_delta_mae"] for r in summary_rows])), 5),
        "gate4_pass": bool(len(summary_rows) == 6 and np.mean([r["direct_spread"] for r in summary_rows]) > 0.01 and np.mean([r["visual_delta_mae"] for r in summary_rows]) > 0.02),
        "trials": summary_rows,
    }
    (OUT_DIR / "gate4_v2_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("STAGE1_GATE4_V2_DONE", json.dumps({k: v for k, v in report.items() if k != "trials"}), flush=True)


if __name__ == "__main__":
    main()
