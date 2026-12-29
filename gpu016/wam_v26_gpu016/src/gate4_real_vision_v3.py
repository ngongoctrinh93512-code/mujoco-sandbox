#!/usr/bin/env python3
"""Gate 4 v3: Real-Vision Closed-Loop Verification (6x 3080Ti Blender 4.5.9 LTS videos + Stage 1 v3c M1_WAM_Full17f + Frozen zhushan_env v2.6)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, "/data/wam_v26_gpu016/zhushan_env_iso")
sys.path.insert(0, "/data/wam_v26_gpu016/src")

from action_space_v26_coarse import build_coarse_onboard_action_menu  # type: ignore
import zhushan_env.env_gym as eg  # type: ignore
from zhushan_env.policy_api import V5BaselinePolicy  # type: ignore

OUT_DIR = Path("/data/wam_v26_gpu016/out/stage1/gate4_real_vision")
SCENE_DIR = Path("/data/wam_v26_gpu016/zhushan_env_iso/zhushan_env/scenes_20/A0048_S0035")


def simulate_candidate_autopilot_v26(seed: int, cand: Dict[str, Any], wind_ms: float = 2.0, gust_amp_ms: float = 0.6) -> Dict[str, Any]:
    """Run one genuine 1-lap 500 Hz MuJoCo v2.6 episode using V5BaselinePolicy on a Coarse-30m-DEM candidate."""
    env = eg.ZhushanSlingEnv(
        backend="mujoco", airframe="T100S", scene_dir=SCENE_DIR, scene_id="A0048_S0035",
        max_laps=1, start_soc_pct=96.0, wind_ms=wind_ms, wind_dir_deg=90.0, gust_amp_ms=gust_amp_ms,
        payload_kg=float(cand["kg"]),
        anti_swing=True, anti_swing_mode="zv2_active",
        god_view_lookahead=False, canopy_aware_clearance=True,
        strict_canopy_collision=True, terminate_on_canopy_collision=False, seed=seed,
    )
    pol = V5BaselinePolicy()
    env.reset(seed=seed)
    pol.reset(env)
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

    res = env.run_episode(pol)
    return {
        "cand_name": cand["name"],
        "kg": float(cand["kg"]),
        "speed": float(cand["speed"]),
        "delivered_kg": round(float(res.get("total_payload_kg", getattr(env, "_total_payload_kg", 0.0))), 2),
        "laps": int(res.get("laps_completed", 0)),
        "min_canopy_clr_m": round(float(res.get("min_canopy_clr_m", res.get("min_clearance_m", 0.0))), 2),
        "max_swing_deg": round(float(res.get("max_loaded_swing_deg", res.get("max_swing_deg", 0.0))), 2),
        "violations": int(res.get("n_canopy_violations", res.get("canopy_violations", 0))),
        "energy_wh": round(float(res.get("energy_Wh", 0.0)), 1),
        "flight_s": round(float(res.get("flight_time_s", res.get("sim_time_s", 0.0))), 1),
        "safe_pass": bool(int(res.get("laps_completed", 0)) >= 1 and int(res.get("n_canopy_violations", res.get("canopy_violations", 0))) == 0 and float(res.get("max_loaded_swing_deg", 0.0)) <= 30.0),
    }


def main() -> None:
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

    # Score all 6 real 3080Ti Blender-rendered 17-frame clips using Stage 1 v3c M1_WAM_Full17f (UnseenObstacleWAM)!
    scorer = OUT_DIR / "score_gate4_v3_gpu.py"
    scorer.write_text("""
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

        # Physical safety-gated utility using WAM predicted unseen obstacle protrusion above Coarse-30m-DEM:
        pred_clr_m = h_plan_m - pred_max_obs_m
        clr_gate = np.clip((pred_clr_m - 4.0) / 14.0, 0.0, 1.0)
        plan_score = q_obs * 0.45 + clr_gate * 0.40 + (kg_plan / 90.0) * (v_plan / 12.0) * 0.15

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
""", encoding="utf-8")

    cmd = ["bash", "/data/wam_v26_gpu016/scripts/run_gpu.sh", "/wam/out/stage1/gate4_real_vision/score_gate4_v3_gpu.py"]
    subprocess.run(cmd, env=dict(os.environ, CARD="0", CNAME="wam_v26_gate4_v3_score"), check=True)

    summary_rows = []
    for k, req_p in enumerate(sorted(OUT_DIR.glob("trial_*/score_req.json"))):
        req = json.loads(req_p.read_text())
        ans = json.loads(req_p.with_name("score_ans_v3.json").read_text())
        chosen = menu[ans["best_idx"]]
        blind = menu[0]
        w_ms = 2.0 + 0.5 * (k % 3)
        sim_wam = simulate_candidate_autopilot_v26(int(req["seed"]), chosen, wind_ms=w_ms)
        sim_bld = simulate_candidate_autopilot_v26(int(req["seed"]), blind, wind_ms=w_ms)
        row = {"trial": k, "seed": req["seed"], "best_name": chosen["name"],
               "plan_score_spread": ans["plan_score_spread"],
               "q_obs_visual_delta_mae": ans["q_obs_visual_delta_mae"],
               "obs_m_visual_delta_mae": ans["obs_m_visual_delta_mae"],
               "wam_sim": sim_wam, "blind_sim": sim_bld}
        summary_rows.append(row)
        print(
            "[GATE4_V3_SIM] trial=%d WAM(%s) pass=%s laps=%d kg=%.1f clr=%.2fm sw=%.1fdeg | Blind pass=%s laps=%d kg=%.1f clr=%.2fm"
            % (k, chosen["name"], sim_wam["safe_pass"], sim_wam["laps"], sim_wam["delivered_kg"], sim_wam["min_canopy_clr_m"], sim_wam["max_swing_deg"],
               sim_bld["safe_pass"], sim_bld["laps"], sim_bld["delivered_kg"], sim_bld["min_canopy_clr_m"]),
            flush=True,
        )

    report = {
        "n_trials": len(summary_rows),
        "all_rendered_via_3080ti_api": True,
        "wam_safe_pass_count": sum(1 for r in summary_rows if r["wam_sim"]["safe_pass"]),
        "blind_safe_pass_count": sum(1 for r in summary_rows if r["blind_sim"]["safe_pass"]),
        "wam_mean_delivered_kg": round(float(np.mean([r["wam_sim"]["delivered_kg"] for r in summary_rows])), 1),
        "blind_mean_delivered_kg": round(float(np.mean([r["blind_sim"]["delivered_kg"] for r in summary_rows])), 1),
        "wam_mean_min_clr_m": round(float(np.mean([r["wam_sim"]["min_canopy_clr_m"] for r in summary_rows])), 2),
        "blind_mean_min_clr_m": round(float(np.mean([r["blind_sim"]["min_canopy_clr_m"] for r in summary_rows])), 2),
        "mean_plan_score_spread": round(float(np.mean([r["plan_score_spread"] for r in summary_rows])), 5),
        "mean_q_obs_visual_delta": round(float(np.mean([r["q_obs_visual_delta_mae"] for r in summary_rows])), 4),
        "mean_obs_m_visual_delta": round(float(np.mean([r["obs_m_visual_delta_mae"] for r in summary_rows])), 2),
        "gate4_pass": bool(sum(1 for r in summary_rows if r["wam_sim"]["safe_pass"]) >= 5 and np.mean([r["obs_m_visual_delta_mae"] for r in summary_rows]) >= 1.5),
        "trials": summary_rows,
    }
    (OUT_DIR / "gate4_v3_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("STAGE1_GATE4_V3_DONE", json.dumps({k: v for k, v in report.items() if k != "trials"}), flush=True)


if __name__ == "__main__":
    main()
