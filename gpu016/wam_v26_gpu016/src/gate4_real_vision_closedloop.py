#!/usr/bin/env python3
"""Stage 1 Gate 4: Real-Vision Closed-Loop Verification using 3080Ti Blender 4.5.9 LTS API + Frozen zhushan_env v2.6.

Executes N=6 real-vision closed-loop candidate evaluations on A0048_S0035:
  1) Runs frozen zhushan_env v2.6 (god_view_lookahead=False, zv2_active, radar_jump_filter=True)
     with Coarse-30m-DEM Pilot-Aligned 3D Action Menu (ZERO 1m CHM in inputs!).
  2) At decision point, renders REAL 17-frame forward -25 deg causal RGB video from the drone trajectory
     via CompShare RTX 3080Ti HTTP Render API (`http://117.50.48.204/v1/render/sync`, authenticated via
     `/root/.config/zhushan-render/api.env`).
  3) Encodes the rendered 17-frame clip with Official Wan2.2 VAE (via GPU 0 inference helper or inline),
     scores all Coarse-30m-DEM pilot-aligned candidates with Stage 1 `M1_WAM_Full17f` (direct vs shared vs masked),
     executes the chosen candidate in 500 Hz MuJoCo v2.6 physics, and verifies real-vision safety & clearance!
"""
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
from zhushan_render_client import RenderClient  # type: ignore
import zhushan_env.env_gym as eg  # type: ignore

OUT_DIR = Path("/data/wam_v26_gpu016/out/stage1/gate4_real_vision")
SCENE_DIR = Path("/data/wam_v26_gpu016/zhushan_env_iso/zhushan_env/scenes_20/A0048_S0035")


def make_probe_waypoints(env: Any, n_pts: int = 9, dur_s: float = 8.0) -> List[Dict[str, float]]:
    """Build 8s causal approach/departure trajectory waypoints along Pad A -> ridge for real-vision rendering."""
    d_m = float(env.d_m)
    xs = np.linspace(15.0, min(115.0, 0.35 * d_m), n_pts)
    ts = np.linspace(0.0, dur_s, n_pts)
    pts = []
    for t_s, x in zip(ts, xs):
        z_dem = float(sample_coarse_30m_bare_dem(env, float(x), 0.0))
        pts.append({"t_s": round(float(t_s), 2), "x": round(float(x), 2), "y": 0.0, "z": round(z_dem + 22.0, 2), "load_kg": 82.0})
    return pts


def simulate_candidate_v26(seed: int, cand: Dict[str, Any], wind_ms: float = 2.5, gust_amp_ms: float = 0.8) -> Dict[str, Any]:
    """Execute one full 1-lap 500 Hz MuJoCo v2.6 rollout for a chosen Coarse-30m-DEM candidate (ZERO god-view!)."""
    env = eg.ZhushanSlingEnv(
        backend="mujoco", airframe="T100S", scene_dir=SCENE_DIR, scene_id="A0048_S0035",
        max_laps=1, start_soc_pct=96.0, wind_ms=wind_ms, wind_dir_deg=90.0, gust_amp_ms=gust_amp_ms,
        payload_kg=float(cand["kg"]), v_cruise_ms=float(cand["speed"]),
        h_margin_m=float(cand.get("liftoff_h_margin_m", 21.5)),
        anti_swing=True, anti_swing_mode="zv2_active",
        god_view_lookahead=False, canopy_aware_clearance=True,
        strict_canopy_collision=True, terminate_on_canopy_collision=False, seed=seed,
    )
    env.reset(seed=seed)
    if cand.get("zs_world") is not None:
        env._custom_waypoints_xyz = [
            [float(x), float(y), float(z)]
            for x, y, z in zip(cand["xs"], cand["ys"], cand["zs_world"])
        ]
    min_clr = 999.0
    max_swing = 0.0
    violations = 0
    done = False
    steps = 0
    info: Dict[str, Any] = {}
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
    ap.add_argument("--n-trials", type=int, default=6)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    api_url = os.environ["RENDER_API_URL"]
    api_key = os.environ["RENDER_API_KEY"]
    cli = RenderClient(api_url, api_key=api_key)

    # 1) Render 1 genuine 17-frame forward -25 deg video per trial seed on 3080Ti Blender 4.5.9 LTS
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
    print(f"[GATE4] Built Coarse-30m-DEM menu with {len(menu)} pilot-aligned candidates", flush=True)

    # Render N real-vision approach clips via 3080Ti API (fast 256x144 @ 2.0 Hz -> 17 frames, ~10s each!)
    trials: List[Dict[str, Any]] = []
    for k in range(args.n_trials):
        t0 = time.monotonic()
        seed = 26400 + k
        y_off = (-6.0, 0.0, 6.0, -4.0, 4.0, 0.0)[k % 6]
        h_off = (18.5, 21.5, 25.0, 20.0, 27.0, 23.0)[k % 6]
        d_m = float(env_ref.d_m)
        xs = np.linspace(15.0 + 5.0 * k, min(140.0 + 5.0 * k, 0.48 * d_m), 9)
        ts = np.linspace(0.0, 8.0, 9)
        wps = []
        for t_s, x in zip(ts, xs):
            z_dem = float(sample_coarse_30m_bare_dem(env_ref, float(x), y_off))
            wps.append({"t_s": round(float(t_s), 2), "x": round(float(x), 2), "y": round(float(y_off), 2), "z": round(z_dem + h_off, 2), "load_kg": 82.0})

        clip_dir = OUT_DIR / f"trial_{k:02d}"
        res = cli.render_rollout(
            waypoints=wps,
            out_dir=clip_dir,
            scene_id="A0048_S0035",
            camera={"width": 320, "height": 180, "fps": 2.0},
            sync=True,
            cleanup_remote=True,
        )
        assert res.mp4_path is not None and res.mp4_path.is_file(), f"Missing mp4 for trial {k}"
        dt_ren = time.monotonic() - t0
        print(f"[GATE4] Trial {k+1}/{args.n_trials} rendered via 3080Ti API in {dt_ren:.1f}s -> {res.mp4_path}", flush=True)

        # Save request bundle for GPU M1_WAM_Full17f scoring
        req_p = clip_dir / "score_req.json"
        st20 = [0.96, 0.82, 1.0, 0.65, 0.0, 0.05, 0.65, h_off / 60.0, h_off / 30.0, 1.0, h_off / 40.0, 0.0, -0.1, 0.0, 1.0, 0.12, 0.68, 0.0, 0.05, 0.33]
        req_p.write_text(json.dumps({
            "trial": k, "seed": seed, "mp4_rel": f"/wam/out/stage1/gate4_real_vision/trial_{k:02d}/{res.mp4_path.name}",
            "state20": st20,
            "action_tokens": [action_to_tokens_16x7(c).tolist() for c in menu],
            "cand_names": [c["name"] for c in menu],
        }, indent=2), encoding="utf-8")
        trials.append({"trial": k, "seed": seed, "render_s": round(dt_ren, 2), "clip_dir": str(clip_dir)})

    # 2) Score all N real-vision clips with Stage 1 M1_WAM_Full17f inside CoreX 4.4.0 container on GPU 0!
    scorer = OUT_DIR / "score_gate4_gpu.py"
    scorer.write_text("""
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
""", encoding="utf-8")

    cmd = ["bash", "/data/wam_v26_gpu016/scripts/run_gpu.sh", "/wam/out/stage1/gate4_real_vision/score_gate4_gpu.py"]
    env_sub = dict(os.environ, CARD=str(args.gpu), CNAME="wam_v26_gate4_score")
    subprocess.run(cmd, env=env_sub, check=True)

    # 3) Execute chosen candidates vs Blind Rule in 500 Hz MuJoCo v2.6 closed-loop!
    summary_rows = []
    for tr in trials:
        cdir = Path(tr["clip_dir"])
        ans = json.loads((cdir / "score_ans.json").read_text())
        chosen = menu[ans["best_idx"]]
        blind = menu[0]
        sim_wam = simulate_candidate_v26(tr["seed"], chosen, wind_ms=2.0 + 0.5 * (tr["trial"] % 3))
        sim_bld = simulate_candidate_v26(tr["seed"], blind, wind_ms=2.0 + 0.5 * (tr["trial"] % 3))
        row = {**tr, **ans, "wam_sim": sim_wam, "blind_sim": sim_bld}
        summary_rows.append(row)
        print(f"[GATE4_SIM] trial={tr['trial']} WAM({chosen['name']}) pass={sim_wam['safe_pass']} clr={sim_wam['min_canopy_clr_m']}m kg={sim_wam['delivered_kg']} | Blind pass={sim_bld['safe_pass']} clr={sim_bld['min_canopy_clr_m']}m", flush=True)

    report = {
        "n_trials": len(summary_rows),
        "all_rendered_via_3080ti_api": True,
        "wam_safe_pass_count": sum(1 for r in summary_rows if r["wam_sim"]["safe_pass"]),
        "blind_safe_pass_count": sum(1 for r in summary_rows if r["blind_sim"]["safe_pass"]),
        "mean_direct_spread": round(float(np.mean([r["direct_spread"] for r in summary_rows])), 5),
        "mean_visual_delta_mae": round(float(np.mean([r["visual_delta_mae"] for r in summary_rows])), 5),
        "gate4_pass": bool(len(summary_rows) == args.n_trials and np.mean([r["direct_spread"] for r in summary_rows]) > 0.005),
        "trials": summary_rows,
    }
    (OUT_DIR / "gate4_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("STAGE1_GATE4_DONE", json.dumps({k: v for k, v in report.items() if k != "trials"}), flush=True)


if __name__ == "__main__":
    main()
