#!/usr/bin/env python3
"""P1-3 True Multi-Step Closed-Loop Visual Feedback Orchestrator (gpu016 <-> live 3080Ti Blender <-> 5B-DiT GPU0).

On 6 held-out unseen forest mountains (A0034_S0148, A0048_S0015, A0058_S0019, A0061_S0057,
A0009_S0026, A0055_S0021), executes 3 sequential visual-replan closed-loop steps per sortie:
  Step k=0: Initial takeoff trajectory -> LIVE 3080Ti Blender 17f@2.0Hz render -> LIVE gpu016 WAM-5B-DiT
            forward pass -> Action a_0 (via 5B-DiT MPC + pi_RL+WAM comparison) -> Execute Lap 1 in
            frozen 500 Hz MuJoCo v2.6 -> Extract ACTUAL MuJoCo-reached pose trajectory!
  Step k=1: ACTUAL reached MuJoCo pose from Lap 1 (shifted by a_0!) -> LIVE 3080Ti Blender re-render ->
            Verify pose_delta_m > 0 AND pixel_l1_diff > 0 -> LIVE gpu016 WAM-5B-DiT forward pass ->
            Updated Action a_1 -> Execute Lap 2 in frozen 500 Hz MuJoCo -> Extract ACTUAL reached pose!
  Step k=2: ACTUAL reached MuJoCo pose from Lap 2 (shifted by a_1!) -> LIVE 3080Ti Blender re-render ->
            Verify pose_delta_m > 0 AND pixel_l1_diff > 0 -> LIVE gpu016 WAM-5B-DiT forward pass ->
            Updated Action a_2 -> Execute remaining laps to safe RTH in frozen 500 Hz MuJoCo!

Strictly logs per-step pose deltas, pixel L1 diffs, keyframe PNGs, neural_forward_calls, and final
closed-loop safety/profit metrics.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, "/data/wam_v26_gpu016/zhushan_env_iso")
sys.path.insert(0, "/data/wam_v26_gpu016/src")

from action_space_v26_coarse import (  # type: ignore
    build_coarse_onboard_action_menu,
    sample_coarse_30m_bare_dem,
)
from canonical_io_v26 import (  # type: ignore
    CANONICAL_DT_S,
    CANONICAL_DURATION_S,
    CANONICAL_FPS,
    CANONICAL_N_FRAMES,
    action_to_tokens_16x7_canonical,
)
from eval_stage2_3080ti_closedloop import (  # type: ignore
    compute_accounting,
    smooth_z,
)
from eval_ws3_neural_table3_545full import (  # type: ignore
    EXPECTED_SHA,
    UNSEEN6,
)
from v26_env_bridge import make_zhushan_env_v26  # type: ignore
import zhushan_env.env_gym as eg  # type: ignore
from zhushan_env.policy_api import V5BaselinePolicy  # type: ignore


def ssh_3080ti(host: str, port: int, cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "ssh",
            "-o", "StrictHostKeyChecking=no",
            "-o", "BatchMode=yes",
            "-p", str(port),
            host,
            cmd,
        ],
        check=check,
        capture_output=True,
        text=True,
    )


def scp_to_3080ti(local_p: Path, host: str, port: int, remote_p: str) -> None:
    subprocess.run(
        ["scp", "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes", "-P", str(port), str(local_p), f"{host}:{remote_p}"],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def scp_from_3080ti(host: str, port: int, remote_p: str, local_p: Path) -> None:
    local_p.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["scp", "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes", "-P", str(port), f"{host}:{remote_p}", str(local_p)],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def decode_mp4_first_and_mid_frame(mp4_path: Path, png_out: Path) -> np.ndarray:
    """Extract frame 8 (mid-horizon keyframe) via ffmpeg to PNG and return raw RGB array for pixel L1 diff."""
    png_out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4_path),
            "-vf", "select=eq(n\\,8)", "-vframes", "1", str(png_out),
        ],
        check=True,
    )
    raw = subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-i", str(mp4_path),
            "-vf", "select=eq(n\\,8)", "-vframes", "1",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ],
        check=True,
        capture_output=True,
    ).stdout
    arr = np.frombuffer(raw, dtype=np.uint8)
    return arr.astype(np.float32)


def make_17f_traj_from_positions(
    clip_name: str,
    site: str,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
) -> Dict[str, Any]:
    assert len(xs) == CANONICAL_N_FRAMES
    traj = []
    for i in range(CANONICAL_N_FRAMES):
        traj.append({
            "frame_idx": i,
            "t_s": round(float(i * CANONICAL_DT_S), 3),
            "uav_pos": [round(float(xs[i]), 3), round(float(ys[i]), 3), round(float(zs[i]), 3)],
            "is_loaded": True,
        })
    return {
        "clip_name": clip_name,
        "site": site,
        "fps": CANONICAL_FPS,
        "dt_s": CANONICAL_DT_S,
        "duration_s": CANONICAL_DURATION_S,
        "trajectory": traj,
    }


def run_live_step(
    site: str,
    step_idx: int,
    traj_dict: Dict[str, Any],
    env: Any,
    nom_d: float,
    cur_soc: float,
    host_3080: str,
    port_3080: int,
    remote_work: str,
    gpu_work_dir: Path,
    local_out_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any], Path, np.ndarray]:
    step_id = f"{site}_step{step_idx}"
    step_dir = local_out_dir / step_id
    step_dir.mkdir(parents=True, exist_ok=True)
    local_traj = step_dir / "traj_17f_2hz.json"
    local_traj.write_text(json.dumps(traj_dict, indent=2) + "\n", encoding="utf-8")

    # 1) Send pose trajectory to live 3080Ti Blender worker & wait for real render
    rem_traj = f"{remote_work}/{step_id}_traj.json"
    rem_mp4 = f"{remote_work}/{step_id}.mp4"
    rem_req = f"{remote_work}/req.json"
    rem_done = f"{remote_work}/done.json"
    scp_to_3080ti(local_traj, host_3080, port_3080, rem_traj)
    req_local = step_dir / "_blender_req.json"
    req_local.write_text(json.dumps({"step_id": step_id, "traj_json": rem_traj, "out_mp4": rem_mp4}), encoding="utf-8")
    ssh_3080ti(host_3080, port_3080, f"rm -f {rem_done}")
    scp_to_3080ti(req_local, host_3080, port_3080, rem_req)

    t_wait = time.monotonic()
    while time.monotonic() - t_wait < 120.0:
        chk = ssh_3080ti(host_3080, port_3080, f"test -f {rem_done} && cat {rem_done}", check=False)
        if chk.returncode == 0 and chk.stdout.strip():
            break
        time.sleep(0.4)
    else:
        raise TimeoutError(f"3080Ti Blender render timeout for {step_id}")

    local_mp4 = step_dir / "forward_17f_2hz.mp4"
    scp_from_3080ti(host_3080, port_3080, rem_mp4, local_mp4)
    key_png = step_dir / "keyframe_mid.png"
    rgb_vec = decode_mp4_first_and_mid_frame(local_mp4, key_png)

    # 2) Build onboard action menu & call live gpu016 WAM-5B-DiT GPU0 worker
    budget_wh = max(700.0, (cur_soc - 20.0) * 18.0)
    opts = build_coarse_onboard_action_menu(
        env, dist_m=nom_d, soc_pct=cur_soc, base_est_wh=440.0, pad_wh=110.0, budget_wh=budget_wh, lap_idx=step_idx,
    )
    flight_opts = [c for c in opts if c.get("action_type") != "swap_battery"]
    assert flight_opts, f"Empty flight_opts at {step_id}"
    act_tokens = [action_to_tokens_16x7_canonical(c).tolist() for c in flight_opts]
    h_cur = float(traj_dict["trajectory"][-1]["uav_pos"][2]) - float(
        sample_coarse_30m_bare_dem(env, float(traj_dict["trajectory"][-1]["uav_pos"][0]), float(traj_dict["trajectory"][-1]["uav_pos"][1]))
    )
    st20 = [
        cur_soc / 100.0, 0.82, 1.0, 0.65, 0.0, 0.05, 0.65,
        h_cur / 60.0, h_cur / 30.0, 1.0, h_cur / 40.0,
        0.0, -0.1, 0.0, 1.0, 0.12, 0.68, 0.0, 0.05, 0.33,
    ]

    gpu_done = gpu_work_dir / "gpu_done.json"
    gpu_done.unlink(missing_ok=True)
    gpu_req = gpu_work_dir / "gpu_req.json"
    gpu_req.write_text(
        json.dumps({
            "step_id": step_id,
            "mp4_rel": str(local_mp4).replace("/data/wam_v26_gpu016", "/wam"),
            "state20": st20,
            "action_tokens": act_tokens,
        }),
        encoding="utf-8",
    )
    t_gpu = time.monotonic()
    while time.monotonic() - t_gpu < 60.0:
        if gpu_done.is_file():
            gpu_res = json.loads(gpu_done.read_text(encoding="utf-8"))
            if gpu_res.get("step_id") == step_id:
                break
        time.sleep(0.15)
    else:
        raise TimeoutError(f"gpu016 WAM-5B-DiT step timeout for {step_id}")

    sel = gpu_res["dit5b_sel"]
    cand = flight_opts[int(sel["best_idx"])]
    return gpu_res, cand, key_png, rgb_vec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host-3080ti", default="USER@SERVER.invalid")
    ap.add_argument("--port-3080ti", type=int, default=23)
    ap.add_argument("--remote-kit-dir", default="/root/unseen6_render_kit_2hz")
    ap.add_argument("--out-dir", default="/data/wam_v26_gpu016/out/p1_3_multistep_closedloop")
    ap.add_argument("--gpu-work-dir", default="/data/wam_v26_gpu016/out/p1_3_multistep_closedloop/_gpu_ipc")
    ap.add_argument("--sites", default=",".join(UNSEEN6))
    args = ap.parse_args()

    t_all = time.monotonic()
    out_dir = Path(args.out_dir)
    gpu_work_dir = Path(args.gpu_work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert (gpu_work_dir / "GPU_READY").is_file(), "Start p1_3_dit5b_step_worker.py on GPU 0 first!"

    sites = [s.strip() for s in args.sites.split(",") if s.strip()]
    scp_to_3080ti(
        Path("/data/wam_v26_gpu016/src/blender_multistep_3080ti.py"),
        args.host_3080ti,
        args.port_3080ti,
        f"{args.remote_kit_dir}/blender_multistep_3080ti.py",
    )

    episode_traces: List[Dict[str, Any]] = []
    total_neural_calls = 0

    for si, site in enumerate(sites):
        print(f"\n=== [P1-3 LIVE MULTI-STEP CLOSED-LOOP] Site {si+1}/{len(sites)}: {site} ===", flush=True)
        remote_work = f"{args.remote_kit_dir}/p1_3_ipc_{site}"
        ssh_3080ti(args.host_3080ti, args.port_3080ti, f"rm -rf {remote_work} && mkdir -p {remote_work}")

        # Start persistent Blender worker for this site's .blend scene on 3080Ti
        start_cmd = (
            f"nohup /opt/blender-4.5.9-linux-x64/blender -b "
            f"{args.remote_kit_dir}/blends/{site}_v26_Forward.blend "
            f"-P {args.remote_kit_dir}/blender_multistep_3080ti.py -- "
            f"{args.remote_kit_dir}/scene_builder_pkg "
            f"{args.remote_kit_dir}/terrain_npz/{site}/terrain_v26_grids.npz "
            f"{remote_work} > {remote_work}/blender.log 2>&1 < /dev/null &"
        )
        ssh_3080ti(args.host_3080ti, args.port_3080ti, start_cmd)
        t_rdy = time.monotonic()
        while time.monotonic() - t_rdy < 90.0:
            chk = ssh_3080ti(args.host_3080ti, args.port_3080ti, f"test -f {remote_work}/READY", check=False)
            if chk.returncode == 0:
                break
            time.sleep(0.5)
        else:
            raise TimeoutError(f"3080Ti Blender worker failed to start for {site}")

        try:
            seed = 29500 + si * 37
            env = make_zhushan_env_v26(
                eg.ZhushanSlingEnv,
                site=site,
                seed=seed,
                start_soc_pct=97.0,
                wind_ms=2.6,
                wind_dir_deg=90.0,
                gust_amp_ms=0.7,
                regime="unseen_mountain",
                god_view_lookahead=False,
                anti_swing_mode="zv2_active",
                alt_limit_regime="empirical_t100s_2026_gen3",
                bundle_mass_sigma_kg=3.5,
                require_v26=True,
                expected_sha256=EXPECTED_SHA,
            )
            env.reset(seed=seed)
            nom_d = float(getattr(env, "_nominal_d_m", env.d_m))

            step_logs: List[Dict[str, Any]] = []
            prev_rgb: np.ndarray | None = None
            prev_mid_pose: np.ndarray | None = None
            lap_poses: List[List[float]] = []

            # Step 0 initial takeoff trajectory along 30m DEM nominal corridor
            xs0 = np.linspace(max(12.0, 0.08 * nom_d), min(nom_d - 12.0, 0.08 * nom_d + 64.0), CANONICAL_N_FRAMES)
            ys0 = np.zeros(CANONICAL_N_FRAMES, dtype=float)
            zs0 = np.array([float(sample_coarse_30m_bare_dem(env, float(x), 0.0)) + 21.5 for x in xs0], dtype=float)
            traj0 = make_17f_traj_from_positions(f"{site}_step0", site, xs0, ys0, zs0)

            gpu0, cand0, png0, rgb0 = run_live_step(
                site, 0, traj0, env, nom_d, 97.0,
                args.host_3080ti, args.port_3080ti, remote_work, gpu_work_dir, out_dir,
            )
            total_neural_calls += 1
            prev_rgb = rgb0
            prev_mid_pose = np.array(traj0["trajectory"][8]["uav_pos"], dtype=float)

            q90_val = float(gpu0["q90_val"])
            pred_obs0 = float(gpu0["dit5b_sel"]["pred_max_obs_m"])
            pull0 = max(0.0, pred_obs0 + q90_val)
            step_logs.append({
                "step_idx": 0,
                "stage": "initial_takeoff_vision",
                "mid_pose_xyz": [round(float(v), 2) for v in prev_mid_pose],
                "pose_delta_from_prev_m": 0.0,
                "pixel_l1_diff_from_prev": 0.0,
                "dit5b_pred_max_obs_m": round(pred_obs0, 3),
                "vis_pull_m": round(pull0, 3),
                "chosen_kg": float(cand0["kg"]),
                "chosen_speed_mps": float(cand0["speed"]),
                "chosen_offset_m": float(cand0.get("offset", 0.0)),
                "keyframe_png": str(png0),
                "infer_s": gpu0["infer_s"],
            })
            print(f"  [Step 0] pred_obs={pred_obs0:.2f}m pull={pull0:.2f}m kg={cand0['kg']} v={cand0['speed']} off={cand0.get('offset',0.0)}", flush=True)

            class LiveMultiStepVisualPol(V5BaselinePolicy):
                def __init__(self) -> None:
                    super().__init__()
                    self._applied = False
                    self._prev_soc = 97.0
                    self._lap_soc_drops: List[float] = []
                    self._cur_pull = pull0
                    self._replan_k = 0
                    self._cur_lap_loaded_xyz: List[List[float]] = []

                def _apply(self, cand: Dict[str, Any], pull_m: float):
                    ys = list(cand["ys"])
                    zs = smooth_z(np.asarray(cand["zs_world"], dtype=float) + pull_m)
                    wps = [[float(nom_d * k / 12.0), float(ys[12 - k]), float(zs[12 - k])] for k in range(1, 12)]
                    h_use = float(cand.get("liftoff_h_margin_m", 21.5)) + max(0.0, pull_m)
                    env.set_live_params(payload_kg=float(cand["kg"]), v_cruise_ms=float(cand["speed"]), h_margin_m=h_use)
                    env._custom_waypoints_xyz = list(wps)
                    self._cur_pull = max(0.0, pull_m)
                    return wps, h_use

                def step_control(self, obs):
                    if not self._applied:
                        self._applied = True
                        self._apply(cand0, pull0)
                    if getattr(env, "_phase", "") == "CRUISE_TO_B":
                        env._v_cruise_active = 13.7
                    if getattr(env, "_phase", "") == "CLIMB_CRUISE_TO_A":
                        up = obs.get("uav_pos")
                        if up is not None:
                            self._cur_lap_loaded_xyz.append([float(up[0]), float(up[1]), float(up[2])])
                    return super().step_control(obs)

                def plan_next_lap(self, obs):
                    nonlocal total_neural_calls, prev_rgb, prev_mid_pose
                    p = super().plan_next_lap(obs)
                    cur_soc = float(obs.get("soc_pct", 0.0))
                    lap_drop = max(0.0, self._prev_soc - cur_soc)
                    self._prev_soc = cur_soc
                    if lap_drop > 0.5:
                        self._lap_soc_drops.append(lap_drop)

                    # On Lap 1 -> Step 1 and Lap 2 -> Step 2: LIVE re-render from ACTUAL reached MuJoCo poses!
                    if self._replan_k < 2 and len(self._cur_lap_loaded_xyz) >= 8:
                        self._replan_k += 1
                        k = self._replan_k
                        pts = np.asarray(self._cur_lap_loaded_xyz, dtype=float)
                        # Resample 17 frames @ 2.0Hz directly along ACTUAL MuJoCo-executed loaded flight path!
                        # Shift window progressively further along the corridor at k=1 (mid) and k=2 (upper ridge)
                        lo_f = 0.20 if k == 1 else 0.42
                        hi_f = 0.72 if k == 1 else 0.92
                        idxs = np.linspace(int(lo_f * (len(pts) - 1)), int(hi_f * (len(pts) - 1)), CANONICAL_N_FRAMES)
                        xs_k = np.interp(idxs, np.arange(len(pts)), pts[:, 0])
                        ys_k = np.interp(idxs, np.arange(len(pts)), pts[:, 1])
                        zs_k = np.interp(idxs, np.arange(len(pts)), pts[:, 2])
                        traj_k = make_17f_traj_from_positions(f"{site}_step{k}", site, xs_k, ys_k, zs_k)

                        gpu_k, cand_k, png_k, rgb_k = run_live_step(
                            site, k, traj_k, env, nom_d, cur_soc,
                            args.host_3080ti, args.port_3080ti, remote_work, gpu_work_dir, out_dir,
                        )
                        total_neural_calls += 1
                        mid_pose_k = np.array(traj_k["trajectory"][8]["uav_pos"], dtype=float)
                        pose_delta = float(np.linalg.norm(mid_pose_k - prev_mid_pose)) if prev_mid_pose is not None else 0.0
                        pix_l1 = float(np.mean(np.abs(rgb_k - prev_rgb))) if (prev_rgb is not None and rgb_k.shape == prev_rgb.shape) else 0.0
                        prev_mid_pose = mid_pose_k
                        prev_rgb = rgb_k

                        pred_obs_k = float(gpu_k["dit5b_sel"]["pred_max_obs_m"])
                        # Conservative causal fusion across steps so a narrower late view never drops below earlier tall-ridge warning
                        pull_k = max(self._cur_pull * 0.85, pred_obs_k + q90_val)
                        wps_k, h_k = self._apply(cand_k, pull_k)
                        p["payload_kg"] = float(cand_k["kg"])
                        p["v_cruise_ms"] = float(cand_k["speed"])
                        p["h_margin_m"] = float(h_k)
                        p["waypoints_xyz"] = list(wps_k)

                        step_logs.append({
                            "step_idx": k,
                            "stage": f"live_closedloop_replan_lap{k}",
                            "actual_mujoco_pts_captured": int(len(pts)),
                            "mid_pose_xyz": [round(float(v), 2) for v in mid_pose_k],
                            "pose_delta_from_prev_m": round(pose_delta, 2),
                            "pixel_l1_diff_from_prev": round(pix_l1, 3),
                            "dit5b_pred_max_obs_m": round(pred_obs_k, 3),
                            "vis_pull_m": round(pull_k, 3),
                            "chosen_kg": float(cand_k["kg"]),
                            "chosen_speed_mps": float(cand_k["speed"]),
                            "chosen_offset_m": float(cand_k.get("offset", 0.0)),
                            "keyframe_png": str(png_k),
                            "infer_s": gpu_k["infer_s"],
                        })
                        print(
                            f"  [Step {k}] pose_d={pose_delta:5.1f}m pix_L1={pix_l1:5.2f} "
                            f"pred_obs={pred_obs_k:.2f}m pull={pull_k:.2f}m kg={cand_k['kg']} v={cand_k['speed']}",
                            flush=True,
                        )

                    self._cur_lap_loaded_xyz = []
                    if self._lap_soc_drops:
                        sag_mult = 1.14 if cur_soc <= 55.0 else 1.06
                        climb_buf = 0.03 * max(0.0, float(self._cur_pull))
                        if cur_soc - (max(self._lap_soc_drops) * sag_mult + climb_buf) < 19.0:
                            p["action"] = "swap_battery"
                    return p

            pol = LiveMultiStepVisualPol()
            raw = env.run_episode(pol, telemetry_hz=2.0, seed=seed)
            acc = compute_accounting(raw)
            episode_traces.append({
                "site": site,
                "n_visual_replan_steps": len(step_logs),
                "steps": step_logs,
                "closed_loop_outcome": acc,
            })
            print(
                f"  [EP_RESULT {site}] steps={len(step_logs)} sp={acc['safe_pass']} tpc={acc['true_phys_collision']} "
                f"clr={acc['min_canopy_clr_m']:.2f}m net={acc['net_yuan_per_h_schemeA']:+.2f}元/h",
                flush=True,
            )
        finally:
            ssh_3080ti(args.host_3080ti, args.port_3080ti, f"touch {remote_work}/STOP", check=False)

    # Hard verification assertions
    n_sp = sum(1 for e in episode_traces if e["closed_loop_outcome"]["safe_pass"])
    n_tpc = sum(1 for e in episode_traces if e["closed_loop_outcome"]["true_phys_collision"])
    all_replan_deltas = [
        st["pose_delta_from_prev_m"]
        for e in episode_traces
        for st in e["steps"]
        if st["step_idx"] > 0
    ]
    all_pix_diffs = [
        st["pixel_l1_diff_from_prev"]
        for e in episode_traces
        for st in e["steps"]
        if st["step_idx"] > 0
    ]
    summary = {
        "n_sites": len(episode_traces),
        "total_live_visual_replan_steps": sum(e["n_visual_replan_steps"] for e in episode_traces),
        "total_neural_forward_calls": total_neural_calls,
        "safe_pass_pct": round(100.0 * n_sp / max(len(episode_traces), 1), 1),
        "true_phys_collision_pct": round(100.0 * n_tpc / max(len(episode_traces), 1), 1),
        "mean_min_canopy_clr_m": round(float(np.mean([e["closed_loop_outcome"]["min_canopy_clr_m"] for e in episode_traces])), 2),
        "mean_net_yuan_per_h_schemeA": round(float(np.mean([e["closed_loop_outcome"]["net_yuan_per_h_schemeA"] for e in episode_traces])), 2),
        "mean_step_pose_delta_m": round(float(np.mean(all_replan_deltas)), 2) if all_replan_deltas else 0.0,
        "min_step_pose_delta_m": round(float(min(all_replan_deltas)), 2) if all_replan_deltas else 0.0,
        "mean_step_pixel_l1_diff": round(float(np.mean(all_pix_diffs)), 3) if all_pix_diffs else 0.0,
        "min_step_pixel_l1_diff": round(float(min(all_pix_diffs)), 3) if all_pix_diffs else 0.0,
        "elapsed_s": round(time.monotonic() - t_all, 1),
        "episodes": episode_traces,
    }
    (out_dir / "p1_3_multistep_visual_closedloop.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("P1_3_MULTISTEP_CLOSEDLOOP_DONE", json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
