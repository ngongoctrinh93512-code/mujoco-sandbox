#!/usr/bin/env python3
"""Prepare self-contained WS3 Unseen-6 Blender 4.5.9 LTS build+render kit on gpu016.

Generates for all 6 canonical held-out unseen mountains:
  ["A0034_S0148", "A0048_S0015", "A0058_S0019", "A0061_S0057", "A0009_S0026", "A0055_S0021"]
  - 6 x 5 = 30 genuine Coarse-30m-DEM 17-frame @ 10Hz approach trajectories (S1..S5, S4/S5 shifted!)
  - ZERO 1m CHM used in any approach trajectory (strictly Coarse-30m-DEM ONLY!).
  - Exact 16-candidate onboard action menu & score_req.json per clip.
  - Self-contained runner `run_3080ti_unseen6_blender.py` to build all 6 .blend scenes and render
    all 30 forward -25 deg 17-frame MP4 clips in <2 minutes on 3080Ti Blender 4.5.9 LTS.
"""
from __future__ import annotations
import json
import shutil
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/data/wam_v26_gpu016/zhushan_env_iso")
sys.path.insert(0, "/data/wam_v26_gpu016/src")

from action_space_v26_coarse import (  # type: ignore
    action_to_tokens_16x7,
    build_coarse_onboard_action_menu,
    sample_coarse_30m_bare_dem,
)
from v26_env_bridge import make_zhushan_env_v26  # type: ignore
import zhushan_env.env_gym as eg  # type: ignore

EXPECTED_SHA = "b6c56f1a5ce5234acc29b5e7bbd7f758a477178759ea45deb8767d4e1c50e4ab"
UNSEEN6 = ["A0034_S0148", "A0048_S0015", "A0058_S0019", "A0061_S0057", "A0009_S0026", "A0055_S0021"]
SCENES_20 = Path("/data/bamboo_mujoco_sim/zhushan_env/scenes_20")
TERRAIN_ROOT = Path("/data/wam_v26_gpu016/assets/unseen6_scenes")
KIT_DIR = Path("/data/wam_v26_gpu016/assets/unseen6_render_kit")
OUT_CLIPS_DIR = Path("/data/wam_v26_gpu016/out/ws3_unseen6_vision/clips_30")

STAGE_CFGS = [
    {"sortie_idx": 1, "tag": "S1_unseen",     "y_off":  0.0, "h_off": 21.5, "x_frac": 0.14, "is_drift": False},
    {"sortie_idx": 2, "tag": "S2_mem_evo",    "y_off": -3.5, "h_off": 22.5, "x_frac": 0.18, "is_drift": False},
    {"sortie_idx": 3, "tag": "S3_mature",     "y_off":  3.5, "h_off": 20.5, "x_frac": 0.22, "is_drift": False},
    {"sortie_idx": 4, "tag": "S4_drift",      "y_off": 11.0, "h_off": 23.0, "x_frac": 0.16, "is_drift": True},
    {"sortie_idx": 5, "tag": "S5_post_drift", "y_off": 14.0, "h_off": 22.0, "x_frac": 0.20, "is_drift": True},
]

RUNNER_CODE = '''#!/usr/bin/env python3
"""Run on 3080Ti: build all 6 unseen .blend scenes via scene_builder_v26.py and render all 30 17-frame -25deg clips."""
from __future__ import annotations
import json, os, shutil, subprocess, sys, time
from pathlib import Path

KIT = Path(__file__).resolve().parent
BLENDER = os.environ.get("BLENDER_BIN", "")
if not BLENDER:
    for cand in ("/opt/blender-4.5.9-linux-x64/blender", "/usr/local/bin/blender", shutil.which("blender") or ""):
        if cand and Path(cand).is_file():
            BLENDER = cand
            break
assert BLENDER, "Blender binary not found; set BLENDER_BIN"

manifest = json.loads((KIT / "unseen6_render_manifest.json").read_text())
blends_dir = KIT / "blends"
clips_out = KIT / "rendered_clips_30"
blends_dir.mkdir(parents=True, exist_ok=True)
clips_out.mkdir(parents=True, exist_ok=True)

t_all = time.monotonic()
# 1) Build 6 real .blend scenes via official scene_builder_v26.py
for site in manifest["sites"]:
    out_blend = blends_dir / f"{site}_v26_Forward.blend"
    out_ver = blends_dir / f"{site}_verify.json"
    if not out_blend.is_file():
        cmd = [
            BLENDER, "-b", "--factory-startup",
            "-P", str(KIT / "scene_builder_pkg" / "scene_builder_v26.py"),
            "--",
            "--scene-dir", str(KIT / "scenes" / site),
            "--terrain-npz", str(KIT / "terrain_npz" / site / "terrain_v26_grids.npz"),
            "--out-blend", str(out_blend),
            "--out-verify-json", str(out_ver),
            "--weather", "sichuan_clear",
        ]
        print(f"[BUILD_BLEND] {site} ...", flush=True)
        subprocess.run(cmd, check=True)
    else:
        print(f"[BUILD_BLEND] {site} already exists", flush=True)

# 2) Render all 30 17-frame @ 10Hz forward -25 deg MP4 clips (using persistent Blender per site!)
render_batch_script = KIT / "_render_site_batch.py"
render_batch_script.write_text("""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[sys.argv.index('--')+1])))
from render_trajectory_v26 import TrajectoryRendererV26

argv = sys.argv[sys.argv.index('--')+1:]
pkg_dir, blend_p, terrain_npz, jobs_json = argv[0], argv[1], argv[2], argv[3]
jobs = json.loads(Path(jobs_json).read_text())
ren = TrajectoryRendererV26(blend_path=None, engine="EEVEE", device="GPU", samples=8, threads=8, weather="sichuan_clear")
for j in jobs:
    out_mp4 = Path(j["out_mp4"])
    if out_mp4.is_file() and out_mp4.stat().st_size > 10000:
        print(f"[SKIP] {j['clip_name']}", flush=True)
        continue
    t0 = time.monotonic()
    rep = ren.render_trajectory(
        out_mp4=out_mp4,
        traj_json=Path(j["traj_json"]),
        width=512, height=256, fps=10.0,
        pitch_deg=-25.0, heading_mode="flight_dir",
        weather="sichuan_clear", show_airframe=True, show_payload=True,
        visual_clamp=False, terrain_npz=Path(terrain_npz),
        samples=8, codec="libx264", crf=20, pipe_mode="native_ffmpeg",
    )
    print(f"[RENDER_OK] {j['clip_name']} frames={rep['ffprobe']['nb_read_frames_int']} dt={time.monotonic()-t0:.1f}s", flush=True)
""", encoding="utf-8")

by_site = {}
for c in manifest["clips"]:
    by_site.setdefault(c["site"], []).append(c)

for site, jobs in by_site.items():
    blend_p = blends_dir / f"{site}_v26_Forward.blend"
    terrain_npz = KIT / "terrain_npz" / site / "terrain_v26_grids.npz"
    site_jobs = []
    for c in jobs:
        cdir = clips_out / c["clip_name"]
        cdir.mkdir(parents=True, exist_ok=True)
        site_jobs.append({
            "clip_name": c["clip_name"],
            "traj_json": str(KIT / "trajs" / f"{c['clip_name']}.json"),
            "out_mp4": str(cdir / "forward_17f.mp4"),
        })
    jobs_p = clips_out / f"_jobs_{site}.json"
    jobs_p.write_text(json.dumps(site_jobs, indent=2), encoding="utf-8")
    cmd = [
        BLENDER, "-b", str(blend_p),
        "-P", str(render_batch_script),
        "--", str(KIT / "scene_builder_pkg"), str(blend_p), str(terrain_npz), str(jobs_p),
    ]
    print(f"[RENDER_SITE] {site} ({len(site_jobs)} clips) ...", flush=True)
    subprocess.run(cmd, check=True)

print(f"ALL_UNSEEN6_BLENDS_AND_30_CLIPS_DONE in {time.monotonic()-t_all:.1f}s", flush=True)
'''


def main() -> None:
    if KIT_DIR.exists():
        shutil.rmtree(KIT_DIR)
    (KIT_DIR / "scenes").mkdir(parents=True, exist_ok=True)
    (KIT_DIR / "terrain_npz").mkdir(parents=True, exist_ok=True)
    (KIT_DIR / "trajs").mkdir(parents=True, exist_ok=True)
    OUT_CLIPS_DIR.mkdir(parents=True, exist_ok=True)

    shutil.copytree("/data/wam_v26_gpu016/src/scene_builder_pkg", KIT_DIR / "scene_builder_pkg")

    clips_meta = []
    for si, site in enumerate(UNSEEN6):
        # Copy minimal required site files for scene_builder_v26.py (read-only from scenes_20)
        dst_s = KIT_DIR / "scenes" / site
        dst_s.mkdir(parents=True, exist_ok=True)
        for fn in (
            "scene_meta.json", "radar_surface_meta.json", "z_grid.npy", "cop30_z_grid.npy",
            "radar_offset_3m.npy", "radar_weight_3m.npy", "chm_grid_1m.npy", "bamboo_mask_1m.npy",
            "texture.png", "texture_esri_z17.png",
        ):
            src_f = SCENES_20 / site / fn
            if src_f.exists():
                shutil.copy2(src_f, dst_s / fn)

        dst_t = KIT_DIR / "terrain_npz" / site
        dst_t.mkdir(parents=True, exist_ok=True)
        shutil.copy2(TERRAIN_ROOT / site / "terrain_v26_grids.npz", dst_t / "terrain_v26_grids.npz")

        env_ref = make_zhushan_env_v26(
            eg.ZhushanSlingEnv, site=site, seed=29000 + si, start_soc_pct=97.0,
            wind_ms=2.5, wind_dir_deg=90.0, gust_amp_ms=0.7, god_view_lookahead=False,
            require_v26=True, expected_sha256=EXPECTED_SHA,
        )
        env_ref.reset(seed=29000 + si)
        d_m = float(env_ref.d_m)
        menu = build_coarse_onboard_action_menu(
            env=env_ref, dist_m=d_m, soc_pct=97.0,
            base_est_wh=440.0, pad_wh=110.0, budget_wh=1300.0, lap_idx=0,
        )

        # Offline ground-truth corridor H_obs statistics (strictly for offline MAE QA ONLY, NEVER passed to policy!)
        xs_eval = np.linspace(0.08 * d_m, 0.92 * d_m, 41)
        gt_obs_profile = [
            float(env_ref._ground_z(float(x), 0.0) + env_ref._effective_canopy_h(float(x), 0.0) - sample_coarse_30m_bare_dem(env_ref, float(x), 0.0))
            for x in xs_eval
        ]
        gt_max_obs_m = round(float(np.max(gt_obs_profile)), 2)
        gt_p90_obs_m = round(float(np.percentile(gt_obs_profile, 90)), 2)
        gt_mean_obs_m = round(float(np.mean(gt_obs_profile)), 2)

        for st in STAGE_CFGS:
            clip_name = f"{site}_{st['tag']}"
            x0 = max(15.0, float(st["x_frac"]) * d_m)
            # 17 frames @ 10 Hz flying forward at 10 m/s -> 16 m span (exact match to training 17f@10Hz!)
            # Also span slightly wider (2.5m/frame -> 40m) to capture strong motion parallax across canopy ridge!
            xs = np.linspace(x0, min(x0 + 48.0, 0.78 * d_m), 17)
            y_val = float(st["y_off"])
            h_off = float(st["h_off"])
            recs = []
            for fi, x in enumerate(xs):
                z_dem = float(sample_coarse_30m_bare_dem(env_ref, float(x), y_val))
                recs.append({
                    "frame_idx": fi,
                    "t_s": round(0.1 * fi, 2),
                    "uav_pos": [round(float(x), 3), round(y_val, 3), round(z_dem + h_off, 3)],
                    "is_loaded": True,
                })
            traj_p = KIT_DIR / "trajs" / f"{clip_name}.json"
            traj_p.write_text(json.dumps({"clip_name": clip_name, "site": site, "trajectory": recs}, indent=2), encoding="utf-8")

            # Also compute local window true H_obs ahead of frame 16 (for offline zero-shot MAE QA)
            xs_ahead = np.linspace(float(xs[-1]), min(float(xs[-1]) + 45.0, 0.95 * d_m), 16)
            gt_ahead_obs = [
                float(env_ref._ground_z(float(x), y_val) + env_ref._effective_canopy_h(float(x), y_val) - sample_coarse_30m_bare_dem(env_ref, float(x), y_val))
                for x in xs_ahead
            ]

            st20 = [0.97, 0.82, 1.0, 0.65, 0.0, 0.05, 0.65, h_off / 60.0, h_off / 30.0, 1.0, h_off / 40.0, 0.0, -0.1, 0.0, 1.0, 0.12, 0.68, 0.0, 0.05, 0.33]
            cdir = OUT_CLIPS_DIR / clip_name
            cdir.mkdir(parents=True, exist_ok=True)
            req = {
                "clip_name": clip_name,
                "site": site,
                "sortie_idx": int(st["sortie_idx"]),
                "tag": st["tag"],
                "is_drift": bool(st["is_drift"]),
                "d_m": round(d_m, 2),
                "h_off": h_off,
                "y_off": y_val,
                "mp4_rel": f"/wam/out/ws3_unseen6_vision/clips_30/{clip_name}/forward_17f.mp4",
                "offline_qa_gt_ahead_max_obs_m": round(float(np.max(gt_ahead_obs)), 2),
                "offline_qa_gt_corridor_max_obs_m": gt_max_obs_m,
                "offline_qa_gt_corridor_p90_obs_m": gt_p90_obs_m,
                "state20": st20,
                "action_tokens": [action_to_tokens_16x7(m).tolist() for m in menu],
                "cand_names": [m["name"] for m in menu],
            }
            (cdir / "score_req.json").write_text(json.dumps(req, indent=2), encoding="utf-8")
            clips_meta.append({
                "clip_name": clip_name, "site": site, "sortie_idx": int(st["sortie_idx"]),
                "tag": st["tag"], "is_drift": bool(st["is_drift"]),
                "gt_ahead_max_obs_m": req["offline_qa_gt_ahead_max_obs_m"],
                "gt_corridor_max_obs_m": gt_max_obs_m,
            })

        print(f"[UNSEEN6_PREP] {site}: d_m={d_m:.1f}m gt_corr_max_obs={gt_max_obs_m:.2f}m gt_p90={gt_p90_obs_m:.2f}m", flush=True)

    (KIT_DIR / "unseen6_render_manifest.json").write_text(json.dumps({
        "sites": UNSEEN6, "n_sites": len(UNSEEN6), "n_clips": len(clips_meta), "clips": clips_meta,
    }, indent=2) + "\n", encoding="utf-8")
    (KIT_DIR / "run_3080ti_unseen6_blender.py").write_text(RUNNER_CODE, encoding="utf-8")
    print(f"UNSEEN6_RENDER_KIT_READY dir={KIT_DIR} n_clips={len(clips_meta)}", flush=True)


if __name__ == "__main__":
    main()
