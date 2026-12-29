#!/usr/bin/env python3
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
clips_out = KIT / "rendered_clips_30_2hz"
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
        width=512, height=256, fps=2.0,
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
            "out_mp4": str(cdir / "forward_17f_2hz.mp4"),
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
