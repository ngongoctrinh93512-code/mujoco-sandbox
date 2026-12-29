#!/usr/bin/env python3
"""Persistent 3080Ti Blender single-step renderer for P1-3 True Multi-Step Closed-Loop Visual Feedback.

Invoked inside Blender (`blender -b <site>_v26_Forward.blend -P blender_multistep_3080ti.py -- <pkg_dir> <terrain_npz> <work_dir>`).
Watches `<work_dir>/req.json`, renders the exact requested 17-frame @ 2.0 Hz (-25 deg forward) pose trajectory
at the UAV's ACTUAL MuJoCo-reached pose into `<out_mp4>`, writes `<work_dir>/done.json`, and waits for the
next closed-loop step until `<work_dir>/STOP` appears!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

argv = sys.argv[sys.argv.index("--") + 1 :]
pkg_dir, terrain_npz, work_dir = Path(argv[0]), Path(argv[1]), Path(argv[2])
sys.path.insert(0, str(pkg_dir))
from render_trajectory_v26 import TrajectoryRendererV26  # type: ignore

work_dir.mkdir(parents=True, exist_ok=True)
ren = TrajectoryRendererV26(
    blend_path=None,
    engine="CYCLES",
    device="GPU",
    samples=8,
    threads=8,
    weather="sichuan_clear",
)
(work_dir / "READY").write_text("READY\n", encoding="utf-8")
print(f"[P1_3_BLENDER_READY] work_dir={work_dir}", flush=True)

req_p = work_dir / "req.json"
done_p = work_dir / "done.json"
stop_p = work_dir / "STOP"

while not stop_p.exists():
    if req_p.exists():
        raw = req_p.read_text(encoding="utf-8")
        req = json.loads(raw)
        req_p.unlink(missing_ok=True)
        t0 = time.monotonic()
        out_mp4 = Path(req["out_mp4"])
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        rep = ren.render_trajectory(
            out_mp4=out_mp4,
            traj_json=Path(req["traj_json"]),
            width=512,
            height=256,
            fps=2.0,
            pitch_deg=-25.0,
            heading_mode="flight_dir",
            weather="sichuan_clear",
            show_airframe=True,
            show_payload=True,
            visual_clamp=False,
            terrain_npz=terrain_npz,
            samples=8,
            codec="libx264",
            crf=20,
            pipe_mode="native_ffmpeg",
        )
        done_p.write_text(
            json.dumps(
                {
                    "step_id": req["step_id"],
                    "out_mp4": str(out_mp4),
                    "n_frames": int(rep["ffprobe"]["nb_read_frames_int"]),
                    "render_s": round(time.monotonic() - t0, 2),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"[P1_3_STEP_RENDERED] {req['step_id']} dt={time.monotonic()-t0:.2f}s", flush=True)
    else:
        time.sleep(0.15)
print("[P1_3_BLENDER_STOP]", flush=True)
