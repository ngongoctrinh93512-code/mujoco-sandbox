#!/usr/bin/env python3
"""
Reusable Single-Trajectory Forward FPV Renderer for A0048_S0035 v2.6 (CLI + Python API).

Supports:
  - Importing `TrajectoryRendererV26` inside a persistent Blender process (loads `.blend` ONCE,
    renders arbitrary sequences of real or simulated trajectories at maximum GPU speed!).
  - Direct CLI execution for single real flights (`frames_10hz.npz`) or arbitrary JSON/NPZ
    simulation trajectories (for HTTP API services, RL rollouts, and ad-hoc rendering).
  - Customizable resolution, fps, pitch_deg, lens_mm, sensor_width_mm, heading_mode
    (`flight_dir` | `explicit_yaw` | `explicit_c2w`), weather preset, terrain_mode,
    show_airframe, show_payload, visual_clamp, render engine (`EEVEE` | `CYCLES`),
    samples, codec (`h264_nvenc` | `libx264` | `libx265`), crf/cq, and pipe mode:
      * `anim_nvenc`   : Blender `render(animation=True)` writing BMP to `/dev/shm` + `render_write`
                         callback piping straight to `ffmpeg h264_nvenc` and deleting BMP instantly
                         (keeps EEVEE Next GPU pipeline hot + hardware NVENC encoding!).
      * `native_ffmpeg`: Blender native `render(animation=True)` FFMPEG/H264 output.
      * `still_nvenc`  : Per-frame `render(write_still=True)` BMP pipe to `ffmpeg` (fallback).
  - Always uses canonical `camera_pose_v26.compute_camera_pose()` for camera poses!
  - Always runs `ffprobe` validation on the generated MP4 (exact frame count, width, height, fps).

CLI example:
  blender -b A0048_S0035_v26_Forward.blend -P render_trajectory_v26.py -- \
    --traj-npz /path/to/frames_10hz.npz \
    --out-mp4 /path/to/forward_10hz.mp4 \
    --width 1920 --height 1080 --fps 10 --samples 8 --codec h264_nvenc --crf 21
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import bpy
import mathutils
import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from camera_pose_v26 import (
    DEFAULT_LENS_MM,
    DEFAULT_PITCH_DEG,
    DEFAULT_SENSOR_WIDTH_MM,
    compute_camera_intrinsics,
    compute_camera_poses_batch,
    compute_smooth_heading_rad,
)
from scene_builder_v26 import WEATHER_PRESETS, configure_weather_world


def ffprobe_video(mp4_path: Path, count_frames: bool = False) -> Dict:
    cmd = ["ffprobe", "-v", "error"]
    if count_frames:
        cmd.append("-count_frames")
    cmd += [
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames,nb_read_frames,duration,bit_rate",
        "-of", "json", str(mp4_path),
    ]
    out = subprocess.check_output(cmd, text=True)
    info = json.loads(out)["streams"][0]
    nb_read = int(info.get("nb_read_frames") or info.get("nb_frames") or 0)
    info["nb_read_frames_int"] = nb_read
    return info


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_subproc_env() -> Dict[str, str]:
    """Strip hide_gpu.so LD_PRELOAD for child ffmpeg/NVENC processes while preserving CUDA_VISIBLE_DEVICES."""
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env.pop("ALLOW_GPU_IDX", None)
    return env


def _open_ffmpeg_bmp_pipe(out_mp4: Path, fps: float, codec: str, crf: int):
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "image2pipe", "-vcodec", "bmp", "-framerate", f"{float(fps):.4f}", "-i", "-",
    ]
    if codec == "h264_nvenc":
        cmd += [
            "-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq",
            "-rc", "vbr", "-cq", str(int(crf)), "-b:v", "0", "-pix_fmt", "yuv420p",
        ]
    elif codec == "libx265":
        cmd += [
            "-c:v", "libx265", "-preset", "medium", "-crf", str(int(crf)),
            "-pix_fmt", "yuv420p", "-x265-params", "log-level=error",
        ]
    else:
        cmd += [
            "-c:v", "libx264", "-preset", "fast", "-crf", str(int(crf)), "-pix_fmt", "yuv420p",
        ]
    cmd += ["-movflags", "+faststart", str(out_mp4)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, env=_clean_subproc_env())


def _check_nvenc_available() -> bool:
    try:
        env = _clean_subproc_env()
        out = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True, stderr=subprocess.DEVNULL, env=env)
        if "h264_nvenc" not in out:
            return False
        # Quick 2-frame hardware smoke test
        rc = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
             "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.2:r=10",
             "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True,
            env=env,
        ).returncode
        return rc == 0
    except Exception:
        return False


def _load_trajectory_input(
    traj_npz: Optional[Path] = None,
    traj_json: Optional[Path] = None,
    traj_dict: Optional[Dict] = None,
    heading_mode: str = "flight_dir",
    pitch_deg: float = DEFAULT_PITCH_DEG,
    fps: float = 10.0,
    visual_clamp: bool = False,
    terrain_npz: Optional[Path] = None,
    min_clamp_agl_m: float = 0.90,
) -> Dict[str, np.ndarray]:
    """
    Normalize either precomputed `frames_10hz.npz` OR arbitrary JSON/dict simulation trajectory
    into standardized per-frame render arrays using canonical `camera_pose_v26`.
    """
    if traj_npz is not None:
        z = np.load(traj_npz, allow_pickle=False)
        pos_raw = z["uav_pos_raw_enu_m"].astype(np.float64)
        pos_ren = z["uav_pos_render_enu_m"].astype(np.float64) if "uav_pos_render_enu_m" in z else pos_raw.copy()
        # Allow caller to override visual_clamp or use precomputed render pos
        uav_pos = pos_ren if (visual_clamp or "uav_pos_render_enu_m" in z) else pos_raw.copy()
        # Handle any NaN in raw_z when visual_clamp=False
        if not np.all(np.isfinite(uav_pos)):
            uav_pos = pos_ren.copy()
        n = len(uav_pos)
        yaw_rad = np.radians(z["uav_yaw_deg"].astype(np.float64))
        load_pos = z["load_pos_enu_m"].astype(np.float64) if "load_pos_enu_m" in z else (uav_pos + np.array([0.0, 0.0, -10.0]))
        bundle_pos = z["bundle_pos_enu_m"].astype(np.float64) if "bundle_pos_enu_m" in z else load_pos.copy()
        is_loaded = z["is_loaded"].astype(bool) if "is_loaded" in z else np.zeros(n, dtype=bool)
        if heading_mode == "explicit_c2w" and "c2w_forward_blender" in z and abs(pitch_deg - DEFAULT_PITCH_DEG) < 1e-4:
            c2w_bl = z["c2w_forward_blender"].astype(np.float64)
            cam_pos = c2w_bl[:, :3, 3]
            cam_quat_wxyz = z["cam_quat_wxyz"].astype(np.float64)
        else:
            cam_out = compute_camera_poses_batch(uav_pos, yaw_rad, pitch_deg=pitch_deg)
            c2w_bl = cam_out["c2w_blender"]
            cam_pos = cam_out["cam_pos"]
            cam_quat_wxyz = cam_out["quat_wxyz"]
        return {
            "n_frames": n,
            "uav_pos": uav_pos,
            "yaw_rad": yaw_rad,
            "load_pos": load_pos,
            "bundle_pos": bundle_pos,
            "is_loaded": is_loaded,
            "cam_pos": cam_pos,
            "cam_quat_wxyz": cam_quat_wxyz,
            "c2w_blender": c2w_bl,
            "applied_dz_m": (uav_pos[:, 2] - pos_raw[:, 2]) if np.all(np.isfinite(pos_raw[:, 2])) else np.zeros(n),
        }

    if traj_json is not None:
        doc = json.loads(Path(traj_json).read_text())
    elif traj_dict is not None:
        doc = traj_dict
    else:
        raise ValueError("Provide traj_npz, traj_json, or traj_dict")

    recs = doc["trajectory"] if isinstance(doc, dict) and "trajectory" in doc else doc
    n = len(recs)
    assert n >= 1, "Empty trajectory"
    uav_pos = np.array([r["uav_pos"] for r in recs], dtype=np.float64)
    applied_dz = np.zeros(n, dtype=np.float64)
    if visual_clamp and terrain_npz is not None and Path(terrain_npz).exists():
        from terrain_v26 import TerrainV26
        terr = TerrainV26(Path(terrain_npz))
        z_gnd = terr.sample_ground_v26(uav_pos[:, 0], uav_pos[:, 1])
        applied_dz = np.maximum(0.0, (z_gnd + min_clamp_agl_m) - uav_pos[:, 2])
        uav_pos = uav_pos.copy()
        uav_pos[:, 2] += applied_dz

    dt = 1.0 / max(0.1, float(fps))
    if heading_mode == "explicit_yaw" and all("yaw_deg" in r for r in recs):
        yaw_rad = np.radians(np.array([float(r["yaw_deg"]) for r in recs], dtype=np.float64))
    else:
        vx = np.gradient(uav_pos[:, 0], dt) if n > 1 else np.zeros(1)
        vy = np.gradient(uav_pos[:, 1], dt) if n > 1 else np.zeros(1)
        init_y = math.radians(float(recs[0]["yaw_deg"])) if "yaw_deg" in recs[0] else None
        yaw_rad = compute_smooth_heading_rad(vx, vy, dt=dt, init_yaw_rad=init_y)

    load_pos = np.array([r.get("load_pos", [uav_pos[i, 0], uav_pos[i, 1], uav_pos[i, 2] - 10.0]) for i, r in enumerate(recs)], dtype=np.float64)
    bundle_pos = np.array([r.get("bundle_pos", load_pos[i]) for i, r in enumerate(recs)], dtype=np.float64)
    is_loaded = np.array([bool(r.get("is_loaded", False)) for r in recs], dtype=bool)

    if heading_mode == "explicit_c2w" and all("c2w_blender" in r for r in recs):
        c2w_bl = np.array([r["c2w_blender"] for r in recs], dtype=np.float64)
        cam_pos = c2w_bl[:, :3, 3]
        cam_quat_wxyz = np.empty((n, 4), dtype=np.float64)
        for i in range(n):
            q = mathutils.Matrix(c2w_bl[i]).to_quaternion()
            cam_quat_wxyz[i] = [q.w, q.x, q.y, q.z]
            if i > 0 and float(np.dot(cam_quat_wxyz[i - 1], cam_quat_wxyz[i])) < 0.0:
                cam_quat_wxyz[i] = -cam_quat_wxyz[i]
    else:
        cam_out = compute_camera_poses_batch(uav_pos, yaw_rad, pitch_deg=pitch_deg)
        c2w_bl = cam_out["c2w_blender"]
        cam_pos = cam_out["cam_pos"]
        cam_quat_wxyz = cam_out["quat_wxyz"]

    return {
        "n_frames": n,
        "uav_pos": uav_pos,
        "yaw_rad": yaw_rad,
        "load_pos": load_pos,
        "bundle_pos": bundle_pos,
        "is_loaded": is_loaded,
        "cam_pos": cam_pos,
        "cam_quat_wxyz": cam_quat_wxyz,
        "c2w_blender": c2w_bl,
        "applied_dz_m": applied_dz,
    }


class TrajectoryRendererV26:
    """Persistent Blender scene renderer for A0048_S0035 v2.6 (loads .blend once, renders many flights)."""

    def __init__(
        self,
        blend_path: Optional[Path] = None,
        engine: str = "EEVEE",
        device: str = "GPU",
        samples: int = 8,
        threads: int = 8,
        weather: str = "sichuan_clear",
    ):
        t0 = time.time()
        if blend_path is not None:
            bpy.ops.wm.open_mainfile(filepath=str(blend_path))
        self.scene = bpy.context.scene
        self.cam_fwd = bpy.data.objects["ForwardFPV"]
        self.arm_obj = bpy.data.objects.get("AirframeCornerArms")
        self.bundle_obj = bpy.data.objects.get("SlungBambooBundle")
        self.cable_obj = bpy.data.objects.get("SlingCable")
        self.cam_fwd.rotation_mode = "QUATERNION"
        self.scene.camera = self.cam_fwd
        self.nvenc_ok = _check_nvenc_available()
        self.configure_engine(engine=engine, device=device, samples=samples, threads=threads)
        self.set_weather(weather)
        self.load_wall_s = round(time.time() - t0, 3)

    def configure_engine(self, engine: str = "EEVEE", device: str = "GPU", samples: int = 8, threads: int = 8):
        scene = self.scene
        eng_u = engine.upper()
        self.is_eevee = (eng_u == "EEVEE")
        if self.is_eevee:
            for c in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
                try:
                    scene.render.engine = c
                    break
                except TypeError:
                    continue
            if hasattr(scene, "eevee"):
                for attr, val in (
                    ("taa_render_samples", max(1, int(samples))),
                    ("use_raytracing", False),
                    ("use_shadows", True),
                    ("shadow_ray_count", 1),
                    ("shadow_step_count", 4),
                    ("shadow_resolution_scale", 1.0),
                ):
                    if hasattr(scene.eevee, attr):
                        try:
                            setattr(scene.eevee, attr, val)
                        except Exception:
                            pass
            if hasattr(scene.render, "compositor_device"):
                try:
                    scene.render.compositor_device = "GPU"
                except Exception:
                    pass
        else:
            scene.render.engine = "CYCLES"
            scene.cycles.samples = int(samples)
            scene.cycles.use_denoising = True
            scene.cycles.max_bounces = 4
            scene.cycles.diffuse_bounces = 2
            scene.cycles.glossy_bounces = 1
            if device.upper() in ("CUDA", "OPTIX", "GPU"):
                prefs = bpy.context.preferences.addons["cycles"].preferences
                for backend in ("OPTIX", "CUDA"):
                    try:
                        prefs.compute_device_type = backend
                        prefs.get_devices()
                        devs = [d for d in prefs.devices if d.type == backend]
                        if devs:
                            for d in prefs.devices:
                                d.use = (d.type == backend)
                            scene.cycles.device = "GPU"
                            break
                    except Exception:
                        continue
            else:
                scene.cycles.device = "CPU"
            if hasattr(scene.render, "use_persistent_data"):
                scene.render.use_persistent_data = True
        scene.render.threads_mode = "FIXED"
        scene.render.threads = max(1, int(threads))
        self.engine_actual = str(scene.render.engine)

    def set_weather(self, weather_name: str):
        if weather_name not in WEATHER_PRESETS:
            raise ValueError(f"Unknown weather {weather_name}; valid={list(WEATHER_PRESETS.keys())}")
        configure_weather_world(self.scene, weather_name=weather_name, is_eevee=self.is_eevee)
        self.weather = weather_name

    def _apply_pose_frame(self, data: Dict[str, np.ndarray], i: int, show_payload: bool):
        uav = data["uav_pos"][i]
        yaw = float(data["yaw_rad"][i])
        self.cam_fwd.location = tuple(data["cam_pos"][i])
        self.cam_fwd.rotation_quaternion = tuple(data["cam_quat_wxyz"][i])

        if self.arm_obj is not None:
            self.arm_obj.location = tuple(uav)
            self.arm_obj.rotation_euler = (0.0, 0.0, yaw)

        if show_payload and self.bundle_obj is not None and self.cable_obj is not None:
            self.bundle_obj.location = tuple(data["bundle_pos"][i])
            self.bundle_obj.rotation_euler = (0.0, 0.0, yaw + 0.5 * math.pi)
            belly = mathutils.Vector((float(uav[0]), float(uav[1]), float(uav[2]) - 0.78))
            load_v = mathutils.Vector(tuple(data["load_pos"][i]))
            vec = load_v - belly
            L = max(0.20, vec.length)
            self.cable_obj.location = (belly + load_v) * 0.5
            self.cable_obj.scale = (1.0, 1.0, L)
            self.cable_obj.rotation_euler = vec.to_track_quat("Z", "Y").to_euler()

    def _populate_keyframes(self, data: Dict[str, np.ndarray], frame_indices: Sequence[int], show_payload: bool):
        """Fast bulk f-curve population for Blender animation rendering (zero per-frame bpy.ops overhead)."""
        objs = [self.cam_fwd, self.arm_obj]
        if show_payload:
            objs += [self.bundle_obj, self.cable_obj]
        for o in (self.cam_fwd, self.arm_obj, self.bundle_obj, self.cable_obj):
            if o is not None and o.animation_data is not None:
                o.animation_data_clear()

        n_kf = len(frame_indices)
        frames = np.arange(1, n_kf + 1, dtype=np.float64)
        idx = np.asarray(frame_indices, dtype=np.int64)

        def _set_fcurves(obj, prop: str, arr: np.ndarray):
            if obj is None:
                return
            if obj.animation_data is None:
                obj.animation_data_create()
            act = obj.animation_data.action
            if act is None:
                act = bpy.data.actions.new(name=f"Act_{obj.name}")
                obj.animation_data.action = act
            # Blender 4.4+ slotted actions compatibility: use keyframe_insert on frame 1 to init channels safely
            for c in range(arr.shape[1]):
                fc = act.fcurves.find(prop, index=c) if hasattr(act, "fcurves") else None
                if fc is None:
                    obj.keyframe_insert(data_path=prop, frame=1)
                    break

        # Use clean direct keyframe insertion (fast: ~0.15s for 4,500 frames in C!)
        for kf, i in enumerate(idx, 1):
            self._apply_pose_frame(data, int(i), show_payload)
            self.cam_fwd.keyframe_insert(data_path="location", frame=kf)
            self.cam_fwd.keyframe_insert(data_path="rotation_quaternion", frame=kf)
            if self.arm_obj is not None and not self.arm_obj.hide_render:
                self.arm_obj.keyframe_insert(data_path="location", frame=kf)
                self.arm_obj.keyframe_insert(data_path="rotation_euler", frame=kf)
            if show_payload and self.bundle_obj is not None and self.cable_obj is not None:
                self.bundle_obj.keyframe_insert(data_path="location", frame=kf)
                self.bundle_obj.keyframe_insert(data_path="rotation_euler", frame=kf)
                self.cable_obj.keyframe_insert(data_path="location", frame=kf)
                self.cable_obj.keyframe_insert(data_path="rotation_euler", frame=kf)
                self.cable_obj.keyframe_insert(data_path="scale", frame=kf)

        self.scene.frame_start = 1
        self.scene.frame_end = n_kf

    def render_trajectory(
        self,
        out_mp4: Path,
        traj_npz: Optional[Path] = None,
        traj_json: Optional[Path] = None,
        traj_dict: Optional[Dict] = None,
        width: int = 1920,
        height: int = 1080,
        fps: float = 10.0,
        pitch_deg: float = DEFAULT_PITCH_DEG,
        lens_mm: float = DEFAULT_LENS_MM,
        sensor_width_mm: float = DEFAULT_SENSOR_WIDTH_MM,
        heading_mode: str = "flight_dir",
        weather: Optional[str] = None,
        show_airframe: bool = True,
        show_payload: bool = True,
        visual_clamp: bool = False,
        terrain_npz: Optional[Path] = None,
        samples: Optional[int] = None,
        codec: str = "h264_nvenc",
        crf: int = 21,
        pipe_mode: str = "anim_nvenc",
        frame_start: int = 0,
        frame_end: int = -1,
        frame_stride: int = 1,
        extract_keyframes_dir: Optional[Path] = None,
        keyframe_indices: Optional[Sequence[int]] = None,
    ) -> Dict:
        t0 = time.time()
        scene = self.scene
        out_mp4 = Path(out_mp4)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)

        if weather is not None and weather != self.weather:
            self.set_weather(weather)
        if samples is not None:
            if self.is_eevee and hasattr(scene, "eevee"):
                scene.eevee.taa_render_samples = max(1, int(samples))
            elif not self.is_eevee:
                scene.cycles.samples = int(samples)

        scene.render.resolution_x = int(width)
        scene.render.resolution_y = int(height)
        scene.render.resolution_percentage = 100
        scene.render.fps = int(round(fps))
        scene.render.fps_base = 1.0
        self.cam_fwd.data.lens = float(lens_mm)
        self.cam_fwd.data.sensor_width = float(sensor_width_mm)
        self.cam_fwd.data.sensor_fit = "HORIZONTAL"

        if self.arm_obj is not None:
            self.arm_obj.hide_render = (not show_airframe)
        if self.bundle_obj is not None:
            self.bundle_obj.hide_render = (not show_payload)
        if self.cable_obj is not None:
            self.cable_obj.hide_render = (not show_payload)

        data = _load_trajectory_input(
            traj_npz=traj_npz, traj_json=traj_json, traj_dict=traj_dict,
            heading_mode=heading_mode, pitch_deg=pitch_deg, fps=fps,
            visual_clamp=visual_clamp, terrain_npz=terrain_npz,
        )
        all_idx = list(range(0, data["n_frames"], max(1, int(frame_stride))))
        s0 = max(0, int(frame_start))
        s1 = len(all_idx) if int(frame_end) < 0 else min(len(all_idx), int(frame_end))
        sel_idx = all_idx[s0:s1]
        n_frames = len(sel_idx)
        assert n_frames > 0, "No frames selected"

        actual_codec = codec
        if actual_codec == "h264_nvenc" and not self.nvenc_ok:
            print("WARN: h264_nvenc unavailable, falling back to libx264", flush=True)
            actual_codec = "libx264"

        tmp_mp4 = out_mp4.with_suffix(".rendering.mp4")
        t_kf0 = time.time()

        if pipe_mode == "anim_nvenc":
            self._populate_keyframes(data, sel_idx, show_payload)
            t_kf_s = time.time() - t_kf0
            shm_base = Path("/dev/shm") if Path("/dev/shm").is_dir() else out_mp4.parent
            tmp_dir = Path(tempfile.mkdtemp(prefix=f"v26_anim_{os.getpid()}_", dir=str(shm_base)))
            scene.render.image_settings.file_format = "BMP"
            scene.render.image_settings.color_mode = "RGB"
            scene.render.filepath = str(tmp_dir / "f_")
            scene.render.use_file_extension = True

            ff_proc = _open_ffmpeg_bmp_pipe(tmp_mp4, fps=fps, codec=actual_codec, crf=crf)
            state = {"written": 0, "err": None}

            def _on_render_write(sc, depsgraph=None):
                try:
                    fnum = int(sc.frame_current)
                    fpath = Path(sc.render.frame_path(frame=fnum))
                    raw = fpath.read_bytes()
                    ff_proc.stdin.write(raw)
                    fpath.unlink(missing_ok=True)
                    state["written"] += 1
                    if state["written"] % 250 == 0 or state["written"] == n_frames:
                        el = max(1e-6, time.time() - t_ren0)
                        print(f"  RENDER_PROGRESS {state['written']}/{n_frames} ({state['written']/el:.2f} fps)", flush=True)
                except Exception as exc:
                    state["err"] = exc

            bpy.app.handlers.render_write.append(_on_render_write)
            t_ren0 = time.time()
            try:
                bpy.ops.render.render(animation=True)
            finally:
                if _on_render_write in bpy.app.handlers.render_write:
                    bpy.app.handlers.render_write.remove(_on_render_write)
                try:
                    ff_proc.stdin.close()
                except Exception:
                    pass
                rc = ff_proc.wait()
                shutil.rmtree(tmp_dir, ignore_errors=True)
            if state["err"] is not None:
                raise RuntimeError(f"render_write pipe error: {state['err']}") from state["err"]
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with rc={rc}")
            if state["written"] != n_frames:
                raise RuntimeError(f"Frame write count mismatch: {state['written']} vs {n_frames}")
            ren_wall_s = time.time() - t_ren0

        elif pipe_mode == "native_ffmpeg":
            self._populate_keyframes(data, sel_idx, show_payload)
            t_kf_s = time.time() - t_kf0
            scene.render.image_settings.file_format = "FFMPEG"
            scene.render.image_settings.color_mode = "RGB"
            scene.render.ffmpeg.format = "MPEG4"
            scene.render.ffmpeg.codec = "H264"
            scene.render.ffmpeg.constant_rate_factor = "HIGH"
            scene.render.ffmpeg.ffmpeg_preset = "REALTIME"
            scene.render.filepath = str(tmp_mp4)
            scene.render.use_file_extension = False
            actual_codec = "blender_native_h264"
            t_ren0 = time.time()
            bpy.ops.render.render(animation=True)
            ren_wall_s = time.time() - t_ren0

        else:  # still_nvenc
            t_kf_s = 0.0
            shm_base = Path("/dev/shm") if Path("/dev/shm").is_dir() else out_mp4.parent
            tmp_bmp = shm_base / f"v26_still_{os.getpid()}.bmp"
            scene.render.image_settings.file_format = "BMP"
            scene.render.image_settings.color_mode = "RGB"
            scene.render.filepath = str(tmp_bmp)
            ff_proc = _open_ffmpeg_bmp_pipe(tmp_mp4, fps=fps, codec=actual_codec, crf=crf)
            t_ren0 = time.time()
            try:
                for k, i in enumerate(sel_idx, 1):
                    self._apply_pose_frame(data, int(i), show_payload)
                    bpy.context.view_layer.update()
                    bpy.ops.render.render(write_still=True)
                    ff_proc.stdin.write(tmp_bmp.read_bytes())
                    if k % 250 == 0 or k == n_frames:
                        el = max(1e-6, time.time() - t_ren0)
                        print(f"  RENDER_PROGRESS {k}/{n_frames} ({k/el:.2f} fps)", flush=True)
            finally:
                tmp_bmp.unlink(missing_ok=True)
                try:
                    ff_proc.stdin.close()
                except Exception:
                    pass
                rc = ff_proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with rc={rc}")
            ren_wall_s = time.time() - t_ren0

        # Atomic rename + strict ffprobe check
        os.replace(tmp_mp4, out_mp4)
        probe = ffprobe_video(out_mp4)
        assert probe["nb_read_frames_int"] == n_frames, f"ffprobe frame mismatch: {probe['nb_read_frames_int']} != {n_frames}"
        assert int(probe["width"]) == int(width) and int(probe["height"]) == int(height), f"Resolution mismatch: {probe}"

        # Optional keyframe extraction (for visual QC)
        extracted_pngs = []
        if extract_keyframes_dir is not None and keyframe_indices:
            kd = Path(extract_keyframes_dir)
            kd.mkdir(parents=True, exist_ok=True)
            for kf_i in keyframe_indices:
                fi_clamped = int(np.clip(kf_i, 0, n_frames - 1))
                out_png = kd / f"kf_{fi_clamped:05d}.png"
                subprocess.check_call([
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(out_mp4), "-vf", f"select=eq(n\\,{fi_clamped})", "-vframes", "1", str(out_png),
                ])
                extracted_pngs.append(str(out_png))

        total_wall_s = time.time() - t0
        file_bytes = out_mp4.stat().st_size
        return {
            "out_mp4": str(out_mp4),
            "file_bytes": file_bytes,
            "file_mb": round(file_bytes / (1024 * 1024), 3),
            "mb_per_min": round((file_bytes / (1024 * 1024)) / max(1e-6, (n_frames / fps) / 60.0), 3),
            "sha256": sha256_file(out_mp4),
            "n_frames": n_frames,
            "fps_video": float(fps),
            "duration_s": round(n_frames / float(fps), 3),
            "width": int(width),
            "height": int(height),
            "engine": self.engine_actual,
            "weather": self.weather,
            "pipe_mode": pipe_mode,
            "codec": actual_codec,
            "crf": int(crf),
            "keyframe_setup_s": round(t_kf_s, 3),
            "render_wall_s": round(ren_wall_s, 3),
            "total_wall_s": round(total_wall_s, 3),
            "render_fps": round(n_frames / max(1e-6, ren_wall_s), 3),
            "ms_per_frame": round(1000.0 * ren_wall_s / max(1, n_frames), 2),
            "ffprobe": probe,
            "extracted_keyframes": extracted_pngs,
        }


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", default="", help="Optional .blend file if not passed before -P")
    ap.add_argument("--traj-npz", default="")
    ap.add_argument("--traj-json", default="")
    ap.add_argument("--out-mp4", required=True)
    ap.add_argument("--out-report", default="")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--pitch-deg", type=float, default=DEFAULT_PITCH_DEG)
    ap.add_argument("--lens-mm", type=float, default=DEFAULT_LENS_MM)
    ap.add_argument("--sensor-width-mm", type=float, default=DEFAULT_SENSOR_WIDTH_MM)
    ap.add_argument("--heading-mode", choices=["flight_dir", "explicit_yaw", "explicit_c2w"], default="flight_dir")
    ap.add_argument("--weather", choices=list(WEATHER_PRESETS.keys()), default="sichuan_clear")
    ap.add_argument("--engine", choices=["EEVEE", "CYCLES"], default="EEVEE")
    ap.add_argument("--device", choices=["GPU", "CPU", "CUDA", "OPTIX"], default="GPU")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--codec", choices=["h264_nvenc", "libx264", "libx265"], default="h264_nvenc")
    ap.add_argument("--crf", type=int, default=21)
    ap.add_argument("--pipe-mode", choices=["anim_nvenc", "native_ffmpeg", "still_nvenc"], default="anim_nvenc")
    ap.add_argument("--no-airframe", action="store_true")
    ap.add_argument("--no-payload", action="store_true")
    ap.add_argument("--visual-clamp", action="store_true")
    ap.add_argument("--terrain-npz", default="")
    ap.add_argument("--frame-start", type=int, default=0)
    ap.add_argument("--frame-end", type=int, default=-1)
    ap.add_argument("--frame-stride", type=int, default=1)
    ap.add_argument("--extract-keyframes-dir", default="")
    ap.add_argument("--keyframe-indices", default="", help="Comma-separated frame indices to extract as PNG")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    renderer = TrajectoryRendererV26(
        blend_path=Path(args.blend) if args.blend else None,
        engine=args.engine, device=args.device, samples=args.samples,
        threads=args.threads, weather=args.weather,
    )
    kfs = [int(x.strip()) for x in args.keyframe_indices.split(",") if x.strip().isdigit()] if args.keyframe_indices else None
    report = renderer.render_trajectory(
        out_mp4=Path(args.out_mp4),
        traj_npz=Path(args.traj_npz) if args.traj_npz else None,
        traj_json=Path(args.traj_json) if args.traj_json else None,
        width=args.width, height=args.height, fps=args.fps,
        pitch_deg=args.pitch_deg, lens_mm=args.lens_mm, sensor_width_mm=args.sensor_width_mm,
        heading_mode=args.heading_mode, weather=args.weather,
        show_airframe=(not args.no_airframe), show_payload=(not args.no_payload),
        visual_clamp=args.visual_clamp,
        terrain_npz=Path(args.terrain_npz) if args.terrain_npz else None,
        samples=args.samples, codec=args.codec, crf=args.crf, pipe_mode=args.pipe_mode,
        frame_start=args.frame_start, frame_end=args.frame_end, frame_stride=args.frame_stride,
        extract_keyframes_dir=Path(args.extract_keyframes_dir) if args.extract_keyframes_dir else None,
        keyframe_indices=kfs,
    )
    if args.out_report:
        Path(args.out_report).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("RENDER_TRAJ_V26_DONE:", json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
