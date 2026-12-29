#!/usr/bin/env python3
"""P0-1 Canonical Video & Action-Token I/O Contract (`canonical_io_v26.py`).

Enforces ONE unified physical schema across:
  - Training dataset extraction (`full_545_v26`)
  - Single-site S0035 18-clip evaluation (`clips_18`)
  - 6-unseen-mountain 30-clip evaluation (`clips_30_2hz`)
  - Multi-step closed-loop visual feedback rollouts (P1-3)

Canonical Video Contract:
  - n_frames   = 17 (frame 0..16, covering past 8.0 s context up to decision time t0)
  - fps        = 2.0 Hz (dt = 0.5 s per frame, matching training STRIDE_10HZ = 5 on 10 Hz video)
  - duration_s = 8.0 s (16 intervals * 0.5 s = 8.0 s; container duration 8.0..8.5 s)

Canonical [16, 7] Action Token Contract (16 future steps @ 2.0 Hz = next 8.0 s):
  - dim[0]: payload_kg / 72.0                  (0.0 for swap_battery)
  - dim[1]: clip(lateral_offset_m / 30.0, -2, 2)
  - dim[2]: clip(vxy_mps, 0, 15) / 12.0        (horizontal ground speed)
  - dim[3]: clip(vup_mps, -8, 8) / 6.0         (TRUE vertical climb/descent speed vz, NEVER constant 1.0!)
  - dim[4]: clip(h_cop30_m, -10, 120) / 30.0   (planned height above Coarse-30m-DEM)
  - dim[5]: is_loaded_flag                     (1.0 for loaded flight, 0.0 for swap/empty)
  - dim[6]: clip(fwd_m / 80.0, -1.5, 1.5) * 0.5 + 0.5 * u   (u = linspace(1/16, 1, 16))
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

ACTION_SCHEMA_VERSION = "v26_p0_canonical_16x7"
CANONICAL_N_FRAMES = 17
CANONICAL_FPS = 2.0
CANONICAL_DT_S = 0.5
CANONICAL_DURATION_S = 8.0  # (17 - 1) * 0.5 s = 8.0 s span


def action_to_tokens_16x7_canonical(
    action: Dict[str, Any],
    dist_m: Optional[float] = None,
) -> np.ndarray:
    """Convert any v2.6 candidate action dict into the canonical [16, 7] token sequence
    matching `build_pilot50_dataset.extract_action_tokens_16x7` channel-by-channel."""
    u = np.linspace(1.0 / 16.0, 1.0, 16, dtype=np.float32)
    grid = np.linspace(0.0, 1.0, 13, dtype=np.float32)
    is_swap = 1.0 if action.get("action_type") == "swap_battery" else 0.0

    ys_13 = np.asarray(action["ys"], dtype=np.float32)
    vs_13 = np.asarray(action["vs"], dtype=np.float32)
    hs_13 = np.asarray(action["hs"], dtype=np.float32)
    zs_13 = np.asarray(action["zs_world"], dtype=np.float32) if "zs_world" in action else hs_13

    # Effective corridor horizontal span (m)
    if dist_m is not None and float(dist_m) > 1.0:
        span_m = float(dist_m)
    elif "length" in action and float(action["length"]) > 1.0:
        span_m = float(action["length"])
    else:
        span_m = 200.0

    # Sample the next 8.0 s (16 steps @ dt = 0.5 s) along the planned candidate trajectory!
    # Forward distance covered in 8.0 s at planned cruise speed v_mean:
    v_mean = float(np.clip(np.mean(vs_13), 1.0, 15.0)) if is_swap < 0.5 else 0.0
    fwd_m = np.cumsum(np.full(16, v_mean * CANONICAL_DT_S, dtype=np.float32))
    frac_path = np.clip(fwd_m / max(span_m, 1.0), 0.0, 1.0)

    # Interpolate planned y, vxy, h_cop30, and z_world along the exact 8.0 s horizon
    y_16 = np.interp(frac_path, grid, ys_13).astype(np.float32)
    v_16 = np.interp(frac_path, grid, vs_13).astype(np.float32) if is_swap < 0.5 else np.zeros(16, dtype=np.float32)
    h_16 = np.interp(frac_path, grid, hs_13).astype(np.float32)

    # TRUE vertical velocity vz (m/s) along the 16 future 0.5 s intervals (dim[3])!
    if is_swap > 0.5:
        vup_16 = np.zeros(16, dtype=np.float32)
    else:
        frac_prev = np.concatenate([[0.0], frac_path[:-1]])
        z_cur = np.interp(frac_path, grid, zs_13).astype(np.float32)
        z_prev = np.interp(frac_prev, grid, zs_13).astype(np.float32)
        vup_16 = (z_cur - z_prev) / float(CANONICAL_DT_S)

    kg_norm = 0.0 if is_swap > 0.5 else float(action["kg"]) / 72.0
    loaded_flag = 0.0 if is_swap > 0.5 else 1.0

    arr = np.stack(
        [
            np.full(16, kg_norm, dtype=np.float32),
            np.clip(y_16 / 30.0, -2.0, 2.0),
            np.clip(v_16, 0.0, 15.0) / 12.0,
            np.clip(vup_16, -8.0, 8.0) / 6.0,
            np.clip(h_16, -10.0, 120.0) / 30.0,
            np.full(16, loaded_flag, dtype=np.float32),
            np.clip(fwd_m / 80.0, -1.5, 1.5) * 0.5 + 0.5 * u,
        ],
        axis=1,
    ).astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=2.0, neginf=-2.0)
    assert arr.shape == (16, 7) and np.isfinite(arr).all()
    return arr


def probe_video_parity(mp4_path: Path) -> Dict[str, Any]:
    """Probe MP4 via ffprobe and verify canonical 17 frames @ 2.0 Hz (8.0 s span)."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-count_frames",
        "-show_entries", "stream=nb_read_frames,nb_frames,r_frame_rate,avg_frame_rate,duration,width,height",
        "-of", "json", str(mp4_path),
    ]
    import shutil
    if shutil.which("ffprobe") is None:
        import cv2
        cap = cv2.VideoCapture(str(mp4_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        nf = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        cap.release()
        span = (nf - 1) / fps if fps > 0 and nf > 1 else 0.0
        return {"n_frames": nf, "fps": round(fps, 4), "span_s": round(span, 4), "probe": "cv2"}
    out = subprocess.check_output(cmd, text=True)
    st = json.loads(out)["streams"][0]
    n_frames = int(st.get("nb_read_frames") or st.get("nb_frames") or 0)
    rfr = str(st.get("r_frame_rate", "0/1"))
    num, den = rfr.split("/")
    fps = float(num) / max(float(den), 1e-6)
    span_s = (n_frames - 1) / max(fps, 1e-6) if n_frames > 1 else 0.0
    dur_s = float(st.get("duration") or span_s)
    return {
        "path": str(mp4_path),
        "n_frames": n_frames,
        "fps": round(fps, 4),
        "span_s": round(span_s, 3),
        "container_duration_s": round(dur_s, 3),
        "width": int(st.get("width", 0)),
        "height": int(st.get("height", 0)),
    }


def assert_video_parity(mp4_path: Path) -> Dict[str, Any]:
    info = probe_video_parity(mp4_path)
    assert info["n_frames"] == CANONICAL_N_FRAMES, f"Video frame count mismatch: {info}"
    assert abs(info["fps"] - CANONICAL_FPS) < 0.1, f"Video FPS mismatch (expected 2.0 Hz): {info}"
    assert abs(info["span_s"] - CANONICAL_DURATION_S) < 0.25, f"Video span mismatch (expected 8.0 s): {info}"
    return info
