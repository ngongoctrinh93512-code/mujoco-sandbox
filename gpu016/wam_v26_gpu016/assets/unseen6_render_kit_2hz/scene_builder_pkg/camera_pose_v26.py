#!/usr/bin/env python3
"""
Unified Forward FPV Camera Pose & Intrinsics Module for A0048_S0035 v2.6.

Shared identically by:
  - Offline 10 Hz real-flight preprocessing (`prep_a0048_flights.py`)
  - Single-trajectory / simulation rendering (`render_trajectory_v26.py`)
  - External HTTP rendering APIs & OpenWAM dataloaders

Design specifications (v2.6):
  - Single forward horizon-stabilized virtual camera (roll = 0 deg, zero gimbal tilt jump)
  - Fixed pitch relative to horizontal plane: -25.0 deg (never -23/-29 deg toggle)
  - Lens: 14.5 mm on 36.0 mm horizontal sensor (HFOV = 102.30 deg, VFOV = 70.11 deg @ 16:9)
  - Body-to-camera mount offset: +0.90 m forward along heading, -0.32 m vertical
  - Right-handed local ENU world frame aligned to Pad A -> Pad B (+Z up)
  - Outputs both Blender/OpenGL (+X right, +Y up, -Z forward) and OpenCV (+X right, +Y down, +Z forward) c2w
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

DEFAULT_LENS_MM = 14.5
DEFAULT_SENSOR_WIDTH_MM = 36.0
DEFAULT_PITCH_DEG = -25.0
DEFAULT_CAM_OFFSET_FWD_M = 0.90
DEFAULT_CAM_OFFSET_UP_M = -0.32

_BLENDER_TO_OPENCV_4X4 = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)


def compute_camera_intrinsics(
    width: int = 1920,
    height: int = 1080,
    lens_mm: float = DEFAULT_LENS_MM,
    sensor_width_mm: float = DEFAULT_SENSOR_WIDTH_MM,
) -> Dict:
    """Compute exact pinhole intrinsics for horizontal-fit sensor."""
    w = int(width)
    h = int(height)
    lens = float(lens_mm)
    sw = float(sensor_width_mm)
    fx = w * lens / sw
    fy = fx  # square pixels
    cx = 0.5 * w
    cy = 0.5 * h
    sh = sw * float(h) / float(w)
    K = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return {
        "width": w,
        "height": h,
        "lens_mm": lens,
        "sensor_width_mm": sw,
        "sensor_height_mm": round(sh, 6),
        "sensor_fit": "HORIZONTAL",
        "fx": round(fx, 6),
        "fy": round(fy, 6),
        "cx": round(cx, 6),
        "cy": round(cy, 6),
        "K": K.tolist(),
        "hfov_deg": round(math.degrees(2.0 * math.atan(sw / (2.0 * lens))), 4),
        "vfov_deg": round(math.degrees(2.0 * math.atan(sh / (2.0 * lens))), 4),
        "distortion_model": "pinhole_zero_distortion",
        "distortion_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
    }


def _rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 proper rotation matrix to unit quaternion [w, x, y, z] (Shepperd method)."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def compute_smooth_heading_rad(
    vx: np.ndarray,
    vy: np.ndarray,
    dt: float = 0.1,
    init_yaw_rad: Optional[float] = None,
    speed_lock_mps: float = 1.2,
    speed_full_mps: float = 2.5,
    tau_s: float = 0.65,
    max_yaw_rate_dps: float = 95.0,
) -> np.ndarray:
    """
    Compute smooth flight-direction heading (unwrapped radians) with hover heading-lock.

    - Below `speed_lock_mps` (hover, hookup, release, takeoff, landing): heading is smoothly locked
      so GPS micro-jitter never causes wild in-place spinning.
    - Between `speed_lock_mps` and `speed_full_mps`: smooth ramp in tracking gain.
    - Above `speed_full_mps`: first-order exponential tracking with time constant `tau_s` and
      physical yaw-rate cap `max_yaw_rate_dps`.
    - Initial heading automatically looks ahead to the first moving segment if `init_yaw_rad` is None.
    """
    vx_a = np.asarray(vx, dtype=np.float64)
    vy_a = np.asarray(vy, dtype=np.float64)
    n = len(vx_a)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    vxy = np.hypot(vx_a, vy_a)
    if init_yaw_rad is None:
        moving = np.where(vxy > speed_lock_mps)[0]
        if len(moving) > 0:
            i0 = int(moving[0])
            init_yaw = math.atan2(float(vy_a[i0]), float(vx_a[i0]))
        else:
            init_yaw = 0.0
    else:
        init_yaw = float(init_yaw_rad)

    alpha_max = 1.0 - math.exp(-max(1e-4, float(dt)) / max(1e-3, float(tau_s)))
    max_step = math.radians(float(max_yaw_rate_dps)) * max(1e-4, float(dt))
    yaw = np.empty(n, dtype=np.float64)
    cur = init_yaw
    span = max(1e-3, float(speed_full_mps) - float(speed_lock_mps))

    for i in range(n):
        sp = float(vxy[i])
        if sp > speed_lock_mps:
            gain = min(1.0, (sp - speed_lock_mps) / span)
            target = math.atan2(float(vy_a[i]), float(vx_a[i]))
            diff = (target - cur + math.pi) % (2.0 * math.pi) - math.pi
            step = (alpha_max * gain) * diff
            if step > max_step:
                step = max_step
            elif step < -max_step:
                step = -max_step
            cur += step
        yaw[i] = cur

    return np.unwrap(yaw)


def compute_camera_pose(
    uav_pos_enu: Sequence[float],
    yaw_rad: float,
    pitch_deg: float = DEFAULT_PITCH_DEG,
    cam_offset_fwd_m: float = DEFAULT_CAM_OFFSET_FWD_M,
    cam_offset_up_m: float = DEFAULT_CAM_OFFSET_UP_M,
) -> Dict[str, np.ndarray]:
    """
    Canonical horizon-stabilized forward FPV camera pose (used identically for real flights & sim).

    Args:
        uav_pos_enu: [x, y, z] UAV position in local ENU meters (+Z up).
        yaw_rad: Horizontal heading in radians (0 = +X along A->B, pi/2 = +Y).
        pitch_deg: Fixed camera elevation angle relative to horizontal plane (negative = pitch down).
                   Default -25.0 deg.
        cam_offset_fwd_m: Forward mount offset along horizontal heading (+0.90 m).
        cam_offset_up_m: Vertical mount offset (-0.32 m).

    Returns dict with:
        cam_pos: (3,) float64
        c2w_blender: (4, 4) float64 (+X right, +Y up, -Z forward; matches Blender matrix_world)
        c2w_opencv: (4, 4) float64 (+X right, +Y down, +Z forward)
        quat_wxyz: (4,) float64 (Blender QUATERNION rotation for c2w_blender)
        quat_xyzw: (4,) float64
        look_dir: (3,) float64 unit viewing direction in world ENU
    """
    ux, uy, uz = float(uav_pos_enu[0]), float(uav_pos_enu[1]), float(uav_pos_enu[2])
    cy, sy = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    pitch_rad = math.radians(float(pitch_deg))
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)

    cam_pos = np.array(
        [
            ux + float(cam_offset_fwd_m) * cy,
            uy + float(cam_offset_fwd_m) * sy,
            uz + float(cam_offset_up_m),
        ],
        dtype=np.float64,
    )

    # Exact horizon-stabilized orthonormal camera frame (zero roll: x_cam.z == 0)
    # Viewing direction = -z_cam = (cp*cy, cp*sy, sp)
    look_dir = np.array([cp * cy, cp * sy, sp], dtype=np.float64)
    x_cam = np.array([sy, -cy, 0.0], dtype=np.float64)  # right
    z_cam = -look_dir                                    # backward (+Z in OpenGL/Blender camera)
    y_cam = np.array([-sp * cy, -sp * sy, cp], dtype=np.float64)  # up = cross(z_cam, x_cam)

    R = np.column_stack((x_cam, y_cam, z_cam))  # 3x3 proper orthonormal (det = +1)
    c2w_bl = np.eye(4, dtype=np.float64)
    c2w_bl[:3, :3] = R
    c2w_bl[:3, 3] = cam_pos
    c2w_cv = c2w_bl @ _BLENDER_TO_OPENCV_4X4

    q_wxyz = _rotmat_to_quat_wxyz(R)
    q_xyzw = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float64)

    return {
        "cam_pos": cam_pos,
        "c2w_blender": c2w_bl,
        "c2w_opencv": c2w_cv,
        "quat_wxyz": q_wxyz,
        "quat_xyzw": q_xyzw,
        "look_dir": look_dir,
    }


def compute_camera_poses_batch(
    uav_pos_enu: np.ndarray,
    yaw_rad: np.ndarray,
    pitch_deg: float = DEFAULT_PITCH_DEG,
    cam_offset_fwd_m: float = DEFAULT_CAM_OFFSET_FWD_M,
    cam_offset_up_m: float = DEFAULT_CAM_OFFSET_UP_M,
) -> Dict[str, np.ndarray]:
    """Vectorized batch version of `compute_camera_pose` for N frames (exact match to scalar)."""
    pos = np.asarray(uav_pos_enu, dtype=np.float64)
    yr = np.asarray(yaw_rad, dtype=np.float64)
    n = len(yr)
    assert pos.shape == (n, 3), f"Expected (N,3) positions, got {pos.shape}"

    cy = np.cos(yr)
    sy = np.sin(yr)
    pitch_rad = math.radians(float(pitch_deg))
    cp = math.cos(pitch_rad)
    sp = math.sin(pitch_rad)

    cam_pos = np.empty((n, 3), dtype=np.float64)
    cam_pos[:, 0] = pos[:, 0] + float(cam_offset_fwd_m) * cy
    cam_pos[:, 1] = pos[:, 1] + float(cam_offset_fwd_m) * sy
    cam_pos[:, 2] = pos[:, 2] + float(cam_offset_up_m)

    c2w_bl = np.zeros((n, 4, 4), dtype=np.float64)
    # Column 0: x_cam = (sy, -cy, 0)
    c2w_bl[:, 0, 0] = sy
    c2w_bl[:, 1, 0] = -cy
    c2w_bl[:, 2, 0] = 0.0
    # Column 1: y_cam = (-sp*cy, -sp*sy, cp)
    c2w_bl[:, 0, 1] = -sp * cy
    c2w_bl[:, 1, 1] = -sp * sy
    c2w_bl[:, 2, 1] = cp
    # Column 2: z_cam = (-cp*cy, -cp*sy, -sp)
    c2w_bl[:, 0, 2] = -cp * cy
    c2w_bl[:, 1, 2] = -cp * sy
    c2w_bl[:, 2, 2] = -sp
    # Column 3: translation
    c2w_bl[:, :3, 3] = cam_pos
    c2w_bl[:, 3, 3] = 1.0

    c2w_cv = c2w_bl @ _BLENDER_TO_OPENCV_4X4
    q_wxyz = np.empty((n, 4), dtype=np.float64)
    for i in range(n):
        q = _rotmat_to_quat_wxyz(c2w_bl[i, :3, :3])
        if i > 0 and float(np.dot(q_wxyz[i - 1], q)) < 0.0:
            q = -q
        q_wxyz[i] = q

    return {
        "cam_pos": cam_pos,
        "c2w_blender": c2w_bl,
        "c2w_opencv": c2w_cv,
        "quat_wxyz": q_wxyz,
    }


def _self_test():
    intr = compute_camera_intrinsics(1920, 1080)
    assert abs(intr["fx"] - 1920 * 14.5 / 36.0) < 1e-6
    assert abs(intr["hfov_deg"] - 102.30) < 0.05

    pos = np.array([[10.0, 20.0, 130.0], [15.0, 22.0, 132.0]], dtype=np.float64)
    yaws = np.array([0.0, 0.5], dtype=np.float64)
    batch = compute_camera_poses_batch(pos, yaws, pitch_deg=-25.0)
    for i in range(2):
        sc = compute_camera_pose(pos[i], yaws[i], pitch_deg=-25.0)
        assert np.max(np.abs(sc["c2w_blender"] - batch["c2w_blender"][i])) < 1e-12
        assert np.max(np.abs(sc["c2w_opencv"] - batch["c2w_opencv"][i])) < 1e-12
        R = sc["c2w_blender"][:3, :3]
        assert np.max(np.abs(R.T @ R - np.eye(3))) < 1e-12
        assert abs(np.linalg.det(R) - 1.0) < 1e-12
        assert abs(R[2, 0]) < 1e-12  # zero roll
        # Look dir pitch check: -Z_cam z-component == sin(-25 deg)
        assert abs((-R[2, 2]) - math.sin(math.radians(-25.0))) < 1e-12
    print("CAMERA_POSE_V26_SELF_TEST_PASS", intr["hfov_deg"], intr["vfov_deg"])


if __name__ == "__main__":
    _self_test()
