#!/usr/bin/env python3
"""
Full-Flight 10 Hz Trajectory Preprocessor, Camera Pose Generator & v2.6 Terrain Audit for A0048_S0035.

Runs CPU-only on worker14 (NEVER touches any GPU!). Processes all 532 core flights from
`scenes20_10hz_radar_agl.parquet` + 13 qualified full-box single-lap extra flights (= 545 flights)
and catalogs all 63 extra flights in `flights_index_v26.parquet`.

Strict scientific & engineering guarantees:
  1. Continuous full-flight 10 Hz timeline (NO 60 s splitting).
  2. Strict separation of `measured` vs `reconstructed` vs `terrain_model` vs `audit_flag` fields.
  3. ZERO silent trajectory tampering: raw_x/y/z preserved verbatim; per-frame anomaly flags
     (`anom_ground_clip`, `anom_canopy_clip`, `anom_sling_clip`, `anom_out_of_box`,
      `anom_radar_jump`, `anom_data_gap`) and minimal suggestion `corr_dz_m` recorded.
  4. Camera extrinsics (`c2w_forward_blender`, `c2w_forward_opencv`, `K_forward`) generated via
     canonical `camera_pose_v26.compute_camera_pose()` with fixed pitch = -25.0 deg,
     lens = 14.5 mm / sensor_width = 36.0 mm, smooth hover-locked flight-direction heading.
  5. Per-flight outputs:
       - `frames_10hz.parquet` (zstd)
       - `frames_10hz.npz` (float64/float32/bool arrays ready for PyTorch/OpenWAM & Blender)
       - `flight_manifest.json` (provenance schema, anchors, anomaly summary)
  6. Site-level outputs:
       - `flights_index_v26.parquet` (all 595 flights: 532 core + 63 extra)
       - `A0048_S0035_v26_terrain_audit.json` & `.csv`
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from scipy.ndimage import gaussian_filter1d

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
from terrain_v26 import TerrainV26

PHASE_IDS = {
    "TAKEOFF_A": 0,
    "CRUISE_TO_B": 1,
    "DESCEND_HOOK_B": 2,
    "HOVER_HOOK_B": 3,
    "LIFT_OFF_B": 4,
    "CLIMB_CRUISE_TO_A": 5,
    "SETTLE_RELEASE_A": 6,
    "RETURN_LAND_A": 7,
}

FIELD_PROVENANCE = {
    # Measured / directly transformed from DJI 10 Hz flight telemetry
    "frame_idx": "timeline_index",
    "unix_ts_ms": "measured",
    "t_s": "measured",
    "meas_lat": "measured",
    "meas_lon": "measured",
    "raw_x_m": "measured_transformed_enu",
    "raw_y_m": "measured_transformed_enu",
    "raw_z_m": "measured_transformed_enu",
    "meas_rel_h_m": "measured",
    "meas_vxy_mps": "measured",
    "meas_vup_mps": "measured",
    "meas_vx_raw_mps": "measured",
    "meas_vy_raw_mps": "measured",
    "meas_vz_raw_mps": "measured",
    "meas_load_kg": "measured",
    "meas_soc_pct": "measured",
    "meas_mode": "measured",
    "meas_rtk_code": "measured",
    "meas_sat_cnt": "measured",
    "meas_f10_event": "measured",
    "meas_radar_alt_raw_m": "measured",
    "meas_radar_alt_clean_m": "measured_cleaned_v24",
    "meas_radar_source_flag": "measured_cleaned_v24",
    # Terrain v2.6 queries at (raw_x, raw_y)
    "terr_z_fab_m": "terrain_model_fabdem",
    "terr_z_cop30_m": "terrain_model_cop30",
    "terr_z_surf_emp_m": "terrain_model_v26_empirical_3m",
    "terr_z_gnd_v26_m": "terrain_model_v26_ground",
    "terr_z_top_v26_m": "terrain_model_v26_surface_top",
    "terr_radar_weight": "terrain_model_v26_empirical_3m",
    "terr_chm_1m": "terrain_model_meta_chm_1m",
    # Audit flags & non-destructive vertical clearance suggestion
    "anom_ground_clip": "audit_flag_on_raw_trajectory",
    "anom_canopy_clip": "audit_flag_on_raw_trajectory",
    "anom_sling_clip": "audit_flag_on_raw_trajectory",
    "anom_out_of_box": "audit_flag_on_raw_trajectory",
    "anom_radar_jump": "audit_flag_on_raw_trajectory",
    "anom_data_gap": "audit_flag_on_raw_trajectory",
    "corr_dz_m": "audit_suggested_min_vertical_clearance_m",
    # Reconstructed kinematics, payload pendulum, attitude, phase & camera
    "applied_dz_m": "reconstructed_render_offset_m",
    "render_x_m": "reconstructed_render_pose",
    "render_y_m": "reconstructed_render_pose",
    "render_z_m": "reconstructed_render_pose",
    "rec_vx_mps": "reconstructed_smoothed_kinematics",
    "rec_vy_mps": "reconstructed_smoothed_kinematics",
    "rec_vz_mps": "reconstructed_smoothed_kinematics",
    "rec_ax_mps2": "reconstructed_smoothed_kinematics",
    "rec_ay_mps2": "reconstructed_smoothed_kinematics",
    "rec_az_mps2": "reconstructed_smoothed_kinematics",
    "rec_yaw_deg": "reconstructed_flight_dir_heading_hover_locked",
    "rec_yaw_rate_dps": "reconstructed_flight_dir_heading_hover_locked",
    "rec_est_roll_deg": "reconstructed_from_accel",
    "rec_est_pitch_deg": "reconstructed_from_accel",
    "rec_uav_quat_w": "reconstructed_from_accel_and_heading",
    "rec_uav_quat_x": "reconstructed_from_accel_and_heading",
    "rec_uav_quat_y": "reconstructed_from_accel_and_heading",
    "rec_uav_quat_z": "reconstructed_from_accel_and_heading",
    "rec_is_loaded": "reconstructed_hysteresis_load_state",
    "rec_lap_idx": "reconstructed_cycle_index",
    "rec_phase": "reconstructed_operation_phase",
    "rec_phase_id": "reconstructed_operation_phase",
    "rec_load_x_m": "reconstructed_10m_damped_spherical_pendulum",
    "rec_load_y_m": "reconstructed_10m_damped_spherical_pendulum",
    "rec_load_z_m": "reconstructed_10m_damped_spherical_pendulum",
    "rec_bundle_x_m": "reconstructed_10m_damped_spherical_pendulum",
    "rec_bundle_y_m": "reconstructed_10m_damped_spherical_pendulum",
    "rec_bundle_z_m": "reconstructed_10m_damped_spherical_pendulum",
    "rec_swing_theta_x_rad": "reconstructed_10m_damped_spherical_pendulum",
    "rec_swing_theta_y_rad": "reconstructed_10m_damped_spherical_pendulum",
    "rec_swing_deg": "reconstructed_10m_damped_spherical_pendulum",
    "rec_tension_N": "reconstructed_10m_damped_spherical_pendulum",
    "cam_pitch_deg": "reconstructed_camera_fixed_minus25deg",
    "cam_pos_x_m": "reconstructed_camera_pose_v26",
    "cam_pos_y_m": "reconstructed_camera_pose_v26",
    "cam_pos_z_m": "reconstructed_camera_pose_v26",
}


def _segment_loaded_hysteresis(load_kg: np.ndarray, dt: float = 0.1,
                               on_kg: float = 20.0, off_kg: float = 10.0,
                               min_dwell_s: float = 1.5) -> np.ndarray:
    loaded = np.zeros(len(load_kg), dtype=bool)
    state = False
    min_n = max(1, int(round(min_dwell_s / max(dt, 1e-3))))
    pending = 0
    for i, w in enumerate(load_kg):
        if not state:
            if w > on_kg:
                pending += 1
                if pending >= min_n:
                    state = True
                    pending = 0
            else:
                pending = 0
        else:
            if w < off_kg:
                pending += 1
                if pending >= min_n:
                    state = False
                    pending = 0
            else:
                pending = 0
        loaded[i] = state
    return loaded


def _find_loaded_intervals(loaded: np.ndarray, min_len: int = 30) -> List[Tuple[int, int]]:
    out = []
    i, n = 0, len(loaded)
    while i < n:
        if loaded[i]:
            j = i
            while j < n and loaded[j]:
                j += 1
            if j - i >= min_len:
                out.append((i, j - 1))
            i = j
        else:
            i += 1
    return out


def _simulate_damped_pendulum(ax: np.ndarray, ay: np.ndarray, dt: float = 0.1,
                              cable_len_m: float = 10.0, zeta: float = 0.12,
                              substeps: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    g = 9.81
    L = max(2.0, float(cable_len_m))
    wn = math.sqrt(g / L)
    h = dt / float(substeps)
    n = len(ax)
    tx = np.zeros(n, dtype=np.float64)
    ty = np.zeros(n, dtype=np.float64)
    th_x = th_y = om_x = om_y = 0.0
    max_rad = math.radians(38.0)
    for i in range(n):
        ax_i = float(np.clip(ax[i], -6.5, 6.5))
        ay_i = float(np.clip(ay[i], -6.5, 6.5))
        for _ in range(substeps):
            al_x = -2.0 * zeta * wn * om_x - (g / L) * math.sin(th_x) - ax_i / L
            al_y = -2.0 * zeta * wn * om_y - (g / L) * math.sin(th_y) - ay_i / L
            om_x += al_x * h
            om_y += al_y * h
            th_x = float(np.clip(th_x + om_x * h, -max_rad, max_rad))
            th_y = float(np.clip(th_y + om_y * h, -max_rad, max_rad))
        tx[i] = th_x
        ty[i] = th_y
    return tx, ty, np.degrees(np.hypot(tx, ty))


def _euler_zyx_to_quat_wxyz_batch(roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    cr, sr = np.cos(0.5 * roll), np.sin(0.5 * roll)
    cp, sp = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    q = np.column_stack((w, x, y, z))
    q /= np.maximum(1e-12, np.linalg.norm(q, axis=1, keepdims=True))
    return q


def _clean_radar_fallback(radar_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fallback radar cleaning for the 13 extra flights not in scenes20_10hz_radar_agl.parquet."""
    r = np.asarray(radar_raw, dtype=np.float64)
    flag = np.zeros(len(r), dtype=np.int8)
    clean = r.copy()
    bad_nan = ~np.isfinite(r)
    bad_oor = np.isfinite(r) & ((r < 0.0) | (r > 58.8))
    flag[bad_nan] = 6
    flag[bad_oor] = 2
    clean[bad_nan | bad_oor] = np.nan
    return clean, flag


# Globals initialized once per worker process
_G_TERR: TerrainV26 | None = None
_G_META: dict | None = None
_G_W2E = None
_G_UX = 1.0
_G_UY = 0.0
_G_INTR: dict | None = None
_G_OUT_ROOT: Path | None = None
_G_VISUAL_CLAMP = True
_G_MIN_CLAMP_AGL = 0.90


def _init_worker(scene_dir_s: str, terrain_npz_s: str, out_root_s: str, visual_clamp: bool, min_clamp_agl: float):
    global _G_TERR, _G_META, _G_W2E, _G_UX, _G_UY, _G_INTR, _G_OUT_ROOT, _G_VISUAL_CLAMP, _G_MIN_CLAMP_AGL
    scene_dir = Path(scene_dir_s)
    _G_META = json.loads((scene_dir / "scene_meta.json").read_text())
    _G_TERR = TerrainV26(Path(terrain_npz_s))
    lon_a, lat_a = float(_G_META["lon_lat_A"][0]), float(_G_META["lon_lat_A"][1])
    lon_b, lat_b = float(_G_META["lon_lat_B"][0]), float(_G_META["lon_lat_B"][1])
    crs_enu = CRS.from_proj4(f"+proj=aeqd +lat_0={lat_a} +lon_0={lon_a} +datum=WGS84 +units=m +no_defs")
    _G_W2E = Transformer.from_crs("EPSG:4326", crs_enu, always_xy=True)
    eb, nb = _G_W2E.transform(lon_b, lat_b)
    dab = math.hypot(eb, nb)
    _G_UX, _G_UY = eb / dab, nb / dab
    _G_INTR = compute_camera_intrinsics(1920, 1080, DEFAULT_LENS_MM, DEFAULT_SENSOR_WIDTH_MM)
    _G_OUT_ROOT = Path(out_root_s)
    _G_VISUAL_CLAMP = bool(visual_clamp)
    _G_MIN_CLAMP_AGL = float(min_clamp_agl)


def _process_one_flight(task: dict) -> dict:
    rid = task["rid"]
    cohort = task["cohort"]
    fi_info = task["fi_info"]
    df_raw = task["df_raw"]
    df_rad = task["df_rad"]

    terr = _G_TERR
    meta = _G_META
    assert terr is not None and meta is not None

    # Sort & deduplicate raw DB 10 Hz rows on t_s
    df = df_raw.sort_values("t_s").drop_duplicates("t_s").reset_index(drop=True)
    # Merge cleaned radar columns from scenes20_10hz_radar_agl if available
    if df_rad is not None and len(df_rad) > 0:
        dr = df_rad.sort_values("t_s").drop_duplicates("t_s")[
            ["t_s", "radar_alt_raw_m", "radar_alt_clean_m", "radar_source_flag"]
        ].copy()
        dr["t_key"] = np.round(dr["t_s"].to_numpy(dtype=np.float64) * 10.0).astype(np.int64)
        df["t_key"] = np.round(df["t_s"].to_numpy(dtype=np.float64) * 10.0).astype(np.int64)
        df = df.merge(dr.drop(columns=["t_s"]), on="t_key", how="left").drop(columns=["t_key"])
    else:
        r_raw = df["radar_alt_m"].to_numpy(dtype=np.float64) if "radar_alt_m" in df.columns else np.full(len(df), np.nan)
        r_clean, r_flag = _clean_radar_fallback(r_raw)
        df["radar_alt_raw_m"] = r_raw
        df["radar_alt_clean_m"] = r_clean
        df["radar_source_flag"] = r_flag

    t_orig = df["t_s"].to_numpy(dtype=np.float64)
    t0, t1 = float(t_orig[0]), float(t_orig[-1])
    n_u = int(round((t1 - t0) * 10.0)) + 1
    t_u = np.round(t0 + np.arange(n_u, dtype=np.float64) * 0.1, 3)

    # Exact linear bracket mapping onto uniform 10 Hz grid (detecting real data gaps!)
    pos = np.clip(np.searchsorted(t_orig, t_u, side="right") - 1, 0, max(0, len(t_orig) - 2))
    pos_hi = np.minimum(pos + 1, len(t_orig) - 1)
    dt_pair = np.maximum(1e-9, t_orig[pos_hi] - t_orig[pos])
    w = np.clip((t_u - t_orig[pos]) / dt_pair, 0.0, 1.0)
    near_lo = np.abs(w) < 1e-3
    near_hi = np.abs(w - 1.0) < 1e-3
    w = np.where(near_lo | near_hi, 0.0, w)
    src_lo = np.where(near_hi, pos_hi, pos)
    src_hi = np.where(near_lo | near_hi, src_lo, pos_hi)
    idx_nn = np.where(w < 0.5, src_lo, src_hi)

    raw_gap_dt = np.where(src_lo == src_hi, 0.0, t_orig[src_hi] - t_orig[src_lo])
    dt_step_orig = np.diff(t_orig, prepend=t_orig[0])
    anom_data_gap = (raw_gap_dt > 0.25) | (dt_step_orig[idx_nn] > 0.25)

    def _lerp_preserve_nan(col: str, default=np.nan) -> np.ndarray:
        if col not in df.columns:
            return np.full(n_u, default, dtype=np.float64)
        arr = df[col].to_numpy(dtype=np.float64)
        a = arr[src_lo]
        b = arr[src_hi]
        same = (src_lo == src_hi)
        return np.where(same, a, np.where(np.isfinite(a) & np.isfinite(b), (1.0 - w) * a + w * b, np.nan))

    lat = _lerp_preserve_nan("lat")
    lon = _lerp_preserve_nan("lon")
    rel_h = _lerp_preserve_nan("rel_h_m")
    vxy_meas = _lerp_preserve_nan("vxy", 0.0)
    vup_meas = _lerp_preserve_nan("vup", 0.0)
    vx_raw = _lerp_preserve_nan("vx")
    vy_raw = _lerp_preserve_nan("vy")
    vz_raw = _lerp_preserve_nan("vz")
    load_kg_meas = _lerp_preserve_nan("load_kg")
    soc_meas = _lerp_preserve_nan("soc_pct")
    f10_ev = _lerp_preserve_nan("f10_event")
    rad_raw = _lerp_preserve_nan("radar_alt_raw_m")
    rad_clean = _lerp_preserve_nan("radar_alt_clean_m")

    mode_arr = df["mode"].fillna(-1).to_numpy(dtype=np.int16)[idx_nn] if "mode" in df.columns else np.full(n_u, -1, dtype=np.int16)
    rtk_arr = df["rtk_code"].fillna(-1).to_numpy(dtype=np.int8)[idx_nn] if "rtk_code" in df.columns else np.full(n_u, -1, dtype=np.int8)
    sat_arr = df["sat_cnt"].fillna(-1).to_numpy(dtype=np.int16)[idx_nn] if "sat_cnt" in df.columns else np.full(n_u, -1, dtype=np.int16)
    rad_flag = df["radar_source_flag"].fillna(6).to_numpy(dtype=np.int8)[idx_nn]

    # Mark missing rel_h_m frames in anom_data_gap as well
    anom_data_gap = anom_data_gap | (~np.isfinite(rel_h)) | (~np.isfinite(lat)) | (~np.isfinite(lon))

    # Fill isolated NaNs only for geometry projection (keeping meas_* NaN verbatim!)
    lat_f = pd.Series(lat).interpolate().bfill().ffill().to_numpy(dtype=np.float64)
    lon_f = pd.Series(lon).interpolate().bfill().ffill().to_numpy(dtype=np.float64)

    # Exact WGS84 -> scenes_20 local ENU aligned to A -> B
    ee, nn = _G_W2E.transform(lon_f, lat_f)
    raw_x = _G_UX * ee + _G_UY * nn
    raw_y = -_G_UY * ee + _G_UX * nn

    # Query v2.6 terrain & empirical surface at (raw_x, raw_y)
    tq = terr.sample_all(raw_x, raw_y)
    z_fab = tq["z_fab"]
    z_cop = tq["z_cop"]
    z_surf_emp = tq["z_surf_emp"]
    z_gnd_v26 = tq["z_gnd_v26"]
    z_top_v26 = tq["z_top_v26"]
    rw_arr = tq["radar_weight"]
    chm_arr = tq["chm_1m"]
    in_box = tq["in_box"]

    # Vertical anchor at stationary takeoff matching zhushan_env v2.6 / build_scenes20_elev_v24
    fin_h = np.isfinite(rel_h)
    vxy_fill = np.nan_to_num(vxy_meas, nan=0.0)
    if np.any(fin_h):
        f0 = int(np.where(fin_h)[0][0])
        stat = fin_h & (np.arange(n_u) < f0 + 60) & (vxy_fill < 0.8) & (rel_h < 3.0)
        if np.sum(stat) >= 5:
            z0_takeoff = float(np.median(z_fab[stat] - rel_h[stat]))
            tk_idx = int(np.where(stat)[0][0])
        else:
            sl = slice(f0, min(n_u, f0 + 15))
            z0_takeoff = float(np.median(z_fab[sl] - rel_h[sl]))
            tk_idx = f0
    else:
        z0_takeoff = float(meta["pad_A"][2])
        tk_idx = 0

    # Raw Z untouched! Fill leading/isolated NaN rel_h only for kinematics/rendering
    raw_z_exact = z0_takeoff + rel_h
    rel_h_fill = pd.Series(rel_h).interpolate().bfill().ffill().fillna(0.0).to_numpy(dtype=np.float64)
    raw_z_fill = z0_takeoff + rel_h_fill

    # Suggested minimal vertical clearance (never modifies raw_z_exact!)
    corr_dz = np.maximum(0.0, (z_gnd_v26 + _G_MIN_CLAMP_AGL) - raw_z_fill)
    applied_dz = corr_dz if _G_VISUAL_CLAMP else np.zeros_like(corr_dz)
    render_x = raw_x.copy()
    render_y = raw_y.copy()
    render_z = raw_z_fill + applied_dz

    # Smooth 3D velocity & acceleration (reconstructed from continuous trajectory)
    dt = 0.1
    xs = gaussian_filter1d(render_x, sigma=2.0)
    ys = gaussian_filter1d(render_y, sigma=2.0)
    zs = gaussian_filter1d(render_z, sigma=2.0)
    rec_vx = np.gradient(xs, dt)
    rec_vy = np.gradient(ys, dt)
    rec_vz = np.gradient(zs, dt)
    rec_ax = np.gradient(gaussian_filter1d(rec_vx, sigma=1.5), dt)
    rec_ay = np.gradient(gaussian_filter1d(rec_vy, sigma=1.5), dt)
    rec_az = np.gradient(gaussian_filter1d(rec_vz, sigma=1.5), dt)
    rec_vxy = np.hypot(rec_vx, rec_vy)

    # Smooth flight-direction heading with hover heading-lock (shared camera_pose_v26 module)
    yaw_rad = compute_smooth_heading_rad(rec_vx, rec_vy, dt=dt, init_yaw_rad=None)
    yaw_deg = np.degrees(yaw_rad)
    yaw_rate_dps = np.gradient(yaw_deg, dt)

    # Estimated airframe attitude from horizontal acceleration (clearly marked reconstructed!)
    cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
    a_fwd = rec_ax * cy + rec_ay * sy
    a_right = rec_ax * sy - rec_ay * cy
    est_pitch_rad = np.clip(-np.arctan2(a_fwd, 9.81), -math.radians(18.0), math.radians(18.0))
    est_roll_rad = np.clip(np.arctan2(a_right, 9.81), -math.radians(18.0), math.radians(18.0))
    est_roll_deg = np.degrees(est_roll_rad)
    est_pitch_deg = np.degrees(est_pitch_rad)
    uav_quat_wxyz = _euler_zyx_to_quat_wxyz_batch(est_roll_rad, est_pitch_rad, yaw_rad)

    # Load hysteresis & 10 m damped spherical pendulum reconstruction
    cable_len_m = 10.0
    load_kg_fill = np.maximum(0.0, np.nan_to_num(load_kg_meas, nan=0.0))
    is_loaded = _segment_loaded_hysteresis(load_kg_fill, dt=dt)
    intervals = _find_loaded_intervals(is_loaded, min_len=30)
    th_x, th_y, swing_deg = _simulate_damped_pendulum(rec_ax, rec_ay, dt=dt, cable_len_m=cable_len_m)

    # Per-lap pickup / dropoff ground anchors from actual flight load transitions
    pickup_anchors = []
    dropoff_anchors = []
    for lo, lf in intervals:
        px, py = float(raw_x[lo]), float(raw_y[lo])
        dx, dy = float(raw_x[lf]), float(raw_y[lf])
        pz = float(terr.sample_ground_v26(px, py)[0])
        dz_g = float(terr.sample_ground_v26(dx, dy)[0])
        pickup_anchors.append([round(px, 3), round(py, 3), round(pz, 3)])
        dropoff_anchors.append([round(dx, 3), round(dy, 3), round(dz_g, 3)])

    pad_a_v26 = terr.meta["pad_A_v26"]
    pad_b_v26 = terr.meta["pad_B_v26"]
    default_pickup = pickup_anchors[0] if pickup_anchors else pad_b_v26
    default_dropoff = dropoff_anchors[0] if dropoff_anchors else pad_a_v26

    # Compute 3D load/hook positions (both raw for audit and rendered clamped above ground), bundle positions, tension, lap & phase
    sin_tx = np.sin(th_x)
    sin_ty = np.sin(th_y)
    cos_p = np.sqrt(np.maximum(0.15, 1.0 - sin_tx * sin_tx - sin_ty * sin_ty))
    dx_p = cable_len_m * sin_tx
    dy_p = cable_len_m * sin_ty
    dz_p = -cable_len_m * cos_p

    # Raw sling Z for strict audit
    load_z_raw_audit = raw_z_fill + dz_p

    # Rendered hook & bundle positions
    load_x = render_x + np.where(is_loaded, dx_p, 0.35 * dx_p)
    load_y = render_y + np.where(is_loaded, dy_p, 0.35 * dy_p)
    load_z = np.maximum(z_gnd_v26 + 0.25, render_z + dz_p)
    bundle_x = np.empty(n_u, dtype=np.float64)
    bundle_y = np.empty(n_u, dtype=np.float64)
    bundle_z = np.empty(n_u, dtype=np.float64)
    tension_n = np.where(
        is_loaded,
        np.maximum(15.0, load_kg_fill) * np.sqrt(rec_ax ** 2 + rec_ay ** 2 + (rec_az + 9.81) ** 2),
        18.0,
    )

    lap_idx = np.zeros(n_u, dtype=np.int16)
    phase_str = np.empty(n_u, dtype=object)
    phase_id = np.zeros(n_u, dtype=np.int8)

    # Assign lap & phase cleanly across all laps
    for i in range(n_u):
        # Determine active/nearest lap
        li_cur = 0
        for k, (lo, lf) in enumerate(intervals):
            if i <= lf:
                li_cur = k
                break
            li_cur = k
        lap_idx[i] = (li_cur + 1) if intervals else 0

        if is_loaded[i]:
            bundle_x[i], bundle_y[i], bundle_z[i] = load_x[i], load_y[i], load_z[i]
        else:
            # Grounded bundle rests at active lap's pickup before load_on, or dropoff after last load_off
            if intervals and i > intervals[-1][1]:
                anc = dropoff_anchors[-1]
            elif intervals:
                anc = pickup_anchors[li_cur]
            else:
                anc = default_pickup
            bundle_x[i], bundle_y[i], bundle_z[i] = anc[0], anc[1], anc[2] + 0.20

        # Phase classification
        d_home = math.hypot(raw_x[i] - raw_x[tk_idx], raw_y[i] - raw_y[tk_idx])
        agl_i = render_z[i] - z_gnd_v26[i]
        if not intervals:
            ph = "TAKEOFF_A" if (i < 100 and d_home < 15.0) else ("RETURN_LAND_A" if (i > n_u - 120 and d_home < 15.0) else "CRUISE_TO_B")
        else:
            lo, lf = intervals[li_cur]
            px_a, py_a = pickup_anchors[li_cur][0], pickup_anchors[li_cur][1]
            dx_a, dy_a = dropoff_anchors[li_cur][0], dropoff_anchors[li_cur][1]
            if is_loaded[i]:
                if i - lo < 50 and rec_vz[i] > 0.5:
                    ph = "LIFT_OFF_B"
                elif lf - i < 75 and (rec_vxy[i] < 2.5 or math.hypot(raw_x[i] - dx_a, raw_y[i] - dy_a) < 18.0):
                    ph = "SETTLE_RELEASE_A"
                else:
                    ph = "CLIMB_CRUISE_TO_A"
            else:
                if i < intervals[0][0] and i < 120 and d_home < 15.0 and agl_i < 15.0:
                    ph = "TAKEOFF_A"
                elif i > intervals[-1][1]:
                    ph = "SETTLE_RELEASE_A" if (i - intervals[-1][1] < 35 and rec_vxy[i] < 2.0) else "RETURN_LAND_A"
                else:
                    d_pick = math.hypot(raw_x[i] - px_a, raw_y[i] - py_a)
                    if d_pick < 18.0 and rec_vxy[i] < 1.5:
                        ph = "HOVER_HOOK_B"
                    elif d_pick < 30.0 and rec_vz[i] < -0.5:
                        ph = "DESCEND_HOOK_B"
                    else:
                        ph = "CRUISE_TO_B"
        phase_str[i] = ph
        phase_id[i] = PHASE_IDS[ph]

    # Strict audit flags on RAW unmodified trajectory
    anom_out_of_box = ~in_box
    anom_ground_clip = np.isfinite(raw_z_exact) & (raw_z_exact < z_gnd_v26 + 0.5)
    # Canopy clip: in_box & moving (or airborne >3m) & raw_z below v2.6 surface top
    anom_canopy_clip = in_box & np.isfinite(raw_z_exact) & (raw_z_exact < z_top_v26) & ((rec_vxy > 1.2) | (chm_arr >= 2.0))
    # Sling clip: loaded and raw 10m sling bottom intersects ground or deep inside canopy
    anom_sling_clip = is_loaded & np.isfinite(raw_z_exact) & (
        (load_z_raw_audit < z_gnd_v26 + 0.25) | (in_box & (load_z_raw_audit < z_top_v26 - 1.5))
    )
    # Radar jump: sudden >8m step in clean radar or >15m disagreement with v2.6 empirical surface
    rad_diff = np.abs(np.diff(rad_clean, prepend=rad_clean[0]))
    rad_valid = (rad_flag == 0) & np.isfinite(rad_clean) & np.isfinite(raw_z_exact)
    rad_resid = np.where(rad_valid, np.abs((raw_z_exact - z_surf_emp) - rad_clean), 0.0)
    anom_radar_jump = (np.isfinite(rad_diff) & (rad_diff > 8.0)) | (rad_valid & in_box & (rad_resid > 15.0))

    # Legacy comparison stats for audit report
    legacy_gnd_clip = in_box & np.isfinite(raw_z_exact) & (raw_z_exact < z_fab + 0.5)
    legacy_can_clip = in_box & np.isfinite(raw_z_exact) & (raw_z_exact < z_fab + chm_arr)
    rad_mae_v26 = float(np.mean(rad_resid[rad_valid & in_box])) if np.any(rad_valid & in_box) else float("nan")
    rad_mae_old = float(
        np.mean(np.abs((raw_z_exact[rad_valid & in_box] - (z_fab[rad_valid & in_box] + chm_arr[rad_valid & in_box])) - rad_clean[rad_valid & in_box]))
    ) if np.any(rad_valid & in_box) else float("nan")

    # Canonical camera poses via compute_camera_poses_batch() — fixed pitch = -25.0 deg!
    render_pos = np.column_stack((render_x, render_y, render_z))
    cam_out = compute_camera_poses_batch(render_pos, yaw_rad, pitch_deg=DEFAULT_PITCH_DEG)
    c2w_bl = cam_out["c2w_blender"]
    c2w_cv = cam_out["c2w_opencv"]
    cam_pos = cam_out["cam_pos"]
    cam_quat_wxyz = cam_out["quat_wxyz"]

    start_ts_ms = int(fi_info.get("start_ts_ms", 0))
    unix_ts_ms = np.round(start_ts_ms + t_u * 1000.0).astype(np.int64)

    # Save per-flight directory
    fdir = _G_OUT_ROOT / "flights" / rid
    fdir.mkdir(parents=True, exist_ok=True)

    # 1. frames_10hz.parquet (complete tabular frame table)
    frame_df = pd.DataFrame({
        "frame_idx": np.arange(n_u, dtype=np.int32),
        "unix_ts_ms": unix_ts_ms,
        "t_s": t_u.astype(np.float64),
        # Measured
        "meas_lat": lat.astype(np.float64),
        "meas_lon": lon.astype(np.float64),
        "raw_x_m": raw_x.astype(np.float64),
        "raw_y_m": raw_y.astype(np.float64),
        "raw_z_m": raw_z_exact.astype(np.float64),
        "meas_rel_h_m": rel_h.astype(np.float32),
        "meas_vxy_mps": vxy_meas.astype(np.float32),
        "meas_vup_mps": vup_meas.astype(np.float32),
        "meas_vx_raw_mps": vx_raw.astype(np.float32),
        "meas_vy_raw_mps": vy_raw.astype(np.float32),
        "meas_vz_raw_mps": vz_raw.astype(np.float32),
        "meas_load_kg": load_kg_meas.astype(np.float32),
        "meas_soc_pct": soc_meas.astype(np.float32),
        "meas_mode": mode_arr,
        "meas_rtk_code": rtk_arr,
        "meas_sat_cnt": sat_arr,
        "meas_f10_event": f10_ev.astype(np.float32),
        "meas_radar_alt_raw_m": rad_raw.astype(np.float32),
        "meas_radar_alt_clean_m": rad_clean.astype(np.float32),
        "meas_radar_source_flag": rad_flag,
        # Terrain v2.6
        "terr_z_fab_m": z_fab.astype(np.float32),
        "terr_z_cop30_m": z_cop.astype(np.float32),
        "terr_z_surf_emp_m": z_surf_emp.astype(np.float32),
        "terr_z_gnd_v26_m": z_gnd_v26.astype(np.float32),
        "terr_z_top_v26_m": z_top_v26.astype(np.float32),
        "terr_radar_weight": rw_arr.astype(np.float32),
        "terr_chm_1m": chm_arr.astype(np.float32),
        # Audit flags
        "anom_ground_clip": anom_ground_clip,
        "anom_canopy_clip": anom_canopy_clip,
        "anom_sling_clip": anom_sling_clip,
        "anom_out_of_box": anom_out_of_box,
        "anom_radar_jump": anom_radar_jump,
        "anom_data_gap": anom_data_gap,
        "corr_dz_m": corr_dz.astype(np.float32),
        # Reconstructed
        "applied_dz_m": applied_dz.astype(np.float32),
        "render_x_m": render_x.astype(np.float64),
        "render_y_m": render_y.astype(np.float64),
        "render_z_m": render_z.astype(np.float64),
        "rec_vx_mps": rec_vx.astype(np.float32),
        "rec_vy_mps": rec_vy.astype(np.float32),
        "rec_vz_mps": rec_vz.astype(np.float32),
        "rec_ax_mps2": rec_ax.astype(np.float32),
        "rec_ay_mps2": rec_ay.astype(np.float32),
        "rec_az_mps2": rec_az.astype(np.float32),
        "rec_yaw_deg": yaw_deg.astype(np.float32),
        "rec_yaw_rate_dps": yaw_rate_dps.astype(np.float32),
        "rec_est_roll_deg": est_roll_deg.astype(np.float32),
        "rec_est_pitch_deg": est_pitch_deg.astype(np.float32),
        "rec_uav_quat_w": uav_quat_wxyz[:, 0].astype(np.float32),
        "rec_uav_quat_x": uav_quat_wxyz[:, 1].astype(np.float32),
        "rec_uav_quat_y": uav_quat_wxyz[:, 2].astype(np.float32),
        "rec_uav_quat_z": uav_quat_wxyz[:, 3].astype(np.float32),
        "rec_is_loaded": is_loaded,
        "rec_lap_idx": lap_idx,
        "rec_phase": phase_str,
        "rec_phase_id": phase_id,
        "rec_load_x_m": load_x.astype(np.float32),
        "rec_load_y_m": load_y.astype(np.float32),
        "rec_load_z_m": load_z.astype(np.float32),
        "rec_bundle_x_m": bundle_x.astype(np.float32),
        "rec_bundle_y_m": bundle_y.astype(np.float32),
        "rec_bundle_z_m": bundle_z.astype(np.float32),
        "rec_swing_theta_x_rad": th_x.astype(np.float32),
        "rec_swing_theta_y_rad": th_y.astype(np.float32),
        "rec_swing_deg": swing_deg.astype(np.float32),
        "rec_tension_N": tension_n.astype(np.float32),
        "cam_pitch_deg": np.full(n_u, DEFAULT_PITCH_DEG, dtype=np.float32),
        "cam_pos_x_m": cam_pos[:, 0].astype(np.float64),
        "cam_pos_y_m": cam_pos[:, 1].astype(np.float64),
        "cam_pos_z_m": cam_pos[:, 2].astype(np.float64),
    })
    frame_df.to_parquet(fdir / "frames_10hz.parquet", index=False, compression="zstd")

    # 2. frames_10hz.npz (matrix & tensor arrays for Blender worker & OpenWAM dataloaders)
    np.savez_compressed(
        fdir / "frames_10hz.npz",
        frame_idx=np.arange(n_u, dtype=np.int32),
        unix_ts_ms=unix_ts_ms,
        t_s=t_u.astype(np.float64),
        # Measured
        meas_lat=lat.astype(np.float64),
        meas_lon=lon.astype(np.float64),
        uav_pos_raw_enu_m=np.column_stack((raw_x, raw_y, raw_z_exact)).astype(np.float64),
        meas_rel_h_m=rel_h.astype(np.float32),
        meas_vxy_mps=vxy_meas.astype(np.float32),
        meas_vup_mps=vup_meas.astype(np.float32),
        meas_load_kg=load_kg_meas.astype(np.float32),
        meas_soc_pct=soc_meas.astype(np.float32),
        meas_mode=mode_arr,
        meas_rtk_code=rtk_arr,
        meas_sat_cnt=sat_arr,
        meas_radar_alt_raw_m=rad_raw.astype(np.float32),
        meas_radar_alt_clean_m=rad_clean.astype(np.float32),
        meas_radar_source_flag=rad_flag,
        # Reconstructed & render poses
        uav_pos_render_enu_m=render_pos.astype(np.float64),
        uav_vel_enu_mps=np.column_stack((rec_vx, rec_vy, rec_vz)).astype(np.float32),
        uav_acc_enu_mps2=np.column_stack((rec_ax, rec_ay, rec_az)).astype(np.float32),
        uav_quat_wxyz=uav_quat_wxyz.astype(np.float32),
        uav_yaw_deg=yaw_deg.astype(np.float32),
        load_pos_enu_m=np.column_stack((load_x, load_y, load_z)).astype(np.float32),
        bundle_pos_enu_m=np.column_stack((bundle_x, bundle_y, bundle_z)).astype(np.float32),
        swing_theta_xy_rad=np.column_stack((th_x, th_y)).astype(np.float32),
        swing_deg=swing_deg.astype(np.float32),
        tension_N=tension_n.astype(np.float32),
        is_loaded=is_loaded,
        lap_idx=lap_idx,
        phase_id=phase_id,
        # Camera intrinsics & extrinsics
        K_forward=np.asarray(_G_INTR["K"], dtype=np.float64),
        cam_pitch_deg=np.full(n_u, DEFAULT_PITCH_DEG, dtype=np.float32),
        cam_pos_enu_m=cam_pos.astype(np.float64),
        cam_quat_wxyz=cam_quat_wxyz.astype(np.float64),
        c2w_forward_blender=c2w_bl.astype(np.float64),
        c2w_forward_opencv=c2w_cv.astype(np.float64),
        # Audit flags
        anom_ground_clip=anom_ground_clip,
        anom_canopy_clip=anom_canopy_clip,
        anom_sling_clip=anom_sling_clip,
        anom_out_of_box=anom_out_of_box,
        anom_radar_jump=anom_radar_jump,
        anom_data_gap=anom_data_gap,
        corr_dz_m=corr_dz.astype(np.float32),
        applied_dz_m=applied_dz.astype(np.float32),
    )

    # 3. flight_manifest.json
    real_takeoff_enu = [round(float(raw_x[tk_idx]), 3), round(float(raw_y[tk_idx]), 3), round(float(raw_z_fill[tk_idx]), 3)]
    real_landing_enu = [round(float(raw_x[-1]), 3), round(float(raw_y[-1]), 3), round(float(raw_z_fill[-1]), 3)]
    anom_counts = {
        "anom_ground_clip": int(anom_ground_clip.sum()),
        "anom_canopy_clip": int(anom_canopy_clip.sum()),
        "anom_sling_clip": int(anom_sling_clip.sum()),
        "anom_out_of_box": int(anom_out_of_box.sum()),
        "anom_radar_jump": int(anom_radar_jump.sum()),
        "anom_data_gap": int(anom_data_gap.sum()),
        "n_frames_corr_dz_gt0": int((corr_dz > 0.0).sum()),
        "corr_dz_max_m": round(float(corr_dz.max()), 3),
        "corr_dz_p99_m": round(float(np.percentile(corr_dz, 99)), 3),
        "legacy_fabdem_ground_clip": int(legacy_gnd_clip.sum()),
        "legacy_fabdem_canopy_clip": int(legacy_can_clip.sum()),
        "radar_mae_v26_m": None if not math.isfinite(rad_mae_v26) else round(rad_mae_v26, 3),
        "radar_mae_legacy_m": None if not math.isfinite(rad_mae_old) else round(rad_mae_old, 3),
    }

    manifest = {
        "schema_version": "openwam_a0048_v26_1080p10hz_v1.0",
        "site_id": "A0048_S0035",
        "elev_version": terr.meta["version"],
        "rid": rid,
        "cohort": cohort,
        "drone_type": str(fi_info.get("drone_type", "T100S")),
        "work_date": str(fi_info.get("work_date", "")),
        "owner_hash": str(fi_info.get("owner_hash", "")),
        "start_ts_ms": start_ts_ms,
        "t_start_s": round(t0, 3),
        "t_end_s": round(t1, 3),
        "duration_s": round(t1 - t0, 3),
        "fps": 10.0,
        "n_frames": int(n_u),
        "n_load_laps_detected": len(intervals),
        "n_load_laps_db": int(fi_info.get("n_load_laps", len(intervals))),
        "rtk_fix_frac": round(float(fi_info.get("rtk_fix_frac", 0.0)), 4),
        "loaded_kg_median": round(float(fi_info.get("loaded_kg_median", 0.0)), 2),
        "in_box_frac": round(float(np.mean(in_box)), 5),
        "z0_takeoff_local_m": round(z0_takeoff, 4),
        "visual_clamp_enabled": _G_VISUAL_CLAMP,
        "visual_clamp_min_uav_agl_m": _G_MIN_CLAMP_AGL if _G_VISUAL_CLAMP else 0.0,
        "camera": {
            "mode": "forward_only_horizon_stabilized",
            "heading_mode": "flight_dir_hover_locked",
            "pitch_deg": DEFAULT_PITCH_DEG,
            "lens_mm": DEFAULT_LENS_MM,
            "sensor_width_mm": DEFAULT_SENSOR_WIDTH_MM,
            "hud": False,
            "intrinsics_1080p": _G_INTR,
        },
        "coordinate_convention": {
            "world": "local_ENU_aligned_to_AB_right_handed_Z_up",
            "c2w_blender": "OpenGL_Blender_camera_X_right_Y_up_minusZ_forward",
            "c2w_opencv": "OpenCV_camera_X_right_Y_down_plusZ_forward",
        },
        "anchors": {
            "pad_A_meta_enu": terr.meta["pad_A_meta"],
            "pad_B_meta_enu": terr.meta["pad_B_meta"],
            "pad_A_v26_enu": pad_a_v26,
            "pad_B_v26_enu": pad_b_v26,
            "real_takeoff_enu": real_takeoff_enu,
            "real_landing_enu": real_landing_enu,
            "pickup_anchors_enu": pickup_anchors,
            "dropoff_anchors_enu": dropoff_anchors,
        },
        "audit": anom_counts,
        "field_provenance": FIELD_PROVENANCE,
        "files": {
            "video": "forward_10hz.mp4",
            "frames_parquet": "frames_10hz.parquet",
            "frames_npz": "frames_10hz.npz",
            "manifest": "flight_manifest.json",
        },
    }
    (fdir / "flight_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    return {
        "rid": rid,
        "cohort": cohort,
        "included_in_render": True,
        "exclusion_reason": "",
        "drone_type": manifest["drone_type"],
        "work_date": manifest["work_date"],
        "start_ts_ms": start_ts_ms,
        "duration_s": manifest["duration_s"],
        "n_frames": int(n_u),
        "n_load_laps_detected": len(intervals),
        "n_load_laps_db": manifest["n_load_laps_db"],
        "rtk_fix_frac": manifest["rtk_fix_frac"],
        "loaded_kg_median": manifest["loaded_kg_median"],
        "in_box_frac": manifest["in_box_frac"],
        "z0_takeoff_local_m": manifest["z0_takeoff_local_m"],
        **anom_counts,
    }


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-dir", default="/data/bamboo_mujoco_sim/zhushan_env/scenes_20/A0048_S0035")
    ap.add_argument("--terrain-npz", default="/data/openwam_A0048_v26_pipeline/inputs/terrain_v26_grids.npz")
    ap.add_argument("--raw-545-parquet", default="/data/openwam_A0048_v26_pipeline/inputs/a0048_raw_db_545.parquet")
    ap.add_argument("--sc20-radar-parquet", default="/data/dji_agras_db_20261219/downward_radar_agl/scenes20_10hz_radar_agl.parquet")
    ap.add_argument("--flights-index-parquet", default="/data/dji_agras_db_20261219/tables/flights_index.parquet")
    ap.add_argument("--extra63-parquet", default="/data/openwam_A0048_v26_pipeline/inputs/a0048_extra63_screen.parquet")
    ap.add_argument("--out-root", default="/data/openwam_A0048_v26_pipeline/prep")
    ap.add_argument("--audit-dir", default="/data/openwam_A0048_v26_pipeline/audit")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--no-visual-clamp", action="store_true", help="Disable visual_clamp (default enabled at 0.90 m AGL for takeoff/landing camera clearance)")
    ap.add_argument("--limit", type=int, default=0, help="Debug limit on number of flights (0 = all)")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    audit_dir = Path(args.audit_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    print("Loading input parquets...", flush=True)
    sc20 = pd.read_parquet(args.sc20_radar_parquet, filters=[("site_id", "==", "A0048_S0035")])
    raw_all = pd.read_parquet(args.raw_545_parquet)
    fi = pd.read_parquet(args.flights_index_parquet)
    ext63 = pd.read_parquet(args.extra63_parquet)

    core_rids = set(sc20["rid"].unique().tolist())
    all_render_rids = sorted(raw_all["rid"].unique().tolist())
    assert core_rids.issubset(set(all_render_rids)), f"Missing core rids: {len(core_rids - set(all_render_rids))}"
    extra_inc_rids = sorted(set(all_render_rids) - core_rids)
    print(f"Loaded {len(core_rids)} core + {len(extra_inc_rids)} qualified extra = {len(all_render_rids)} render flights.", flush=True)

    if args.limit > 0:
        all_render_rids = all_render_rids[:args.limit]

    fi_map = fi[fi["rid"].isin(all_render_rids)].set_index("rid").to_dict("index")
    raw_groups = {rid: g for rid, g in raw_all.groupby("rid", sort=False)}
    rad_groups = {rid: g for rid, g in sc20.groupby("rid", sort=False)}

    tasks = []
    for rid in all_render_rids:
        tasks.append({
            "rid": rid,
            "cohort": "core_532" if rid in core_rids else "extra_13_lap1",
            "fi_info": fi_map.get(rid, {}),
            "df_raw": raw_groups[rid],
            "df_rad": rad_groups.get(rid, None),
        })

    results = []
    n_workers = min(args.workers, max(1, len(tasks)))
    print(f"Processing {len(tasks)} flights across {n_workers} CPU workers...", flush=True)
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(args.scene_dir, args.terrain_npz, str(out_root), (not args.no_visual_clamp), 0.90),
    ) as ex:
        futs = [ex.submit(_process_one_flight, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if idx % 50 == 0 or idx == len(tasks):
                print(f"  [{time.time()-t0:5.1f}s] {idx}/{len(tasks)} flights done", flush=True)

    res_df = pd.DataFrame(results).sort_values(["cohort", "start_ts_ms", "rid"]).reset_index(drop=True)

    # Build full flights_index_v26.parquet (545 included + 50 screened-out extra = 595 total)
    excl_df = ext63[~ext63["qualified_for_render"]].copy()
    excl_rows = []
    for _, r in excl_df.iterrows():
        excl_rows.append({
            "rid": str(r["rid"]),
            "cohort": "extra_50_excluded",
            "included_in_render": False,
            "exclusion_reason": str(r["exclusion_reason"]),
            "drone_type": str(r["drone_type"]),
            "work_date": str(r["work_date"]),
            "start_ts_ms": 0,
            "duration_s": float(r["duration_s"]),
            "n_frames": int(r["n_frames"]),
            "n_load_laps_detected": int(r["n_load_laps"]),
            "n_load_laps_db": int(r["n_load_laps"]),
            "rtk_fix_frac": float(r["rtk_fix_frac"]),
            "loaded_kg_median": 0.0,
            "in_box_frac": float(r["in_box_frac"]),
        })
    full_idx = pd.concat([res_df, pd.DataFrame(excl_rows)], ignore_index=True)
    full_idx.to_parquet(out_root / "flights_index_v26.parquet", index=False)

    # Save per-flight audit CSV & site-level audit JSON
    audit_csv = audit_dir / "A0048_S0035_v26_terrain_audit.csv"
    res_df.to_csv(audit_csv, index=False)

    tot_frames = int(res_df["n_frames"].sum())
    tot_dur_s = float(res_df["duration_s"].sum())
    core_sub = res_df[res_df["cohort"] == "core_532"]
    terr = TerrainV26(Path(args.terrain_npz))
    audit_summary = {
        "site_id": "A0048_S0035",
        "elev_version": terr.meta["version"],
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "visual_clamp_enabled": not args.no_visual_clamp,
        "visual_clamp_min_uav_agl_m": 0.90 if (not args.no_visual_clamp) else 0.0,
        "terrain_anchors": {
            "pad_A_meta": terr.meta["pad_A_meta"],
            "pad_A_v26": terr.meta["pad_A_v26"],
            "pad_B_meta_legacy_fabdem": terr.meta["pad_B_meta"],
            "pad_B_v26": terr.meta["pad_B_v26"],
            "pad_B_empirical_surface_m": terr.meta["pad_b_surf_emp_m"],
            "pad_B_delta_vs_fabdem_m": terr.meta["pad_b_delta_vs_fabdem_m"],
        },
        "flight_counts": {
            "core_532": int((res_df["cohort"] == "core_532").sum()),
            "extra_qualified_lap1": int((res_df["cohort"] == "extra_13_lap1").sum()),
            "total_included_render": int(len(res_df)),
            "extra_screened_out": int(len(excl_rows)),
            "total_cataloged_in_box": int(len(full_idx)),
        },
        "totals_included": {
            "total_frames_10hz": tot_frames,
            "total_duration_s": round(tot_dur_s, 1),
            "total_duration_hours": round(tot_dur_s / 3600.0, 2),
            "mean_frames_per_flight": round(tot_frames / max(1, len(res_df)), 1),
            "core_532_frames": int(core_sub["n_frames"].sum()),
            "core_532_hours": round(float(core_sub["duration_s"].sum()) / 3600.0, 2),
        },
        "anomaly_totals_frames": {
            k: int(res_df[k].sum())
            for k in (
                "anom_ground_clip", "anom_canopy_clip", "anom_sling_clip",
                "anom_out_of_box", "anom_radar_jump", "anom_data_gap",
                "n_frames_corr_dz_gt0", "legacy_fabdem_ground_clip", "legacy_fabdem_canopy_clip",
            )
        },
        "anomaly_totals_pct": {
            k: round(100.0 * float(res_df[k].sum()) / max(1, tot_frames), 4)
            for k in (
                "anom_ground_clip", "anom_canopy_clip", "anom_sling_clip",
                "anom_out_of_box", "anom_radar_jump", "anom_data_gap",
                "n_frames_corr_dz_gt0", "legacy_fabdem_ground_clip", "legacy_fabdem_canopy_clip",
            )
        },
        "flights_with_any_anomaly": {
            k: int((res_df[k] > 0).sum())
            for k in (
                "anom_ground_clip", "anom_canopy_clip", "anom_sling_clip",
                "anom_out_of_box", "anom_radar_jump", "anom_data_gap",
            )
        },
        "radar_agreement_mae_m": {
            "v26_empirical_3m_median_flight_mae": round(float(res_df["radar_mae_v26_m"].median()), 3),
            "legacy_fabdem_chm_median_flight_mae": round(float(res_df["radar_mae_legacy_m"].median()), 3),
        },
        "corr_dz_stats_m": {
            "p99_across_flights_max": round(float(res_df["corr_dz_p99_m"].max()), 3),
            "max_across_all_frames": round(float(res_df["corr_dz_max_m"].max()), 3),
        },
        "prep_wall_s": round(time.time() - t0, 2),
    }
    audit_json = audit_dir / "A0048_S0035_v26_terrain_audit.json"
    audit_json.write_text(json.dumps(audit_summary, indent=2, ensure_ascii=False))
    # Also copy audit reports into prep dir so they get bundled & uploaded to TOS
    (out_root / "A0048_S0035_v26_terrain_audit.json").write_text(audit_json.read_text())
    (out_root / "A0048_S0035_v26_terrain_audit.csv").write_text(audit_csv.read_text())

    print("PREP_ALL_DONE:", json.dumps(audit_summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
