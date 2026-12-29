"""Strict zhushan_env v2.6 Bridge, Zero-Leakage Onboard Observation Extractor & Dynamic Drift Wrapper.

Enforces:
  1) SHA-256 verification of sealed zhushan_env v2.6 (`env_gym.py`) when `--require-v26` is active.
  2) Explicit `god_view_lookahead=False` + `anti_swing_mode='zv2_active'` + `payload_physics_regime='t100s_v25_real'`
     for ALL onboard agents (Blind Onboard Rule, BC & MF-RL, Swap-WAM variants).
  3) `god_view_lookahead=True` reserved EXCLUSIVELY for `God-View Oracle`.
  4) Dynamic Drift regime: unannounced Pad B hook-point shift (+25m XY / +20m Z), intensified gusts, sigma=7 kg.
  5) 20D pure-onboard proprioception vector (ZERO oracle channels: radar + radar_locked + q_std + IMU + SOC + completed history).
"""
from __future__ import annotations

import hashlib
import inspect
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ENV_GYM_PATH = Path("/data/bamboo_mujoco_sim/zhushan_env/env_gym.py")
SCENES_20_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/scenes_20")
RADAR_LOCK_M = 58.8


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_v26_env_capabilities(
    env_cls: Any,
    *,
    require_v26: bool = True,
    expected_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    sig = inspect.signature(env_cls.__init__)
    params = set(sig.parameters.keys())
    has_god_view = "god_view_lookahead" in params
    has_anti_swing_mode = "anti_swing_mode" in params
    has_payload_regime = "payload_physics_regime" in params
    has_alt_limit = "alt_limit_regime" in params

    env_sha = compute_file_sha256(ENV_GYM_PATH) if ENV_GYM_PATH.is_file() else "MISSING"
    if require_v26:
        missing = []
        if not has_god_view:
            missing.append("god_view_lookahead")
        if not has_anti_swing_mode:
            missing.append("anti_swing_mode")
        if not has_payload_regime:
            missing.append("payload_physics_regime")
        if missing:
            raise RuntimeError(
                f"zhushan_env v2.6 NOT sealed yet! Missing required __init__ kwargs: {missing}. "
                f"Wait for Phase 1 seal or pass --allow-v25-dryrun for CPU dry-run."
            )
        if expected_sha256 and expected_sha256 != "PENDING_PHASE1_SEAL" and env_sha != expected_sha256:
            raise RuntimeError(f"zhushan_env SHA-256 mismatch! expected={expected_sha256}, actual={env_sha}")

    return {
        "env_gym_sha256": env_sha,
        "has_god_view_lookahead": has_god_view,
        "has_anti_swing_mode": has_anti_swing_mode,
        "has_payload_physics_regime": has_payload_regime,
        "has_alt_limit_regime": has_alt_limit,
        "v26_ready": bool(has_god_view and has_anti_swing_mode and has_payload_regime),
    }


def make_zhushan_env_v26(
    env_cls: Any,
    *,
    site: str,
    seed: int,
    start_soc_pct: float,
    wind_ms: float,
    wind_dir_deg: float,
    gust_amp_ms: float,
    regime: str = "unseen_mountain",
    god_view_lookahead: bool = False,
    anti_swing_mode: str = "zv2_active",
    alt_limit_regime: str = "t100s_120m_soft60",
    bundle_mass_sigma_kg: float = 7.0,
    payload_kg: float = 82.0,
    max_laps: int = 6,
    pad_b_shift_xy_m: Tuple[float, float] = (0.0, 0.0),
    pad_b_shift_z_m: float = 0.0,
    gust_scale: float = 1.0,
    require_v26: bool = True,
    expected_sha256: Optional[str] = None,
) -> Any:
    """Instantiate ZhushanSlingEnv with strict v2.6_onboard (or God-View Oracle) configuration."""
    caps = verify_v26_env_capabilities(env_cls, require_v26=require_v26, expected_sha256=expected_sha256)
    sig_params = set(inspect.signature(env_cls.__init__).parameters.keys())

    eff_gust = float(gust_amp_ms) * float(gust_scale)
    kwargs: Dict[str, Any] = dict(
        backend="mujoco",
        airframe="T100S",
        scene_dir=SCENES_20_DIR / site,
        scene_id=site,
        max_laps=int(max_laps),
        start_soc_pct=float(start_soc_pct),
        wind_ms=float(wind_ms),
        wind_dir_deg=float(wind_dir_deg),
        gust_amp_ms=eff_gust,
        payload_kg=float(payload_kg),
        anti_swing=True,
        canopy_aware_clearance=True,
        strict_canopy_collision=True,
        terminate_on_canopy_collision=False,
        include_radar_tension_obs=True,
        radar_surface_mode="empirical_3m",
        canopy_safety_mode="slope_aware",
        alt_limit_regime=str(alt_limit_regime),
        payload_physics_regime="t100s_v25_real",
        bundle_mass_sigma_kg=float(bundle_mass_sigma_kg),
        seed=int(seed),
    )

    # Inject v2.6 sealed flags when supported by ZhushanSlingEnv
    if "env_preset" in sig_params:
        kwargs["env_preset"] = "v2.6_oracle" if bool(god_view_lookahead) else "v2.6_onboard"
    if "god_view_lookahead" in sig_params:
        kwargs["god_view_lookahead"] = bool(god_view_lookahead)
    if "anti_swing_mode" in sig_params:
        kwargs["anti_swing_mode"] = str(anti_swing_mode)
    if "e103_empty_hook_swing_guard" in sig_params:
        kwargs["e103_empty_hook_swing_guard"] = True
    if "radar_pad_align" in sig_params:
        kwargs["radar_pad_align"] = True
    if "radar_jump_filter" in sig_params:
        kwargs["radar_jump_filter"] = True
    if "e111_bundle_tip_guard" in sig_params:
        kwargs["e111_bundle_tip_guard"] = True

    env = env_cls(**kwargs)

    # Apply Dynamic Drift unannounced hook-point shift (Pad B +25m XY / +20m Z)
    dx, dy = float(pad_b_shift_xy_m[0]), float(pad_b_shift_xy_m[1])
    dz = float(pad_b_shift_z_m)
    if regime == "dynamic_drift" and (abs(dx) > 1e-6 or abs(dy) > 1e-6 or abs(dz) > 1e-6):
        apply_dynamic_drift_pad_shift(env, dx=dx, dy=dy, dz=dz)

    env._v26_meta = {
        "regime": regime,
        "god_view_lookahead": bool(god_view_lookahead),
        "anti_swing_mode": anti_swing_mode,
        "alt_limit_regime": alt_limit_regime,
        "bundle_mass_sigma_kg": float(bundle_mass_sigma_kg),
        "pad_b_shift_xyz": [dx, dy, dz],
        "gust_scale": float(gust_scale),
        "env_gym_sha256": caps["env_gym_sha256"],
    }
    return env


def apply_dynamic_drift_pad_shift(env: Any, *, dx: float, dy: float, dz: float) -> Dict[str, Any]:
    """Shift Pad B hook-point in-place to simulate unannounced mountain loading-point drift (+25m XY, +20m Z).

    The nominal mission distance `d_m` recorded prior to flight is intentionally preserved as
    `nominal_d_m` so blind/replay policies experience genuine geometric drift unless adapted onboard.
    """
    if not hasattr(env, "_pad_B_pos"):
        return {"applied": False, "reason": "no _pad_B_pos"}
    orig_b = np.asarray(env._pad_B_pos, dtype=float).copy()
    env._nominal_pad_B_pos = orig_b.copy()
    env._nominal_d_m = float(getattr(env, "d_m", np.linalg.norm(orig_b[:2])))

    new_b = orig_b.copy()
    new_b[0] += float(dx)
    new_b[1] += float(dy)
    if hasattr(env, "_ground_z"):
        gz_new = float(env._ground_z(float(new_b[0]), float(new_b[1])))
        # Apply requested elevation shift bounded to valid terrain clearance
        new_b[2] = max(gz_new + 0.5, orig_b[2] + float(dz))
    else:
        new_b[2] = orig_b[2] + float(dz)

    env._pad_B_pos = new_b
    if hasattr(env, "pad_B_pos"):
        env.pad_B_pos = new_b.copy()
    return {
        "applied": True,
        "orig_pad_b": orig_b.tolist(),
        "shifted_pad_b": new_b.tolist(),
        "xy_shift_m": round(float(math.hypot(dx, dy)), 2),
        "z_shift_m": round(float(new_b[2] - orig_b[2]), 2),
    }


def extract_onboard_state_20d(
    *,
    soc_pct: float,
    imu_tilt_rad: float,
    uav_vel_xyz: Any,
    radar_obs_m: float,
    radar_locked: bool,
    q_std_2s_kg: float,
    prev_lap_q_std_kg: float,
    lap_idx: int,
    energy_budget_ratio: float,
    completed_laps: List[Dict[str, Any]],
    pad_a_to_b_nominal_m: float,
    est_wh_per_lap: float,
    est_time_per_lap_s: float,
) -> np.ndarray:
    """Build strict 20D pure-onboard proprioception vector (ZERO future terrain / god-view leak).

    Layout (20 float32 values, all derived strictly from onboard sensors + completed sortie history):
      [0]  soc_pct / 100.0
      [1]  1.0 (active mission flag)
      [2]  imu_tilt_rad / 0.50 (clamped [0, 2.5])
      [3]  |v_xyz| / 12.0
      [4]  radar_obs_m / 60.0 (clamped [0, 3.0] — replaces oracle clearance!)
      [5]  drag_proxy = max(0, imu_tilt * 3.2 - 0.04 * vxy) (replaces oracle wind!)
      [6]  lap_idx / 6.0
      [7]  energy_budget_ratio (clamped [0, 2.0])
      [8]  prev_lap_payload_kg / 90.0
      [9]  prev_lap_energy_wh / 450.0
      [10] prev_lap_time_s / 120.0
      [11] prev_lap_max_swing_deg / 25.0
      [12] completed_laps_count / 6.0
      [13] nominal_d_m / 400.0
      [14] est_wh_per_lap / 450.0
      [15] est_time_per_lap_s / 120.0
      [16] radar_obs_m / 120.0 (fine extended range)
      [17] 1.0 if radar_locked else 0.0
      [18] q_std_2s_kg / 15.0 (live sling tension oscillation)
      [19] prev_lap_q_std_kg / 15.0 (completed sortie swing/tension memory)
    """
    vel = np.asarray(uav_vel_xyz, dtype=np.float64).reshape(-1)
    v_norm = float(np.linalg.norm(vel)) if vel.size >= 3 else 0.0
    v_xy = float(math.hypot(float(vel[0]), float(vel[1]))) if vel.size >= 2 else 0.0
    drag_proxy = float(max(0.0, float(imu_tilt_rad) * 3.2 - 0.04 * v_xy))

    last = completed_laps[-1] if completed_laps else {}
    prev_kg = float(last.get("payload_kg", 0.0))
    prev_wh = float(last.get("lap_energy_wh", 0.0))
    prev_t = float(last.get("lap_time_s", 0.0))
    prev_sw = float(last.get("loaded_max_swing_deg", 0.0))

    vec = np.array(
        [
            float(np.clip(soc_pct / 100.0, 0.0, 1.2)),
            1.0,
            float(np.clip(imu_tilt_rad / 0.50, 0.0, 2.5)),
            float(np.clip(v_norm / 12.0, 0.0, 2.0)),
            float(np.clip(radar_obs_m / 60.0, 0.0, 3.0)),
            float(np.clip(drag_proxy, 0.0, 2.5)),
            float(np.clip(lap_idx / 6.0, 0.0, 1.5)),
            float(np.clip(energy_budget_ratio, 0.0, 2.0)),
            float(np.clip(prev_kg / 90.0, 0.0, 1.5)),
            float(np.clip(prev_wh / 450.0, 0.0, 2.5)),
            float(np.clip(prev_t / 120.0, 0.0, 2.5)),
            float(np.clip(prev_sw / 25.0, 0.0, 2.0)),
            float(np.clip(len(completed_laps) / 6.0, 0.0, 1.5)),
            float(np.clip(pad_a_to_b_nominal_m / 400.0, 0.0, 2.5)),
            float(np.clip(est_wh_per_lap / 450.0, 0.0, 2.5)),
            float(np.clip(est_time_per_lap_s / 120.0, 0.0, 2.5)),
            float(np.clip(radar_obs_m / 120.0, 0.0, 2.0)),
            1.0 if radar_locked else 0.0,
            float(np.clip(q_std_2s_kg / 15.0, 0.0, 2.0)),
            float(np.clip(prev_lap_q_std_kg / 15.0, 0.0, 2.0)),
        ],
        dtype=np.float32,
    )
    assert vec.shape == (20,) and np.isfinite(vec).all(), f"Invalid 20D onboard state: {vec}"
    return vec
