"""Standard Gymnasium RL & Closed-Loop Simulation Environment for Zhushan UAV Bamboo-Sling.

Supports two backends under a single unified API:
  - backend="reduced": ultra-fast (< 0.5 ms/episode) lap-level Gymnasium environment
    using exact V5.0 physics_layer.predict_lap_physics + nonlinear LiPo soc_drop
    and V5.0 structural economics (C_bat=10.66, C_swap=18.66, rev=164.48 RMB/t,
    w_time=40.01 RMB/h).
  - backend="mujoco": real 500 Hz MuJoCo 3D slung-load physics stepped at
    control_hz=20.0 Hz (25 physics substeps per step(action)), with residual
    4D control, live dynamic perturbation via set_live_params(...), real-time
    safety event monitoring, and seamless run_episode(policy, frame_cb, stop_event).
"""

from __future__ import annotations

import json
import math
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import gymnasium as gym
import mujoco
import numpy as np

SIM_ROOT = Path("/data/bamboo_mujoco_sim")
V5_IRL_ROOT = SIM_ROOT / "v5_irl"
ZHUSHAN_ENV_ROOT = SIM_ROOT / "zhushan_env"
DEFAULT_V5_RESULTS_PATH = V5_IRL_ROOT / "v5_results.json"
DEFAULT_SCENE_DIR = V5_IRL_ROOT / "scenes" / "case80505_v5"

for _p in (str(SIM_ROOT), str(V5_IRL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import physics_layer as pl  # noqa: E402
from contracts.schema import CONSTANTS, MJCF_NAMES, SimConfig  # noqa: E402
from src.control.antiswing import AntiSwingController  # noqa: E402
from src.control.mission_fsm import _PolylineTracker, _RayTerrainQuery  # noqa: E402
from src.control.se3_controller import (  # noqa: E402
    SE3Controller,
    compute_safe_altitude,
    quat_wxyz_to_rotmat,
)
from src.physics.aerodynamics_wind import WindField, apply_aerodynamics  # noqa: E402
from src.terrain.elevation import TerrainQuery  # noqa: E402
from v5_irl.mujoco_v5.airframes_v5 import (  # noqa: E402
    V5_ACTION_PROFILES,
    V5_AIRFRAMES,
    V5PropulsionBattery,
    build_v5_world_mjcf,
    get_airframe_spec,
)
from v5_irl.mujoco_v5.mujoco_closed_loop import _FastTerrainQuery  # noqa: E402

from .policy_api import BasePilotPolicy, V5BaselinePolicy, _default_payload_for_airframe  # noqa: E402
from collections import deque
from .spaces import (  # noqa: E402
    RESIDUAL_GAIN_SPAN,
    RESIDUAL_VEL_XY_MAX,
    RESIDUAL_VEL_Z_MAX,
    RADAR_MMWAVE_MAX_RANGE_M,
    RADAR_TENSION_OBS_DIM,
    RADAR_TENSION_OBS_NAMES,
    kg_to_payload_ratio,
    make_mujoco_action_space,
    make_mujoco_observation_space,
    make_reduced_action_space,
    make_reduced_observation_space,
    mult_to_speed_ratio,
    pack_mujoco_obs,
    pack_radar_tension_obs,
    pack_reduced_obs,
    ATTITUDE_OBS_DIM,
    ATTITUDE_OBS_NAMES,
    EULER_CONVENTION,
    euler_zyx_to_quat_wxyz,
    pack_attitude_obs,
    pack_signal_obs,
    payload_ratio_to_kg,
    quat_wxyz_to_euler_zyx,
    unpack_attitude_obs,
    unpack_radar_tension_obs,
    speed_ratio_to_mult,
)
from .rc_link_model import (
    RCLinkStateTracker,
    compute_rc_link_budget,
    suggest_ridge_relay_pos,
)
from .signal_occlusion import (
    EmpiricalDwellSampler,
    MountainSignalModel,
    RTK_FIX,
    load_empirical_calibration,
)

# Frozen V5.0 economic & safety constants
C_BAT_YUAN: float = 10.66
C_FUEL_YUAN: float = 8.00
C_SWAP_YUAN: float = 18.66
REV_YUAN_PER_TON_DEFAULT: float = 164.48169275842278
W_TIME_YUAN_H_DEFAULT: float = 40.005397789686
C_ELEC_YUAN_KWH_DEFAULT: float = 0.7936234346310782
TAU_SWAP_S: float = 90.0
LOW_SOC_THRESHOLD_PCT: float = 10.0
LOW_SOC_FORCED_LAND_PENALTY_YUAN: float = 200.0
COLLISION_PENALTY_YUAN: float = 200.0
CLEARANCE_WARN_M: float = 3.0
COLLISION_CLEARANCE_M: float = 0.5
SWING_LIMIT_DEG: float = 25.0
TENSION_LIMIT_MULT: float = 1.8

# Configurable altitude-limit regimes calibrated on 226k DJI Agras 10 Hz flights
ALT_LIMIT_REGIMES: Dict[str, Dict[str, Optional[float]]] = {
    "none": {
        "alt_hard_cap_m": None,
        "rel_h_hard_cap_m": None,
        "radar_soft_start_m": None,
        "radar_soft_penalty_yuan_per_m_s": 0.0,
        "asymmetric_climb_cap_m": None,
    },
    "t100s_120m_soft60": {
        "alt_hard_cap_m": 120.0,
        "rel_h_hard_cap_m": 500.0,
        "radar_soft_start_m": 60.0,
        "radar_soft_penalty_yuan_per_m_s": 0.004,
        "asymmetric_climb_cap_m": None,
    },
    "t100_asym60_cap120": {
        "alt_hard_cap_m": 120.0,
        "rel_h_hard_cap_m": 500.0,
        "radar_soft_start_m": 60.0,
        "radar_soft_penalty_yuan_per_m_s": 0.004,
        "asymmetric_climb_cap_m": 58.0,
    },
    "caac_agri_30m": {
        "alt_hard_cap_m": 30.0,
        "rel_h_hard_cap_m": 500.0,
        "radar_soft_start_m": None,
        "radar_soft_penalty_yuan_per_m_s": 0.0,
        "asymmetric_climb_cap_m": None,
    },
}

G_ACCEL: float = float(CONSTANTS["g"])


def resolve_scene_dir(
    scene_dir: Optional[Union[str, Path]] = None,
    scene_id: Optional[str] = None,
) -> Path:
    """Locate a scene directory containing scene_meta.json."""
    if scene_dir is not None:
        p = Path(scene_dir)
        if (p / "scene_meta.json").exists():
            return p
        raise FileNotFoundError(f"scene_meta.json not found in {p}")

    if scene_id is not None:
        candidates = [
            ZHUSHAN_ENV_ROOT / "scenes_20" / scene_id,
            V5_IRL_ROOT / "scenes" / scene_id,
            V5_IRL_ROOT / "scenes" / "real_matched_16" / scene_id,
            V5_IRL_ROOT / "scenes" / "grid_syn" / scene_id,
            SIM_ROOT / "assets" / "scenes" / scene_id,
        ]
        for c in candidates:
            if (c / "scene_meta.json").exists():
                return c
        raise FileNotFoundError(f"Scene {scene_id!r} not found in standard scene directories")

    return DEFAULT_SCENE_DIR


def _advance_pos_vel(
    pos: np.ndarray,
    vel: np.ndarray,
    target_pos: np.ndarray,
    max_speed_xy: float,
    max_accel_xy: float,
    max_decel_xy: float,
    vz_min: float,
    vz_max: float,
    az_max: float,
    dt: float,
    rem_path_m: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact V5 kinematic reference trajectory generator (matches V5MissionRunner)."""
    new_pos = pos.copy()
    new_vel = vel.copy()
    acc = np.zeros(3, dtype=np.float64)

    d_xy = target_pos[:2] - pos[:2]
    dist_xy = float(np.hypot(d_xy[0], d_xy[1]))
    stop_dist = dist_xy if rem_path_m is None else max(float(rem_path_m), 0.0)
    if dist_xy > 1e-4:
        u_xy = d_xy / dist_xy
        v_stop = math.sqrt(2.0 * max_decel_xy * stop_dist)
        v_des_mag = min(max_speed_xy, v_stop)
        if stop_dist < 0.3 and dist_xy < 0.3:
            v_des_mag = min(v_des_mag, 2.0 * dist_xy)
        v_des_xy = v_des_mag * u_xy
    else:
        v_des_xy = np.zeros(2, dtype=np.float64)

    dv_xy = v_des_xy - vel[:2]
    dv_norm = float(np.hypot(dv_xy[0], dv_xy[1]))
    max_dv = max_accel_xy * dt
    if dv_norm > max_dv and dv_norm > 1e-9:
        dv_xy *= max_dv / dv_norm
    new_vel[:2] = vel[:2] + dv_xy
    acc[:2] = dv_xy / max(dt, 1e-6)
    new_pos[:2] = pos[:2] + 0.5 * (vel[:2] + new_vel[:2]) * dt
    if dist_xy < 0.03 and float(np.hypot(new_vel[0], new_vel[1])) < 0.05:
        new_pos[:2] = target_pos[:2]
        new_vel[:2] = 0.0
        acc[:2] = 0.0

    dz = float(target_pos[2] - pos[2])
    vz_stop = math.copysign(math.sqrt(2.0 * az_max * abs(dz)), dz) if abs(dz) > 1e-4 else 0.0
    if abs(dz) < 0.25:
        vz_stop = float(np.clip(2.2 * dz, vz_min, vz_max))
    vz_des = float(np.clip(vz_stop, vz_min, vz_max))
    dv_z = float(np.clip(vz_des - vel[2], -az_max * dt, az_max * dt))
    new_vel[2] = vel[2] + dv_z
    acc[2] = dv_z / max(dt, 1e-6)
    new_pos[2] = pos[2] + 0.5 * (vel[2] + new_vel[2]) * dt
    return new_pos, new_vel, acc


def slope_tol_m(slope_deg: float) -> float:
    """Slope-induced canopy clearance tolerance (m) for 30m DEM peak clipping false positives."""
    s = float(slope_deg)
    if s <= 15.0:
        return 0.0
    return float(min(4.0, 2.5 * (math.tan(math.radians(s)) - math.tan(math.radians(15.0)))))


class ZhushanSlingEnv(gym.Env):
    """Collaborator-ready Gymnasium environment for Zhushan UAV bamboo sling transport."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        backend: str = "reduced",
        airframe: str = "T100S",
        scene_dir: Optional[Union[str, Path]] = None,
        scene_id: Optional[str] = None,
        max_laps: int = 6,
        start_soc_pct: float = 99.0,
        wind_ms: float = 4.0,
        wind_dir_deg: float = 90.0,
        gust_amp_ms: float = 1.0,
        payload_kg: Optional[float] = None,
        control_hz: float = 20.0,
        anti_swing: bool = True,
        include_arming: bool = False,
        route_params: Optional[Dict[str, float]] = None,
        site_spec: Optional[Dict[str, Any]] = None,
        v5_results_path: Union[str, Path] = DEFAULT_V5_RESULTS_PATH,
        render_mode: Optional[str] = None,
        canopy_aware_clearance: bool = False,
        enable_signal_occlusion: bool = False,
        include_signal_obs: bool = False,
        signal_occlusion_scale: float = 1.0,
        dwell_calibration: str = "v5_default",
        dwell_randomize: bool = False,
        calibration_path: Optional[Union[str, Path]] = None,
        calibrate_cable_dynamics: bool = True,
        strict_canopy_collision: Optional[bool] = None,
        terminate_on_canopy_collision: bool = False,
        swing_violation_deg: float = 28.0,
        enable_rc_link_model: bool = False,
        rc_comm_mode: str = "direct_rc",
        rc_relay_pos: Optional[Sequence[float]] = None,
        rc_apply_action_latency: bool = True,
        photoreal_visuals: bool = False,
        include_attitude_obs: bool = False,
        include_radar_tension_obs: bool = False,
        radar_mmwave_range_m: float = 58.8,
        alt_limit_regime: str = "none",
        alt_hard_cap_m: Optional[float] = None,
        rel_h_hard_cap_m: Optional[float] = None,
        radar_soft_start_m: Optional[float] = None,
        radar_soft_penalty_yuan_per_m_s: Optional[float] = None,
        asymmetric_climb_cap_m: Optional[float] = None,
        terminate_on_alt_violation: bool = False,
        seed: int = 42,
        radar_surface_mode: str = "empirical_3m",
        canopy_safety_mode: str = "slope_aware",
        dem30m_radar_noise_std_m: float = 0.0,
    ) -> None:
        super().__init__()
        if site_spec is not None:
            if scene_dir is None and site_spec.get("scene_dir"):
                scene_dir = site_spec["scene_dir"]
            if scene_id is None and site_spec.get("site_id"):
                scene_id = str(site_spec["site_id"])
            rp = dict(route_params or {})
            for k in ("d_m", "dh_m", "slope_far_deg", "elev_base_m"):
                if k not in rp and site_spec.get(k) is not None:
                    rp[k] = float(site_spec[k])
            route_params = rp
        if backend not in ("reduced", "mujoco"):
            raise ValueError(f"backend must be 'reduced' or 'mujoco', got {backend!r}")
        if airframe not in V5_AIRFRAMES:
            raise ValueError(f"airframe must be one of {list(V5_AIRFRAMES)}, got {airframe!r}")

        self.backend: str = str(backend)
        self.airframe: str = str(airframe)
        self.max_laps: int = int(max(1, max_laps))
        self.start_soc_pct: float = float(np.clip(start_soc_pct, 10.0, 100.0))
        self.wind_ms: float = float(max(0.0, wind_ms))
        self.wind_dir_deg: float = float(wind_dir_deg)
        self.gust_amp_ms: float = float(max(0.0, gust_amp_ms))
        self.control_hz: float = float(max(1.0, control_hz))
        self.anti_swing: bool = bool(anti_swing)
        self.include_arming: bool = bool(include_arming)
        self.render_mode: Optional[str] = render_mode
        self.photoreal_visuals: bool = bool(photoreal_visuals)
        self.canopy_aware_clearance: bool = bool(canopy_aware_clearance)
        self.enable_signal_occlusion: bool = bool(enable_signal_occlusion)
        self.include_signal_obs: bool = bool(include_signal_obs)
        self.include_attitude_obs: bool = bool(include_attitude_obs)
        self.include_radar_tension_obs: bool = bool(include_radar_tension_obs)
        self.radar_mmwave_range_m: float = float(np.clip(radar_mmwave_range_m, 10.0, RADAR_MMWAVE_MAX_RANGE_M))
        if radar_surface_mode not in ("empirical_3m", "cop30_bare", "legacy_chm"):
            raise ValueError(
                f"radar_surface_mode must be 'empirical_3m', 'cop30_bare' or 'legacy_chm', got {radar_surface_mode!r}"
            )
        if canopy_safety_mode not in ("slope_aware", "legacy_strict"):
            raise ValueError(
                f"canopy_safety_mode must be 'slope_aware' or 'legacy_strict', got {canopy_safety_mode!r}"
            )
        self.radar_surface_mode: str = str(radar_surface_mode)
        self.canopy_safety_mode: str = str(canopy_safety_mode)
        self.dem30m_radar_noise_std_m: float = float(max(0.0, dem30m_radar_noise_std_m))
        self._last_radar_surface_weight: float = 0.0
        self._last_uav_agl_cop30_m: float = 0.0
        self._last_uav_agl_radar_surface_m: float = 0.0
        self._last_terrain_slope_deg: float = 0.0
        if alt_limit_regime not in ALT_LIMIT_REGIMES:
            raise ValueError(
                f"alt_limit_regime must be one of {list(ALT_LIMIT_REGIMES)}, got {alt_limit_regime!r}"
            )
        self.alt_limit_regime: str = str(alt_limit_regime)
        _al_cfg = ALT_LIMIT_REGIMES[self.alt_limit_regime]
        self.alt_hard_cap_m: Optional[float] = (
            float(alt_hard_cap_m) if alt_hard_cap_m is not None else _al_cfg["alt_hard_cap_m"]
        )
        self.rel_h_hard_cap_m: Optional[float] = (
            float(rel_h_hard_cap_m) if rel_h_hard_cap_m is not None else _al_cfg["rel_h_hard_cap_m"]
        )
        self.radar_soft_start_m: Optional[float] = (
            float(radar_soft_start_m) if radar_soft_start_m is not None else _al_cfg["radar_soft_start_m"]
        )
        self.radar_soft_penalty_yuan_per_m_s: float = float(
            radar_soft_penalty_yuan_per_m_s
            if radar_soft_penalty_yuan_per_m_s is not None
            else (_al_cfg["radar_soft_penalty_yuan_per_m_s"] or 0.0)
        )
        self.asymmetric_climb_cap_m: Optional[float] = (
            float(asymmetric_climb_cap_m)
            if asymmetric_climb_cap_m is not None
            else _al_cfg["asymmetric_climb_cap_m"]
        )
        self.terminate_on_alt_violation: bool = bool(terminate_on_alt_violation)
        self._sensor_rng: np.random.Generator = np.random.default_rng(int(seed) + 918273)
        self._tension_win_kg: deque = deque(maxlen=max(4, int(round(2.0 * self.control_hz))))
        self._last_radar_obs_m: float = 0.0
        self._last_radar_locked: bool = True
        self._last_radar_source_mode: str = "mmwave_f14_6"
        self._last_uav_agl_m: float = 0.0
        self._last_uav_rel_h_m: float = 0.0
        self._last_tension_q_std_2s_kg: float = 0.0
        self._prev_lap_q_std_kg: float = 0.0
        self._lap_q_sum: float = 0.0
        self._lap_q_sq_sum: float = 0.0
        self._lap_q_cnt: int = 0
        self._alt_soft_penalty_cum_yuan: float = 0.0
        self._global_max_uav_agl_m: float = 0.0
        self._global_max_uav_rel_h_m: float = 0.0
        self._radar_steps_total: int = 0
        self._radar_steps_unlocked: int = 0
        self.signal_occlusion_scale: float = float(max(0.0, signal_occlusion_scale))
        if dwell_calibration not in ("v5_default", "empirical_f10_7", "empirical_f10_7_raw"):
            raise ValueError(
                f"dwell_calibration must be 'v5_default', 'empirical_f10_7', or 'empirical_f10_7_raw', got {dwell_calibration!r}"
            )
        self.dwell_calibration: str = str(dwell_calibration)
        self.dwell_randomize: bool = bool(dwell_randomize)
        self.calibration_path: Optional[Union[str, Path]] = calibration_path
        self.calibrate_cable_dynamics: bool = bool(calibrate_cable_dynamics)
        self.strict_canopy_collision: bool = (
            bool(self.canopy_aware_clearance)
            if strict_canopy_collision is None
            else bool(strict_canopy_collision)
        )
        self.terminate_on_canopy_collision: bool = bool(terminate_on_canopy_collision)
        self.swing_violation_deg: float = float(swing_violation_deg)
        self.enable_rc_link_model: bool = bool(enable_rc_link_model)
        self.rc_comm_mode: str = str(rc_comm_mode)
        self.rc_relay_pos: Optional[np.ndarray] = np.asarray(rc_relay_pos, dtype=np.float64) if rc_relay_pos is not None else None
        self.rc_apply_action_latency: bool = bool(rc_apply_action_latency)
        self._rc_tracker: RCLinkStateTracker = RCLinkStateTracker(
            comm_mode=self.rc_comm_mode,
            control_hz=self.control_hz,
            apply_action_latency=self.rc_apply_action_latency,
        )
        self._rc_pos_xyz: np.ndarray = np.zeros(3, dtype=np.float64)
        self._rc_pad_b_xyz: np.ndarray = np.zeros(3, dtype=np.float64)
        self._rc_active_relay_xyz: Optional[np.ndarray] = None
        self._last_rc_info: Dict[str, Any] = {
            "rc_link_margin_db": 30.0,
            "rc_link_quality": 1.0,
            "rc_nlos_type": "LOS",
            "rc_latency_ms": 30.0,
            "rc_link_lost": False,
        }
        self._empirical_calib: Dict[str, Any] = load_empirical_calibration(calibration_path)
        self._signal_model: MountainSignalModel = MountainSignalModel(
            calib=self._empirical_calib,
        )
        self._dwell_sampler: EmpiricalDwellSampler = EmpiricalDwellSampler(
            calib=self._empirical_calib,
            mode="empirical_f10_7" if self.dwell_calibration.startswith("empirical_f10_7") else "v5_default",
            randomize=self.dwell_randomize,
            airframe=self.airframe,
        )
        self._active_signal_occlusion_scale: float = self.signal_occlusion_scale
        self._last_signal_info: Dict[str, Any] = {
            "rtk_state": RTK_FIX,
            "sat_cnt": 24,
            "sky_occlusion_frac": 0.0,
            "pos_drift_m": 0.0,
            "pos_uncertainty_m": 0.03,
            "telemetry_holdout": False,
        }
        self._last_held_obs_22: Optional[np.ndarray] = None
        self._global_outage_max_swing: float = 0.0
        self._site_mean_sky_occlusion_cache: Dict[str, float] = {}
        self.canopy_pad_clear_radius_m: float = 14.0
        self._init_seed: int = int(seed)

        # Load frozen V5.0 structural parameters & airframe models
        self.v5_results_path = Path(v5_results_path)
        with self.v5_results_path.open("r", encoding="utf-8") as f:
            v5_res = json.load(f)
        self._theta_main: Dict[str, Any] = dict(v5_res["theta_main"])
        self._phi_models: Dict[str, Dict[str, Any]] = {
            k: dict(v) for k, v in v5_res["phi_models"].items()
        }
        self._phi: Dict[str, Any] = dict(self._phi_models.get(self.airframe, self._phi_models["T100S"]))
        self._spec: Dict[str, Any] = get_airframe_spec(self.airframe)
        self._ap_base: Dict[str, float] = dict(V5_ACTION_PROFILES[self.airframe])

        self.c_bat_yuan: float = float(self._theta_main.get("c_bat_yuan", C_BAT_YUAN))
        self.c_swap_yuan: float = float(self._theta_main.get("c_swap", C_SWAP_YUAN))
        self.rev_yuan_per_ton: float = float(self._theta_main.get("rev_param", REV_YUAN_PER_TON_DEFAULT))
        self.w_time_yuan_h: float = float(self._theta_main.get("w_time", W_TIME_YUAN_H_DEFAULT))
        self.c_elec_yuan_kwh: float = float(self._theta_main.get("c_elec", C_ELEC_YUAN_KWH_DEFAULT))
        self.tau_swap_s: float = float(self._theta_main.get("tau_swap_s", TAU_SWAP_S))

        self.cap_kg: float = float(self._spec["cap_kg"])
        self.nominal_kwh: float = float(self._spec["nominal_kwh"])
        self.default_payload_kg: float = float(
            payload_kg if payload_kg is not None else _default_payload_for_airframe(self.airframe)
        )
        self._payload_kg: float = float(self.default_payload_kg)

        # Load scene metadata (used by both reduced and mujoco backends)
        self.scene_dir: Path = resolve_scene_dir(scene_dir=scene_dir, scene_id=scene_id)
        with (self.scene_dir / "scene_meta.json").open("r", encoding="utf-8") as f:
            self.scene_meta: Dict[str, Any] = json.load(f)
        self.scene_id: str = str(self.scene_meta.get("scene_id", self.scene_dir.name))

        pad_a = self.scene_meta.get("pad_A", [0.0, 0.0, 0.0])
        pad_b = self.scene_meta.get("pad_B", [255.0, 0.0, -50.0])
        default_d_m = float(
            self.scene_meta.get(
                "distance_m",
                math.hypot(float(pad_b[0]) - float(pad_a[0]), float(pad_b[1]) - float(pad_a[1])),
            )
        )
        default_dh_m = float(self.scene_meta.get("dz_m", float(pad_b[2]) - float(pad_a[2])))
        default_slope = float(self.scene_meta.get("slope_deg_mean", 24.5))
        z_origin = float(self.scene_meta.get("z_origin", 508.73))
        default_elev = z_origin + float(pad_a[2])
        self._radar_offset_file_present: bool = (self.scene_dir / "radar_offset_3m.npy").is_file()

        rp = route_params or {}
        self.d_m: float = float(rp.get("d_m", default_d_m))
        self.dh_m: float = float(rp.get("dh_m", default_dh_m))
        self.slope_far_deg: float = float(rp.get("slope_far_deg", default_slope))
        self.elev_base_m: float = float(rp.get("elev_base_m", default_elev))

        # Apply initial dwell calibration (v5_default is a no-op)
        self._apply_dwell_calibration()

        # Define Gymnasium spaces (reduced: 9/13/17D; mujoco: 22..36D)
        if self.backend == "reduced":
            self.observation_space = make_reduced_observation_space(
                include_signal_obs=self.include_signal_obs,
                include_radar_tension_obs=self.include_radar_tension_obs,
            )
            self.action_space = make_reduced_action_space()
        else:
            self.observation_space = make_mujoco_observation_space(
                include_signal_obs=self.include_signal_obs,
                include_attitude_obs=self.include_attitude_obs,
                include_radar_tension_obs=self.include_radar_tension_obs,
            )
            self.action_space = make_mujoco_action_space()

        # Lazy MuJoCo handles (reused across reset() calls for speed)
        self._model: Optional[mujoco.MjModel] = None
        self._data: Optional[mujoco.MjData] = None
        self._scratch_data: Optional[mujoco.MjData] = None
        self._terrain_query: Any = None
        self._wind_field: Optional[WindField] = None
        self._propulsion: Optional[V5PropulsionBattery] = None
        self._se3: Optional[SE3Controller] = None
        self._antiswing: Optional[AntiSwingController] = None
        self._config: Optional[SimConfig] = None
        self._renderer: Optional[mujoco.Renderer] = None
        self._built_key: Optional[Tuple[str, str]] = None

        # Lightweight Bellman evaluator for telemetry curves (v_cont, v_swap, p_cont)
        self._bellman_helper: Optional[V5BaselinePolicy] = None

        # Episode state placeholders (populated in reset())
        self._soc_pct: float = self.start_soc_pct
        self._lap_idx: int = 0
        self._t_s: float = 0.0
        self._cum_profit_yuan: float = 0.0
        self._total_payload_kg: float = 0.0
        self._total_energy_wh: float = 0.0
        self._laps_summary: List[Dict[str, Any]] = []
        self._episode_events: List[Dict[str, Any]] = []
        self._last_event_log_t: Dict[str, float] = {}
        self._n_warnings: int = 0
        self._n_violations: int = 0
        self._safety_passed: bool = True
        self._swap_performed: bool = False
        self._success: bool = False
        self._failure_reason: str = ""
        self._external_ctrl: Optional[Dict[str, Any]] = None
        self._defer_lap_decision: bool = False
        self._pending_lap_decision: bool = False
        self._last_lap_stats: Optional[Dict[str, Any]] = None
        self._custom_waypoints_xyz: Optional[List[Any]] = None

        # Telemetry scalars
        self._cur_v_cont: float = 0.0
        self._cur_v_swap: float = 0.0
        self._cur_p_cont: float = 1.0
        self._last_tension_N: float = 0.0
        self._last_swing_deg: float = 0.0
        self._last_clearance_m: float = 0.0
        self._last_canopy_h_m: float = 0.0
        self._last_canopy_clearance_m: float = 0.0
        self._global_min_canopy_clr: float = float('inf')
        self._last_wind_vec: np.ndarray = np.zeros(3, dtype=np.float64)
        self._last_step_events: List[Dict[str, Any]] = []

        # MuJoCo FSM state attributes
        self._phase: str = "TAKEOFF_A"
        self._phase_t: float = 0.0
        self._is_loaded: bool = False
        self._m_unloaded_kg: float = float(self._spec["empty_kg"])
        self._m_payload_kg: float = float(self._payload_kg)
        self._m_loaded_kg: float = self._m_unloaded_kg + self._m_payload_kg
        self._m_eff: float = self._m_unloaded_kg
        self._m_eff_release_start: float = self._m_loaded_kg
        self._v_cruise_active: float = float(self._ap_base["v_cruise_max"])
        self._v_up_active: float = float(self._ap_base["v_up_max"])
        self._v_dn_active: float = float(self._ap_base["v_dn_max"])
        self._h_out_active: float = max(float(self._ap_base["h_out_margin_m"]), 13.0)
        self._h_in_active: float = max(float(self._ap_base["h_in_margin_m"]), 14.5)
        self._step_counter: int = 0
        self._dt: float = 0.002
        self._n_substeps: int = int(max(1, round(1.0 / (self.control_hz * self._dt))))

    # ------------------------------------------------------------------
    # Site / metadata helpers
    # ------------------------------------------------------------------
    def get_site_info(self) -> Dict[str, Any]:
        """Return site metadata dict for Tier-1 policy hook select_start_pad."""
        pad_a = self.scene_meta.get("pad_A", [0.0, 0.0, 0.0])
        pad_b = self.scene_meta.get("pad_B", [self.d_m, 0.0, self.dh_m])
        return {
            "scene_id": self.scene_id,
            "scene_dir": str(self.scene_dir),
            "airframe": self.airframe,
            "pad_A": [float(v) for v in pad_a],
            "pad_B": [float(v) for v in pad_b],
            "pad_a_xy": (float(pad_a[0]), float(pad_a[1])),
            "pad_b_xy": (float(pad_b[0]), float(pad_b[1])),
            "d_m": self.d_m,
            "dh_m": self.dh_m,
            "slope_far_deg": self.slope_far_deg,
            "elev_base_m": self.elev_base_m,
            "wind_ms": self.wind_ms,
        }

    def _ensure_bellman_helper(self) -> V5BaselinePolicy:
        if self._bellman_helper is None:
            self._bellman_helper = V5BaselinePolicy(v5_results_path=self.v5_results_path)
        return self._bellman_helper

    def _update_bellman_telemetry(self) -> None:
        helper = self._ensure_bellman_helper()
        ev = helper.evaluate_bellman(
            {
                "airframe": self.airframe,
                "d_m": self.d_m,
                "dh_m": self.dh_m,
                "slope_far_deg": self.slope_far_deg,
                "elev_base_m": self.elev_base_m,
                "wind_ms": self.wind_ms,
                "payload_kg": self._payload_kg,
                "start_soc_pct": self.start_soc_pct,
                "soc_pct": self._soc_pct,
                "nominal_kwh": self.nominal_kwh,
                "last_lap_stats": self._last_lap_stats,
            }
        )
        self._cur_v_cont = float(ev["v_cont"])
        self._cur_v_swap = float(ev["v_swap"])
        self._cur_p_cont = float(ev["p_cont"])

    # ------------------------------------------------------------------
    # Live dynamic parameter perturbation
    # ------------------------------------------------------------------
    def _apply_payload_mass(self, payload_kg: float) -> None:
        q_kg = float(np.clip(payload_kg, 5.0, self.cap_kg * 1.15))
        self._payload_kg = q_kg
        self._m_payload_kg = q_kg
        if self._config is not None:
            self._config.m_payload_kg = q_kg
        if self._model is not None and self._bundle_body_id >= 0:
            old_m = max(float(self._model.body_mass[self._bundle_body_id]), 1e-3)
            if abs(q_kg - old_m) > 1e-6:
                ratio = q_kg / old_m
                self._model.body_mass[self._bundle_body_id] = q_kg
                self._model.body_inertia[self._bundle_body_id] *= ratio
                # Update model constants on scratch MjData so active self._data state is untouched
                if self._scratch_data is None:
                    self._scratch_data = mujoco.MjData(self._model)
                mujoco.mj_setConst(self._model, self._scratch_data)
                if self._data is not None:
                    mujoco.mj_forward(self._model, self._data)
        self._m_loaded_kg = self._m_unloaded_kg + q_kg
        if self._is_loaded:
            self._m_eff = self._m_loaded_kg
        if self._se3 is not None:
            self._se3.max_thrust_N = 2.8 * (self._m_loaded_kg + 15.0) * G_ACCEL

    def set_live_params(
        self,
        wind_ms: Optional[float] = None,
        wind_dir_deg: Optional[float] = None,
        gust_amp_ms: Optional[float] = None,
        payload_kg: Optional[float] = None,
        anti_swing: Optional[bool] = None,
        v_cruise_ms: Optional[float] = None,
        h_margin_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Dynamically perturb wind, gusts, payload mass, anti-swing, speed, or clearance live."""
        if wind_ms is not None:
            self.wind_ms = float(max(0.0, wind_ms))
            if self._wind_field is not None:
                self._wind_field.wind_speed_ms = self.wind_ms
            if self._config is not None:
                self._config.wind_speed_ms = self.wind_ms

        if wind_dir_deg is not None:
            self.wind_dir_deg = float(wind_dir_deg)
            if self._wind_field is not None:
                self._wind_field.wind_dir_deg = self.wind_dir_deg
                rad = math.radians(self.wind_dir_deg)
                self._wind_field.dir_unit = np.array([math.cos(rad), math.sin(rad), 0.0], dtype=np.float64)
            if self._config is not None:
                self._config.wind_dir_deg = self.wind_dir_deg

        if gust_amp_ms is not None:
            self.gust_amp_ms = float(max(0.0, gust_amp_ms))
            if self._wind_field is not None:
                self._wind_field.gust_amp_ms = self.gust_amp_ms
            if self._config is not None:
                self._config.gust_amp_ms = self.gust_amp_ms

        if payload_kg is not None:
            self._apply_payload_mass(float(payload_kg))

        if anti_swing is not None:
            self.anti_swing = bool(anti_swing)
            mode_str = "anti_swing" if self.anti_swing else "baseline"
            if self._config is not None:
                self._config.control_mode = mode_str
            if self._antiswing is not None:
                self._antiswing.control_mode = mode_str

        if v_cruise_ms is not None:
            v_max_allowed = float(self._ap_base["v_cruise_max"]) * 1.25
            self._v_cruise_active = float(np.clip(v_cruise_ms, 2.0, v_max_allowed))

        if h_margin_m is not None:
            sling_len = float(self._config.sling_length_m) if self._config is not None else 8.0
            hm = float(np.clip(h_margin_m, sling_len + 5.0, 65.0))
            self._h_out_active = hm
            self._h_in_active = max(hm + 2.0, sling_len + 6.5)

        return {
            "wind_ms": self.wind_ms,
            "wind_dir_deg": self.wind_dir_deg,
            "gust_amp_ms": self.gust_amp_ms,
            "payload_kg": self._payload_kg,
            "anti_swing": self.anti_swing,
            "v_cruise_ms": self._v_cruise_active,
            "h_margin_m": self._h_in_active,
        }

    # ------------------------------------------------------------------
    # Safety event recording
    # ------------------------------------------------------------------
    def _record_event(
        self,
        ev_type: str,
        severity: str,
        value: float,
        threshold: float,
        step_events: List[Dict[str, Any]],
        rate_limit_s: float = 1.0,
    ) -> None:
        ev = {
            "type": str(ev_type),
            "severity": str(severity),
            "t_s": float(self._t_s),
            "lap": int(max(1, self._lap_idx)),
            "phase": str(self._phase if self.backend == "mujoco" else "REDUCED_LAP"),
            "value": float(value),
            "threshold": float(threshold),
        }
        step_events.append(ev)
        last_t = self._last_event_log_t.get(ev_type, -1e9)
        if severity == "violation" or (self._t_s - last_t) >= rate_limit_s or self.backend == "reduced":
            self._episode_events.append(ev)
            self._last_event_log_t[ev_type] = float(self._t_s)
            if severity == "violation":
                self._n_violations += 1
                self._safety_passed = False
            else:
                self._n_warnings += 1

    # ------------------------------------------------------------------
    # MuJoCo initialization & low-level helpers
    # ------------------------------------------------------------------
    def _ensure_mujoco_model(self) -> None:
        key = (self.airframe, str(self.scene_dir.resolve()), self.photoreal_visuals)
        if self._model is not None and self._built_key == key:
            return

        terrain_xml = Path(self.scene_meta.get("terrain_xml_path", self.scene_dir / "terrain.xml"))
        if not terrain_xml.exists():
            terrain_xml = self.scene_dir / "terrain.xml"

        self._config = SimConfig(
            m_uav_kg=float(self._spec["empty_kg"]),
            m_payload_kg=float(self.default_payload_kg),
            control_mode="anti_swing" if self.anti_swing else "baseline",
            wind_speed_ms=self.wind_ms,
            wind_dir_deg=self.wind_dir_deg,
            gust_amp_ms=self.gust_amp_ms,
            cruise_speed_ms=float(self._ap_base["v_cruise_max"]),
            cruise_clearance_m=float(self._ap_base["h_in_margin_m"]),
            hook_dwell_s=float(self._ap_base["hook_first_s"]),
            release_dwell_s=float(self._ap_base["release_s"]),
            seed=self._init_seed,
        )

        tmp_xml = f"/tmp/zhushan_env_{self.airframe}_{uuid.uuid4().hex[:8]}.xml"
        try:
            build_v5_world_mjcf(terrain_xml, self.scene_meta, self.airframe, self._config, tmp_xml, start_attached=False)
            if self.photoreal_visuals:
                from .mujoco_visual_upgrade import upgrade_mjcf_visuals
                self._visual_upgrade_stats = upgrade_mjcf_visuals(tmp_xml)
            else:
                self._visual_upgrade_stats = None
            self._model = mujoco.MjModel.from_xml_path(tmp_xml)
            if self.calibrate_cable_dynamics:
                for j in range(self._model.njnt):
                    jname = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
                    if jname.startswith("sling_ball"):
                        dof_adr = int(self._model.jnt_dofadr[j])
                        for k_dof in range(3):
                            if dof_adr + k_dof < self._model.nv:
                                self._model.dof_damping[dof_adr + k_dof] = 1.8
                        self._model.jnt_stiffness[j] = 0.10
                for eq_i in range(self._model.neq):
                    ename = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_EQUALITY, eq_i) or ""
                    if "hook" in ename:
                        self._model.eq_solref[eq_i, 0] = 0.08
                        self._model.eq_solref[eq_i, 1] = 1.5
        finally:
            if os.path.exists(tmp_xml):
                os.remove(tmp_xml)

        self._data = mujoco.MjData(self._model)
        self._scratch_data = mujoco.MjData(self._model)
        self._built_key = key

        # Resolve MuJoCo IDs once
        m = self._model
        self._uav_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["uav_body"])
        self._hook_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["hook_body"])
        self._bundle_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["payload_body"])
        self._seg0_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{MJCF_NAMES['sling_prefix']}0")

        self._uav_jnt_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, MJCF_NAMES["uav_joint"])
        self._uav_qpos_adr = int(m.jnt_qposadr[self._uav_jnt_id])
        self._uav_dof_adr = int(m.jnt_dofadr[self._uav_jnt_id])

        self._bundle_jnt_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, MJCF_NAMES["payload_joint"])
        self._bundle_qpos_adr = int(m.jnt_qposadr[self._bundle_jnt_id])
        self._bundle_dof_adr = int(m.jnt_dofadr[self._bundle_jnt_id])

        self._pad_A_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["site_A"])
        self._pad_B_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["site_B"])
        self._hook_top_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["hook_top"])
        self._hook_tip_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["hook_site"])
        self._bundle_attach_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["payload_attach"])

        self._hook_weld_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, MJCF_NAMES["hook_weld"])
        self._ground_rest_weld_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "ground_rest_weld")
        self._terrain_geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, MJCF_NAMES["terrain_geom"])

        tq = TerrainQuery(self.scene_dir / "scene_meta.json")
        self._terrain_query = _FastTerrainQuery(tq)
        self._obj_vel6 = np.zeros(6, dtype=np.float64)

        self._dt = float(m.opt.timestep) if m.opt.timestep > 0 else float(self._config.dt)
        self._n_substeps = int(max(1, round(1.0 / (self.control_hz * self._dt))))

    def _get_uav_state(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self._data is not None
        qpos = self._data.qpos[self._uav_qpos_adr : self._uav_qpos_adr + 7]
        qvel = self._data.qvel[self._uav_dof_adr : self._uav_dof_adr + 6]
        return qpos[:3].copy(), qpos[3:7].copy(), qvel[:3].copy(), qvel[3:6].copy()

    def _get_site_pos_vel(self, site_id: int, fallback_body_id: int) -> Tuple[np.ndarray, np.ndarray]:
        assert self._model is not None and self._data is not None
        if site_id >= 0:
            pos = self._data.site_xpos[site_id].copy()
            mujoco.mj_objectVelocity(self._model, self._data, mujoco.mjtObj.mjOBJ_SITE, site_id, self._obj_vel6, 0)
            return pos, self._obj_vel6[3:6].copy()
        pos = self._data.xpos[fallback_body_id].copy()
        mujoco.mj_objectVelocity(self._model, self._data, mujoco.mjtObj.mjOBJ_BODY, fallback_body_id, self._obj_vel6, 0)
        return pos, self._obj_vel6[3:6].copy()

    def _get_body_pos_vel(self, body_id: int) -> Tuple[np.ndarray, np.ndarray]:
        assert self._model is not None and self._data is not None
        pos = self._data.xpos[body_id].copy()
        mujoco.mj_objectVelocity(self._model, self._data, mujoco.mjtObj.mjOBJ_BODY, body_id, self._obj_vel6, 0)
        return pos, self._obj_vel6[3:6].copy()

    @staticmethod
    def slope_tol_m(slope_deg: float) -> float:
        return slope_tol_m(slope_deg)

    def _ground_z(self, x: float, y: float) -> float:
        return float(self._terrain_query.get_elevation(float(x), float(y)))

    def _ground_z_cop30(self, x: float, y: float) -> float:
        tq = self._terrain_query
        if tq is None:
            return 0.0
        if hasattr(tq, "get_elevation_cop30"):
            return float(tq.get_elevation_cop30(float(x), float(y)))
        return self._ground_z(x, y)

    def _radar_surface_offset(self, x: float, y: float) -> float:
        tq = self._terrain_query
        if tq is not None and hasattr(tq, "get_radar_surface_offset"):
            return float(tq.get_radar_surface_offset(float(x), float(y)))
        return 0.0

    def _radar_surface_weight(self, x: float, y: float) -> float:
        tq = self._terrain_query
        if tq is not None and hasattr(tq, "get_radar_surface_weight"):
            return float(tq.get_radar_surface_weight(float(x), float(y)))
        return 0.0

    def _terrain_slope_deg_at(self, x: float, y: float) -> float:
        tq = self._terrain_query
        if tq is not None and hasattr(tq, "get_terrain_slope_deg"):
            return float(tq.get_terrain_slope_deg(float(x), float(y)))
        return float(self.slope_far_deg)

    def _radar_surface_mode_active(self) -> str:
        if self.radar_surface_mode != "empirical_3m":
            return self.radar_surface_mode
        tq = self._terrain_query
        if tq is not None:
            return "empirical_3m" if bool(getattr(tq, "has_empirical_radar_surface", False)) else "legacy_chm"
        return "empirical_3m" if self._radar_offset_file_present else "legacy_chm"

    def _effective_canopy_h(self, x: float, y: float) -> float:
        if self._terrain_query is None or not getattr(self._terrain_query, "has_canopy_height", False):
            return 0.0
        chm = float(self._terrain_query.get_canopy_height(float(x), float(y)))
        if chm <= 0.0:
            return 0.0
        pa = self._terrain_query.pad_A
        pb = self._terrain_query.pad_B
        da = math.hypot(float(x) - float(pa[0]), float(y) - float(pa[1]))
        db = math.hypot(float(x) - float(pb[0]), float(y) - float(pb[1]))
        d_pad = min(da, db)
        r_clr = self.canopy_pad_clear_radius_m
        if d_pad <= r_clr:
            return 0.0
        if d_pad < r_clr + 10.0:
            return chm * ((d_pad - r_clr) / 10.0)
        return chm

    def _corridor_altitude(
        self,
        x: float,
        y: float,
        dir_xy: np.ndarray,
        clearance_m: float,
        target_pad: np.ndarray,
        extra_guard: float = 0.0,
    ) -> float:
        chm_0 = self._effective_canopy_h(x, y) if self.canopy_aware_clearance else 0.0
        z_max = compute_safe_altitude(x, y, self._terrain_query, clearance_m + chm_0)
        remaining = float(np.hypot(target_pad[0] - x, target_pad[1] - y))
        for look_m in (5.0, 10.0, 18.0, 28.0, 42.0, 58.0):
            lm = min(look_m, remaining)
            lx = x + lm * float(dir_xy[0])
            ly = y + lm * float(dir_xy[1])
            chm_l = self._effective_canopy_h(lx, ly) if self.canopy_aware_clearance else 0.0
            z_max = max(z_max, compute_safe_altitude(lx, ly, self._terrain_query, clearance_m + chm_l))
        return max(z_max, float(extra_guard))

    def _compute_tension_N(self) -> float:
        assert self._model is not None and self._data is not None
        mujoco.mj_rnePostConstraint(self._model, self._data)
        if self._seg0_body_id >= 0:
            return float(np.linalg.norm(self._data.cfrc_int[self._seg0_body_id, 3:6]))
        if self._hook_body_id >= 0:
            return float(np.linalg.norm(self._data.cfrc_int[self._hook_body_id, 3:6]))
        return 0.0

    def _stage_next_bundle(self) -> None:
        assert self._model is not None and self._data is not None
        if self._hook_weld_id >= 0 and self._data.eq_active[self._hook_weld_id]:
            raise RuntimeError("Cannot restage cargo while hook_weld is active")
        q = slice(self._bundle_qpos_adr, self._bundle_qpos_adr + 7)
        v = slice(self._bundle_dof_adr, self._bundle_dof_adr + 6)
        self._data.qpos[q] = self._model.qpos0[q]
        self._data.qvel[v] = 0.0
        self._data.qacc_warmstart[v] = 0.0
        self._data.xfrc_applied[self._bundle_body_id] = 0.0
        if self._ground_rest_weld_id >= 0:
            self._data.eq_active[self._ground_rest_weld_id] = 1
        mujoco.mj_forward(self._model, self._data)

    def _extract_waypoint_z_floor(self, pos_xy: np.ndarray) -> float:
        if not self._custom_waypoints_xyz:
            return -1e9
        pts = [np.asarray(wp, dtype=np.float64).ravel() for wp in self._custom_waypoints_xyz]
        pts3 = [p for p in pts if p.size >= 3]
        if not pts3:
            return -1e9
        best_d = float("inf")
        best_z = -1e9
        for p in pts3:
            d = float(np.hypot(p[0] - pos_xy[0], p[1] - pos_xy[1]))
            if d < best_d:
                best_d = d
                best_z = float(p[2])
        return best_z if best_d < 35.0 else -1e9

    def _compute_dwell_hover_powers_kw(self) -> Tuple[float, float]:
        """Return (P_hook_unloaded_kw, P_release_kw) calibrated from 500 Hz MuJoCo."""
        empty_kg = float(self._spec.get("empty_kg", 54.9))
        p_hov = float(self._spec.get("p_hover_kw", 10.6))
        q_typ = float(self.default_payload_kg)
        ratio_mass = ((empty_kg / 54.9) / ((empty_kg + q_typ) / (54.9 + 72.85))) ** 1.5
        p_hook_kw = float(max(2.5, 6.00 * (p_hov / 10.6) * ratio_mass))
        p_rel_kw = float(1.20 * p_hook_kw)
        return p_hook_kw, p_rel_kw

    def _apply_dwell_calibration(
        self,
        dwell_override: Optional[Dict[str, float]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        """Apply v5_default or empirical f10.7 dwell timers (with optional randomization/override)."""
        v5_ap = dict(V5_ACTION_PROFILES[self.airframe])
        self._ap_base["hook_first_s"] = float(v5_ap["hook_first_s"])
        self._ap_base["hook_repeat_s"] = float(v5_ap["hook_repeat_s"])
        self._ap_base["release_s"] = float(v5_ap["release_s"])

        if self.dwell_calibration in ("empirical_f10_7", "empirical_f10_7_raw"):
            self._dwell_sampler.mode = "empirical_f10_7"
            self._dwell_sampler.randomize = bool(self.dwell_randomize)
            emp_h1, emp_hr, emp_rel = self._dwell_sampler.sample(
                rng=rng, airframe=self.airframe, ap_base=v5_ap
            )
            if self.dwell_calibration == "empirical_f10_7":
                # Overhead-compensated MuJoCo timers so observable vxy<=1m/s hover windows
                # match real 51,355-flight DJI lift dwell (20.3 / 19.3 / 12.85 s)
                self._ap_base["hook_first_s"] = float(max(3.5, emp_h1 - 8.2))
                self._ap_base["hook_repeat_s"] = float(max(3.5, emp_hr - 6.1))
                self._ap_base["release_s"] = float(max(2.0, emp_rel - 9.0))
            else:
                self._ap_base["hook_first_s"] = float(emp_h1)
                self._ap_base["hook_repeat_s"] = float(emp_hr)
                self._ap_base["release_s"] = float(emp_rel)

        if dwell_override:
            if "hook_scale" in dwell_override:
                hs = float(dwell_override["hook_scale"])
                self._ap_base["hook_first_s"] = float(max(2.5, self._ap_base["hook_first_s"] * hs))
                self._ap_base["hook_repeat_s"] = float(max(2.5, self._ap_base["hook_repeat_s"] * hs))
            if "release_scale" in dwell_override:
                rs = float(dwell_override["release_scale"])
                self._ap_base["release_s"] = float(max(1.5, self._ap_base["release_s"] * rs))
            for k in ("hook_first_s", "hook_repeat_s", "release_s"):
                if k in dwell_override:
                    self._ap_base[k] = float(max(1.5, dwell_override[k]))

    def _estimate_corridor_sky_occlusion(self) -> float:
        """Estimate mean corridor sky occlusion for reduced backend / initial reset."""
        sid = str(self.scene_id)
        if sid in self._site_mean_sky_occlusion_cache:
            return self._site_mean_sky_occlusion_cache[sid]
        occ = float(np.clip(self.slope_far_deg / 60.0 * 0.45, 0.02, 0.65))
        try:
            meta_p = Path(self.scene_dir) / "scene_meta.json"
            if meta_p.exists():
                tq = self._terrain_query if getattr(self, "_terrain_query", None) is not None else TerrainQuery(meta_p)
                pa = self.scene_meta.get("pad_A", [0.0, 0.0, 0.0])
                pb = self.scene_meta.get("pad_B", [100.0, 0.0, 0.0])
                vals = []
                for frac in (0.15, 0.35, 0.5, 0.65, 0.85):
                    sx = float(pa[0]) + frac * (float(pb[0]) - float(pa[0]))
                    sy = float(pa[1]) + frac * (float(pb[1]) - float(pa[1]))
                    zg = float(tq.get_elevation(sx, sy))
                    ch = float(tq.get_canopy_height(sx, sy)) if getattr(tq, "has_canopy_height", False) else 0.0
                    sz = zg + ch + 12.0
                    vals.append(self._signal_model.compute_sky_occlusion_frac(tq, sx, sy, sz))
                if vals:
                    occ = float(np.mean(vals))
        except Exception:
            pass
        self._site_mean_sky_occlusion_cache[sid] = occ
        return occ

    def get_uav_attitude(self) -> Dict[str, Any]:
        """Return instantaneous UAV attitude (intrinsic ZYX Euler in ENU frame, quaternion, angvel).

        On backend="mujoco" after reset(), returns exact 500 Hz physics ground truth.
        On backend="reduced" (or before reset), returns neutral level hover with is_physics_truth=False.
        """
        if self.backend == "mujoco" and self._data is not None:
            _, uav_quat, _, uav_angvel = self._get_uav_state()
            euler_rad = quat_wxyz_to_euler_zyx(uav_quat)
            euler_deg = np.degrees(euler_rad)
            R_uav = quat_wxyz_to_rotmat(uav_quat)
            tilt_deg = float(np.degrees(np.arccos(np.clip(R_uav[2, 2], -1.0, 1.0))))
            _eu_rad = quat_wxyz_to_euler_zyx(uav_quat)
            self._global_max_tilt_deg = max(self._global_max_tilt_deg, tilt_deg)
            self._global_max_abs_roll_deg = max(self._global_max_abs_roll_deg, abs(math.degrees(float(_eu_rad[0]))))
            self._global_max_abs_pitch_deg = max(self._global_max_abs_pitch_deg, abs(math.degrees(float(_eu_rad[1]))))
            return {
                "uav_euler_rad": [float(v) for v in euler_rad],
                "uav_euler_deg": [float(v) for v in euler_deg],
                "uav_roll_rad": float(euler_rad[0]),
                "uav_pitch_rad": float(euler_rad[1]),
                "uav_yaw_rad": float(euler_rad[2]),
                "uav_roll_deg": float(euler_deg[0]),
                "uav_pitch_deg": float(euler_deg[1]),
                "uav_yaw_deg": float(euler_deg[2]),
                "uav_tilt_deg": float(tilt_deg),
                "uav_quat_wxyz": [float(v) for v in uav_quat],
                "uav_angvel_rad_s": [float(v) for v in uav_angvel],
                "euler_convention": EULER_CONVENTION,
                "is_physics_truth": True,
            }
        return {
            "uav_euler_rad": [0.0, 0.0, 0.0],
            "uav_euler_deg": [0.0, 0.0, 0.0],
            "uav_roll_rad": 0.0,
            "uav_pitch_rad": 0.0,
            "uav_yaw_rad": 0.0,
            "uav_roll_deg": 0.0,
            "uav_pitch_deg": 0.0,
            "uav_yaw_deg": 0.0,
            "uav_tilt_deg": 0.0,
            "uav_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "uav_angvel_rad_s": [0.0, 0.0, 0.0],
            "euler_convention": EULER_CONVENTION,
            "is_physics_truth": False,
        }

    def _attitude_info_fields(self) -> Dict[str, Any]:
        return self.get_uav_attitude()

    def _estimate_reduced_q_std_kg(self, q_kg: float, speed_mult: float) -> float:
        """Empirical DJI T100S sling load jitter (q_std, kg) surrogate for reduced backend."""
        slope_term = 0.11 * max(0.0, float(self.slope_far_deg) - 6.0)
        wind_term = 0.28 * float(self.wind_ms) + 0.35 * float(self.gust_amp_ms)
        mass_scale = max(0.2, min(1.2, q_kg / max(self.cap_kg, 1.0)))
        spd_scale = max(0.6, min(1.4, speed_mult)) ** 1.15
        return max(0.2, min(18.0, (0.75 + slope_term + wind_term) * mass_scale * spd_scale))

    def _update_canopy_safety_post_step(
        self,
        uav_pos_end: np.ndarray,
        step_events: List[Dict[str, Any]],
        reward: float,
        terminated: bool,
    ) -> Tuple[float, bool]:
        bundle_pos_end = self._data.xpos[self._bundle_body_id]
        hook_tip_pos_end = self._data.site_xpos[self._hook_tip_id]
        ux_end, uy_end = float(uav_pos_end[0]), float(uav_pos_end[1])
        uav_chm_end = self._effective_canopy_h(ux_end, uy_end)
        uav_clr_end = float(uav_pos_end[2] - self._ground_z(ux_end, uy_end) - uav_chm_end)

        if self._is_loaded:
            bx_end, by_end = float(bundle_pos_end[0]), float(bundle_pos_end[1])
            chm_sel = self._effective_canopy_h(bx_end, by_end)
            clr_sel = float(bundle_pos_end[2] - self._ground_z(bx_end, by_end) - chm_sel)
            slope_sel = self._terrain_slope_deg_at(bx_end, by_end)
        elif self._phase == "CRUISE_TO_B":
            hx_end, hy_end = float(hook_tip_pos_end[0]), float(hook_tip_pos_end[1])
            hook_chm_end = self._effective_canopy_h(hx_end, hy_end)
            hook_clr_end = float(hook_tip_pos_end[2] - self._ground_z(hx_end, hy_end) - hook_chm_end)
            if uav_clr_end <= hook_clr_end:
                chm_sel, clr_sel, slope_sel = uav_chm_end, uav_clr_end, self._terrain_slope_deg_at(ux_end, uy_end)
            else:
                chm_sel, clr_sel, slope_sel = hook_chm_end, hook_clr_end, self._terrain_slope_deg_at(hx_end, hy_end)
        else:
            chm_sel, clr_sel, slope_sel = uav_chm_end, uav_clr_end, self._terrain_slope_deg_at(ux_end, uy_end)

        self._last_canopy_h_m = float(chm_sel)
        self._last_canopy_clearance_m = float(clr_sel)
        can_tol = self.slope_tol_m(slope_sel) if self.canopy_safety_mode == "slope_aware" else 0.0
        if self._phase in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A") and self._last_canopy_h_m > 0.5:
            self._global_min_canopy_clr = min(self._global_min_canopy_clr, self._last_canopy_clearance_m)
            if self.strict_canopy_collision:
                if self._last_canopy_clearance_m < -can_tol:
                    self._record_event(
                        "CANOPY_COLLISION", "violation", self._last_canopy_clearance_m, -can_tol, step_events
                    )
                    if not self._failure_reason:
                        self._failure_reason = "canopy_collision"
                    reward -= 0.5 * COLLISION_PENALTY_YUAN * (1.0 / max(self.control_hz, 1.0))
                    if self.terminate_on_canopy_collision:
                        terminated = True
                elif self._last_canopy_clearance_m + can_tol < 3.0:
                    self._record_event(
                        "CANOPY_CLEARANCE_WARN", "warning", self._last_canopy_clearance_m, 3.0, step_events
                    )
        return reward, terminated

    def _update_radar_tension_sensors(
        self,
        uav_pos: np.ndarray,
        uav_agl_ground: float,
        canopy_h_uav: float,
        *,
        is_init: bool = False,
    ) -> None:
        """Simulate DJI T100S Gen-3 downward mmWave radar (<=58.8 m) + 30 m DEM handoff + rolling 2s tension q_std."""
        ux, uy, uz = float(uav_pos[0]), float(uav_pos[1]), float(uav_pos[2])
        uav_agl_g = float(max(0.0, uav_agl_ground))
        uav_agl_canopy = float(max(0.0, uav_agl_g - max(0.0, canopy_h_uav)))
        pad_a_z = float(self._pad_A_pos[2]) if hasattr(self, "_pad_A_pos") else 0.0
        uav_rel_h = float(uav_pos[2] - pad_a_z)
        active_mode = self._radar_surface_mode_active()

        if self._terrain_query is not None:
            uav_agl_cop30 = float(max(0.0, uz - self._ground_z_cop30(ux, uy)))
        else:
            uav_agl_cop30 = uav_agl_g
        if active_mode == "empirical_3m" and self._terrain_query is not None:
            z_surf = self._ground_z(ux, uy) + self._radar_surface_offset(ux, uy)
            uav_agl_surface = float(max(0.0, uz - z_surf))
            r_weight = self._radar_surface_weight(ux, uy)
        elif active_mode == "cop30_bare":
            uav_agl_surface = uav_agl_cop30
            r_weight = 0.0
        else:
            uav_agl_surface = uav_agl_canopy
            r_weight = 0.0

        self._last_radar_surface_weight = float(r_weight)
        self._last_uav_agl_cop30_m = float(uav_agl_cop30)
        self._last_uav_agl_radar_surface_m = float(uav_agl_surface)
        self._last_terrain_slope_deg = self._terrain_slope_deg_at(ux, uy)

        self._last_uav_agl_m = uav_agl_g
        self._last_uav_rel_h_m = uav_rel_h
        self._global_max_uav_agl_m = max(self._global_max_uav_agl_m, uav_agl_g)
        self._global_max_uav_rel_h_m = max(self._global_max_uav_rel_h_m, uav_rel_h)

        if uav_agl_surface <= self.radar_mmwave_range_m:
            noise = 0.0 if is_init else float(self._sensor_rng.normal(0.0, 0.15))
            self._last_radar_obs_m = float(np.clip(uav_agl_surface + noise, 0.0, RADAR_MMWAVE_MAX_RANGE_M))
            self._last_radar_locked = True
            self._last_radar_source_mode = "mmwave_f14_6"
        else:
            # Gen-3 30 m DEM grid cell quantization handoff (f14=8) on Cop30 bare ground
            gx30 = math.floor(ux / 30.0 + 0.5) * 30.0
            gy30 = math.floor(uy / 30.0 + 0.5) * 30.0
            if self._terrain_query is not None:
                gnd30 = self._ground_z_cop30(gx30, gy30)
            else:
                gnd30 = self._ground_z(gx30, gy30)
            dem_noise = 0.0
            if not is_init and self.dem30m_radar_noise_std_m > 0.0:
                dem_noise = float(self._sensor_rng.normal(0.0, self.dem30m_radar_noise_std_m))
            self._last_radar_obs_m = float(np.clip(uz - gnd30 + dem_noise, 0.0, 250.0))
            self._last_radar_locked = False
            self._last_radar_source_mode = "dem30m_f14_8"

        if not is_init:
            self._radar_steps_total += 1
            if not self._last_radar_locked:
                self._radar_steps_unlocked += 1

        if is_init:
            self._tension_win_kg.clear()
            self._last_tension_q_std_2s_kg = 0.0
        elif self._is_loaded and self._last_clearance_m > 0.65:
            q_inst = float(self._last_tension_N / G_ACCEL)
            self._tension_win_kg.append(q_inst)
            if len(self._tension_win_kg) >= 3:
                self._last_tension_q_std_2s_kg = float(np.std(np.fromiter(self._tension_win_kg, dtype=np.float64)))
            else:
                self._last_tension_q_std_2s_kg = 0.0
            if self._phase == "CLIMB_CRUISE_TO_A":
                self._lap_q_sum += q_inst
                self._lap_q_sq_sum += q_inst * q_inst
                self._lap_q_cnt += 1
        else:
            if self._tension_win_kg:
                self._tension_win_kg.clear()
            self._last_tension_q_std_2s_kg = 0.0

    def _radar_tension_info_fields(self) -> Dict[str, Any]:
        return {
            "radar_obs_m": float(self._last_radar_obs_m),
            "radar_locked": bool(self._last_radar_locked),
            "radar_source_mode": str(self._last_radar_source_mode),
            "uav_agl_m": float(self._last_uav_agl_m),
            "uav_rel_h_m": float(self._last_uav_rel_h_m),
            "tension_q_std_2s_kg": float(self._last_tension_q_std_2s_kg),
            "prev_lap_q_std_kg": float(self._prev_lap_q_std_kg),
            "alt_limit_regime": str(self.alt_limit_regime),
            "alt_soft_penalty_cum_yuan": float(self._alt_soft_penalty_cum_yuan),
            "radar_surface_mode_active": self._radar_surface_mode_active(),
            "radar_surface_weight": float(self._last_radar_surface_weight),
            "uav_agl_cop30_m": float(self._last_uav_agl_cop30_m),
            "uav_agl_radar_surface_m": float(self._last_uav_agl_radar_surface_m),
            "terrain_slope_deg": float(self._last_terrain_slope_deg),
        }

    def _signal_info_fields(self) -> Dict[str, Any]:
        s = self._last_signal_info
        return {
            "rtk_state": int(s.get("rtk_state", RTK_FIX)),
            "sat_cnt": int(s.get("sat_cnt", 24)),
            "sky_occlusion_frac": float(s.get("sky_occlusion_frac", 0.0)),
            "pos_drift_m": float(s.get("pos_drift_m", 0.0)),
            "telemetry_holdout": bool(s.get("telemetry_holdout", False)),
            "rc_link_margin_db": float(self._last_rc_info.get("link_margin_db", self._last_rc_info.get("rc_link_margin_db", 30.0))),
            "rc_link_quality": float(self._last_rc_info.get("rc_link_quality", 1.0)),
            "rc_nlos_type": str(self._last_rc_info.get("nlos_type", self._last_rc_info.get("rc_nlos_type", "LOS"))),
            "rc_latency_ms": float(self._last_rc_info.get("rc_latency_ms", 30.0)),
            "rc_link_lost": bool(self._last_rc_info.get("rc_link_lost", False)),
        }

    # ------------------------------------------------------------------
    # Gymnasium reset()
    # ------------------------------------------------------------------
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}

        if "route_params" in opts and opts["route_params"]:
            rp = opts["route_params"]
            self.d_m = float(rp.get("d_m", self.d_m))
            self.dh_m = float(rp.get("dh_m", self.dh_m))
            self.slope_far_deg = float(rp.get("slope_far_deg", self.slope_far_deg))
            self.elev_base_m = float(rp.get("elev_base_m", self.elev_base_m))
        if "wind_ms" in opts:
            self.wind_ms = float(max(0.0, opts["wind_ms"]))
        if "start_soc_pct" in opts:
            self.start_soc_pct = float(np.clip(opts["start_soc_pct"], 10.0, 100.0))
        if "payload_kg" in opts:
            self._payload_kg = float(opts["payload_kg"])
        else:
            self._payload_kg = float(self.default_payload_kg)

        self._soc_pct = float(self.start_soc_pct)
        self._lap_idx = 0
        self._t_s = 0.0
        self._cum_profit_yuan = 0.0
        self._total_payload_kg = 0.0
        self._total_energy_wh = 0.0
        self._laps_summary = []
        self._episode_events = []
        self._last_event_log_t = {}
        self._last_step_events = []
        self._last_canopy_h_m = 0.0
        self._last_canopy_clearance_m = 0.0
        self._global_min_canopy_clr = float("inf")
        if self.backend != "reduced":
            self._sensor_rng = np.random.default_rng((int(seed) if seed is not None else self._init_seed) + 918273)
        self._tension_win_kg.clear()
        self._last_radar_obs_m = 0.0
        self._last_radar_locked = True
        self._last_radar_source_mode = "mmwave_f14_6"
        self._last_uav_agl_m = 0.0
        self._last_uav_rel_h_m = 0.0
        self._last_tension_q_std_2s_kg = 0.0
        self._prev_lap_q_std_kg = 0.0
        self._lap_q_sum = 0.0
        self._lap_q_sq_sum = 0.0
        self._lap_q_cnt = 0
        self._alt_soft_penalty_cum_yuan = 0.0
        self._global_max_uav_agl_m = 0.0
        self._global_max_uav_rel_h_m = 0.0
        self._radar_steps_total = 0
        self._radar_steps_unlocked = 0
        self._n_warnings = 0
        self._n_violations = 0
        self._safety_passed = True
        self._swap_performed = False
        self._success = False
        self._failure_reason = ""
        self._external_ctrl = None
        self._pending_lap_decision = False
        self._last_lap_stats = None
        self._custom_waypoints_xyz = None

        self._active_signal_occlusion_scale = float(
            max(0.0, opts.get("signal_occlusion_scale", self.signal_occlusion_scale))
        )
        self._apply_dwell_calibration(
            dwell_override=opts.get("dwell_override_s"),
            rng=self.np_random,
        )
        self._global_outage_max_swing = 0.0
        self._last_held_obs_22 = None

        self._v_cruise_active = float(self._ap_base["v_cruise_max"])
        self._v_up_active = float(self._ap_base["v_up_max"])
        self._v_dn_active = float(self._ap_base["v_dn_max"])
        self._h_out_active = max(float(self._ap_base["h_out_margin_m"]), 13.0)
        self._h_in_active = max(float(self._ap_base["h_in_margin_m"]), 14.5)

        if self.backend == "reduced":
            self._phase = "REDUCED_LAP"
            self._last_swing_deg = 0.0
            self._last_clearance_m = float(self._h_in_active - 8.0)
            self._last_uav_agl_m = float(self._h_in_active)
            self._last_radar_obs_m = float(min(self._h_in_active, self.radar_mmwave_range_m, RADAR_MMWAVE_MAX_RANGE_M))
            self._last_radar_locked = bool(self._h_in_active <= self.radar_mmwave_range_m)
            self._last_radar_source_mode = "mmwave_f14_6" if self._last_radar_locked else "dem30m_f14_8"
            self._last_radar_surface_weight = 0.0
            self._last_uav_agl_radar_surface_m = float(self._last_radar_obs_m)
            self._last_uav_agl_cop30_m = float(self._h_in_active)
            self._last_terrain_slope_deg = float(self.slope_far_deg)
            self._last_uav_rel_h_m = float(max(0.0, abs(self.dh_m)) + self._h_in_active)
            self._global_max_uav_agl_m = self._last_uav_agl_m
            self._global_max_uav_rel_h_m = self._last_uav_rel_h_m
            self._global_max_swing = 0.0
            self._global_loaded_max_swing = 0.0
            self._global_max_tilt_deg = 0.0
            self._global_max_abs_roll_deg = 0.0
            self._global_max_abs_pitch_deg = 0.0
            self._global_min_clr = float(self._h_in_active - 8.0)
            init_occ = self._estimate_corridor_sky_occlusion() if (self.enable_signal_occlusion or self.include_signal_obs) else 0.0
            if self.enable_signal_occlusion:
                self._last_signal_info = self._signal_model.reset(
                    rng=self.np_random,
                    occlusion_scale=self._active_signal_occlusion_scale,
                    initial_sky_occlusion=init_occ,
                )
            else:
                self._last_signal_info = {
                    "rtk_state": RTK_FIX,
                    "sat_cnt": 24,
                    "sky_occlusion_frac": float(init_occ),
                    "pos_drift_m": 0.0,
                    "pos_uncertainty_m": 0.03,
                    "telemetry_holdout": False,
                }
            obs = self._get_reduced_obs()
            info = {
                "backend": "reduced",
                "airframe": self.airframe,
                "scene_id": self.scene_id,
                "soc_pct": self._soc_pct,
                "lap_idx": self._lap_idx,
                "events": [],
                **self._signal_info_fields(),
                **self._attitude_info_fields(),
                **self._radar_tension_info_fields(),
            }
            return obs, info

        # MuJoCo backend reset
        self._ensure_mujoco_model()
        assert self._model is not None and self._data is not None and self._config is not None

        mujoco.mj_resetData(self._model, self._data)
        self._config.control_mode = "anti_swing" if self.anti_swing else "baseline"
        self._config.wind_speed_ms = self.wind_ms
        self._config.wind_dir_deg = self.wind_dir_deg
        self._config.gust_amp_ms = self.gust_amp_ms

        if self._hook_weld_id >= 0:
            self._data.eq_active[self._hook_weld_id] = 0
        if self._ground_rest_weld_id >= 0:
            self._data.eq_active[self._ground_rest_weld_id] = 1
        mujoco.mj_forward(self._model, self._data)

        self._pad_A_pos = self._data.site_xpos[self._pad_A_id].copy() if self._pad_A_id >= 0 else np.zeros(3)
        self._pad_B_pos = (
            self._data.site_xpos[self._pad_B_id].copy()
            if self._pad_B_id >= 0
            else np.array([self.d_m, 0.0, self.dh_m], dtype=np.float64)
        )
        self._uav_spawn_qpos = self._data.qpos[self._uav_qpos_adr : self._uav_qpos_adr + 7].copy()

        self._m_unloaded_kg = (
            float(self._model.body_subtreemass[self._uav_body_id])
            if self._uav_body_id >= 0
            else float(self._spec["empty_kg"])
        )
        self._se3 = SE3Controller(self._config)
        if self._uav_body_id >= 0:
            self._se3.set_inertia(self._model.body_inertia[self._uav_body_id])
        self._antiswing = AntiSwingController(self._config)
        self._apply_payload_mass(self._payload_kg)

        wf_seed = int(self.np_random.integers(0, 2**31 - 1)) if seed is not None else self._init_seed
        self._wind_field = WindField(
            wind_speed_ms=self.wind_ms,
            wind_dir_deg=self.wind_dir_deg,
            gust_amp_ms=self.gust_amp_ms,
            seed=wf_seed,
        )
        self._propulsion = V5PropulsionBattery(
            self._config,
            airframe_name=self.airframe,
            start_soc_pct=self.start_soc_pct,
        )

        # Initialize FSM state
        uav_pos, _, _, _ = self._get_uav_state()
        self._ref_pos = uav_pos.copy()
        self._ref_vel = np.zeros(3, dtype=np.float64)
        self._ref_acc = np.zeros(3, dtype=np.float64)
        self._cur_target_pos = self._pad_A_pos.copy()

        self._lap_idx = 1
        self._arming_target_s = float(self._ap_base["arming_s"]) if self.include_arming else 0.0
        self._phase = "ARMING" if self._arming_target_s > 0.1 else "TAKEOFF_A"
        self._phase_t = 0.0
        self._is_loaded = False
        self._m_eff = self._m_unloaded_kg
        self._m_eff_release_start = self._m_loaded_kg

        self._hook_substage = "APPROACH_HOVER"
        self._hook_dwell_timer = 0.0
        self._uav_to_hook_dz = float(self._config.sling_length_m) + 0.35
        self._hook_bias_xy = np.zeros(2, dtype=np.float64)

        self._settle_substage = "WAIT_SETTLE"
        self._settle_calm_timer = 0.0
        self._release_dwell_timer = 0.0
        self._uav_to_bundle_dz = float(self._config.sling_length_m) + 0.55

        self._land_substage = "CLEAR_HOOK"
        self._land_calm_timer = 0.0
        self._hover_trim_xy = np.zeros(2, dtype=np.float64)
        self._next_bundle_needed = False

        bundle_init_pos, _ = self._get_body_pos_vel(self._bundle_body_id)
        self._poly_to_B = _PolylineTracker(None, self._pad_A_pos[:2], bundle_init_pos[:2])
        self._poly_to_A = _PolylineTracker(None, self._pad_B_pos[:2], self._pad_A_pos[:2])

        self._lap_start_t = 0.0
        self._lap_start_wh = 0.0
        self._lap_start_soc = float(self.start_soc_pct)
        self._lap_max_swing = 0.0
        self._lap_loaded_max_swing = 0.0
        self._lap_max_tension = 0.0
        self._lap_loaded_tension_sum = 0.0
        self._lap_loaded_tension_n = 0
        self._lap_min_clr = float("inf")

        self._global_max_swing = 0.0
        self._global_loaded_max_swing = 0.0
        self._global_max_tilt_deg = 0.0
        self._global_max_abs_roll_deg = 0.0
        self._global_max_abs_pitch_deg = 0.0
        self._global_max_tension = 0.0
        self._global_min_clr = float("inf")
        self._global_min_canopy_clr = float("inf")
        self._last_canopy_h_m = 0.0
        self._last_canopy_clearance_m = 0.0
        self._step_counter = 0
        self._max_sortie_time_s = max(320.0, 260.0 * self.max_laps)

        self._last_tension_N = 0.0
        self._last_swing_deg = 0.0
        self._last_clearance_m = float(max(0.0, uav_pos[2] - self._ground_z(uav_pos[0], uav_pos[1])))
        self._update_radar_tension_sensors(
            uav_pos,
            self._last_clearance_m,
            self._effective_canopy_h(float(uav_pos[0]), float(uav_pos[1])),
            is_init=True,
        )
        self._last_wind_vec = self._wind_field.sample_wind(uav_pos, 0.0, terrain_slope_deg=self.slope_far_deg)
        self._update_bellman_telemetry()

        uav_pos0, _, _, _ = self._get_uav_state()
        self._rc_tracker.reset()
        pa_z = float(self._terrain_query.get_elevation(float(self._pad_A_pos[0]), float(self._pad_A_pos[1])))
        pb_z = float(self._terrain_query.get_elevation(float(self._pad_B_pos[0]), float(self._pad_B_pos[1])))
        self._rc_pos_xyz = np.array([float(self._pad_A_pos[0]), float(self._pad_A_pos[1]), pa_z + 1.6], dtype=np.float64)
        self._rc_pad_b_xyz = np.array([float(self._pad_B_pos[0]), float(self._pad_B_pos[1]), pb_z + 1.6], dtype=np.float64)
        if self.rc_comm_mode == "relay_node":
            self._rc_active_relay_xyz = (
                self.rc_relay_pos.copy()
                if self.rc_relay_pos is not None
                else suggest_ridge_relay_pos(self._terrain_query, self._pad_A_pos, self._pad_B_pos)
            )
        else:
            self._rc_active_relay_xyz = self.rc_relay_pos
        if self.enable_rc_link_model:
            self._last_rc_info = self._rc_tracker.step(
                self._terrain_query, self._rc_pos_xyz, uav_pos0, 0.0,
                relay_pos=self._rc_active_relay_xyz, pad_b_rc_pos=self._rc_pad_b_xyz,
            )
        else:
            self._last_rc_info = {"rc_link_margin_db": 30.0, "rc_link_quality": 1.0, "rc_nlos_type": "LOS", "rc_latency_ms": 30.0, "rc_link_lost": False}
        init_occ = (
            self._signal_model.compute_sky_occlusion_frac(
                self._terrain_query, float(uav_pos0[0]), float(uav_pos0[1]), float(uav_pos0[2])
            )
            if (self.enable_signal_occlusion or self.include_signal_obs)
            else 0.0
        )
        if self.enable_signal_occlusion:
            self._last_signal_info = self._signal_model.reset(
                rng=self.np_random,
                occlusion_scale=self._active_signal_occlusion_scale,
                initial_sky_occlusion=init_occ,
            )
        else:
            self._last_signal_info = {
                "rtk_state": RTK_FIX,
                "sat_cnt": 24,
                "sky_occlusion_frac": float(init_occ),
                "pos_drift_m": 0.0,
                "pos_uncertainty_m": 0.03,
                "telemetry_holdout": False,
            }
        obs = self._get_mujoco_obs()
        info = {
            "backend": "mujoco",
            "airframe": self.airframe,
            "scene_id": self.scene_id,
            "t_s": 0.0,
            "lap": 1,
            "phase": self._phase,
            "soc_pct": self._soc_pct,
            "events": [],
            "lap_completed": False,
            **self._signal_info_fields(),
            **self._attitude_info_fields(),
            **self._radar_tension_info_fields(),
        }
        return obs, info

    # ------------------------------------------------------------------
    # Observation builders
    # ------------------------------------------------------------------
    def _get_reduced_obs(self) -> np.ndarray:
        obs9 = pack_reduced_obs(
            soc_pct=self._soc_pct,
            lap_idx=self._lap_idx,
            d_m=self.d_m,
            dh_m=self.dh_m,
            slope_far_deg=self.slope_far_deg,
            wind_ms=self.wind_ms,
            payload_cap_kg=self.cap_kg,
            nominal_kwh=self.nominal_kwh,
            elev_base_m=self.elev_base_m,
        )
        parts = [obs9]
        if self.include_signal_obs:
            s = self._last_signal_info
            sig4 = s.get("signal_obs_4d")
            if sig4 is None:
                sig4 = pack_signal_obs(
                    rtk_state=s.get("rtk_state", RTK_FIX),
                    sat_cnt=s.get("sat_cnt", 24),
                    sky_occlusion_frac=s.get("sky_occlusion_frac", 0.0),
                    pos_uncertainty_m=s.get("pos_uncertainty_m", 0.03),
                )
            parts.append(np.asarray(sig4, dtype=np.float32))
        if self.include_radar_tension_obs:
            parts.append(
                pack_radar_tension_obs(
                    radar_obs_m=self._last_radar_obs_m,
                    radar_locked=self._last_radar_locked,
                    tension_q_std_2s_kg=self._last_tension_q_std_2s_kg,
                    prev_lap_q_std_kg=self._prev_lap_q_std_kg,
                )
            )
        if len(parts) == 1:
            return obs9
        return np.concatenate(parts).astype(np.float32)

    def _get_mujoco_obs(self) -> np.ndarray:
        assert self._propulsion is not None
        uav_pos, _, uav_vel, _ = self._get_uav_state()
        bundle_pos, _ = self._get_body_pos_vel(self._bundle_body_id)
        hook_tip_pos, _ = self._get_site_pos_vel(self._hook_tip_id, self._hook_body_id)
        load_pos = bundle_pos if self._is_loaded else hook_tip_pos

        rel_target = self._cur_target_pos - uav_pos
        bundle_rel = load_pos - uav_pos
        obs22 = pack_mujoco_obs(
            uav_pos=uav_pos,
            uav_vel=uav_vel,
            rel_target_xyz=rel_target,
            bundle_rel_xyz=bundle_rel,
            swing_deg=self._last_swing_deg,
            tension_N=self._last_tension_N,
            clearance_m=self._last_clearance_m,
            soc_pct=self._soc_pct,
            power_kw=float(self._propulsion.power_kW),
            is_loaded=self._is_loaded,
            phase_name=self._phase,
            wind_vec_xyz=self._last_wind_vec,
        )
        if self.enable_signal_occlusion:
            obs22 = self._signal_model.perturb_mujoco_obs(
                obs22, self._last_signal_info, last_held_obs=self._last_held_obs_22
            )
            if not bool(self._last_signal_info.get("telemetry_holdout", False)):
                self._last_held_obs_22 = obs22.copy()
        parts = [obs22]
        if self.include_signal_obs:
            s = self._last_signal_info
            sig4 = s.get("signal_obs_4d")
            if sig4 is None:
                sig4 = pack_signal_obs(
                    rtk_state=s.get("rtk_state", RTK_FIX),
                    sat_cnt=s.get("sat_cnt", 24),
                    sky_occlusion_frac=s.get("sky_occlusion_frac", 0.0),
                    pos_uncertainty_m=s.get("pos_uncertainty_m", 0.03),
                )
            parts.append(np.asarray(sig4, dtype=np.float32))
        if self.include_attitude_obs:
            _, uav_quat_obs, _, uav_angvel_obs = self._get_uav_state()
            eu_obs = quat_wxyz_to_euler_zyx(uav_quat_obs)
            parts.append(pack_attitude_obs(float(eu_obs[0]), float(eu_obs[1]), float(eu_obs[2]), uav_angvel_obs))
        if self.include_radar_tension_obs:
            parts.append(
                pack_radar_tension_obs(
                    radar_obs_m=self._last_radar_obs_m,
                    radar_locked=self._last_radar_locked,
                    tension_q_std_2s_kg=self._last_tension_q_std_2s_kg,
                    prev_lap_q_std_kg=self._prev_lap_q_std_kg,
                )
            )
        if len(parts) == 1:
            return obs22
        return np.concatenate(parts).astype(np.float32)

    # ------------------------------------------------------------------
    # Gymnasium step() dispatcher
    # ------------------------------------------------------------------
    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self.backend == "reduced":
            return self._step_reduced(action)
        return self._step_mujoco(action)

    # ------------------------------------------------------------------
    # Reduced-order step (< 0.1 ms)
    # ------------------------------------------------------------------
    def _compute_aero_speed_multipliers(
        self,
        tau_base_s: float,
        q_kg: float,
        speed_mult: float,
    ) -> Tuple[float, float]:
        """Momentum-theory + 500 Hz MuJoCo aligned (tau_mult, e_mult) for reduced backend.

        Heavy-lift multirotors are hover-induced-power dominated: within the safe
        mountain cruise envelope (v <= 12.6 m/s), increasing cruise speed shortens
        hover duration (~1/v) faster than quadratic parasitic drag (~v^2) increases
        power, reducing per-lap energy consumption. Outbound legs also fly unloaded
        (m_empty only), softening loaded-only (m_empty + q)^1.5 payload scaling.

        Calibrated on 80-point 500 Hz MuJoCo 3D benchmark across 8 Zhushan sites
        (k_drag = 0.065 from MuJoCo CdA_eff ~ 1.1 m^2 vs P_hover ~ 15.5 kW).
        """
        sm = float(max(speed_mult, 0.35))
        v_nom = float(self._phi.get("v_cruise", self._spec.get("v_cruise", 12.0)))
        f_raw = (2.0 * self.d_m / max(v_nom, 1.0)) / max(float(tau_base_s), 20.0)

        f_ct = float(np.clip(0.7732 * f_raw, 0.05, 0.85))
        f_ce = float(np.clip(1.0945 * f_raw, 0.05, 0.85))

        # 1) Lap duration multiplier: non-cruise overhead + cruise (~1/v)
        tau_mult = (1.0656 + 0.3817 * (f_raw - 0.50)) * ((1.0 - f_ct) + f_ct / sm)

        # 2) Unloaded-outbound / loaded-inbound mass correction (airframe-invariant)
        m_empty = float(self._phi.get("empty_kg", self._spec.get("empty_kg", 54.9)))
        q_ref = 0.78 * float(self.cap_kg)
        w_empty = 0.6518
        r_mass_ref = (1.0 - w_empty) + w_empty * (m_empty / max(m_empty + q_ref, 1.0)) ** 1.5
        r_mass = (
            (1.0 - w_empty) + w_empty * (m_empty / max(m_empty + float(q_kg), 1.0)) ** 1.5
        ) / max(r_mass_ref, 1e-6)

        # 3) Momentum-theory cruise energy: induced hover (~1/v) + parasitic drag (~v^2)
        k_drag = 0.065
        cruise_e_factor = (1.0 - k_drag) / sm + k_drag * (sm ** 2)
        e_mult = (
            (1.0699 + 0.3103 * (f_raw - 0.50))
            * r_mass
            * ((1.0 - f_ce) + f_ce * cruise_e_factor)
        )
        return float(max(tau_mult, 0.5)), float(max(e_mult, 0.5))

    def _step_reduced(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act = np.asarray(action, dtype=np.float32).reshape(3)
        continue_logit = float(np.clip(act[0], -1.0, 1.0))
        payload_ratio = float(np.clip(act[1], 0.0, 1.0))
        speed_ratio = float(np.clip(act[2], 0.0, 1.0))

        q_kg = payload_ratio_to_kg(payload_ratio, self.cap_kg)
        speed_mult = speed_ratio_to_mult(speed_ratio)
        self._payload_kg = q_kg

        step_events: List[Dict[str, Any]] = []
        terminated = False
        truncated = False
        reward = 0.0
        lap_completed = False
        lap_stats: Optional[Dict[str, Any]] = None

        if continue_logit < 0.0:
            # Pilot elects to swap battery / conclude sortie
            swap_cost = self.c_swap_yuan + self.w_time_yuan_h * (self.tau_swap_s / 3600.0)
            reward = -float(swap_cost)
            self._cum_profit_yuan += reward
            self._swap_performed = True
            self._success = True
            terminated = True
        else:
            tau_base_s, e_base_wh = pl.predict_lap_physics(
                self.d_m,
                self.dh_m,
                self.slope_far_deg,
                self.elev_base_m,
                self.wind_ms,
                q_kg,
                self._phi,
            )
            tau_mult, e_mult = self._compute_aero_speed_multipliers(
                float(tau_base_s), q_kg, speed_mult
            )
            tau_s = float(tau_base_s) * tau_mult
            e_wh = float(e_base_wh) * e_mult
            v5_ap = V5_ACTION_PROFILES[self.airframe]
            next_lap = self._lap_idx + 1
            active_hook_s = float(self._ap_base["hook_first_s"] if next_lap == 1 else self._ap_base["hook_repeat_s"])
            base_hook_s = float(v5_ap["hook_first_s"] if next_lap == 1 else v5_ap["hook_repeat_s"])
            delta_hook_s = active_hook_s - base_hook_s
            delta_rel_s = float(self._ap_base["release_s"]) - float(v5_ap["release_s"])
            if abs(delta_hook_s) > 1e-6 or abs(delta_rel_s) > 1e-6:
                p_hook_kw, p_rel_kw = self._compute_dwell_hover_powers_kw()
                tau_s = float(max(20.0, tau_s + delta_hook_s + delta_rel_s))
                e_wh = float(max(20.0, e_wh + (p_hook_kw * delta_hook_s + p_rel_kw * delta_rel_s) * (1000.0 / 3600.0)))
            dsoc = float(pl.soc_drop(e_wh, self._soc_pct, nominal_kwh=self.nominal_kwh))
            soc_before = self._soc_pct
            self._soc_pct = float(max(0.0, self._soc_pct - dsoc))
            self._lap_idx += 1
            self._t_s += tau_s
            self._total_payload_kg += q_kg
            self._total_energy_wh += e_wh
            lap_completed = True

            rev = self.rev_yuan_per_ton * (q_kg / 1000.0)
            cost_time = self.w_time_yuan_h * (tau_s / 3600.0)
            cost_elec = self.c_elec_yuan_kwh * (e_wh / 1000.0)
            lap_profit = float(rev - cost_time - cost_elec)
            reward = lap_profit
            self._cum_profit_yuan += lap_profit

            if self._soc_pct < LOW_SOC_THRESHOLD_PCT:
                self._record_event(
                    "LOW_SOC_FORCED_LAND",
                    "violation",
                    self._soc_pct,
                    LOW_SOC_THRESHOLD_PCT,
                    step_events,
                )
                reward -= LOW_SOC_FORCED_LAND_PENALTY_YUAN
                self._cum_profit_yuan -= LOW_SOC_FORCED_LAND_PENALTY_YUAN
                self._success = False
                self._failure_reason = "low_soc_forced_land"
                terminated = True
            elif self._lap_idx >= self.max_laps:
                # Reached sortie lap cap -> perform end-of-sortie battery swap
                swap_cost = self.c_swap_yuan + self.w_time_yuan_h * (self.tau_swap_s / 3600.0)
                reward -= float(swap_cost)
                self._cum_profit_yuan -= float(swap_cost)
                self._swap_performed = True
                self._success = True
                truncated = True

            lap_q_std = self._estimate_reduced_q_std_kg(q_kg, speed_mult)
            self._last_tension_q_std_2s_kg = lap_q_std
            self._prev_lap_q_std_kg = lap_q_std
            est_valley_agl = float(self._h_in_active + 0.25 * max(0.0, abs(self.dh_m)))
            self._last_uav_agl_m = est_valley_agl
            self._last_radar_locked = bool(est_valley_agl <= self.radar_mmwave_range_m)
            self._last_radar_obs_m = float(
                min(est_valley_agl, RADAR_MMWAVE_MAX_RANGE_M) if self._last_radar_locked else min(est_valley_agl, 250.0)
            )
            self._last_uav_agl_radar_surface_m = float(est_valley_agl)
            self._last_radar_source_mode = "mmwave_f14_6" if self._last_radar_locked else "dem30m_f14_8"
            self._global_max_uav_agl_m = max(self._global_max_uav_agl_m, est_valley_agl)
            if self.radar_soft_start_m is not None and self.radar_soft_penalty_yuan_per_m_s > 0.0 and est_valley_agl > self.radar_soft_start_m:
                soft_pen = self.radar_soft_penalty_yuan_per_m_s * (est_valley_agl - self.radar_soft_start_m) * (1.0 + 0.15 * float(self.wind_ms)) * (0.25 * tau_s)
                reward -= float(soft_pen)
                self._cum_profit_yuan -= float(soft_pen)
                self._alt_soft_penalty_cum_yuan += float(soft_pen)
            if self.alt_hard_cap_m is not None and est_valley_agl > self.alt_hard_cap_m:
                self._record_event("ALT_CEILING_VIOLATION", "violation", est_valley_agl, self.alt_hard_cap_m, step_events)
                if self._failure_reason in ("", None):
                    self._failure_reason = "alt_ceiling_violation"
                if self.terminate_on_alt_violation:
                    terminated = True

            lap_stats = {
                "lap": int(self._lap_idx),
                "airframe": self.airframe,
                "payload_kg": float(q_kg),
                "speed_mult": float(speed_mult),
                "lap_time_s": float(tau_s),
                "lap_energy_wh": float(e_wh),
                "lap_soc_drop_pp": float(soc_before - self._soc_pct),
                "soc_end_pct": float(self._soc_pct),
                "loaded_q_std_kg": float(lap_q_std),
                "lap_profit_yuan": float(lap_profit),
                "cum_profit_yuan": float(self._cum_profit_yuan),
            }
            self._laps_summary.append(lap_stats)
            self._last_lap_stats = lap_stats

        if self.enable_signal_occlusion:
            lap_dt = float(lap_stats["lap_time_s"]) if lap_stats is not None else float(self.tau_swap_s)
            self._last_signal_info = self._signal_model.sample_reduced_lap_signal(
                mean_sky_occlusion=self._estimate_corridor_sky_occlusion(),
                lap_dt_s=lap_dt,
                rng=self.np_random,
            )
        self._last_step_events = step_events
        obs = self._get_reduced_obs()
        info = {
            "backend": "reduced",
            "airframe": self.airframe,
            "scene_id": self.scene_id,
            "lap_idx": int(self._lap_idx),
            "soc_pct": float(self._soc_pct),
            "cum_profit_yuan": float(self._cum_profit_yuan),
            "lap_completed": bool(lap_completed),
            "lap_stats": lap_stats,
            "events": step_events,
            "safety_passed": bool(self._safety_passed),
            "safety_violations": sorted({str(e["type"]) for e in self._episode_events if e.get("severity") == "violation"}),
            "success": bool(self._success),
            "failure_reason": self._failure_reason,
            **self._signal_info_fields(),
            **self._attitude_info_fields(),
            **self._radar_tension_info_fields(),
        }
        return obs, float(reward), bool(terminated), bool(truncated), info

    # ------------------------------------------------------------------
    # MuJoCo 20 Hz step (25 x 500 Hz physics substeps)
    # ------------------------------------------------------------------
    def _apply_lap_plan(self, plan: Dict[str, Any]) -> None:
        """Apply Tier-2 policy decision returned by plan_next_lap after lap completion."""
        act_str = str(plan.get("action", "swap_battery")).lower()
        if "v_cont" in plan:
            self._cur_v_cont = float(plan["v_cont"])
        if "v_swap" in plan:
            self._cur_v_swap = float(plan["v_swap"])
        if "p_cont" in plan:
            self._cur_p_cont = float(plan["p_cont"])

        if plan.get("v_cruise_ms") is not None:
            self.set_live_params(v_cruise_ms=float(plan["v_cruise_ms"]))
        if plan.get("h_margin_m") is not None:
            self.set_live_params(h_margin_m=float(plan["h_margin_m"]))
        if plan.get("waypoints_xyz") is not None:
            self._custom_waypoints_xyz = list(plan["waypoints_xyz"])
        else:
            self._custom_waypoints_xyz = None

        if self._last_lap_stats is not None:
            self._last_lap_stats["action_after_lap"] = act_str
            self._last_lap_stats["v_cont"] = float(self._cur_v_cont)
            self._last_lap_stats["v_swap"] = float(self._cur_v_swap)
            self._last_lap_stats["p_cont"] = float(self._cur_p_cont)

        if act_str == "continue" and self._lap_idx < self.max_laps:
            if plan.get("payload_kg") is not None:
                self._apply_payload_mass(float(plan["payload_kg"]))
            self._next_bundle_needed = True
            self._phase = "RECLIMB_A"
        else:
            self._phase = "LAND_A"

        self._phase_t = 0.0
        self._land_substage = "CLEAR_HOOK"
        self._land_calm_timer = 0.0
        self._hover_trim_xy[:] = 0.0
        self._pending_lap_decision = False

    def _step_mujoco(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert (
            self._model is not None
            and self._data is not None
            and self._config is not None
            and self._propulsion is not None
            and self._se3 is not None
            and self._antiswing is not None
            and self._wind_field is not None
        )

        act = np.asarray(action, dtype=np.float32).reshape(4)
        if self.enable_rc_link_model and self.rc_apply_action_latency:
            act = self._rc_tracker.filter_action(act)
        act = np.clip(np.nan_to_num(act, nan=0.0), -1.0, 1.0)
        res_dv_xy = act[:2].astype(np.float64) * RESIDUAL_VEL_XY_MAX
        res_dv_z = float(act[2]) * RESIDUAL_VEL_Z_MAX
        gain_scale = 1.0 + float(act[3]) * RESIDUAL_GAIN_SPAN

        ext_ctrl = self._external_ctrl
        self._external_ctrl = None
        if ext_ctrl is not None and "residual_action" in ext_ctrl:
            ra = np.clip(np.asarray(ext_ctrl["residual_action"], dtype=np.float64).reshape(4), -1.0, 1.0)
            res_dv_xy = ra[:2] * RESIDUAL_VEL_XY_MAX
            res_dv_z = float(ra[2]) * RESIDUAL_VEL_Z_MAX
            gain_scale = 1.0 + float(ra[3]) * RESIDUAL_GAIN_SPAN
            ext_ctrl = None

        dt = self._dt
        step_events: List[Dict[str, Any]] = []
        terminated = False
        truncated = False
        lap_completed = False
        completed_lap_stats: Optional[Dict[str, Any]] = None

        e_wh_start = float(self._propulsion.energy_Wh)
        t_start = float(self._t_s)
        reward = 0.0

        hook_first_s = float(self._ap_base["hook_first_s"])
        hook_repeat_s = float(self._ap_base["hook_repeat_s"])
        release_s = float(self._ap_base["release_s"])

        for _ in range(self._n_substeps):
            if self._next_bundle_needed:
                self._stage_next_bundle()
                self._lap_idx += 1
                self._next_bundle_needed = False
                self._hover_trim_xy[:] = 0.0
                self._hook_bias_xy[:] = 0.0
                self._hook_substage = "APPROACH_HOVER"
                self._hook_dwell_timer = 0.0
                self._settle_substage = "WAIT_SETTLE"
                self._settle_calm_timer = 0.0
                self._release_dwell_timer = 0.0
                self._antiswing.reset()
                self._poly_to_B = _PolylineTracker(
                    self._custom_waypoints_xyz,
                    self._pad_A_pos[:2],
                    self._pad_B_pos[:2],
                )
                self._lap_start_t = float(self._t_s)
                self._lap_start_wh = float(self._propulsion.energy_Wh)
                self._lap_start_soc = float(self._propulsion.soc_pct)
                self._lap_loaded_max_swing = 0.0
                self._lap_max_swing = 0.0
                self._lap_max_tension = 0.0
                self._lap_loaded_tension_sum = 0.0
                self._lap_loaded_tension_n = 0
                self._lap_q_sum = 0.0
                self._lap_q_sq_sum = 0.0
                self._lap_q_cnt = 0
                self._lap_min_clr = float("inf")

            active_phase = self._phase
            uav_pos, uav_quat, uav_vel, uav_angvel = self._get_uav_state()
            hook_top_pos, hook_top_vel = self._get_site_pos_vel(self._hook_top_id, self._uav_body_id)
            hook_tip_pos, hook_tip_vel = self._get_site_pos_vel(self._hook_tip_id, self._hook_body_id)
            bundle_attach_pos, _ = self._get_site_pos_vel(self._bundle_attach_id, self._bundle_body_id)
            bundle_pos, bundle_vel = self._get_body_pos_vel(self._bundle_body_id)

            if not (np.all(np.isfinite(uav_pos)) and np.all(np.isfinite(bundle_pos))):
                self._record_event("COLLISION", "violation", 0.0, COLLISION_CLEARANCE_M, step_events)
                self._failure_reason = "numerical_divergence"
                reward -= COLLISION_PENALTY_YUAN
                terminated = True
                break

            uav_ground_z = self._ground_z(uav_pos[0], uav_pos[1])
            bundle_ground_z = self._ground_z(bundle_pos[0], bundle_pos[1])
            hook_ground_z = self._ground_z(hook_tip_pos[0], hook_tip_pos[1])

            uav_agl = float(uav_pos[2] - uav_ground_z)
            bundle_agl = float(bundle_pos[2] - bundle_ground_z)
            hook_agl = float(hook_tip_pos[2] - hook_ground_z)

            if self._is_loaded:
                inst_clearance = bundle_agl
            elif active_phase in ("CRUISE_TO_B",):
                inst_clearance = min(uav_agl, hook_agl)
            else:
                inst_clearance = uav_agl
            self._last_clearance_m = float(inst_clearance)

            R_uav = quat_wxyz_to_rotmat(uav_quat)
            tilt_deg = float(np.degrees(np.arccos(np.clip(R_uav[2, 2], -1.0, 1.0))))
            if tilt_deg > 65.0:
                self._record_event("COLLISION", "violation", tilt_deg, 65.0, step_events)
                self._failure_reason = "attitude_flip"
                reward -= COLLISION_PENALTY_YUAN
                terminated = True
                break

            # Clearance monitoring during airborne transit phases
            if active_phase == "CLIMB_CRUISE_TO_A" or (
                active_phase == "SETTLE_RELEASE_A" and self._settle_substage == "WAIT_SETTLE"
            ):
                self._lap_min_clr = min(self._lap_min_clr, bundle_agl)
                self._global_min_clr = min(self._global_min_clr, bundle_agl)
                if bundle_agl < COLLISION_CLEARANCE_M:
                    self._record_event("COLLISION", "violation", bundle_agl, COLLISION_CLEARANCE_M, step_events)
                    self._failure_reason = "bundle_terrain_collision"
                    reward -= COLLISION_PENALTY_YUAN
                    terminated = True
                    break
                elif bundle_agl < CLEARANCE_WARN_M:
                    self._record_event("CLEARANCE_WARN", "warning", bundle_agl, CLEARANCE_WARN_M, step_events)
            elif active_phase == "CRUISE_TO_B":
                if uav_agl < COLLISION_CLEARANCE_M:
                    self._record_event("COLLISION", "violation", uav_agl, COLLISION_CLEARANCE_M, step_events)
                    self._failure_reason = "uav_terrain_crash"
                    reward -= COLLISION_PENALTY_YUAN
                    terminated = True
                    break
                elif min(uav_agl, hook_agl) < CLEARANCE_WARN_M:
                    self._record_event(
                        "CLEARANCE_WARN", "warning", min(uav_agl, hook_agl), CLEARANCE_WARN_M, step_events
                    )

            load_pos, load_vel = (bundle_pos, bundle_vel) if self._is_loaded else (hook_tip_pos, hook_tip_vel)

            damping_weight = 1.0
            if active_phase == "SETTLE_RELEASE_A":
                if self._settle_substage == "DESCEND_RELEASE":
                    damping_weight = float(np.clip((bundle_agl - 0.5) / 1.0, 0.0, 1.0))
                elif self._settle_substage == "DWELL_RELEASE":
                    damping_weight = 0.0

            extra_acc_trim = np.zeros(2, dtype=np.float64)
            is_arming_step = False

            v_cruise = self._v_cruise_active
            v_up = self._v_up_active
            v_dn = self._v_dn_active
            h_out = self._h_out_active
            h_in = self._h_in_active

            # ---------------- FSM Phase Logic ----------------
            if active_phase == "ARMING":
                is_arming_step = True
                self._data.qpos[self._uav_qpos_adr : self._uav_qpos_adr + 7] = self._uav_spawn_qpos
                self._data.qvel[self._uav_dof_adr : self._uav_dof_adr + 6] = 0.0
                self._ref_pos = self._uav_spawn_qpos[:3].copy()
                self._ref_vel[:] = 0.0
                self._ref_acc[:] = 0.0
                self._cur_target_pos = self._uav_spawn_qpos[:3].copy()
                if self._phase_t >= self._arming_target_s:
                    self._phase = "TAKEOFF_A"
                    self._phase_t = 0.0

            elif active_phase in ("TAKEOFF_A", "RECLIMB_A"):
                target_z = max(float(self._pad_A_pos[2]), self._ground_z(self._pad_A_pos[0], self._pad_A_pos[1])) + h_out
                if self.canopy_aware_clearance:
                    _d_ab = self._pad_B_pos[:2] - self._pad_A_pos[:2]
                    _n_ab = max(float(np.linalg.norm(_d_ab)), 1e-6)
                    _dir_ab = _d_ab / _n_ab
                    target_z = max(target_z, self._corridor_altitude(self._pad_A_pos[0], self._pad_A_pos[1], _dir_ab, h_out, self._pad_B_pos))
                target_pos = np.array([self._pad_A_pos[0], self._pad_A_pos[1], target_z], dtype=np.float64)
                self._cur_target_pos = target_pos
                self._ref_pos, self._ref_vel, self._ref_acc = _advance_pos_vel(
                    self._ref_pos, self._ref_vel, target_pos, 3.0, 2.0, 2.0, -v_dn, v_up, 3.0, dt
                )
                horiz_err = float(np.hypot(uav_pos[0] - target_pos[0], uav_pos[1] - target_pos[1]))
                if uav_pos[2] >= target_z - 0.6 and abs(uav_vel[2]) < 0.8 and horiz_err < 0.8:
                    self._phase = "CRUISE_TO_B"
                    self._phase_t = 0.0
                    self._poly_to_B.reset()

            elif active_phase == "CRUISE_TO_B":
                carrot_xy, dir_xy, rem_path_m, spd_scale = self._poly_to_B.query(self._ref_pos[:2], lookahead_m=11.0)
                end_B_xy = bundle_pos[:2].copy() if rem_path_m < 6.0 else self._poly_to_B.end_xy
                if rem_path_m < 6.0:
                    carrot_xy = end_B_xy
                    rem_eff = float(np.hypot(end_B_xy[0] - self._ref_pos[0], end_B_xy[1] - self._ref_pos[1]))
                else:
                    rem_eff = rem_path_m
                wp_z_floor = self._extract_waypoint_z_floor(self._ref_pos[:2])
                z_corr = self._corridor_altitude(
                    self._ref_pos[0], self._ref_pos[1], dir_xy, h_out, self._pad_B_pos, extra_guard=wp_z_floor
                )
                z_hover_B = max(
                    float(bundle_pos[2]) + float(self._config.sling_length_m) + 3.0,
                    self._ground_z(self._ref_pos[0], self._ref_pos[1]) + float(self._config.sling_length_m) + 2.5,
                )
                blend_r = 14.0 if self.canopy_aware_clearance else 24.0
                blend = float(np.clip(1.0 - (rem_eff - 4.0) / max(blend_r - 4.0, 1.0), 0.0, 1.0)) if rem_eff < blend_r else 0.0
                z_target = (1.0 - blend) * z_corr + blend * z_hover_B
                z_gap = max(0.0, z_target - float(uav_pos[2]))
                if self.canopy_aware_clearance and z_gap > 1.2:
                    climb_throttle = 1.0 / (1.0 + 0.45 * z_gap)
                    v_xy_cb = v_cruise * spd_scale * max(0.12, climb_throttle)
                else:
                    climb_throttle = 1.0 / (1.0 + 0.08 * z_gap) if uav_agl < h_out + 2.0 else 1.0
                    v_xy_cb = v_cruise * spd_scale * max(0.35, climb_throttle)
                if z_gap > 6.0 and uav_agl < 18.0:
                    v_xy_cb = min(v_xy_cb, max(0.5, 0.4 * (uav_agl - 3.0)))
                target_pos = np.array([carrot_xy[0], carrot_xy[1], z_target], dtype=np.float64)
                self._cur_target_pos = target_pos
                self._ref_pos, self._ref_vel, self._ref_acc = _advance_pos_vel(
                    self._ref_pos, self._ref_vel, target_pos, v_xy_cb, 2.6, 2.3, -v_dn, v_up, 4.0, dt, rem_path_m=rem_eff
                )
                uav_rem = float(np.hypot(uav_pos[0] - end_B_xy[0], uav_pos[1] - end_B_xy[1]))
                uav_hspd = float(np.hypot(uav_vel[0], uav_vel[1]))
                if rem_eff < 0.35 and uav_rem < 3.0 and uav_hspd < 1.5:
                    self._phase = "DESCEND_HOOK_B"
                    self._phase_t = 0.0
                    self._hook_substage = "APPROACH_HOVER"
                    self._hook_dwell_timer = 0.0
                    self._hook_bias_xy[:] = 0.0
                    self._uav_to_hook_dz = float(self._config.sling_length_m) + 0.35

            elif active_phase == "DESCEND_HOOK_B":
                hook_sw = self._antiswing.compute_swing_state(hook_top_pos, hook_top_vel, hook_tip_pos, hook_tip_vel, dt)
                raw_hook_err_xy = bundle_attach_pos[:2] - hook_tip_pos[:2]
                hook_damp_xy = np.clip(
                    np.array([10.0 * hook_sw.theta_x - 1.8 * hook_sw.dtheta_x, 10.0 * hook_sw.theta_y - 1.8 * hook_sw.dtheta_y]),
                    -2.5,
                    2.5,
                )
                self._hook_bias_xy = np.clip(
                    self._hook_bias_xy + 0.07 * np.clip(raw_hook_err_xy, -0.9, 0.9) * dt, -1.5, 1.5
                )
                extra_acc_trim = hook_damp_xy

                dwell_req = hook_first_s if self._lap_idx == 1 else hook_repeat_s
                if self._hook_substage == "APPROACH_HOVER":
                    z_app = max(
                        float(bundle_attach_pos[2]) + float(self._config.sling_length_m) + 2.0,
                        uav_ground_z + float(self._config.sling_length_m) + 1.5,
                    )
                    target_pos = np.array([bundle_attach_pos[0], bundle_attach_pos[1], z_app], dtype=np.float64)
                    self._cur_target_pos = target_pos
                    self._ref_pos, self._ref_vel, self._ref_acc = _advance_pos_vel(
                        self._ref_pos, self._ref_vel, target_pos, 2.5, 1.5, 1.5, -1.5, 2.0, 2.5, dt
                    )
                    h_err = float(np.hypot(uav_pos[0] - target_pos[0], uav_pos[1] - target_pos[1]))
                    if (h_err < 0.85 and hook_sw.swing_deg < 6.0 and float(np.linalg.norm(uav_vel)) < 0.7 and self._phase_t > 1.2) or self._phase_t > 3.5:
                        measured_dz = float(uav_pos[2] - hook_tip_pos[2])
                        self._uav_to_hook_dz = float(
                            np.clip(measured_dz, float(self._config.sling_length_m) - 0.5, float(self._config.sling_length_m) + 1.5)
                        )
                        self._hook_substage = "ALIGN_DWELL"
                else:
                    z_hook_target = max(
                        float(bundle_attach_pos[2]) + self._uav_to_hook_dz + 0.08,
                        float(bundle_pos[2]) + float(self._config.sling_length_m) + 0.20,
                    )
                    target_pos = np.array(
                        [bundle_attach_pos[0] + self._hook_bias_xy[0], bundle_attach_pos[1] + self._hook_bias_xy[1], z_hook_target],
                        dtype=np.float64,
                    )
                    self._cur_target_pos = target_pos
                    self._ref_pos, self._ref_vel, self._ref_acc = _advance_pos_vel(
                        self._ref_pos, self._ref_vel, target_pos, 1.5, 1.0, 1.2, -1.0, 1.2, 2.0, dt
                    )
                    tip_horiz = float(np.hypot(hook_tip_pos[0] - bundle_attach_pos[0], hook_tip_pos[1] - bundle_attach_pos[1]))
                    tip_dz = abs(float(hook_tip_pos[2] - bundle_attach_pos[2]))
                    uav_horiz_b = float(np.hypot(uav_pos[0] - bundle_attach_pos[0], uav_pos[1] - bundle_attach_pos[1]))
                    if (tip_horiz < 1.50 and tip_dz < 1.20 and float(np.linalg.norm(uav_vel)) < 1.2) or (
                        uav_horiz_b < 2.1 and self._phase_t > 8.0
                    ):
                        self._hook_dwell_timer += dt
                    elif tip_horiz > 2.8:
                        self._hook_dwell_timer = max(0.0, self._hook_dwell_timer - 0.25 * dt)

                    if self._hook_dwell_timer >= dwell_req:
                        if self._ground_rest_weld_id >= 0:
                            self._data.eq_active[self._ground_rest_weld_id] = 0
                        if self._hook_weld_id >= 0:
                            self._data.eq_active[self._hook_weld_id] = 1
                        self._is_loaded = True
                        self._phase = "LIFT_OFF_B"
                        self._phase_t = 0.0
                        self._hover_trim_xy[:] = 0.0
                        self._ref_pos[:2] = uav_pos[:2].copy()
                        self._ref_vel[:] = 0.0

            elif active_phase == "LIFT_OFF_B":
                ramp = min(1.0, self._phase_t / 0.8)
                self._m_eff = self._m_unloaded_kg + ramp * self._m_payload_kg
                z_lift = max(
                    bundle_ground_z + float(self._config.sling_length_m) + 6.5,
                    uav_ground_z + h_in + 1.5,
                )
                if self.canopy_aware_clearance:
                    _d_ba = self._pad_A_pos[:2] - self._ref_pos[:2]
                    _n_ba = max(float(np.linalg.norm(_d_ba)), 1e-6)
                    _dir_ba = _d_ba / _n_ba
                    z_lift = max(z_lift, self._corridor_altitude(self._ref_pos[0], self._ref_pos[1], _dir_ba, h_in, self._pad_A_pos))
                vz_cap = min(v_up, 1.0 + 1.8 * min(1.0, self._phase_t / 1.0))
                target_pos = np.array([self._ref_pos[0], self._ref_pos[1], z_lift], dtype=np.float64)
                self._cur_target_pos = target_pos
                self._ref_pos, self._ref_vel, self._ref_acc = _advance_pos_vel(
                    self._ref_pos, self._ref_vel, target_pos, 1.0, 1.0, 1.0, -1.0, vz_cap, 2.5, dt
                )
                if bundle_agl >= 5.0 and uav_agl >= h_in - 0.5 and (not self.canopy_aware_clearance or uav_pos[2] >= z_lift - 1.5):
                    self._m_eff = self._m_loaded_kg
                    self._phase = "CLIMB_CRUISE_TO_A"
                    self._phase_t = 0.0
                    rev_wps = list(reversed(self._custom_waypoints_xyz)) if self._custom_waypoints_xyz else None
                    self._poly_to_A = _PolylineTracker(rev_wps, self._ref_pos[:2], self._pad_A_pos[:2])
                    self._antiswing.reset(self._ref_pos[:2])

            elif active_phase == "CLIMB_CRUISE_TO_A":
                self._m_eff = self._m_loaded_kg
                carrot_xy, dir_xy, rem_path_m, spd_scale = self._poly_to_A.query(self._ref_pos[:2], lookahead_m=11.0)
                end_A_xy = self._poly_to_A.end_xy
                if rem_path_m < 4.0:
                    carrot_xy = end_A_xy
                    rem_eff = float(np.hypot(end_A_xy[0] - self._ref_pos[0], end_A_xy[1] - self._ref_pos[1]))
                else:
                    rem_eff = rem_path_m

                chm_u = self._effective_canopy_h(uav_pos[0], uav_pos[1]) if self.canopy_aware_clearance else 0.0
                chm_b = self._effective_canopy_h(bundle_pos[0], bundle_pos[1]) if self.canopy_aware_clearance else 0.0
                z_uav_guard = self._ground_z(uav_pos[0], uav_pos[1]) + h_in + chm_u
                bundle_clear_floor = max(6.5, float(h_in) - float(self._config.sling_length_m))
                z_bundle_guard = bundle_ground_z + float(self._config.sling_length_m) + bundle_clear_floor + chm_b
                wp_z_floor = self._extract_waypoint_z_floor(self._ref_pos[:2])
                z_target = self._corridor_altitude(
                    self._ref_pos[0],
                    self._ref_pos[1],
                    dir_xy,
                    h_in,
                    self._pad_A_pos,
                    extra_guard=max(z_uav_guard, z_bundle_guard, wp_z_floor),
                )
                z_gap = max(0.0, z_target - float(uav_pos[2]))
                if self.canopy_aware_clearance and z_gap > 1.2:
                    climb_throttle = 1.0 / (1.0 + 0.45 * z_gap)
                    v_xy_ca = v_cruise * spd_scale * max(0.12, climb_throttle)
                else:
                    climb_throttle = 1.0 / (1.0 + 0.08 * z_gap) if uav_agl < h_in + 2.0 else 1.0
                    v_xy_ca = v_cruise * spd_scale * max(0.35, climb_throttle)
                target_pos = np.array([carrot_xy[0], carrot_xy[1], z_target], dtype=np.float64)
                self._cur_target_pos = target_pos
                _az_climb = 0.65 if self.calibrate_cable_dynamics else 4.0
                self._ref_pos, self._ref_vel, self._ref_acc = _advance_pos_vel(
                    self._ref_pos, self._ref_vel, target_pos, v_xy_ca, 2.6, 2.3, -v_dn, v_up, _az_climb, dt, rem_path_m=rem_eff
                )
                uav_rem = float(np.hypot(uav_pos[0] - end_A_xy[0], uav_pos[1] - end_A_xy[1]))
                if rem_eff < 0.35 and uav_rem < 5.5:
                    self._phase = "SETTLE_RELEASE_A"
                    self._phase_t = 0.0
                    self._settle_substage = "WAIT_SETTLE"
                    self._settle_calm_timer = 0.0
                    self._release_dwell_timer = 0.0
                    self._hover_trim_xy[:] = 0.0

            elif active_phase == "SETTLE_RELEASE_A":
                uav_err_xy = self._pad_A_pos[:2] - uav_pos[:2]
                if self._settle_substage in ("WAIT_SETTLE", "DESCEND_RELEASE"):
                    self._hover_trim_xy = np.clip(self._hover_trim_xy + 0.25 * uav_err_xy * dt, -1.5, 1.5)
                    extra_acc_trim = self._hover_trim_xy.copy()

                pad_A_gz = max(float(self._pad_A_pos[2]), self._ground_z(self._pad_A_pos[0], self._pad_A_pos[1]))
                if self._settle_substage == "WAIT_SETTLE":
                    self._m_eff = self._m_loaded_kg
                    z_hold = pad_A_gz + h_in
                    target_pos = np.array([self._pad_A_pos[0], self._pad_A_pos[1], z_hold], dtype=np.float64)
                    self._cur_target_pos = target_pos
                    self._ref_pos, self._ref_vel, self._ref_acc = _advance_pos_vel(
                        self._ref_pos, self._ref_vel, target_pos, 3.0, 1.5, 1.5, -2.5, 3.5, 3.0, dt
                    )
                    horiz_err = float(np.hypot(uav_pos[0] - self._pad_A_pos[0], uav_pos[1] - self._pad_A_pos[1]))
                    pre_swing = self._antiswing.compute_swing_state(hook_top_pos, hook_top_vel, load_pos, load_vel, dt)
                    eq_deg = float(np.degrees(np.hypot(self._antiswing._theta_aero_est[0], self._antiswing._theta_aero_est[1])))
                    dtheta_norm = float(np.hypot(pre_swing.dtheta_x, pre_swing.dtheta_y))
                    if horiz_err < 1.4 and dtheta_norm < 0.14 and abs(pre_swing.swing_deg - eq_deg) < 4.8:
                        self._settle_calm_timer += dt
                    else:
                        self._settle_calm_timer = 0.0
                    if self._settle_calm_timer >= 0.55 or self._phase_t >= 7.0:
                        self._uav_to_bundle_dz = float(
                            np.clip(
                                uav_pos[2] - bundle_pos[2],
                                float(self._config.sling_length_m) - 0.3,
                                float(self._config.sling_length_m) + 1.5,
                            )
                        )
                        self._settle_substage = "DESCEND_RELEASE"
                        self._phase_t = 0.0

                elif self._settle_substage == "DESCEND_RELEASE":
                    self._m_eff = self._m_loaded_kg
                    z_touch = pad_A_gz + self._uav_to_bundle_dz + 0.12
                    target_pos = np.array([self._pad_A_pos[0], self._pad_A_pos[1], z_touch], dtype=np.float64)
                    self._cur_target_pos = target_pos
                    vz_rel = -0.8 if bundle_agl < 2.2 else -2.2
                    self._ref_pos, self._ref_vel, self._ref_acc = _advance_pos_vel(
                        self._ref_pos, self._ref_vel, target_pos, 1.8, 1.2, 1.2, vz_rel, 1.2, 2.5, dt
                    )
                    if bundle_agl < 0.38 or self._phase_t >= 11.0:
                        self._settle_substage = "DWELL_RELEASE"
                        self._phase_t = 0.0
                        self._release_dwell_timer = 0.0
                        self._m_eff_release_start = self._m_loaded_kg

                else:  # DWELL_RELEASE
                    ramp_dn = min(1.0, self._phase_t / 0.6)
                    self._m_eff = self._m_eff_release_start - ramp_dn * self._m_payload_kg
                    z_slack = pad_A_gz + self._uav_to_bundle_dz - 0.12
                    target_pos = np.array([self._pad_A_pos[0], self._pad_A_pos[1], z_slack], dtype=np.float64)
                    self._cur_target_pos = target_pos
                    self._ref_pos, self._ref_vel, self._ref_acc = _advance_pos_vel(
                        self._ref_pos, self._ref_vel, target_pos, 1.0, 0.8, 0.8, -0.5, 0.5, 1.5, dt
                    )
                    self._release_dwell_timer += dt
                    if self._release_dwell_timer >= release_s:
                        if self._hook_weld_id >= 0:
                            self._data.eq_active[self._hook_weld_id] = 0
                        self._is_loaded = False
                        self._m_eff = self._m_unloaded_kg

                        lap_time_s = float(self._t_s - self._lap_start_t)
                        lap_wh = float(self._propulsion.energy_Wh - self._lap_start_wh)
                        lap_soc_drop = float(self._lap_start_soc - self._propulsion.soc_pct)
                        lap_mean_kw = float((lap_wh * 3.6) / max(lap_time_s, 1e-6))
                        lap_clr = float(self._lap_min_clr) if math.isfinite(self._lap_min_clr) else 0.0

                        q_flown = float(self._m_payload_kg)
                        self._total_payload_kg += q_flown
                        lap_rev = self.rev_yuan_per_ton * (q_flown / 1000.0)
                        lap_cost_time = self.w_time_yuan_h * (lap_time_s / 3600.0)
                        lap_cost_elec = self.c_elec_yuan_kwh * (lap_wh / 1000.0)
                        lap_profit = float(lap_rev - lap_cost_time - lap_cost_elec)
                        self._cum_profit_yuan += lap_profit
                        reward += lap_rev

                        if self._lap_q_cnt >= 3:
                            _q_mean = self._lap_q_sum / self._lap_q_cnt
                            _q_var = max(0.0, self._lap_q_sq_sum / self._lap_q_cnt - _q_mean * _q_mean)
                            lap_loaded_q_std_kg = float(math.sqrt(_q_var))
                        else:
                            lap_loaded_q_std_kg = float(self._last_tension_q_std_2s_kg)
                        self._prev_lap_q_std_kg = lap_loaded_q_std_kg

                        completed_lap_stats = {
                            "lap": int(self._lap_idx),
                            "airframe": self.airframe,
                            "payload_kg": q_flown,
                            "lap_time_s": lap_time_s,
                            "lap_energy_wh": lap_wh,
                            "lap_soc_drop_pp": lap_soc_drop,
                            "mean_power_kw": lap_mean_kw,
                            "loaded_max_swing_deg": float(self._lap_loaded_max_swing),
                            "max_swing_deg": float(self._lap_max_swing),
                            "max_tension_N": float(self._lap_max_tension),
                            "mean_loaded_tension_N": float(self._lap_loaded_tension_sum / max(self._lap_loaded_tension_n, 1)),
                            "loaded_q_std_kg": lap_loaded_q_std_kg,
                            "min_clearance_m": lap_clr,
                            "soc_end_pct": float(self._propulsion.soc_pct),
                            "d_m": self.d_m,
                            "dh_m": self.dh_m,
                            "lap_profit_yuan": lap_profit,
                            "cum_profit_yuan": float(self._cum_profit_yuan),
                        }
                        self._laps_summary.append(completed_lap_stats)
                        self._last_lap_stats = completed_lap_stats
                        lap_completed = True
                        self._update_bellman_telemetry()

                        if self._defer_lap_decision:
                            # Caller (run_episode) will invoke policy.plan_next_lap and _apply_lap_plan
                            self._pending_lap_decision = True
                            self._phase = "LAND_A"
                            self._phase_t = 0.0
                            self._land_substage = "CLEAR_HOOK"
                            self._land_calm_timer = 0.0
                            self._hover_trim_xy[:] = 0.0
                            break
                        else:
                            # Standalone Gymnasium default lap decision (V5 Bellman p_cont >= 0.5)
                            cont = (self._cur_p_cont >= 0.5) and (self._lap_idx < self.max_laps) and (self._propulsion.soc_pct > 20.0)
                            self._apply_lap_plan({"action": "continue" if cont else "swap_battery"})

            elif active_phase == "LAND_A":
                self._m_eff = self._m_unloaded_kg
                uav_err_xy = self._pad_A_pos[:2] - uav_pos[:2]
                self._hover_trim_xy = np.clip(self._hover_trim_xy + 0.20 * uav_err_xy * dt, -1.5, 1.5)
                extra_acc_trim = self._hover_trim_xy.copy()

                pad_A_gz = max(float(self._pad_A_pos[2]), self._ground_z(self._pad_A_pos[0], self._pad_A_pos[1]))
                if self._land_substage == "CLEAR_HOOK":
                    z_clr = pad_A_gz + float(self._config.sling_length_m) + 1.0
                    target_pos = np.array([self._pad_A_pos[0], self._pad_A_pos[1], z_clr], dtype=np.float64)
                    self._cur_target_pos = target_pos
                    self._ref_pos, self._ref_vel, self._ref_acc = _advance_pos_vel(
                        self._ref_pos, self._ref_vel, target_pos, 1.8, 1.2, 1.2, -1.5, 2.0, 2.5, dt
                    )
                    if self._phase_t >= 0.8:
                        self._land_substage = "DESCEND_LAND"
                        self._phase_t = 0.0
                else:
                    target_pos = np.array([self._pad_A_pos[0], self._pad_A_pos[1], pad_A_gz + 0.45], dtype=np.float64)
                    self._cur_target_pos = target_pos
                    vz_down = -1.3 if uav_agl < 3.5 else -min(v_dn, 3.6)
                    self._ref_pos, self._ref_vel, self._ref_acc = _advance_pos_vel(
                        self._ref_pos, self._ref_vel, target_pos, 1.5, 1.0, 1.0, vz_down, 1.0, 2.8, dt
                    )
                    if uav_agl < 1.25 and abs(uav_vel[2]) < 0.35 and self._phase_t > 2.0:
                        self._land_calm_timer += dt
                    else:
                        self._land_calm_timer = 0.0
                    if self._land_calm_timer >= 0.45:
                        self._success = True
                        self._swap_performed = True
                        swap_cost = self.c_swap_yuan + self.w_time_yuan_h * (self.tau_swap_s / 3600.0)
                        self._cum_profit_yuan -= float(swap_cost)
                        reward -= float(self.c_swap_yuan)
                        self._phase = "SWAP_BATTERY"
                        terminated = True
                        break

            # ---------------- AntiSwing + Residual / Policy Control + SE(3) ----------------
            eff_damping_weight = float(np.clip(damping_weight * gain_scale, 0.0, 1.5))
            swing_state, p_cmd, v_cmd, a_cmd, extra_xy = self._antiswing.step(
                hook_top_pos,
                hook_top_vel,
                load_pos,
                load_vel,
                self._ref_pos,
                self._ref_vel,
                self._ref_acc,
                dt,
                is_loaded=self._is_loaded,
                damping_weight=min(eff_damping_weight, 1.0),
            )
            if eff_damping_weight > 1.0 and self.anti_swing and self._is_loaded:
                extra_xy = (
                    float(np.clip(extra_xy[0] * eff_damping_weight, -3.5, 3.5)),
                    float(np.clip(extra_xy[1] * eff_damping_weight, -3.5, 3.5)),
                )

            if is_arming_step:
                thrust_N, torque_Nm = 0.0, np.zeros(3, dtype=np.float64)
            else:
                # Apply either external policy step_control override or Gymnasium 4D residual
                if ext_ctrl is not None and "vel_cmd_xyz" in ext_ctrl:
                    vc = np.asarray(ext_ctrl["vel_cmd_xyz"], dtype=np.float64).reshape(3)
                    v_xy_norm = float(np.hypot(vc[0], vc[1]))
                    v_xy_lim = float(self._ap_base["v_cruise_max"])
                    if v_xy_norm > v_xy_lim and v_xy_norm > 1e-6:
                        vc[:2] *= v_xy_lim / v_xy_norm
                    vc[2] = float(np.clip(vc[2], -v_dn, v_up))
                    v_cmd = vc
                    p_cmd = uav_pos + vc * (0.25)
                    a_cmd_total = np.clip((vc - uav_vel) * 2.0, -4.0, 4.0)
                elif ext_ctrl is not None and "acc_cmd_xyz" in ext_ctrl:
                    ac = np.asarray(ext_ctrl["acc_cmd_xyz"], dtype=np.float64).reshape(3)
                    ac[:2] = np.clip(ac[:2], -4.5, 4.5)
                    ac[2] = float(np.clip(ac[2], -4.0, 4.0))
                    p_cmd = uav_pos.copy()
                    v_cmd = uav_vel.copy()
                    a_cmd_total = ac
                else:
                    if float(np.any(act[:3] != 0.0)):
                        v_cmd = v_cmd.copy()
                        v_cmd[0] += res_dv_xy[0]
                        v_cmd[1] += res_dv_xy[1]
                        v_cmd[2] = float(np.clip(v_cmd[2] + res_dv_z, -v_dn, v_up))
                        v_xy_n = float(np.hypot(v_cmd[0], v_cmd[1]))
                        v_xy_lim = float(self._ap_base["v_cruise_max"]) * 1.15
                        if v_xy_n > v_xy_lim and v_xy_n > 1e-6:
                            v_cmd[:2] *= v_xy_lim / v_xy_n
                        p_cmd = p_cmd.copy()
                        p_cmd[0] += res_dv_xy[0] * 0.15
                        p_cmd[1] += res_dv_xy[1] * 0.15
                        p_cmd[2] += res_dv_z * 0.15
                    a_cmd_total = a_cmd + np.array([extra_acc_trim[0], extra_acc_trim[1], 0.0], dtype=np.float64)

                # Asymmetric climb-only AGL shield (e.g., T100 / manual mode=1: forbid climb >= 58m, allow downhill valley crossing)
                if self.asymmetric_climb_cap_m is not None and uav_agl >= self.asymmetric_climb_cap_m:
                    if v_cmd[2] > 0.0:
                        v_cmd = v_cmd.copy()
                        v_cmd[2] = 0.0
                    if p_cmd[2] > uav_pos[2]:
                        p_cmd = p_cmd.copy()
                        p_cmd[2] = float(uav_pos[2])
                    if a_cmd_total[2] > 0.0:
                        a_cmd_total = a_cmd_total.copy()
                        a_cmd_total[2] = 0.0

                thrust_N, torque_Nm = self._se3.compute_control(
                    uav_pos,
                    uav_quat,
                    uav_vel,
                    uav_angvel,
                    p_cmd,
                    v_cmd,
                    a_cmd_total,
                    yaw_des=0.0,
                    m_eff_kg=self._m_eff,
                    extra_acc_xy=extra_xy,
                )

            if is_arming_step:
                self._data.xfrc_applied[:] = 0.0
            elif self._wind_field is not None and (self._step_counter % 5 == 0):
                self._data.xfrc_applied[:] = 0.0
                apply_aerodynamics(self._model, self._data, self._wind_field, self._terrain_query, self._t_s)
            self._step_counter += 1

            prop_res = self._propulsion.step_actuators_and_power(
                self._model,
                self._data,
                thrust_N,
                torque_Nm,
                dt,
                is_loaded=self._is_loaded,
                is_arming=is_arming_step,
            )
            self._soc_pct = float(prop_res["soc_pct"])
            self._total_energy_wh = float(prop_res["energy_Wh"])

            if not is_arming_step:
                if active_phase == "SETTLE_RELEASE_A":
                    last_int = self._model.opt.integrator
                    self._model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICIT
                    self._model.opt.timestep = dt / 4.0
                    try:
                        mujoco.mj_step(self._model, self._data, nstep=4)
                    finally:
                        self._model.opt.integrator = last_int
                        self._model.opt.timestep = dt
                else:
                    mujoco.mj_step(self._model, self._data)

            self._t_s += dt
            self._phase_t += dt

            self._last_swing_deg = float(swing_state.swing_deg)
            load_airborne = (
                self._is_loaded
                and bundle_agl > 0.65
                and active_phase in ("LIFT_OFF_B", "CLIMB_CRUISE_TO_A", "SETTLE_RELEASE_A")
            ) or (
                not self._is_loaded
                and hook_agl > 0.65
                and active_phase in ("TAKEOFF_A", "RECLIMB_A", "CRUISE_TO_B")
            )
            if load_airborne:
                self._lap_max_swing = max(self._lap_max_swing, self._last_swing_deg)
                self._global_max_swing = max(self._global_max_swing, self._last_swing_deg)
                if self._is_loaded:
                    self._lap_loaded_max_swing = max(self._lap_loaded_max_swing, self._last_swing_deg)
                    self._global_loaded_max_swing = max(self._global_loaded_max_swing, self._last_swing_deg)

            # Low-SOC forced landing check (< 10.0%)
            if self._soc_pct < LOW_SOC_THRESHOLD_PCT:
                self._record_event(
                    "LOW_SOC_FORCED_LAND",
                    "violation",
                    self._soc_pct,
                    LOW_SOC_THRESHOLD_PCT,
                    step_events,
                )
                self._failure_reason = "low_soc_forced_land"
                reward -= LOW_SOC_FORCED_LAND_PENALTY_YUAN
                terminated = True
                break

            if self._t_s >= self._max_sortie_time_s:
                self._failure_reason = "timeout"
                truncated = True
                break

        # End of 20 Hz control step: compute tension, wind sample, swing/tension warnings, dense reward
        uav_pos_end, _, _, _ = self._get_uav_state()
        reward, terminated = self._update_canopy_safety_post_step(
            uav_pos_end, step_events, reward, terminated
        )
        self._last_tension_N = self._compute_tension_N()
        self._lap_max_tension = max(self._lap_max_tension, self._last_tension_N)
        self._global_max_tension = max(self._global_max_tension, self._last_tension_N)
        self._last_wind_vec = self._wind_field.sample_wind(
            uav_pos_end, self._t_s, terrain_slope_deg=self.slope_far_deg
        )
        uav_agl_end = float(uav_pos_end[2] - self._ground_z(float(uav_pos_end[0]), float(uav_pos_end[1])))
        uav_canopy_end = self._effective_canopy_h(float(uav_pos_end[0]), float(uav_pos_end[1]))
        self._update_radar_tension_sensors(uav_pos_end, uav_agl_end, uav_canopy_end, is_init=False)

        # Loaded cargo swing & cable tension limit checks at 20 Hz
        if (
            self._is_loaded
            and self._last_clearance_m > 0.65
            and self._phase in ("LIFT_OFF_B", "CLIMB_CRUISE_TO_A", "SETTLE_RELEASE_A")
        ):
            if self._last_swing_deg > self.swing_violation_deg:
                self._record_event(
                    "SWING_CRITICAL_VIOLATION",
                    "violation",
                    self._last_swing_deg,
                    self.swing_violation_deg,
                    step_events,
                )
                if not self._failure_reason:
                    self._failure_reason = "swing_critical_violation"
            elif self._last_swing_deg > SWING_LIMIT_DEG:
                self._record_event("SWING_OVER_LIMIT", "warning", self._last_swing_deg, SWING_LIMIT_DEG, step_events)

        if self._is_loaded and self._phase == "CLIMB_CRUISE_TO_A" and self._last_clearance_m > 1.0:
            self._lap_loaded_tension_sum += self._last_tension_N
            self._lap_loaded_tension_n += 1
        tension_limit = TENSION_LIMIT_MULT * self._m_payload_kg * G_ACCEL
        if (
            self._is_loaded
            and self._phase == "CLIMB_CRUISE_TO_A"
            and self._last_clearance_m > 1.0
            and self._last_tension_N > tension_limit
        ):
            self._record_event("TENSION_OVER_LIMIT", "warning", self._last_tension_N, tension_limit, step_events)

        step_dt = max(0.0, self._t_s - t_start)
        step_e_wh = max(0.0, float(self._propulsion.energy_Wh) - e_wh_start)
        reward -= self.c_elec_yuan_kwh * (step_e_wh / 1000.0)
        reward -= self.w_time_yuan_h * (step_dt / 3600.0)
        if self._is_loaded and self._last_swing_deg > 10.0:
            reward -= 0.002 * (self._last_swing_deg - 10.0) * step_dt
        for ev in step_events:
            if ev["type"] == "CLEARANCE_WARN":
                reward -= 0.2
            elif ev["type"] in ("SWING_OVER_LIMIT", "TENSION_OVER_LIMIT"):
                reward -= 0.1

        # Configurable altitude-ceiling hard shield & >60 m radar-unlock wind-coupled soft penalty
        if self._phase in ("TAKEOFF_A", "RECLIMB_A", "CRUISE_TO_B", "LIFT_OFF_B", "CLIMB_CRUISE_TO_A"):
            if self.alt_hard_cap_m is not None and self._last_uav_agl_m > self.alt_hard_cap_m:
                self._record_event(
                    "ALT_CEILING_VIOLATION",
                    "violation",
                    self._last_uav_agl_m,
                    self.alt_hard_cap_m,
                    step_events,
                )
                if self._failure_reason in ("", None):
                    self._failure_reason = "alt_ceiling_violation"
                reward -= 0.5 * COLLISION_PENALTY_YUAN * step_dt
                if self.terminate_on_alt_violation:
                    terminated = True
            if self.rel_h_hard_cap_m is not None and self._last_uav_rel_h_m > self.rel_h_hard_cap_m:
                self._record_event(
                    "REL_HEIGHT_VIOLATION",
                    "violation",
                    self._last_uav_rel_h_m,
                    self.rel_h_hard_cap_m,
                    step_events,
                )
                if self._failure_reason in ("", None):
                    self._failure_reason = "rel_height_violation"
                reward -= 0.5 * COLLISION_PENALTY_YUAN * step_dt
                if self.terminate_on_alt_violation:
                    terminated = True
            if (
                self.radar_soft_start_m is not None
                and self.radar_soft_penalty_yuan_per_m_s > 0.0
                and self._last_uav_agl_m > self.radar_soft_start_m
            ):
                _w_xy = float(np.hypot(self._last_wind_vec[0], self._last_wind_vec[1]))
                _soft_pen = (
                    self.radar_soft_penalty_yuan_per_m_s
                    * (self._last_uav_agl_m - self.radar_soft_start_m)
                    * (1.0 + 0.15 * _w_xy)
                    * step_dt
                )
                reward -= float(_soft_pen)
                self._alt_soft_penalty_cum_yuan += float(_soft_pen)

        if self.enable_rc_link_model:
            self._last_rc_info = self._rc_tracker.step(
                self._terrain_query, self._rc_pos_xyz, uav_pos_end, max(step_dt, 1e-3),
                relay_pos=self._rc_active_relay_xyz, pad_b_rc_pos=self._rc_pad_b_xyz,
            )
            if self._is_loaded and bool(self._last_rc_info.get("rc_link_lost", False)):
                self._global_outage_max_swing = max(self._global_outage_max_swing, float(self._last_swing_deg))
        if self.enable_signal_occlusion:
            sky_occ = self._signal_model.compute_sky_occlusion_frac(
                self._terrain_query, float(uav_pos_end[0]), float(uav_pos_end[1]), float(uav_pos_end[2])
            )
            self._last_signal_info = self._signal_model.step(
                dt=max(step_dt, 1e-3), sky_occlusion_frac=sky_occ, rng=self.np_random
            )
            if self._is_loaded and int(self._last_signal_info.get("rtk_state", RTK_FIX)) < RTK_FIX:
                self._global_outage_max_swing = max(self._global_outage_max_swing, float(self._last_swing_deg))
        elif self.include_signal_obs:
            sky_occ = self._signal_model.compute_sky_occlusion_frac(
                self._terrain_query, float(uav_pos_end[0]), float(uav_pos_end[1]), float(uav_pos_end[2])
            )
            self._last_signal_info = {
                "rtk_state": RTK_FIX,
                "sat_cnt": 24,
                "sky_occlusion_frac": float(sky_occ),
                "pos_drift_m": 0.0,
                "pos_uncertainty_m": 0.03,
                "telemetry_holdout": False,
            }

        self._last_step_events = step_events
        obs = self._get_mujoco_obs()
        info = {
            "backend": "mujoco",
            "airframe": self.airframe,
            "scene_id": self.scene_id,
            "t_s": float(self._t_s),
            "lap": int(self._lap_idx),
            "phase": str(self._phase),
            "soc_pct": float(self._soc_pct),
            "power_kw": float(self._propulsion.power_kW),
            "energy_wh": float(self._propulsion.energy_Wh),
            "swing_deg": float(self._last_swing_deg),
            "cable_tension_N": float(self._last_tension_N),
            "clearance_m": float(self._last_clearance_m),
            "canopy_height_m": float(self._last_canopy_h_m),
            "canopy_clearance_m": float(self._last_canopy_clearance_m),
            "cum_profit_yuan": float(self._cum_profit_yuan),
            "lap_completed": bool(lap_completed),
            "lap_stats": completed_lap_stats,
            "events": step_events,
            "safety_passed": bool(self._safety_passed),
            "success": bool(self._success),
            "failure_reason": self._failure_reason,
            **self._signal_info_fields(),
            **self._attitude_info_fields(),
            **self._radar_tension_info_fields(),
        }
        return obs, float(reward), bool(terminated), bool(truncated), info

    # ------------------------------------------------------------------
    # Frame dict & Episode summary builders
    # ------------------------------------------------------------------
    def _build_frame_dict(self) -> Dict[str, Any]:
        min_clr = (
            float(self._global_min_clr)
            if math.isfinite(self._global_min_clr)
            else float(self._last_clearance_m)
        )
        if self.backend == "mujoco":
            assert self._propulsion is not None
            uav_pos, _, uav_vel, _ = self._get_uav_state()
            hook_pos, _ = self._get_site_pos_vel(self._hook_tip_id, self._hook_body_id)
            bundle_pos, _ = self._get_body_pos_vel(self._bundle_body_id)
            return {
                "t_s": float(self._t_s),
                "lap": int(self._lap_idx),
                "phase": str(self._phase),
                "uav_pos": [float(v) for v in uav_pos],
                "uav_vel": [float(v) for v in uav_vel],
                **self._attitude_info_fields(),
                **self._radar_tension_info_fields(),
                "hook_pos": [float(v) for v in hook_pos],
                "bundle_pos": [float(v) for v in bundle_pos],
                "is_loaded": bool(self._is_loaded),
                "swing_deg": float(self._last_swing_deg),
                "cable_tension_N": float(self._last_tension_N),
                "min_clearance_m": min_clr,
            "min_canopy_clearance_m": float(self._global_min_canopy_clr) if math.isfinite(self._global_min_canopy_clr) else float(min_clr),
            "canopy_aware_clearance": bool(self.canopy_aware_clearance),
            "enable_signal_occlusion": bool(self.enable_signal_occlusion),
            "dwell_calibration": str(self.dwell_calibration),
            "outage_max_swing_deg": float(self._global_outage_max_swing),
            "signal_summary": self._signal_model.get_episode_summary() if self.enable_signal_occlusion else {},
            "enable_rc_link_model": bool(self.enable_rc_link_model),
            "rc_summary": self._rc_tracker.get_summary() if self.enable_rc_link_model else {},
            "has_real_chm": bool(getattr(self._terrain_query, "has_canopy_height", False)) if self._terrain_query is not None else False,
                "clearance_m": float(self._last_clearance_m),
            "canopy_height_m": float(self._last_canopy_h_m),
            "canopy_clearance_m": float(self._last_canopy_clearance_m),
                "power_kw": float(self._propulsion.power_kW),
                "energy_wh": float(self._propulsion.energy_Wh),
                "soc_pct": float(self._soc_pct),
                "v_cont": float(self._cur_v_cont),
                "v_swap": float(self._cur_v_swap),
                "p_cont": float(self._cur_p_cont),
                "cum_profit_yuan": float(self._cum_profit_yuan),
                "events": list(self._last_step_events),
                "wind_ms": float(self.wind_ms),
            }

        pad_a = [float(v) for v in self.scene_meta.get("pad_A", [0.0, 0.0, 0.0])]
        return {
            "t_s": float(self._t_s),
            "lap": int(self._lap_idx),
            "phase": str(self._phase),
            "uav_pos": pad_a,
            "uav_vel": [0.0, 0.0, 0.0],
            **self._attitude_info_fields(),
            "hook_pos": [pad_a[0], pad_a[1], pad_a[2] - 8.0],
            "bundle_pos": pad_a,
            "is_loaded": False,
            "swing_deg": 0.0,
            "cable_tension_N": 0.0,
            "min_clearance_m": min_clr,
            "min_canopy_clearance_m": float(self._global_min_canopy_clr) if math.isfinite(self._global_min_canopy_clr) else float(min_clr),
            "canopy_aware_clearance": bool(self.canopy_aware_clearance),
            "enable_signal_occlusion": bool(self.enable_signal_occlusion),
            "dwell_calibration": str(self.dwell_calibration),
            "outage_max_swing_deg": float(self._global_outage_max_swing),
            "signal_summary": self._signal_model.get_episode_summary() if self.enable_signal_occlusion else {},
            "enable_rc_link_model": bool(self.enable_rc_link_model),
            "rc_summary": self._rc_tracker.get_summary() if self.enable_rc_link_model else {},
            "has_real_chm": bool(getattr(self._terrain_query, "has_canopy_height", False)) if self._terrain_query is not None else False,
            "clearance_m": min_clr,
            "power_kw": float(self._spec["p_hover_kw"]),
            "energy_wh": float(self._total_energy_wh),
            "soc_pct": float(self._soc_pct),
            "v_cont": float(self._cur_v_cont),
            "v_swap": float(self._cur_v_swap),
            "p_cont": float(self._cur_p_cont),
            "cum_profit_yuan": float(self._cum_profit_yuan),
            "events": list(self._last_step_events),
            "wind_ms": float(self.wind_ms),
        }

    def _build_lap_obs(self) -> Dict[str, Any]:
        return {
            "lap_idx": int(self._lap_idx),
            "max_laps": int(self.max_laps),
            "soc_pct": float(self._soc_pct),
            "start_soc_pct": float(self.start_soc_pct),
            "airframe": self.airframe,
            "scene_id": self.scene_id,
            "d_m": float(self.d_m),
            "dh_m": float(self.dh_m),
            "slope_far_deg": float(self.slope_far_deg),
            "elev_base_m": float(self.elev_base_m),
            "wind_ms": float(self.wind_ms),
            "payload_kg": float(self._payload_kg),
            "cap_kg": float(self.cap_kg),
            "nominal_kwh": float(self.nominal_kwh),
            "cum_profit_yuan": float(self._cum_profit_yuan),
            "total_flight_s": float(self._t_s),
            "total_energy_Wh": float(self._total_energy_wh),
            "prev_lap_q_std_kg": float(self._prev_lap_q_std_kg),
            "radar_obs_m": float(self._last_radar_obs_m),
            "radar_locked": bool(self._last_radar_locked),
            "last_lap_stats": dict(self._last_lap_stats) if self._last_lap_stats is not None else None,
        }

    def _build_episode_summary(self, telemetry: List[Dict[str, Any]]) -> Dict[str, Any]:
        n_laps = int(len(self._laps_summary))
        total_payload_kg = float(self._total_payload_kg)
        total_flight_s = float(self._t_s)
        total_energy_wh = float(self._total_energy_wh)
        total_tons = total_payload_kg / 1000.0
        swap_s = float(self.tau_swap_s if self._swap_performed else 0.0)
        total_cycle_s = total_flight_s + swap_s

        ton_per_hour = float(total_tons / (total_cycle_s / 3600.0)) if total_cycle_s > 1e-6 else 0.0
        total_cost_yuan = (
            (self.c_swap_yuan if self._swap_performed else 0.0)
            + self.w_time_yuan_h * (total_cycle_s / 3600.0)
            + self.c_elec_yuan_kwh * (total_energy_wh / 1000.0)
        )
        yuan_per_ton = float(total_cost_yuan / total_tons) if total_tons > 1e-6 else 0.0
        min_clr = (
            float(self._global_min_clr)
            if math.isfinite(self._global_min_clr)
            else float(self._last_clearance_m)
        )

        return {
            "backend": self.backend,
            "airframe": self.airframe,
            "scene_id": self.scene_id,
            "success": bool(self._success),
            "safety_passed": bool(self._safety_passed),
            "safety_violations": sorted({str(e["type"]) for e in self._episode_events if e.get("severity") == "violation"}),
            "failure_reason": self._failure_reason,
            "n_laps_completed": n_laps,
            "total_payload_kg": total_payload_kg,
            "total_flight_s": total_flight_s,
            "total_energy_Wh": total_energy_wh,
            "start_soc_pct": float(self.start_soc_pct),
            "end_soc_pct": float(self._soc_pct),
            "ton_per_hour": ton_per_hour,
            "yuan_per_ton": yuan_per_ton,
            "cum_profit_yuan": float(self._cum_profit_yuan),
            "max_swing_deg": float(self._global_loaded_max_swing),
            "loaded_max_swing_deg": float(self._global_loaded_max_swing),
            "all_phase_max_swing_deg": float(self._global_max_swing),
            "max_tilt_deg": float(getattr(self, "_global_max_tilt_deg", 0.0)),
            "max_abs_roll_deg": float(getattr(self, "_global_max_abs_roll_deg", 0.0)),
            "max_abs_pitch_deg": float(getattr(self, "_global_max_abs_pitch_deg", 0.0)),
            "max_uav_agl_m": float(self._global_max_uav_agl_m),
            "max_uav_rel_h_m": float(self._global_max_uav_rel_h_m),
            "frac_radar_unlocked": float(self._radar_steps_unlocked / max(self._radar_steps_total, 1)),
            "prev_lap_q_std_kg": float(self._prev_lap_q_std_kg),
            "alt_limit_regime": str(self.alt_limit_regime),
            "alt_soft_penalty_cum_yuan": float(self._alt_soft_penalty_cum_yuan),
            "min_clearance_m": min_clr,
            "min_canopy_clearance_m": float(self._global_min_canopy_clr) if math.isfinite(self._global_min_canopy_clr) else float(min_clr),
            "canopy_aware_clearance": bool(self.canopy_aware_clearance),
            "enable_signal_occlusion": bool(self.enable_signal_occlusion),
            "dwell_calibration": str(self.dwell_calibration),
            "outage_max_swing_deg": float(self._global_outage_max_swing),
            "signal_summary": self._signal_model.get_episode_summary() if self.enable_signal_occlusion else {},
            "enable_rc_link_model": bool(self.enable_rc_link_model),
            "rc_summary": self._rc_tracker.get_summary() if self.enable_rc_link_model else {},
            "has_real_chm": bool(getattr(self._terrain_query, "has_canopy_height", False)) if self._terrain_query is not None else False,
            "n_warnings": int(self._n_warnings),
            "n_violations": int(self._n_violations),
            "events": list(self._episode_events),
            "laps": list(self._laps_summary),
            "telemetry": telemetry,
        }

    # ------------------------------------------------------------------
    # Unified high-level policy rollout: run_episode()
    # ------------------------------------------------------------------
    def run_episode(
        self,
        policy: BasePilotPolicy,
        frame_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        stop_event: Optional[Any] = None,
        seed: Optional[int] = None,
        telemetry_hz: float = 2.0,
        frame_cb_hz: float = 15.0,
    ) -> Dict[str, Any]:
        """Run a full multi-lap sortie under policy on either reduced or MuJoCo backend."""
        site_info = self.get_site_info()
        policy.reset(site_info)
        pad_sel = policy.select_start_pad(site_info)
        if not bool(pad_sel.get("use_uav", True)):
            self.reset(seed=seed)
            self._success = True
            self._safety_passed = True
            return self._build_episode_summary(telemetry=[])

        if self.backend == "reduced":
            return self._run_episode_reduced(policy, frame_cb=frame_cb, stop_event=stop_event, seed=seed)
        return self._run_episode_mujoco(
            policy,
            frame_cb=frame_cb,
            stop_event=stop_event,
            seed=seed,
            telemetry_hz=telemetry_hz,
            frame_cb_hz=frame_cb_hz,
        )

    def _run_episode_reduced(
        self,
        policy: BasePilotPolicy,
        frame_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        stop_event: Optional[Any] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        self.reset(seed=seed)
        telemetry: List[Dict[str, Any]] = []

        cur_payload_kg = float(self._payload_kg)
        cur_speed_mult = 1.0

        while True:
            if stop_event is not None and stop_event.is_set():
                self._failure_reason = "stopped_by_user"
                break

            act = np.array(
                [
                    1.0,
                    kg_to_payload_ratio(cur_payload_kg, self.cap_kg),
                    mult_to_speed_ratio(cur_speed_mult),
                ],
                dtype=np.float32,
            )
            _, _, terminated, truncated, _ = self.step(act)
            self._update_bellman_telemetry()
            frame = self._build_frame_dict()
            telemetry.append(frame)
            if frame_cb is not None:
                frame_cb(frame)

            if terminated or truncated:
                break

            lap_obs = self._build_lap_obs()
            plan = policy.plan_next_lap(lap_obs)
            if "v_cont" in plan:
                self._cur_v_cont = float(plan["v_cont"])
            if "v_swap" in plan:
                self._cur_v_swap = float(plan["v_swap"])
            if "p_cont" in plan:
                self._cur_p_cont = float(plan["p_cont"])

            act_str = str(plan.get("action", "swap_battery")).lower()
            if self._last_lap_stats is not None:
                self._last_lap_stats["action_after_lap"] = act_str
                self._last_lap_stats["v_cont"] = float(self._cur_v_cont)
                self._last_lap_stats["v_swap"] = float(self._cur_v_swap)
                self._last_lap_stats["p_cont"] = float(self._cur_p_cont)

            if act_str != "continue" or self._lap_idx >= self.max_laps:
                # Execute swap_battery / stop_job step
                swap_act = np.array([-1.0, 0.5, 0.5], dtype=np.float32)
                self.step(swap_act)
                self._phase = "SWAP_BATTERY"
                swap_frame = self._build_frame_dict()
                telemetry.append(swap_frame)
                if frame_cb is not None:
                    frame_cb(swap_frame)
                break

            if plan.get("payload_kg") is not None:
                cur_payload_kg = float(np.clip(plan["payload_kg"], 15.0, self.cap_kg))
            if plan.get("v_cruise_ms") is not None:
                v_nom = float(self._phi.get("v_cruise", self._spec["v_cruise"]))
                cur_speed_mult = float(np.clip(float(plan["v_cruise_ms"]) / max(v_nom, 1.0), 0.70, 1.30))

        return self._build_episode_summary(telemetry=telemetry)

    def _run_episode_mujoco(
        self,
        policy: BasePilotPolicy,
        frame_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        stop_event: Optional[Any] = None,
        seed: Optional[int] = None,
        telemetry_hz: float = 2.0,
        frame_cb_hz: float = 15.0,
    ) -> Dict[str, Any]:
        self._defer_lap_decision = True
        try:
            obs, _ = self.reset(seed=seed)
            telemetry: List[Dict[str, Any]] = []
            zero_act = np.zeros(4, dtype=np.float32)

            tel_period = 1.0 / max(float(telemetry_hz), 0.25)
            cb_period = 1.0 / max(float(frame_cb_hz), 1.0)
            next_tel_t = 0.0
            next_cb_t = 0.0

            while True:
                if stop_event is not None and stop_event.is_set():
                    self._failure_reason = "stopped_by_user"
                    break

                att_rt = self.get_uav_attitude()
                rt_obs = {
                    "obs": obs,
                    "t_s": float(self._t_s),
                    "lap": int(self._lap_idx),
                    "phase": str(self._phase),
                    "uav_pos": obs[0:3].copy(),
                    "uav_vel": obs[3:6].copy(),
                    "rel_target_xyz": obs[6:9].copy(),
                    "bundle_rel_xyz": obs[9:12].copy(),
                    "swing_deg": float(obs[12]),
                    "tension_N": float(obs[13]),
                    "clearance_m": float(obs[14]),
                    "soc_pct": float(obs[15]),
                    "power_kw": float(obs[16]),
                    "is_loaded": bool(obs[17] >= 0.5),
                    "wind_vec_xyz": obs[19:22].copy(),
                    "uav_roll_rad": float(att_rt["uav_roll_rad"]),
                    "uav_pitch_rad": float(att_rt["uav_pitch_rad"]),
                    "uav_yaw_rad": float(att_rt["uav_yaw_rad"]),
                    "uav_angvel_rad_s": np.asarray(att_rt["uav_angvel_rad_s"], dtype=np.float32),
                    "radar_obs_m": float(self._last_radar_obs_m),
                    "radar_locked": bool(self._last_radar_locked),
                    "radar_source_mode": str(self._last_radar_source_mode),
                    "tension_q_std_2s_kg": float(self._last_tension_q_std_2s_kg),
                    "prev_lap_q_std_kg": float(self._prev_lap_q_std_kg),
                }
                ctrl_override = policy.step_control(rt_obs)
                self._external_ctrl = ctrl_override

                obs, _, terminated, truncated, info = self.step(zero_act)

                if info.get("lap_completed") and self._pending_lap_decision and not (terminated or truncated):
                    lap_obs = self._build_lap_obs()
                    plan = policy.plan_next_lap(lap_obs)
                    self._apply_lap_plan(plan)

                need_tel = (self._t_s + 1e-9 >= next_tel_t) or terminated or truncated or bool(info.get("lap_completed"))
                need_cb = frame_cb is not None and (
                    (self._t_s + 1e-9 >= next_cb_t) or terminated or truncated or bool(info.get("lap_completed"))
                )
                if need_tel or need_cb:
                    frame = self._build_frame_dict()
                    if need_tel:
                        telemetry.append(frame)
                        while next_tel_t <= self._t_s + 1e-9:
                            next_tel_t += tel_period
                    if need_cb and frame_cb is not None:
                        frame_cb(frame)
                        while next_cb_t <= self._t_s + 1e-9:
                            next_cb_t += cb_period

                if terminated or truncated:
                    break

            return self._build_episode_summary(telemetry=telemetry)
        finally:
            self._defer_lap_decision = False
            self._external_ctrl = None

    # ------------------------------------------------------------------
    # Optional RGB rendering & cleanup
    # ------------------------------------------------------------------
    def render(self) -> Optional[np.ndarray]:
        if self.render_mode != "rgb_array" or self.backend != "mujoco":
            return None
        if self._model is None or self._data is None:
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self._model, height=480, width=640)
        self._renderer.update_scene(self._data)
        return self._renderer.render()

    def render_dual_fpv(self, width: int = 640, height: int = 360) -> Dict[str, np.ndarray]:
        """Render live dual-camera RGB views (forward_fpv + nadir_belly) matching DJI RC Plus perspectives."""
        if self.backend != "mujoco":
            raise RuntimeError("render_dual_fpv requires backend='mujoco'")
        self._ensure_mujoco_model()
        if self._model is None or self._data is None:
            raise RuntimeError("MuJoCo model not initialized")
        uav = np.asarray(self._data.xpos[self._uav_body_id], dtype=np.float64)
        pa = np.asarray(self.scene_meta["pad_A"], dtype=np.float64)
        pb = np.asarray(self.scene_meta["pad_B"], dtype=np.float64)
        if self._phase in ("TAKEOFF_A", "CRUISE_TO_B", "DESCEND_HOOK_B", "RECLIMB_A"):
            dx, dy = float(pb[0] - pa[0]), float(pb[1] - pa[1])
        else:
            dx, dy = float(pa[0] - pb[0]), float(pa[1] - pb[1])
        yaw_deg = float(np.degrees(np.arctan2(dy, dx)))
        yaw_rad = float(np.radians(yaw_deg))
        if getattr(self, "_dual_renderer", None) is None or self._dual_renderer.width != width or self._dual_renderer.height != height:
            if getattr(self, "_dual_renderer", None) is not None:
                self._dual_renderer.close()
            self._dual_renderer = mujoco.Renderer(self._model, height=height, width=width)
        ren = self._dual_renderer
        # Forward FPV gimbal (~pitch -25 deg)
        cam_fwd = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(self._model, cam_fwd)
        cam_fwd.lookat[:] = uav + np.array([12.0 * np.cos(yaw_rad), 12.0 * np.sin(yaw_rad), -5.6])
        cam_fwd.distance = 13.0
        cam_fwd.elevation = -25.0
        cam_fwd.azimuth = yaw_deg
        ren.update_scene(self._data, camera=cam_fwd)
        rgb_fwd = ren.render().copy()
        # Nadir belly camera (straight down)
        cam_nad = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(self._model, cam_nad)
        cam_nad.lookat[:] = uav + np.array([0.28 * np.cos(yaw_rad), 0.28 * np.sin(yaw_rad), -10.35])
        cam_nad.distance = 10.0
        cam_nad.elevation = -89.5
        cam_nad.azimuth = yaw_deg
        ren.update_scene(self._data, camera=cam_nad)
        rgb_nad = ren.render().copy()
        return {"forward_fpv": rgb_fwd, "nadir_belly": rgb_nad}

    def close(self) -> None:
        if getattr(self, "_dual_renderer", None) is not None:
            try:
                self._dual_renderer.close()
            except Exception:
                pass
            self._dual_renderer = None
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
        super().close()
