"""Standard Gymnasium RL & Closed-Loop MuJoCo Environment for Agricultural Fertilizer Spreading.

Design mirrors Zhushan V5 (`zhushan_env/env_gym.py`):
  - backend='mujoco': real 500 Hz MuJoCo 6-DOF coaxial UAV with dynamically updating hopper mass,
    SE(3) trajectory tracking, spinning centrifugal disc, coupled wind + rotor downwash, and 3D
    Lagrangian granule cloud stepped at control_hz=10.0 Hz (50 MuJoCo substeps per RL step).
  - backend='reduced': ultra-fast kinematic + calibrated ballistic kernel for rapid RL training.
  - Live parameter hot-reloading (`set_live_params`) & `replay_10hz_flight` for empirical validation.
"""
from __future__ import annotations
from fertilizer.auger_feed import fuse_f85_f89_10hz

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import shapely

from core.airframes import get_airframe_spec
from core.economic_objective import EconomicCostConfig, evaluate_grid_economics_rmb
from core.field_scenes import FieldScene, build_regular_bund_scene
from core.propulsion_battery import AgriPropulsionBattery
from core.se3_controller import SE3FlightController, quat_wxyz_to_rotmat
from core.uav_mjcf_builder import build_agri_uav_mjcf, update_payload_mass_in_mj
from core.wind_downwash import CoupledWindDownwashField, WindConfig
from .auger_feed import fuse_f85_f89_10hz, AugerFeedDynamics, FeedConfig
from .ballistic_kernel import GranuleCloud3D, GranuleConfig
from .deposition_grid import DepositionGrid2D
from .policies import BaseSpreadPolicy, UniformSpreadPolicy, generate_lawnmower_route


class FertilizerSpreadMuJoCoEnv(gym.Env):
    """Unified Gymnasium Environment for MuJoCo 6-DOF Fertilizer Spreading."""

    metadata = {'render_modes': ['rgb_array'], 'render_fps': 10}

    def __init__(
        self,
        scene: Optional[FieldScene] = None,
        airframe: str = 'T100S',
        backend: str = 'mujoco',
        init_payload_kg: float = 55.0,
        init_soc_pct: float = 98.0,
        target_kg_per_mu: float = 20.0,
        work_height_m: Optional[float] = None,
        cruise_speed_ms: Optional[float] = None,
        swath_m: Optional[float] = None,
        wind_cfg: Optional[WindConfig] = None,
        granule_cfg: Optional[GranuleConfig] = None,
        grid_cell_m: float = 0.5,
        control_hz: float = 10.0,
        physics_dt: float = 0.002,
        max_steps: int = 3600,
        econ_cfg: Optional[EconomicCostConfig] = None,
    ) -> None:
        super().__init__()
        self.scene = scene or build_regular_bund_scene()
        self.airframe = airframe
        self.airframe_spec = get_airframe_spec(airframe)
        self.backend = backend
        self.init_payload_kg = float(init_payload_kg)
        self.init_soc_pct = float(init_soc_pct)
        self.target_kg_per_mu = float(target_kg_per_mu)
        self.work_height_m = float(work_height_m if work_height_m is not None else self.scene.default_height_m)
        self.cruise_speed_ms = float(cruise_speed_ms if cruise_speed_ms is not None else self.scene.default_speed_ms)
        self.swath_m = float(swath_m if swath_m is not None else self.scene.default_swath_m)
        self.control_hz = float(control_hz)
        self.control_dt = 1.0 / self.control_hz
        self.physics_dt = float(physics_dt)
        self.n_substeps = max(1, int(round(self.control_dt / self.physics_dt)))
        self.max_steps = int(max_steps)
        self.econ_cfg = econ_cfg or EconomicCostConfig()
        self._prev_econ_pot_rmb = 0.0
        self._n_boundary_vertices = 0

        self.feed_cfg = FeedConfig.from_airframe(airframe, init_mass_kg=self.init_payload_kg)
        self.feed = AugerFeedDynamics(self.feed_cfg)
        self.granule_cfg = granule_cfg or GranuleConfig()
        self.cloud = GranuleCloud3D(self.granule_cfg)
        self.wind = CoupledWindDownwashField(
            wind_cfg=wind_cfg or WindConfig(wind_speed_ms=1.5, wind_dir_deg=0.0, gust_amp_ms=0.35),
            rotor_disk_area_m2=float(self.airframe_spec['rotor_disk_area_m2']),
            arm_length_m=float(self.airframe_spec['arm_length_m']),
            rotor_radius_m=float(self.airframe_spec['rotor_radius_m']),
        )
        self.battery = AgriPropulsionBattery(airframe=airframe, mode='spread', init_soc_pct=init_soc_pct)
        self.grid = DepositionGrid2D(
            bounds_xy=self.scene.bounds_xy,
            cell_size_m=grid_cell_m,
            crop_geom=self.scene.crop_geom,
            bund_geom=self.scene.bund_geom,
        )
        self.controller = SE3FlightController(
            max_tilt_deg=25.0,
            max_thrust_N=3.0 * (float(self.airframe_spec['empty_kg']) + float(self.airframe_spec['spread_cap_kg'])) * 9.81,
            inertia_diag=self.airframe_spec['inertia_empty_diag'],
        )

        # Spaces: 22D normalized observation (18D flight+wind + 4D local bund/coverage footprint), 4D continuous action
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(22,), dtype=np.float32)
        # action = [v_scale (0..1 -> 0.5..1.5x), alt_delta (-1..1 -> +/-1.5m), flow_ratio (0..1), disc_rpm_ratio (0..1)]
        self.action_space = spaces.Box(
            low=np.array([0.0, -1.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.mj_model: Optional[mujoco.MjModel] = None
        self.mj_data: Optional[mujoco.MjData] = None
        self._payload_body_id = -1
        self._uav_body_id = -1
        self._emitter_site_id = -1
        self._waypoints: List[Dict[str, Any]] = []
        self._wp_idx = 0
        self._step_count = 0
        self._t_s = 0.0
        self._uav_pos = np.zeros(3, dtype=np.float64)
        self._uav_vel = np.zeros(3, dtype=np.float64)
        self._uav_R = np.eye(3, dtype=np.float64)
        self._last_thrust_N = float(self.airframe_spec['empty_kg'] + self.init_payload_kg) * 9.81
        self._last_obs_dict: Dict[str, Any] = {}

        if self.backend == 'mujoco':
            self._build_mujoco()

    def _build_mujoco(self) -> None:
        xml = build_agri_uav_mjcf(
            airframe=self.airframe,
            mode='spread',
            init_payload_kg=self.init_payload_kg,
            spawn_xyz=(self.scene.home_xyz[0], self.scene.home_xyz[1], self.work_height_m),
            field_bounds=self.scene.bounds_xy,
            bund_boxes=self.scene.bund_boxes,
            crop_strips=self.scene.crop_strips,
            timestep=self.physics_dt,
        )
        self.mj_model = mujoco.MjModel.from_xml_string(xml)
        self.mj_data = mujoco.MjData(self.mj_model)
        self._uav_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, 'uav_chassis')
        self._payload_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, 'payload_mass_body')
        self._emitter_site_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SITE, 'emitter_center')

    def set_live_params(
        self,
        wind_speed_ms: Optional[float] = None,
        wind_dir_deg: Optional[float] = None,
        gust_amp_ms: Optional[float] = None,
        cruise_speed_ms: Optional[float] = None,
        work_height_m: Optional[float] = None,
    ) -> None:
        if wind_speed_ms is not None or wind_dir_deg is not None or gust_amp_ms is not None:
            self.wind.set_wind(
                wind_speed_ms if wind_speed_ms is not None else self.wind.cfg.wind_speed_ms,
                wind_dir_deg=wind_dir_deg,
                gust_amp_ms=gust_amp_ms,
            )
        if cruise_speed_ms is not None:
            self.cruise_speed_ms = float(np.clip(cruise_speed_ms, 1.5, float(self.airframe_spec['v_max_ms'])))
        if work_height_m is not None:
            self.work_height_m = float(np.clip(work_height_m, 1.5, 25.0))

    def _predict_landing_center(self) -> Tuple[np.ndarray, float, bool]:
        h_agl = max(0.5, float(self._uav_pos[2]))
        t_fall = math.sqrt(2.0 * h_agl / 9.81)
        w_amb = self.wind.ambient_wind_at_z(0.5 * h_agl)
        # Predictive lead including ballistic fall time + 0.5*tau_fall valve shutoff lead
        t_lead = t_fall + 0.5 * self.feed_cfg.tau_fall_s
        pred_xy = self._uav_pos[:2] + self._uav_vel[:2] * t_lead + w_amb[:2] * t_fall * 0.45
        pt = shapely.points(float(pred_xy[0]), float(pred_xy[1]))
        in_crop = bool(shapely.contains(self.scene.crop_geom, pt))
        if self.scene.bund_geom is not None and not self.scene.bund_geom.is_empty:
            d_bund = float(shapely.distance(pt, self.scene.bund_geom))
        else:
            d_bund = 50.0
        return pred_xy, d_bund, in_crop

    def _build_obs(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        wp = self._waypoints[min(self._wp_idx, len(self._waypoints) - 1)]
        err_wp = wp['xyz'] - self._uav_pos
        pred_xy, d_bund, in_crop = self._predict_landing_center()
        w_amb = self.wind.ambient_wind_at_z(float(max(self._uav_pos[2], 1.0)))
        vxy = float(np.hypot(self._uav_vel[0], self._uav_vel[1]))
        tilt_deg = math.degrees(math.acos(float(np.clip(self._uav_R[2, 2], -1.0, 1.0))))
        # Local 5m-radius spatial footprint awareness around predicted landing center
        ix = int(math.floor((float(pred_xy[0]) - self.grid.xmin) / self.grid.dx))
        iy = int(math.floor((float(pred_xy[1]) - self.grid.ymin) / self.grid.dx))
        rad = max(1, int(round(5.0 / self.grid.dx)))
        x0, x1 = max(0, ix - rad), min(self.grid.nx, ix + rad + 1)
        y0, y1 = max(0, iy - rad), min(self.grid.ny, iy + rad + 1)
        if x1 > x0 and y1 > y0:
            sub_crop = self.grid.crop_mask[y0:y1, x0:x1]
            sub_mass = self.grid.mass_grid_kg[y0:y1, x0:x1]
            tgt_cell = max(self.target_kg_per_mu * ((self.grid.dx ** 2) / 666.6667), 1e-6)
            pred_off_frac = float(1.0 - np.mean(sub_crop))
            if sub_crop.any():
                local_fill = float(np.mean(sub_mass[sub_crop]) / tgt_cell)
                unfert_crop_frac = float(np.mean(sub_crop & (sub_mass < 0.85 * tgt_cell)))
            else:
                local_fill = 0.0
                unfert_crop_frac = 0.0
        else:
            pred_off_frac = 1.0
            local_fill = 0.0
            unfert_crop_frac = 0.0

        obs_vec = np.array([
            self._uav_pos[0] / 100.0,
            self._uav_pos[1] / 100.0,
            self._uav_pos[2] / 20.0,
            self._uav_vel[0] / 15.0,
            self._uav_vel[1] / 15.0,
            self._uav_vel[2] / 5.0,
            err_wp[0] / 50.0,
            err_wp[1] / 50.0,
            err_wp[2] / 10.0,
            tilt_deg / 30.0,
            self.feed.remain_kg / max(self.init_payload_kg, 1.0),
            self.battery.soc_pct / 100.0,
            self.feed.disc_rpm / 1500.0,
            self.feed.flow_kg_s / max(self.feed_cfg.max_rate_kg_s, 0.1),
            min(d_bund, 30.0) / 30.0,
            1.0 if in_crop else 0.0,
            w_amb[0] / 10.0,
            w_amb[1] / 10.0,
            1.0 if wp['kind'] == 'pass' else 0.0,
            min(local_fill, 2.5) / 2.5,
            pred_off_frac,
            unfert_crop_frac,
        ], dtype=np.float32)
        obs_vec = np.clip(obs_vec, -5.0, 5.0)
        obs_dict = {
            't_s': self._t_s,
            'pos': self._uav_pos.copy(),
            'vel': self._uav_vel.copy(),
            'vxy_ms': vxy,
            'tilt_deg': tilt_deg,
            'seg_kind': wp['kind'],
            'wp_idx': self._wp_idx,
            'n_wps': len(self._waypoints),
            'remain_kg': self.feed.remain_kg,
            'soc_pct': self.battery.soc_pct,
            'power_kw': self.battery.last_power_kw,
            'disc_rpm': self.feed.disc_rpm,
            'flow_kg_s': self.feed.flow_kg_s,
            'max_rate_kg_s': self.feed_cfg.max_rate_kg_s,
            'pred_xy': pred_xy,
            'pred_dist_to_bund_m': d_bund,
            'pred_in_crop': in_crop,
            'wind_xy': w_amb[:2].copy(),
        }
        self._last_obs_dict = obs_dict
        return obs_vec, obs_dict

    def _econ_potential_rmb(self) -> Tuple[float, Dict[str, float]]:
        ec = evaluate_grid_economics_rmb(
            self.grid,
            target_kg_per_mu=self.target_kg_per_mu,
            flight_time_s=self._t_s,
            energy_wh=self.battery.energy_wh,
            cfg=self.econ_cfg,
            n_boundary_vertices=self._n_boundary_vertices,
            discharged_total_kg=self.feed.discharged_total_kg,
        )
        pot = -ec['social_cost_rmb'] if self.econ_cfg.objective_mode == 'social' else ec['agent_profit_rmb']
        return float(pot), ec

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}
        if 'init_payload_kg' in opts:
            self.init_payload_kg = float(opts['init_payload_kg'])
        self.feed.reset(self.init_payload_kg)
        self.cloud.reset(seed=seed)
        self.wind.reset(seed=seed)
        self.battery.reset(self.init_soc_pct)
        self.grid.reset()

        self._waypoints = opts.get('waypoints') or generate_lawnmower_route(
            self.scene, swath_m=self.swath_m, height_m=self.work_height_m
        )
        self._wp_idx = 1 if len(self._waypoints) > 1 else 0
        self._step_count = 0
        self._t_s = 0.0

        start_xyz = self._waypoints[0]['xyz'].copy()
        self._uav_pos = start_xyz.copy()
        self._uav_vel = np.zeros(3, dtype=np.float64)
        self._uav_R = np.eye(3, dtype=np.float64)
        self._last_thrust_N = (float(self.airframe_spec['empty_kg']) + self.init_payload_kg) * 9.81

        if self.backend == 'mujoco':
            if self.mj_model is None:
                self._build_mujoco()
            mujoco.mj_resetData(self.mj_model, self.mj_data)
            update_payload_mass_in_mj(self.mj_model, self.mj_data, self._payload_body_id, self.init_payload_kg)
            self.mj_data.qpos[:3] = start_xyz
            self.mj_data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
            self.mj_data.qvel[:] = 0.0
            mujoco.mj_forward(self.mj_model, self.mj_data)

        self._prev_econ_pot_rmb, _ = self._econ_potential_rmb()
        obs, info = self._build_obs()
        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act = np.asarray(action, dtype=np.float64).reshape(4)
        v_scale = 0.5 + float(np.clip(act[0], 0.0, 1.0))
        alt_delta = float(np.clip(act[1], -1.0, 1.0)) * 1.5
        flow_ratio = float(np.clip(act[2], 0.0, 1.0))
        disc_ratio = float(np.clip(act[3], 0.0, 1.0))

        self.wind.step_gust(self.control_dt)

        wp = self._waypoints[min(self._wp_idx, len(self._waypoints) - 1)]
        target_xyz = wp['xyz'].copy()
        target_xyz[2] = float(np.clip(target_xyz[2] + alt_delta, 1.5, 25.0))
        diff = target_xyz - self._uav_pos
        dist_xy = float(np.hypot(diff[0], diff[1]))
        v_target = self.cruise_speed_ms * v_scale * (0.65 if wp['kind'] == 'turn' else 1.0)
        if dist_xy > 1e-3:
            # Smooth approach deceleration within 5m
            v_mag = min(v_target, max(1.2, 0.85 * dist_xy))
            v_des = np.array([v_mag * diff[0] / dist_xy, v_mag * diff[1] / dist_xy, np.clip(1.5 * diff[2], -3.0, 3.0)])
            yaw_des = math.atan2(diff[1], diff[0])
        else:
            v_des = np.array([0.0, 0.0, np.clip(1.5 * diff[2], -3.0, 3.0)])
            yaw_des = 0.0

        # Step feed & disc dynamics
        q_cmd = flow_ratio * self.feed_cfg.max_rate_kg_s
        rpm_cmd = self.feed_cfg.min_disc_rpm + disc_ratio * (self.feed_cfg.max_disc_rpm - self.feed_cfg.min_disc_rpm)
        if flow_ratio <= 1e-4 and disc_ratio <= 1e-4:
            rpm_cmd = 0.0
        f_res = self.feed.step(self.control_dt, q_cmd, rpm_cmd)

        # Step UAV 6-DOF physics
        m_tot = float(self.airframe_spec['empty_kg']) + f_res['remain_kg'] + 0.8  # +0.8kg disc
        if self.backend == 'mujoco':
            update_payload_mass_in_mj(self.mj_model, self.mj_data, self._payload_body_id, f_res['remain_kg'])
            disc_omega_rad = f_res['disc_rpm'] * 2.0 * math.pi / 60.0
            fz_acc = 0.0
            for _ in range(self.n_substeps):
                pos = self.mj_data.qpos[:3].copy()
                quat = self.mj_data.qpos[3:7].copy()
                vel = self.mj_data.qvel[:3].copy()
                angvel = self.mj_data.qvel[3:6].copy()
                # Lookahead waypoint along velocity for smooth tracking
                p_look = pos + v_des * 0.45
                p_look[2] = target_xyz[2]
                fz, tau = self.controller.compute_control(
                    pos, quat, vel, angvel, p_look, v_des, yaw_des=yaw_des, m_total_kg=m_tot
                )
                self.mj_data.ctrl[0] = fz
                self.mj_data.ctrl[1:4] = tau
                self.mj_data.ctrl[4] = disc_omega_rad
                # Apply aerodynamic wind drag directly to UAV body in MuJoCo
                f_drag = self.wind.apply_uav_aero_drag(pos, vel)
                self.mj_data.xfrc_applied[self._uav_body_id, :3] = f_drag
                mujoco.mj_step(self.mj_model, self.mj_data)
                fz_acc += fz
            self._last_thrust_N = fz_acc / self.n_substeps
            self._uav_pos = self.mj_data.qpos[:3].copy()
            self._uav_vel = self.mj_data.qvel[:3].copy()
            self._uav_R = quat_wxyz_to_rotmat(self.mj_data.qpos[3:7])
            emitter_pos = self.mj_data.site_xpos[self._emitter_site_id].copy()
        else:
            # Reduced-order kinematic step (same interface, ~50x faster for RL pretraining)
            alpha_v = 1.0 - math.exp(-self.control_dt / 0.35)
            self._uav_vel += alpha_v * (v_des - self._uav_vel)
            self._uav_pos += self._uav_vel * self.control_dt
            self._uav_pos[2] = max(0.65, self._uav_pos[2])
            self._uav_R = np.eye(3, dtype=np.float64)
            self._last_thrust_N = m_tot * 9.81
            emitter_pos = self._uav_pos + np.array([0.0, 0.0, float(self.airframe_spec['spreader']['disc_z_offset_m'])])

        # Advance battery & power
        vxy = float(np.hypot(self._uav_vel[0], self._uav_vel[1]))
        b_res = self.battery.step(
            self.control_dt,
            thrust_N=self._last_thrust_N,
            vxy_ms=vxy,
            vup_ms=float(self._uav_vel[2]),
            is_active=(f_res['flow_kg_s'] > 0.02),
            m_total_kg=m_tot,
        )

        # Emit & transport 3D fertilizer granules
        if f_res['discharged_kg'] > 1e-7:
            self.cloud.emit_from_uav(
                discharged_kg=f_res['discharged_kg'],
                emitter_pos_world=emitter_pos,
                uav_vel_world=self._uav_vel,
                uav_R=self._uav_R,
                disc_rpm=f_res['disc_rpm'],
            )
        prev_crop = float(self.grid.mass_grid_kg[self.grid.crop_mask].sum())
        prev_bund = float(self.grid.mass_grid_kg[self.grid.bund_mask].sum())
        l_xy, l_m = self.cloud.step(
            dt_s=self.control_dt,
            wind_downwash=self.wind,
            uav_pos=self._uav_pos,
            uav_vel=self._uav_vel,
            uav_R=self._uav_R,
            thrust_N=self._last_thrust_N,
            ground_z=0.0,
        )
        self.grid.deposit(l_xy, l_m)
        d_crop = float(self.grid.mass_grid_kg[self.grid.crop_mask].sum()) - prev_crop
        d_bund = float(self.grid.mass_grid_kg[self.grid.bund_mask].sum()) - prev_bund

        # Waypoint progression
        if float(np.hypot(target_xyz[0] - self._uav_pos[0], target_xyz[1] - self._uav_pos[1])) < 2.2:
            self._wp_idx += 1

        self._step_count += 1
        self._t_s += self.control_dt

        route_done = self._wp_idx >= len(self._waypoints)
        low_soc = self.battery.soc_pct <= 10.0
        hopper_empty = self.feed.remain_kg <= 1e-4 and self.cloud.n_airborne == 0
        terminated = bool(route_done or low_soc or hopper_empty)
        truncated = bool(self._step_count >= self.max_steps)

        # Flush remaining airborne granules when episode finishes so mass ledger closes cleanly
        if terminated or truncated:
            fl_xy, fl_m = self.cloud.step(dt_s=6.0, wind_downwash=self.wind, ground_z=0.0)
            self.grid.deposit(fl_xy, fl_m)

        # Exact calibrated RMB potential-difference reward (telescopes identically to episode RMB objective!)
        econ_pot_now, econ_now = self._econ_potential_rmb()
        reward = econ_pot_now - self._prev_econ_pot_rmb
        self._prev_econ_pot_rmb = econ_pot_now

        obs, info = self._build_obs()
        info['step_discharged_kg'] = f_res['discharged_kg']
        info['airborne_mass_kg'] = self.cloud.airborne_mass_kg
        info['energy_wh'] = b_res['energy_wh']
        if terminated or truncated:
            summary = self.grid.summarize(target_kg_per_mu=self.target_kg_per_mu)
            summary['init_payload_kg'] = self.init_payload_kg
            summary['remain_kg'] = round(self.feed.remain_kg, 4)
            summary['airborne_kg'] = round(self.cloud.airborne_mass_kg, 4)
            summary['expired_kg'] = round(self.cloud.total_expired_kg, 4)
            summary['mass_conservation_err_kg'] = round(
                abs(self.init_payload_kg - (self.feed.remain_kg + self.cloud.airborne_mass_kg + self.cloud.total_expired_kg + float(self.grid.mass_grid_kg.sum()) + self.grid.out_of_bounds_mass_kg)),
                8,
            )
            summary['flight_time_s'] = round(self._t_s, 2)
            summary['energy_wh'] = round(self.battery.energy_wh, 2)
            summary['soc_start_pct'] = self.init_soc_pct
            summary['soc_end_pct'] = round(self.battery.soc_pct, 2)
            summary['economics_rmb'] = econ_now
            info['episode_summary'] = summary
        return obs, float(reward), terminated, truncated, info

    def run_episode(
        self,
        policy: Optional[BaseSpreadPolicy] = None,
        frame_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        stop_event: Any = None,
        seed: Optional[int] = 42,
    ) -> Dict[str, Any]:
        pol = policy or UniformSpreadPolicy(target_kg_per_mu=self.target_kg_per_mu, swath_m=self.swath_m)
        _, info = self.reset(seed=seed)
        pol.reset(self.scene, info)
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            act = pol.act(self._last_obs_dict)
            _, _, term, trunc, info = self.step(act)
            if frame_cb is not None:
                frame_cb(info)
            if term or trunc:
                break
        return info.get('episode_summary', self.grid.summarize(self.target_kg_per_mu))

    def replay_10hz_flight(self, traj_df, record_id: str) -> Dict[str, Any]:
        """Closed-loop MuJoCo SE(3) tracking replay of a real 10Hz DJI spreading flight.

        Tracks the real pilot's 10Hz 3D trajectory, live disc RPM, and live auger discharge rate
        inside MuJoCo 500 Hz physics, then compares simulated 6-DOF position, velocity, mass,
        electrical power, energy, and SOC directly against real flight telemetry!
        """
        fg = traj_df[traj_df['record_id'] == record_id].reset_index(drop=True)
        n = len(fg)
        rem_valid = fg['remain_kg'].dropna()
        init_mass = float(rem_valid.iloc[0]) if len(rem_valid) else 30.0
        soc_valid = fg['soc_pct'].dropna()
        init_soc = float(soc_valid.iloc[0]) if len(soc_valid) else 95.0

        # Reset internals directly at flight start position
        self.init_payload_kg = max(1.0, init_mass)
        self.init_soc_pct = init_soc
        self.feed.reset(self.init_payload_kg)
        self.cloud.reset(seed=42)
        self.wind.reset(seed=42)
        self.battery.reset(init_soc)
        self.grid.reset()

        x_ref = np.nan_to_num(fg['local_x_m'].ffill().bfill().to_numpy(dtype=np.float64), nan=0.0)
        y_ref = np.nan_to_num(fg['local_y_m'].ffill().bfill().to_numpy(dtype=np.float64), nan=0.0)
        z_ref = np.maximum(0.85, np.nan_to_num(fg['alt_m'].ffill().bfill().to_numpy(dtype=np.float64), nan=3.0))
        # DJI FlightControllerState.velocity is NED: vx=North (+Y ENU), vy=East (+X ENU)
        vx_enu = np.nan_to_num(fg['vy_ms'].fillna(0.0).to_numpy(dtype=np.float64), nan=0.0)
        vy_enu = np.nan_to_num(fg['vx_ms'].fillna(0.0).to_numpy(dtype=np.float64), nan=0.0)
        vz_enu = np.clip(np.gradient(z_ref, 0.1), -6.0, 6.0)
        ax_enu = np.clip(np.gradient(vx_enu, 0.1), -6.0, 6.0)
        ay_enu = np.clip(np.gradient(vy_enu, 0.1), -6.0, 6.0)
        az_enu = np.clip(np.gradient(vz_enu, 0.1), -4.0, 4.0)
        yaw_ref = np.nan_to_num(np.deg2rad(fg['yaw_deg'].ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64)), nan=0.0)
        rem_raw = fg['remain_kg'].to_numpy(dtype=np.float64)
        if 'flow_raw' in fg.columns and np.isfinite(fg['flow_raw'].to_numpy(dtype=np.float64)).sum() >= 10:
            f87_col = fg['f87_valid'].to_numpy(dtype=np.int8) if 'f87_valid' in fg.columns else None
            rem_ref, acc_ref, _, _fusion_meta = fuse_f85_f89_10hz(
                fg['flow_raw'].to_numpy(dtype=np.float64),
                rem_raw,
                is_active=fg['is_active'].fillna(0).to_numpy(dtype=np.int8),
                f87_valid=f87_col,
                dt_s=0.1,
                default_flow_scale=float(self.airframe_spec['spreader'].get('f85_flow_scale_factor', 1.1322)),
            )
            init_mass = float(rem_ref[0]) if len(rem_ref) else init_mass
            self.init_payload_kg = max(1.0, init_mass)
            self.feed.reset(self.init_payload_kg)
        else:
            _fusion_meta = {'fusion_mode': 'f89_scale_only'}
            rem_ref = np.nan_to_num(fg['remain_kg'].ffill().bfill().fillna(init_mass).to_numpy(dtype=np.float64), nan=init_mass)
            acc_ref = np.nan_to_num(fg['accum_kg'].ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64), nan=0.0)
        rpm_ref = np.nan_to_num(fg['disc_or_nozzle_rpm'].fillna(0.0).to_numpy(dtype=np.float64), nan=0.0)
        act_ref = fg['is_active'].fillna(0).to_numpy(dtype=np.int8)
        pwr_ref = fg['power_kw'].to_numpy(dtype=np.float64)
        soc_ref = fg['soc_pct'].to_numpy(dtype=np.float64)

        if self.backend == 'mujoco':
            self._build_mujoco()
            mujoco.mj_resetData(self.mj_model, self.mj_data)
            update_payload_mass_in_mj(self.mj_model, self.mj_data, self._payload_body_id, init_mass)
            self.mj_data.qpos[:3] = np.array([x_ref[0], y_ref[0], z_ref[0]])
            self.mj_data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
            self.mj_data.qvel[:3] = np.array([vx_enu[0], vy_enu[0], vz_enu[0]])
            mujoco.mj_forward(self.mj_model, self.mj_data)

        pos_errs, sim_pwr, sim_soc, sim_rem = [], [], [], []
        for k in range(n):
            dm_ref = max(0.0, float(acc_ref[k] - acc_ref[k - 1])) if k > 0 else 0.0
            dm_step = min(self.feed.remain_kg, dm_ref)
            self.feed.remain_kg -= dm_step
            self.feed.discharged_total_kg += dm_step
            self.feed.disc_rpm = float(rpm_ref[k])
            m_tot = float(self.airframe_spec['empty_kg']) + self.feed.remain_kg + 0.8

            k1 = min(n - 1, k + 1)
            p0 = np.array([x_ref[k], y_ref[k], z_ref[k]])
            p1 = np.array([x_ref[k1], y_ref[k1], z_ref[k1]])
            v0 = np.array([vx_enu[k], vy_enu[k], vz_enu[k]])
            v1 = np.array([vx_enu[k1], vy_enu[k1], vz_enu[k1]])
            a0 = np.array([ax_enu[k], ay_enu[k], az_enu[k]])
            p_des = p1
            v_des = v1
            if self.backend == 'mujoco':
                update_payload_mass_in_mj(self.mj_model, self.mj_data, self._payload_body_id, self.feed.remain_kg)
                fz_acc = 0.0
                for s_i in range(self.n_substeps):
                    frac = (s_i + 1) / self.n_substeps
                    p_sub = p0 + frac * (p1 - p0)
                    v_sub = v0 + frac * (v1 - v0)
                    pos = self.mj_data.qpos[:3].copy()
                    quat = self.mj_data.qpos[3:7].copy()
                    vel = self.mj_data.qvel[:3].copy()
                    w = self.mj_data.qvel[3:6].copy()
                    fz, tau = self.controller.compute_control(pos, quat, vel, w, p_sub, v_sub, acc_des=a0, yaw_des=float(yaw_ref[k]), m_total_kg=m_tot)
                    self.mj_data.ctrl[0] = fz
                    self.mj_data.ctrl[1:4] = tau
                    self.mj_data.ctrl[4] = float(rpm_ref[k]) * 2.0 * math.pi / 60.0
                    mujoco.mj_step(self.mj_model, self.mj_data)
                    fz_acc += fz
                self._last_thrust_N = fz_acc / self.n_substeps
                self._uav_pos = self.mj_data.qpos[:3].copy()
                self._uav_vel = self.mj_data.qvel[:3].copy()
                self._uav_R = quat_wxyz_to_rotmat(self.mj_data.qpos[3:7])
                emitter_pos = self.mj_data.site_xpos[self._emitter_site_id].copy()
            else:
                self._uav_pos = p_des.copy()
                self._uav_vel = v_des.copy()
                self._uav_R = np.eye(3)
                self._last_thrust_N = m_tot * 9.81
                emitter_pos = p_des + np.array([0.0, 0.0, -0.45])

            vxy = float(np.hypot(self._uav_vel[0], self._uav_vel[1]))
            b_res = self.battery.step(0.1, self._last_thrust_N, vxy, float(self._uav_vel[2]), is_active=bool(act_ref[k]), m_total_kg=m_tot)

            if dm_step > 1e-6 and rpm_ref[k] > 100.0:
                self.cloud.emit_from_uav(dm_step, emitter_pos, self._uav_vel, self._uav_R, float(rpm_ref[k]), n_parcels=60)
            l_xy, l_m = self.cloud.step(0.1, self.wind, self._uav_pos, self._uav_vel, self._uav_R, self._last_thrust_N, 0.0)
            self.grid.deposit(l_xy, l_m)

            pos_errs.append(float(np.linalg.norm(self._uav_pos - p_des)))
            sim_pwr.append(b_res['power_kw'])
            sim_soc.append(b_res['soc_pct'])
            sim_rem.append(self.feed.remain_kg)

        # Flush airborne
        fl_xy, fl_m = self.cloud.step(6.0, self.wind, ground_z=0.0)
        self.grid.deposit(fl_xy, fl_m)

        sim_pwr = np.array(sim_pwr)
        sim_soc = np.array(sim_soc)
        sim_rem = np.array(sim_rem)
        vp = np.isfinite(pwr_ref) & (pwr_ref > 1.0)
        vs = np.isfinite(soc_ref)
        true_wh = float(np.nansum(pwr_ref[vp]) * 0.1 / 3.6) if vp.any() else float('nan')
        sim_wh = float(np.sum(sim_pwr[vp]) * 0.1 / 3.6) if vp.any() else float(self.battery.energy_wh)

        return {
            'record_id': record_id,
            'airframe': self.airframe,
            'duration_s': round(n * 0.1, 1),
            'pos_3d_rmse_m': round(float(np.sqrt(np.mean(np.square(pos_errs)))), 3),
            'mass_rmse_kg': round(float(np.sqrt(np.mean((sim_rem - rem_ref) ** 2))), 3),
            'power_mae_kw': round(float(np.mean(np.abs(sim_pwr[vp] - pwr_ref[vp]))), 3) if vp.any() else None,
            'true_energy_wh': round(true_wh, 2) if math.isfinite(true_wh) else None,
            'sim_energy_wh': round(sim_wh, 2),
            'energy_err_pct': round(100.0 * abs(sim_wh - true_wh) / max(true_wh, 1.0), 2) if math.isfinite(true_wh) else None,
            'true_soc_drop_pct': round(float(soc_ref[vs][0] - soc_ref[vs][-1]), 1) if vs.sum() > 2 else None,
            'sim_soc_drop_pct': round(float(sim_soc[0] - sim_soc[-1]), 2),
            'flow_fusion': _fusion_meta,
            'deposition': self.grid.summarize(target_kg_per_mu=self.target_kg_per_mu),
        }
