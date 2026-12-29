"""Standard Gymnasium RL & Closed-Loop MuJoCo Environment for Crop Protection Spraying."""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import shapely

from core.airframes import get_airframe_spec
from core.field_scenes import FieldScene, build_regular_bund_scene
from core.propulsion_battery import AgriPropulsionBattery
from core.se3_controller import SE3FlightController, quat_wxyz_to_rotmat
from core.uav_mjcf_builder import build_agri_uav_mjcf, update_payload_mass_in_mj
from core.wind_downwash import CoupledWindDownwashField, WindConfig
from fertilizer.deposition_grid import DepositionGrid2D
from fertilizer.policies import generate_lawnmower_route
from .atomizer_pump import PumpAtomizerDynamics, SprayActuatorConfig
from .droplet_physics import CanopyProfile, DropletCloud3D, DropletConfig
from .policies import BaseSprayPolicy, UniformSprayPolicy


class CropSprayMuJoCoEnv(gym.Env):
    """Unified Gymnasium Environment for Coupled MuJoCo 6-DOF Crop Protection Spraying."""

    metadata = {'render_modes': ['rgb_array'], 'render_fps': 10}

    def __init__(
        self,
        scene: Optional[FieldScene] = None,
        airframe: str = 'T100S',
        backend: str = 'mujoco',
        init_tank_kg: float = 75.0,
        init_soc_pct: float = 98.0,
        target_l_per_mu: float = 2.5,
        work_height_m: float = 3.0,
        cruise_speed_ms: float = 4.5,
        swath_m: float = 8.0,
        wind_cfg: Optional[WindConfig] = None,
        droplet_cfg: Optional[DropletConfig] = None,
        canopy: Optional[CanopyProfile] = None,
        grid_cell_m: float = 0.5,
        control_hz: float = 10.0,
        physics_dt: float = 0.002,
        max_steps: int = 4200,
    ) -> None:
        super().__init__()
        self.canopy = canopy or CanopyProfile(height_m=0.90, lai=3.5)
        self.scene = scene or build_regular_bund_scene(canopy_height_m=self.canopy.height_m, canopy_lai=self.canopy.lai)
        self.airframe = airframe
        self.airframe_spec = get_airframe_spec(airframe)
        self.backend = backend
        self.init_tank_kg = float(init_tank_kg)
        self.init_soc_pct = float(init_soc_pct)
        self.target_l_per_mu = float(target_l_per_mu)
        self.work_height_m = float(work_height_m)
        self.cruise_speed_ms = float(cruise_speed_ms)
        self.swath_m = float(swath_m)
        self.control_hz = float(control_hz)
        self.control_dt = 1.0 / self.control_hz
        self.physics_dt = float(physics_dt)
        self.n_substeps = max(1, int(round(self.control_dt / self.physics_dt)))
        self.max_steps = int(max_steps)

        self.act_cfg = SprayActuatorConfig.from_airframe(airframe, init_tank_kg=self.init_tank_kg)
        self.actuator = PumpAtomizerDynamics(self.act_cfg)
        self.droplet_cfg = droplet_cfg or DropletConfig()
        self.cloud = DropletCloud3D(self.droplet_cfg, canopy=self.canopy)
        self.wind = CoupledWindDownwashField(
            wind_cfg=wind_cfg or WindConfig(wind_speed_ms=2.5, wind_dir_deg=0.0, gust_amp_ms=0.45),
            rotor_disk_area_m2=float(self.airframe_spec['rotor_disk_area_m2']),
            arm_length_m=float(self.airframe_spec['arm_length_m']),
            rotor_radius_m=float(self.airframe_spec['rotor_radius_m']),
        )
        self.battery = AgriPropulsionBattery(airframe=airframe, mode='spray', init_soc_pct=init_soc_pct)
        self.grid = DepositionGrid2D(
            bounds_xy=self.scene.bounds_xy,
            cell_size_m=grid_cell_m,
            crop_geom=self.scene.crop_geom,
            bund_geom=self.scene.bund_geom,
        )
        self.controller = SE3FlightController(
            max_tilt_deg=24.0,
            max_thrust_N=3.0 * (float(self.airframe_spec['empty_kg']) + float(self.airframe_spec['spray_cap_kg'])) * 9.81,
            inertia_diag=self.airframe_spec['inertia_empty_diag'],
        )

        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(20,), dtype=np.float32)
        self.action_space = spaces.Box(
            low=np.array([0.0, -1.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.mj_model: Optional[mujoco.MjModel] = None
        self.mj_data: Optional[mujoco.MjData] = None
        self._uav_body_id = -1
        self._payload_body_id = -1
        self._nozzle_site_ids: List[int] = []
        self._waypoints: List[Dict[str, Any]] = []
        self._wp_idx = 0
        self._step_count = 0
        self._t_s = 0.0
        self._uav_pos = np.zeros(3, dtype=np.float64)
        self._uav_vel = np.zeros(3, dtype=np.float64)
        self._uav_R = np.eye(3, dtype=np.float64)
        self._last_thrust_N = float(self.airframe_spec['empty_kg'] + self.init_tank_kg) * 9.81
        self._last_dv50_um = 180.0
        self._last_obs_dict: Dict[str, Any] = {}

        if self.backend == 'mujoco':
            self._build_mujoco()

    def _build_mujoco(self) -> None:
        xml = build_agri_uav_mjcf(
            airframe=self.airframe,
            mode='spray',
            init_payload_kg=self.init_tank_kg,
            spawn_xyz=(self.scene.home_xyz[0], self.scene.home_xyz[1], self.work_height_m),
            field_bounds=self.scene.bounds_xy,
            bund_boxes=self.scene.bund_boxes,
            crop_strips=self.scene.crop_strips,
            canopy_height_m=self.canopy.height_m,
            timestep=self.physics_dt,
        )
        self.mj_model = mujoco.MjModel.from_xml_string(xml)
        self.mj_data = mujoco.MjData(self.mj_model)
        self._uav_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, 'uav_chassis')
        self._payload_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, 'payload_mass_body')
        n_noz = int(self.airframe_spec['sprayer']['n_nozzles'])
        self._nozzle_site_ids = [
            mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SITE, f'nozzle_{i}') for i in range(n_noz)
        ]

    def set_live_params(
        self,
        wind_speed_ms: Optional[float] = None,
        wind_dir_deg: Optional[float] = None,
        temp_c: Optional[float] = None,
        rh_pct: Optional[float] = None,
        canopy_lai: Optional[float] = None,
    ) -> None:
        if wind_speed_ms is not None or wind_dir_deg is not None:
            self.wind.set_wind(
                wind_speed_ms if wind_speed_ms is not None else self.wind.cfg.wind_speed_ms,
                wind_dir_deg=wind_dir_deg,
            )
        if temp_c is not None:
            self.droplet_cfg.temp_c = float(temp_c)
        if rh_pct is not None:
            self.droplet_cfg.rh_pct = float(np.clip(rh_pct, 10.0, 99.0))
        if canopy_lai is not None:
            self.canopy.lai = max(0.0, float(canopy_lai))

    def _predict_deposition_center(self) -> Tuple[np.ndarray, float, bool]:
        h_above_can = max(0.5, float(self._uav_pos[2]) - self.canopy.height_m)
        v_down = max(2.5, 0.55 * self.wind.induced_velocity_hover(self._last_thrust_N))
        t_fall = h_above_can / v_down
        w_amb = self.wind.ambient_wind_at_z(max(0.5, float(self._uav_pos[2]) * 0.5))
        pred_xy = self._uav_pos[:2] + self._uav_vel[:2] * (t_fall + 0.5 * self.act_cfg.tau_pump_fall_s) + w_amb[:2] * t_fall
        pt = shapely.points(float(pred_xy[0]), float(pred_xy[1]))
        in_crop = bool(shapely.contains(self.scene.crop_geom, pt))
        d_bund = float(shapely.distance(pt, self.scene.bund_geom)) if (self.scene.bund_geom is not None and not self.scene.bund_geom.is_empty) else 50.0
        return pred_xy, d_bund, in_crop

    def _build_obs(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        wp = self._waypoints[min(self._wp_idx, len(self._waypoints) - 1)]
        err_wp = wp['xyz'] - self._uav_pos
        pred_xy, d_bund, in_crop = self._predict_deposition_center()
        w_amb = self.wind.ambient_wind_at_z(float(max(self._uav_pos[2], 1.0)))
        vxy = float(np.hypot(self._uav_vel[0], self._uav_vel[1]))
        tilt_deg = math.degrees(math.acos(float(np.clip(self._uav_R[2, 2], -1.0, 1.0))))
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
            self.actuator.remain_kg / max(self.init_tank_kg, 1.0),
            self.battery.soc_pct / 100.0,
            self.actuator.nozzle_rpm / 18000.0,
            self.actuator.flow_l_min / max(self.act_cfg.max_flow_l_min, 1.0),
            self._last_dv50_um / 400.0,
            min(d_bund, 30.0) / 30.0,
            1.0 if in_crop else 0.0,
            w_amb[0] / 10.0,
            w_amb[1] / 10.0,
            self.droplet_cfg.rh_pct / 100.0,
        ], dtype=np.float32)
        obs_vec = np.clip(obs_vec, -5.0, 5.0)
        obs_dict = {
            't_s': self._t_s,
            'pos': self._uav_pos.copy(),
            'vel': self._uav_vel.copy(),
            'vxy_ms': vxy,
            'tilt_deg': tilt_deg,
            'seg_kind': wp['kind'],
            'remain_kg': self.actuator.remain_kg,
            'soc_pct': self.battery.soc_pct,
            'power_kw': self.battery.last_power_kw,
            'flow_l_min': self.actuator.flow_l_min,
            'max_flow_l_min': self.act_cfg.max_flow_l_min,
            'nozzle_rpm': self.actuator.nozzle_rpm,
            'dv50_um': self._last_dv50_um,
            'pred_xy': pred_xy,
            'pred_dist_to_bund_m': d_bund,
            'pred_in_crop': in_crop,
            'wind_xy': w_amb[:2].copy(),
            'temp_c': self.droplet_cfg.temp_c,
            'rh_pct': self.droplet_cfg.rh_pct,
        }
        self._last_obs_dict = obs_dict
        return obs_vec, obs_dict

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}
        if 'init_tank_kg' in opts:
            self.init_tank_kg = float(opts['init_tank_kg'])
        self.actuator.reset(self.init_tank_kg)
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
        self._last_thrust_N = (float(self.airframe_spec['empty_kg']) + self.init_tank_kg) * 9.81

        if self.backend == 'mujoco':
            if self.mj_model is None:
                self._build_mujoco()
            mujoco.mj_resetData(self.mj_model, self.mj_data)
            update_payload_mass_in_mj(self.mj_model, self.mj_data, self._payload_body_id, self.init_tank_kg)
            self.mj_data.qpos[:3] = start_xyz
            self.mj_data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
            self.mj_data.qvel[:] = 0.0
            mujoco.mj_forward(self.mj_model, self.mj_data)

        return self._build_obs()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act = np.asarray(action, dtype=np.float64).reshape(4)
        v_scale = 0.5 + float(np.clip(act[0], 0.0, 1.0))
        alt_delta = float(np.clip(act[1], -1.0, 1.0)) * 1.5
        flow_ratio = float(np.clip(act[2], 0.0, 1.0))
        noz_ratio = float(np.clip(act[3], 0.0, 1.0))

        self.wind.step_gust(self.control_dt)
        wp = self._waypoints[min(self._wp_idx, len(self._waypoints) - 1)]
        target_xyz = wp['xyz'].copy()
        target_xyz[2] = float(np.clip(target_xyz[2] + alt_delta, self.canopy.height_m + 1.0, 20.0))
        diff = target_xyz - self._uav_pos
        dist_xy = float(np.hypot(diff[0], diff[1]))
        v_target = self.cruise_speed_ms * v_scale * (0.65 if wp['kind'] == 'turn' else 1.0)
        if dist_xy > 1e-3:
            v_mag = min(v_target, max(1.0, 0.85 * dist_xy))
            v_des = np.array([v_mag * diff[0] / dist_xy, v_mag * diff[1] / dist_xy, np.clip(1.5 * diff[2], -2.5, 2.5)])
            yaw_des = math.atan2(diff[1], diff[0])
        else:
            v_des = np.array([0.0, 0.0, np.clip(1.5 * diff[2], -2.5, 2.5)])
            yaw_des = 0.0

        q_cmd = flow_ratio * self.act_cfg.max_flow_l_min
        rpm_cmd = self.act_cfg.min_nozzle_rpm + noz_ratio * (self.act_cfg.max_nozzle_rpm - self.act_cfg.min_nozzle_rpm)
        a_res = self.actuator.step(self.control_dt, q_cmd, rpm_cmd)
        self._last_dv50_um = a_res['dv50_um']

        m_tot = float(self.airframe_spec['empty_kg']) + a_res['remain_kg']
        if self.backend == 'mujoco':
            update_payload_mass_in_mj(self.mj_model, self.mj_data, self._payload_body_id, a_res['remain_kg'])
            fz_acc = 0.0
            for _ in range(self.n_substeps):
                pos = self.mj_data.qpos[:3].copy()
                quat = self.mj_data.qpos[3:7].copy()
                vel = self.mj_data.qvel[:3].copy()
                w = self.mj_data.qvel[3:6].copy()
                p_look = pos + v_des * 0.45
                p_look[2] = target_xyz[2]
                fz, tau = self.controller.compute_control(pos, quat, vel, w, p_look, v_des, yaw_des=yaw_des, m_total_kg=m_tot)
                self.mj_data.ctrl[0] = fz
                self.mj_data.ctrl[1:4] = tau
                self.mj_data.xfrc_applied[self._uav_body_id, :3] = self.wind.apply_uav_aero_drag(pos, vel)
                mujoco.mj_step(self.mj_model, self.mj_data)
                fz_acc += fz
            self._last_thrust_N = fz_acc / self.n_substeps
            self._uav_pos = self.mj_data.qpos[:3].copy()
            self._uav_vel = self.mj_data.qvel[:3].copy()
            self._uav_R = quat_wxyz_to_rotmat(self.mj_data.qpos[3:7])
            noz_world = [self.mj_data.site_xpos[sid].copy() for sid in self._nozzle_site_ids]
        else:
            alpha_v = 1.0 - math.exp(-self.control_dt / 0.35)
            self._uav_vel += alpha_v * (v_des - self._uav_vel)
            self._uav_pos += self._uav_vel * self.control_dt
            self._uav_pos[2] = max(self.canopy.height_m + 0.8, self._uav_pos[2])
            self._uav_R = np.eye(3)
            self._last_thrust_N = m_tot * 9.81
            noz_world = [self._uav_pos + np.asarray(p, dtype=np.float64) for p in self.airframe_spec['sprayer']['nozzle_positions_body']]

        vxy = float(np.hypot(self._uav_vel[0], self._uav_vel[1]))
        b_res = self.battery.step(self.control_dt, self._last_thrust_N, vxy, float(self._uav_vel[2]), is_active=(a_res['flow_l_min'] > 0.2), m_total_kg=m_tot)

        if a_res['discharged_kg'] > 1e-8:
            self.cloud.emit_from_nozzles(a_res['discharged_kg'], noz_world, self._uav_vel, self._uav_R, a_res['dv50_um'])

        prev_crop = float(self.grid.mass_grid_kg[self.grid.crop_mask].sum())
        prev_off = float(self.grid.mass_grid_kg[~self.grid.crop_mask].sum()) + self.grid.out_of_bounds_mass_kg
        prev_evap = self.cloud.evaporated_kg
        d_xy, d_m = self.cloud.step(
            self.control_dt, self.wind, self._uav_pos, self._uav_vel, self._uav_R, self._last_thrust_N, crop_geom=self.scene.crop_geom
        )
        self.grid.deposit(d_xy, d_m)
        d_crop = float(self.grid.mass_grid_kg[self.grid.crop_mask].sum()) - prev_crop
        d_off = (float(self.grid.mass_grid_kg[~self.grid.crop_mask].sum()) + self.grid.out_of_bounds_mass_kg) - prev_off
        d_evap = self.cloud.evaporated_kg - prev_evap

        if float(np.hypot(target_xyz[0] - self._uav_pos[0], target_xyz[1] - self._uav_pos[1])) < 2.0:
            self._wp_idx += 1

        self._step_count += 1
        self._t_s += self.control_dt
        terminated = bool((self._wp_idx >= len(self._waypoints)) or (self.battery.soc_pct <= 10.0) or (self.actuator.remain_kg <= 1e-4 and self.cloud.n_airborne == 0))
        truncated = bool(self._step_count >= self.max_steps)

        if terminated or truncated:
            fl_xy, fl_m = self.cloud.step(10.0, self.wind, crop_geom=self.scene.crop_geom)
            self.grid.deposit(fl_xy, fl_m)

        reward = 2.0 * d_crop - 5.0 * d_off - 3.0 * d_evap - 0.002 * b_res['d_energy_wh']
        obs, info = self._build_obs()
        info['energy_wh'] = b_res['energy_wh']
        if terminated or truncated:
            dep_sum = self.grid.summarize(target_kg_per_mu=self.target_l_per_mu)
            can_sum = self.cloud.canopy_summary()
            tot_acct = self.actuator.remain_kg + self.cloud.airborne_mass_kg + self.cloud.evaporated_kg + self.cloud.airborne_drift_escaped_kg + float(self.grid.mass_grid_kg.sum()) + self.grid.out_of_bounds_mass_kg
            info['episode_summary'] = {
                'deposition': dep_sum,
                'canopy_and_drift': can_sum,
                'init_tank_kg': self.init_tank_kg,
                'remain_kg': round(self.actuator.remain_kg, 4),
                'mass_conservation_err_kg': round(abs(self.init_tank_kg - tot_acct), 8),
                'flight_time_s': round(self._t_s, 2),
                'energy_wh': round(self.battery.energy_wh, 2),
                'soc_end_pct': round(self.battery.soc_pct, 2),
            }
        return obs, float(reward), terminated, truncated, info

    def run_episode(
        self,
        policy: Optional[BaseSprayPolicy] = None,
        frame_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        stop_event: Any = None,
        seed: Optional[int] = 42,
    ) -> Dict[str, Any]:
        pol = policy or UniformSprayPolicy(target_l_per_mu=self.target_l_per_mu, swath_m=self.swath_m)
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
        return info.get('episode_summary', {})

    def replay_10hz_flight(self, traj_df, record_id: str, nozzle_rpm: float = 11000.0) -> Dict[str, Any]:
        """Closed-loop MuJoCo 500 Hz SE(3) tracking replay of a real 10Hz DJI spraying flight."""
        fg = traj_df[traj_df['record_id'] == record_id].reset_index(drop=True)
        n = len(fg)
        rem_valid = fg['remain_kg'].dropna()
        init_mass = float(rem_valid.iloc[0]) if len(rem_valid) else 70.0
        soc_valid = fg['soc_pct'].dropna()
        init_soc = float(soc_valid.iloc[0]) if len(soc_valid) else 95.0

        self.init_tank_kg = max(1.0, init_mass)
        self.init_soc_pct = init_soc
        self.actuator.reset(self.init_tank_kg)
        self.cloud.reset(seed=42)
        self.wind.reset(seed=42)
        self.battery.reset(init_soc)
        self.grid.reset()

        x_ref = np.nan_to_num(fg['local_x_m'].ffill().bfill().to_numpy(dtype=np.float64), nan=0.0)
        y_ref = np.nan_to_num(fg['local_y_m'].ffill().bfill().to_numpy(dtype=np.float64), nan=0.0)
        z_ref = np.maximum(1.2, np.nan_to_num(fg['alt_m'].ffill().bfill().to_numpy(dtype=np.float64), nan=3.0))
        vx_enu = np.nan_to_num(fg['vy_ms'].fillna(0.0).to_numpy(dtype=np.float64), nan=0.0)
        vy_enu = np.nan_to_num(fg['vx_ms'].fillna(0.0).to_numpy(dtype=np.float64), nan=0.0)
        vz_enu = np.clip(np.gradient(z_ref, 0.1), -6.0, 6.0)
        ax_enu = np.clip(np.gradient(vx_enu, 0.1), -6.0, 6.0)
        ay_enu = np.clip(np.gradient(vy_enu, 0.1), -6.0, 6.0)
        az_enu = np.clip(np.gradient(vz_enu, 0.1), -4.0, 4.0)
        yaw_ref = np.nan_to_num(np.deg2rad(fg['yaw_deg'].ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64)), nan=0.0)
        rem_ref = np.nan_to_num(fg['remain_kg'].ffill().bfill().fillna(init_mass).to_numpy(dtype=np.float64), nan=init_mass)
        flw_ref = np.nan_to_num(fg['flow_raw'].fillna(0.0).to_numpy(dtype=np.float64), nan=0.0)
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
            a_res = self.actuator.step(0.1, float(flw_ref[k]) if act_ref[k] else 0.0, nozzle_rpm)
            m_tot = float(self.airframe_spec['empty_kg']) + a_res['remain_kg']
            k1 = min(n - 1, k + 1)
            p0 = np.array([x_ref[k], y_ref[k], z_ref[k]])
            p1 = np.array([x_ref[k1], y_ref[k1], z_ref[k1]])
            v0 = np.array([vx_enu[k], vy_enu[k], vz_enu[k]])
            v1 = np.array([vx_enu[k1], vy_enu[k1], vz_enu[k1]])
            a0 = np.array([ax_enu[k], ay_enu[k], az_enu[k]])
            p_des = p1
            v_des = v1

            if self.backend == 'mujoco':
                update_payload_mass_in_mj(self.mj_model, self.mj_data, self._payload_body_id, a_res['remain_kg'])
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
                    mujoco.mj_step(self.mj_model, self.mj_data)
                    fz_acc += fz
                self._last_thrust_N = fz_acc / self.n_substeps
                self._uav_pos = self.mj_data.qpos[:3].copy()
                self._uav_vel = self.mj_data.qvel[:3].copy()
                self._uav_R = quat_wxyz_to_rotmat(self.mj_data.qpos[3:7])
                noz_world = [self.mj_data.site_xpos[sid].copy() for sid in self._nozzle_site_ids]
            else:
                self._uav_pos = p_des.copy()
                self._uav_vel = v_des.copy()
                self._uav_R = np.eye(3)
                self._last_thrust_N = m_tot * 9.81
                noz_world = [p_des + np.asarray(p, dtype=np.float64) for p in self.airframe_spec['sprayer']['nozzle_positions_body']]

            vxy = float(np.hypot(self._uav_vel[0], self._uav_vel[1]))
            b_res = self.battery.step(0.1, self._last_thrust_N, vxy, float(self._uav_vel[2]), is_active=bool(act_ref[k]), m_total_kg=m_tot)

            if a_res['discharged_kg'] > 1e-7:
                self.cloud.emit_from_nozzles(a_res['discharged_kg'], noz_world, self._uav_vel, self._uav_R, a_res['dv50_um'])
            d_xy, d_m = self.cloud.step(0.1, self.wind, self._uav_pos, self._uav_vel, self._uav_R, self._last_thrust_N, crop_geom=self.scene.crop_geom)
            self.grid.deposit(d_xy, d_m)

            pos_errs.append(float(np.linalg.norm(self._uav_pos - p_des)))
            sim_pwr.append(b_res['power_kw'])
            sim_soc.append(b_res['soc_pct'])
            sim_rem.append(a_res['remain_kg'])

        fl_xy, fl_m = self.cloud.step(10.0, self.wind, crop_geom=self.scene.crop_geom)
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
            'deposition': self.grid.summarize(target_kg_per_mu=self.target_l_per_mu),
            'canopy_and_drift': self.cloud.canopy_summary(),
        }
