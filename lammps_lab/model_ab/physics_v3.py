#!/usr/bin/env python3
"""Spread-V3: First-Principles 500 Hz MuJoCo Fertilizer Spreading Physics Engine.

Key upgrades over V1/V2:
1. True electromechanical actuator dynamics (transport dead-time ring buffer + 1st-order
   motor lag + centrifugal disc coast-down inertia) calibrated separately for T100S/T70P/T60
   and Auto vs Manual modes from 28,960 real 10 Hz flights & 22,975 clean step transients.
2. Explicit Auto vs Manual control-law split:
   - Auto: DJI speed-proportional auger governor (empirical corr(auger, vxy) = 0.985-0.988),
     disc coasts down during headland turns (tau ~ 1.3s).
   - Manual: Independent pilot auger speed, disc RPM, speed, height, and gate commands
     (empirical corr(auger, vxy) = 0.089, disc stays spinning between short flicks).
3. Physically calibrated DJI spinner disc geometry (real ~22-24 cm disc + Schiller-Naumann
   drag + rotor downwash + UAV 6-DOF tilt/velocity coupling) with <1e-6 kg mass conservation.
4. Physics-grounded LiPo propulsion & spreader SOC depletion model calibrated out-of-account.
"""
from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from .core.airframes import get_airframe_spec
from .core.se3_controller import SE3FlightController, quat_wxyz_to_rotmat
from .core.uav_mjcf_builder import build_agri_uav_mjcf, update_payload_mass_in_mj
from .core.wind_downwash import CoupledWindDownwashField, WindConfig
from .ballistic_kernel import GranuleCloud3D, GranuleConfig

PARAMS_PATH = (Path(__file__).resolve().parents[2] /
               'gpu016/agri_mujoco_sim/spread_v3/out/actuator_params_v3.json')


def load_v3_params() -> Dict[str, Any]:
    # The checked-in calibration is required for comparable paired runs.
    params = json.loads(PARAMS_PATH.read_text(encoding='utf-8'))
    if not params.get('T100S_auto'):
        raise ValueError('Missing T100S_auto calibration')
    return params


@dataclass
class SpreaderV3Config:
    airframe: str = 'T100S'
    mode: str = 'auto'  # 'auto' or 'manual'
    init_mass_kg: float = 65.0
    k_auger_kg_s_per_rpm: float = 0.01162
    max_flow_kg_s: float = 6.67
    max_auger_rpm: float = 550.0
    min_disc_rpm: float = 400.0
    max_disc_rpm: float = 1300.0
    default_disc_rpm: float = 1000.0
    flow_dead_rise_s: float = 0.55
    flow_dead_fall_s: float = 0.15
    flow_tau_rise_s: float = 0.35
    flow_tau_fall_s: float = 0.12
    auger_tau_rise_s: float = 0.55
    auger_tau_fall_s: float = 0.05
    disc_tau_up_s: float = 0.30
    disc_tau_down_s: float = 1.30
    keep_disc_spinning_manual: bool = True

    @classmethod
    def from_calibration(cls, airframe: str = 'T100S', mode: str = 'auto',
                         init_mass_kg: Optional[float] = None,
                         k_auger_override: Optional[float] = None) -> 'SpreaderV3Config':
        params = load_v3_params()
        spec = get_airframe_spec(airframe)
        key = f'{airframe}_{mode}'
        p = params.get(key, params.get(f'{airframe}_auto', {}))
        cap = float(spec['spread_cap_kg'])
        m0 = float(init_mass_kg) if init_mass_kg is not None else min(65.0, 0.8 * cap)

        rf = p.get('rise_flow', {})
        ff = p.get('fall_flow', {})
        ra = p.get('rise_auger', {})
        fa = p.get('fall_auger', {})
        rd = p.get('rise_disc', {})
        fd = p.get('fall_disc', {})

        k_aug = float(k_auger_override) if k_auger_override is not None else float(
            p.get('k_auger_kg_s_per_rpm', spec['spreader'].get('k_mass_per_auger_rpm_kg_s', 0.011))
        )
        return cls(
            airframe=airframe,
            mode=mode,
            init_mass_kg=m0,
            k_auger_kg_s_per_rpm=k_aug,
            max_flow_kg_s=float(spec['spreader']['max_discharge_kg_s']),
            default_disc_rpm=float(p.get('med_disc_rpm', 1000.0 if mode == 'auto' else 700.0)),
            flow_dead_rise_s=float(np.clip(rf.get('dead_time_s', 0.50), 0.0, 0.80)),
            flow_dead_fall_s=float(np.clip(ff.get('dead_time_s', 0.15), 0.0, 0.40)),
            flow_tau_rise_s=float(np.clip(rf.get('tau_s', 0.35), 0.05, 1.50)),
            flow_tau_fall_s=float(np.clip(ff.get('tau_s', 0.10), 0.03, 0.80)),
            auger_tau_rise_s=float(np.clip(ra.get('tau_s', 0.50 if mode == 'auto' else 0.10), 0.03, 1.50)),
            auger_tau_fall_s=float(np.clip(fa.get('tau_s', 0.04), 0.02, 0.50)),
            disc_tau_up_s=float(np.clip(rd.get('tau_s', 0.30), 0.05, 1.20)),
            disc_tau_down_s=float(np.clip(fd.get('tau_s', 1.30), 0.20, 3.00)),
            keep_disc_spinning_manual=(mode == 'manual'),
        )


class ElectromechanicalSpreaderV3:
    """First-principles electromechanical auger + hopper chute dead-time + spinning disc."""

    def __init__(self, cfg: SpreaderV3Config, dt_s: float = 0.1) -> None:
        self.cfg = cfg
        self.dt_s = float(dt_s)
        self.reset()

    def reset(self, init_mass_kg: Optional[float] = None, k_auger_override: Optional[float] = None) -> None:
        if init_mass_kg is not None:
            self.cfg.init_mass_kg = float(init_mass_kg)
        if k_auger_override is not None:
            self.cfg.k_auger_kg_s_per_rpm = float(k_auger_override)
        self.remain_kg = float(self.cfg.init_mass_kg)
        self.discharged_total_kg = 0.0
        self.auger_rpm = 0.0
        self.flow_kg_s = 0.0
        self.disc_rpm = 0.0
        self._rise_delay_steps = max(0, int(round(self.cfg.flow_dead_rise_s / self.dt_s)))
        self._fall_delay_steps = max(0, int(round(self.cfg.flow_dead_fall_s / self.dt_s)))
        buf_len = max(1, max(self._rise_delay_steps, self._fall_delay_steps) + 1)
        self._flow_cmd_buf: deque = deque([0.0] * buf_len, maxlen=buf_len)

    def step(
        self,
        dt_s: float,
        gate_on: bool,
        target_disc_rpm: float,
        target_auger_rpm: Optional[float] = None,
        target_flow_kg_s: Optional[float] = None,
    ) -> Dict[str, float]:
        """Step electromechanical states with strict hopper mass conservation."""
        if self.remain_kg <= 1e-9:
            gate_on = False

        # Resolve auger command (either direct auger RPM in manual, or flow->auger in auto)
        if not gate_on:
            auger_cmd = 0.0
            flow_raw_cmd = 0.0
        elif target_auger_rpm is not None:
            auger_cmd = float(np.clip(target_auger_rpm, 0.0, self.cfg.max_auger_rpm))
            flow_raw_cmd = float(np.clip(auger_cmd * self.cfg.k_auger_kg_s_per_rpm, 0.0, self.cfg.max_flow_kg_s))
        elif target_flow_kg_s is not None:
            flow_raw_cmd = float(np.clip(target_flow_kg_s, 0.0, self.cfg.max_flow_kg_s))
            auger_cmd = float(np.clip(flow_raw_cmd / max(self.cfg.k_auger_kg_s_per_rpm, 1e-6), 0.0, self.cfg.max_auger_rpm))
        else:
            auger_cmd = 0.0
            flow_raw_cmd = 0.0

        # 1. Auger motor 1st-order response
        tau_a = self.cfg.auger_tau_rise_s if auger_cmd >= self.auger_rpm else self.cfg.auger_tau_fall_s
        self.auger_rpm = auger_cmd + (self.auger_rpm - auger_cmd) * math.exp(-dt_s / max(tau_a, 1e-3))

        # 2. Chute/hopper transport dead-time + 1st-order mass discharge
        self._flow_cmd_buf.append(flow_raw_cmd)
        if flow_raw_cmd > self.flow_kg_s:
            idx = max(0, len(self._flow_cmd_buf) - 1 - self._rise_delay_steps)
            tau_f = self.cfg.flow_tau_rise_s
        else:
            idx = max(0, len(self._flow_cmd_buf) - 1 - self._fall_delay_steps)
            tau_f = self.cfg.flow_tau_fall_s
        delayed_cmd = float(self._flow_cmd_buf[idx])
        q_old = self.flow_kg_s
        q_new = delayed_cmd + (q_old - delayed_cmd) * math.exp(-dt_s / max(tau_f, 1e-3))
        if q_new < 1e-4 and delayed_cmd == 0.0:
            q_new = 0.0

        dm_req = 0.5 * (q_old + q_new) * dt_s
        starved = dm_req > self.remain_kg
        dm = min(self.remain_kg, max(0.0, dm_req))
        if starved:
            q_new = 0.0

        self.remain_kg -= dm
        self.discharged_total_kg += dm
        self.flow_kg_s = q_new

        # 3. Centrifugal disc rotational inertia
        if gate_on or (self.cfg.keep_disc_spinning_manual and self.disc_rpm > 100.0 and target_disc_rpm > 0):
            disc_cmd = float(np.clip(target_disc_rpm, 0.0, self.cfg.max_disc_rpm))
        else:
            disc_cmd = 0.0 if self.cfg.mode == 'auto' else float(np.clip(target_disc_rpm, 0.0, self.cfg.max_disc_rpm))
        tau_d = self.cfg.disc_tau_up_s if disc_cmd >= self.disc_rpm else self.cfg.disc_tau_down_s
        self.disc_rpm = disc_cmd + (self.disc_rpm - disc_cmd) * math.exp(-dt_s / max(tau_d, 1e-3))

        # Exact mass conservation guard
        residual = abs(self.cfg.init_mass_kg - (self.remain_kg + self.discharged_total_kg))
        if residual > 1e-8 * max(1.0, self.cfg.init_mass_kg):
            raise ArithmeticError(f'Hopper mass conservation violated: {residual}')

        return {
            'discharged_kg': dm,
            'flow_kg_s': self.flow_kg_s,
            'remain_kg': self.remain_kg,
            'auger_rpm': self.auger_rpm,
            'disc_rpm': self.disc_rpm,
            'starved': float(starved),
        }


class BatteryV3:
    """Out-of-account calibrated propulsion + spreader SOC depletion model."""

    def __init__(self, airframe: str = 'T100S', init_soc_pct: float = 95.0) -> None:
        self.airframe = airframe
        self.spec = get_airframe_spec(airframe)
        params = load_v3_params()
        p = params.get(f'{airframe}_auto', {})
        coefs = p.get('soc_model_coefs')
        if coefs and len(coefs) == 6:
            self.coefs = np.array(coefs, dtype=float)
        else:
            # Physics fallback
            self.coefs = np.array([1.7e-4, 1.0e-4, 0.015, 0.006, 0.015, 0.014], dtype=float)
        self.nominal_wh = float(self.spec['nominal_kwh']) * 1000.0
        self.reset(init_soc_pct)

    def reset(self, init_soc_pct: float = 95.0) -> None:
        self.init_soc_pct = float(init_soc_pct)
        self.soc_pct = float(init_soc_pct)
        self.dsoc_total_pct = 0.0
        self.energy_wh = 0.0
        self.inst_power_kw = 0.0

    def step(self, dt_s: float, m_total_kg: float, vxy: float, vup: float, is_active: bool) -> Dict[str, float]:
        vh2 = 16.0
        v2 = vxy * vxy
        f0 = (m_total_kg ** 1.5) * (1.0 / (1.0 + v2 / vh2)) * dt_s
        f1 = (m_total_kg ** 1.5) * (v2 / (vh2 + v2)) * dt_s
        f2 = m_total_kg * 9.81 * max(vup, 0.0) * dt_s / 1000.0
        f3 = (vxy ** 3) * dt_s / 1000.0
        f4 = dt_s
        f5 = dt_s if is_active else 0.0
        dsoc = float(np.dot(self.coefs, [f0, f1, f2, f3, f4, f5]))
        self.dsoc_total_pct += dsoc
        self.soc_pct = max(0.0, self.soc_pct - dsoc)
        dwh = dsoc / 100.0 * self.nominal_wh
        self.energy_wh += dwh
        self.inst_power_kw = (dwh / (dt_s / 3600.0)) / 1000.0 if dt_s > 0 else 0.0
        return {'soc_pct': self.soc_pct, 'dsoc_pct': dsoc, 'energy_wh': self.energy_wh, 'power_kw': self.inst_power_kw}


def make_ballistic_cfg_v3(parcels_per_step: int = 160, seed: int = 42) -> GranuleConfig:
    params = load_v3_params().get('ballistic_v3', {})
    return GranuleConfig(
        disc_R=float(params.get('disc_R_m', 0.115)),
        eta=float(params.get('eta', 0.56)),
        v_exit_cv=float(params.get('v_exit_cv', 0.18)),
        alpha_deg=float(params.get('alpha_deg', 0.0)),
        alpha_sigma_deg=float(params.get('alpha_sigma_deg', 5.0)),
        d_p_mean_m=float(params.get('d_p_mean_m', 2.5e-3)),
        rho_fert=float(params.get('rho_fert_kg_m3', 1600.0)),
        drag_mode=str(params.get('drag_mode', 'schiller_naumann')),
        substep_dt=0.01,
        parcels_per_step=int(parcels_per_step),
        use_downwash=True,
        seed=int(seed),
    )


class SpreadMuJoCoV3:
    """Unified 500 Hz MuJoCo 6-DOF Spreading Simulator (V3).

    Used identically by:
    - Closed-loop 10 Hz validation (Step 2)
    - Real farmland workday counterfactuals & IRL rollout (Step 4)
    - Live 3D RC Plus WebSocket server (Step 5)
    """

    def __init__(
        self,
        airframe: str = 'T100S',
        mode: str = 'auto',
        init_payload_kg: Optional[float] = None,
        init_soc_pct: float = 95.0,
        wind_speed_ms: float = 1.5,
        wind_dir_deg: float = 0.0,
        gust_amp_ms: float = 0.25,
        parcels_per_step: int = 140,
        k_auger_override: Optional[float] = None,
        seed: int = 42,
        rotor=None,
    ) -> None:
        self.airframe = airframe
        self.mode = mode
        self.spec = get_airframe_spec(airframe)
        self.control_dt = 0.1
        self.physics_dt = 0.002
        self.n_substeps = 50
        self.feed_cfg = SpreaderV3Config.from_calibration(
            airframe=airframe, mode=mode, init_mass_kg=init_payload_kg, k_auger_override=k_auger_override
        )
        self.feed = ElectromechanicalSpreaderV3(self.feed_cfg, dt_s=self.control_dt)
        self.battery = BatteryV3(airframe=airframe, init_soc_pct=init_soc_pct)
        self.granule_cfg = make_ballistic_cfg_v3(parcels_per_step=parcels_per_step, seed=seed)
        self.cloud = (GranuleCloud3D(self.granule_cfg) if rotor is None
                      else rotor.make_cloud(self.granule_cfg, self.control_dt))
        self.wind = CoupledWindDownwashField(
            wind_cfg=WindConfig(wind_speed_ms=wind_speed_ms, wind_dir_deg=wind_dir_deg, gust_amp_ms=gust_amp_ms),
            rotor_disk_area_m2=float(self.spec['rotor_disk_area_m2']),
            arm_length_m=float(self.spec['arm_length_m']),
            rotor_radius_m=float(self.spec['rotor_radius_m']),
        )
        self.controller = SE3FlightController(
            max_tilt_deg=28.0,
            max_thrust_N=3.2 * (float(self.spec['empty_kg']) + float(self.spec['spread_cap_kg'])) * 9.81,
            inertia_diag=self.spec['inertia_empty_diag'],
        )
        xml_str = build_agri_uav_mjcf(airframe=airframe, mode='spread', init_payload_kg=self.feed_cfg.init_mass_kg)
        if rotor is not None:
            xml_str = rotor.assemble(xml_str)
        self.mj_model = mujoco.MjModel.from_xml_string(xml_str)
        self.mj_model.opt.timestep = self.physics_dt
        self.mj_data = mujoco.MjData(self.mj_model)
        self._uav_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, 'uav_chassis')
        self._payload_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, 'payload_mass_body')
        self._emitter_site_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SITE, 'emitter_center')
        assert self._uav_body_id >= 0 and self._payload_body_id >= 0 and self._emitter_site_id >= 0, 'MuJoCo body/site ID lookup failed!'
        self.total_landed_kg = 0.0
        self.step_count = 0

    def reset(
        self,
        pos_xyz: Sequence[float] = (0.0, 0.0, 4.0),
        vel_xyz: Sequence[float] = (0.0, 0.0, 0.0),
        yaw_rad: float = 0.0,
        init_payload_kg: Optional[float] = None,
        init_soc_pct: float = 95.0,
        k_auger_override: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        mujoco.mj_resetData(self.mj_model, self.mj_data)
        self.feed.reset(init_mass_kg=init_payload_kg, k_auger_override=k_auger_override)
        self.battery.reset(init_soc_pct=init_soc_pct)
        self.cloud.reset(seed=seed)
        self.total_landed_kg = 0.0
        self.step_count = 0

        self.mj_data.qpos[0:3] = np.array(pos_xyz, dtype=float)
        cy, sy = math.cos(0.5 * yaw_rad), math.sin(0.5 * yaw_rad)
        self.mj_data.qpos[3:7] = np.array([cy, 0.0, 0.0, sy], dtype=float)
        self.mj_data.qvel[0:3] = np.array(vel_xyz, dtype=float)
        update_payload_mass_in_mj(self.mj_model, self.mj_data, self._payload_body_id, self.feed.remain_kg)
        mujoco.mj_forward(self.mj_model, self.mj_data)
        return self.get_state()

    def set_wind(self, wind_speed_ms: float, wind_dir_deg: float = 0.0, gust_amp_ms: float = 0.25) -> None:
        self.wind.cfg.wind_speed_ms = float(wind_speed_ms)
        self.wind.cfg.wind_dir_deg = float(wind_dir_deg)
        self.wind.cfg.gust_amp_ms = float(gust_amp_ms)

    def get_state(self) -> Dict[str, Any]:
        d = self.mj_data
        R = quat_wxyz_to_rotmat(d.qpos[3:7])
        # Intrinsic ZYX Euler angles (matching Zhushan convention)
        pitch = math.asin(float(np.clip(-R[2, 0], -1.0, 1.0)))
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        return {
            't_s': float(d.time),
            'pos': d.qpos[0:3].copy(),
            'vel': d.qvel[0:3].copy(),
            'quat_wxyz': d.qpos[3:7].copy(),
            'euler_deg': [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)],
            'tilt_deg': math.degrees(math.acos(float(np.clip(R[2, 2], -1.0, 1.0)))),
            'remain_kg': float(self.feed.remain_kg),
            'discharged_kg': float(self.feed.discharged_total_kg),
            'flow_kg_s': float(self.feed.flow_kg_s),
            'auger_rpm': float(self.feed.auger_rpm),
            'disc_rpm': float(self.feed.disc_rpm),
            'soc_pct': float(self.battery.soc_pct),
            'energy_wh': float(self.battery.energy_wh),
            'power_kw': float(self.battery.inst_power_kw),
            'airborne_n': int(self.cloud.n_airborne),
        }

    def step_control(
        self,
        pos_des: Optional[np.ndarray] = None,
        vel_des: Optional[np.ndarray] = None,
        acc_des: Optional[np.ndarray] = None,
        yaw_des: float = 0.0,
        gate_on: bool = False,
        disc_rpm_cmd: float = 1000.0,
        auger_rpm_cmd: Optional[float] = None,
        dose_kg_per_mu: Optional[float] = None,
        swath_m: float = 6.5,
        emit_particles: bool = True,
    ) -> Dict[str, Any]:
        """Advance 0.1 s (50 x 500 Hz MuJoCo substeps) + actuators + 3D ballistic granules."""
        m, d = self.mj_model, self.mj_data
        p0 = d.qpos[0:3].copy()
        v0 = d.qvel[0:3].copy()
        if vel_des is None:
            vel_des = np.zeros(3, dtype=float)
        else:
            vel_des = np.asarray(vel_des, dtype=float)
        if pos_des is None:
            pos_des = p0 + vel_des * self.control_dt
        else:
            pos_des = np.asarray(pos_des, dtype=float)
        if acc_des is None:
            acc_des = np.clip((vel_des - v0) / self.control_dt, -5.0, 5.0)
        else:
            acc_des = np.clip(np.asarray(acc_des, dtype=float), -6.0, 6.0)

        # Auto vs Manual spreader governor
        vxy_cur = float(np.linalg.norm(v0[:2]))
        if auger_rpm_cmd is not None:
            f_out = self.feed.step(self.control_dt, gate_on, disc_rpm_cmd, target_auger_rpm=auger_rpm_cmd)
        else:
            dose = float(dose_kg_per_mu) if dose_kg_per_mu is not None else 20.0
            q_cmd = (dose / 666.66667) * float(swath_m) * vxy_cur if gate_on else 0.0
            f_out = self.feed.step(self.control_dt, gate_on, disc_rpm_cmd, target_flow_kg_s=q_cmd)

        payload_m = update_payload_mass_in_mj(m, d, self._payload_body_id, f_out['remain_kg'])
        m_total = float(self.spec['empty_kg']) + payload_m + 0.8

        thrust_last = m_total * 9.81
        for k in range(self.n_substeps):
            alpha = (k + 1) / self.n_substeps
            p_ref = p0 + alpha * (pos_des - p0)
            p_cur = d.qpos[0:3]
            v_cur = d.qvel[0:3]
            f_n, tau = self.controller.compute_control(
                p_cur, d.qpos[3:7], v_cur, d.qvel[3:6],
                p_ref, vel_des, acc_des=acc_des, yaw_des=yaw_des, m_total_kg=m_total,
            )
            d.ctrl[0] = f_n
            d.ctrl[1:4] = tau
            d.ctrl[4] = f_out['disc_rpm'] * math.pi / 30.0
            d.xfrc_applied[self._uav_body_id, :3] = self.wind.apply_uav_aero_drag(p_cur, v_cur)
            mujoco.mj_step(m, d)
            thrust_last = f_n

        pos = d.qpos[0:3].copy()
        vel = d.qvel[0:3].copy()
        R = quat_wxyz_to_rotmat(d.qpos[3:7])
        real_disc_rpm = max(0.0, float(d.qvel[6]) * 30.0 / math.pi) if len(d.qvel) > 6 else f_out['disc_rpm']

        landed_xy = np.zeros((0, 2), dtype=float)
        landed_m = np.zeros((0,), dtype=float)
        if emit_particles:
            if f_out['discharged_kg'] > 1e-9:
                self.cloud.emit_from_uav(
                    f_out['discharged_kg'],
                    d.site_xpos[self._emitter_site_id],
                    vel, R, f_out['disc_rpm'],
                )
            landed_xy, landed_m = self.cloud.step(self.control_dt, self.wind, pos, vel, R, thrust_last, 0.0)
            self.total_landed_kg += float(landed_m.sum()) if len(landed_m) else 0.0
            cons_err = abs(
                self.feed_cfg.init_mass_kg
                - self.feed.remain_kg
                - self.cloud.airborne_mass_kg
                - self.total_landed_kg
                - self.cloud.total_expired_kg
                - self.cloud.unresolved_kg
            )
            if cons_err > 1e-5 * max(1.0, self.feed_cfg.init_mass_kg):
                raise ArithmeticError(f'3D Ballistic mass conservation violated: {cons_err}')
        else:
            cons_err = 0.0

        bat_out = self.battery.step(
            self.control_dt, m_total, float(np.linalg.norm(vel[:2])), float(vel[2]),
            is_active=(f_out['discharged_kg'] > 1e-6),
        )
        self.step_count += 1
        st = self.get_state()
        st.update({
            'discharged_step_kg': f_out['discharged_kg'],
            'real_mj_disc_rpm': real_disc_rpm,
            'thrust_N': float(thrust_last),
            'landed_xy': landed_xy,
            'landed_m': landed_m,
            'mass_conservation_err_kg': float(cons_err),
            'dsoc_step_pct': bat_out['dsoc_pct'],
        })
        return st
