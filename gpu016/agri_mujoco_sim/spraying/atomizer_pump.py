"""10Hz-Calibrated Dual-Pump Flow Dynamics & Centrifugal Rotary Nozzle Atomization Model."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np

from core.airframes import get_airframe_spec


def centrifugal_vmd_um(nozzle_rpm: float, flow_per_nozzle_l_min: float) -> float:
    """Empirical centrifugal disc VMD (Dv50, um) anchored to Zhu, He, Wang et al. (2024, R^2=0.965)."""
    rpm = float(np.clip(nozzle_rpm, 4000.0, 20000.0))
    q = float(np.clip(flow_per_nozzle_l_min, 0.2, 12.0))
    dv50 = -0.00697 * rpm + 20.23 * min(q, 6.0) + 164.60 + 6.5 * max(0.0, q - 6.0)
    return float(np.clip(dv50, 55.0, 420.0))


def sample_rosin_rammler_um(
    rng: np.random.Generator,
    dv50_um: float,
    n: int,
    spread_q: float = 2.65,
) -> np.ndarray:
    """Sample volume-weighted droplet diameters (um) from Rosin-Rammler distribution with exact Dv50."""
    x_char = dv50_um / (math.log(2.0) ** (1.0 / spread_q))
    u = rng.uniform(0.005, 0.995, size=n)
    d = x_char * ((-np.log(1.0 - u)) ** (1.0 / spread_q))
    return np.clip(d, 20.0, 700.0)


@dataclass
class SprayActuatorConfig:
    airframe: str = 'T100S'
    init_tank_kg: float = 75.0
    liquid_density_kg_l: float = 1.0
    n_nozzles: int = 4
    max_flow_l_min: float = 40.0
    default_flow_l_min: float = 20.0
    tau_pump_rise_s: float = 0.8
    tau_pump_fall_s: float = 0.35
    tau_nozzle_s: float = 0.45
    default_nozzle_rpm: float = 11000.0
    min_nozzle_rpm: float = 5000.0
    max_nozzle_rpm: float = 18000.0
    k_mass_per_pump_rpm: float = 8.5e-5

    @classmethod
    def from_airframe(cls, airframe: str, init_tank_kg: float | None = None) -> 'SprayActuatorConfig':
        spec = get_airframe_spec(airframe)
        sp = spec['sprayer']
        cap = float(spec['spray_cap_kg'])
        return cls(
            airframe=airframe,
            init_tank_kg=float(init_tank_kg) if init_tank_kg is not None else min(75.0, 0.90 * cap),
            n_nozzles=int(sp['n_nozzles']),
            max_flow_l_min=float(sp['max_flow_l_min']),
            default_flow_l_min=float(sp['default_flow_l_min']),
            tau_pump_rise_s=float(sp['tau_pump_rise_s']),
            tau_pump_fall_s=float(sp['tau_pump_fall_s']),
            default_nozzle_rpm=float(sp['default_nozzle_rpm']),
            min_nozzle_rpm=float(sp['min_nozzle_rpm']),
            max_nozzle_rpm=float(sp['max_nozzle_rpm']),
            k_mass_per_pump_rpm=float(sp['k_mass_per_pump_rpm_kg_s']),
        )


class PumpAtomizerDynamics:
    """First-order dual-pump + rotary atomizer dynamics with strict liquid mass conservation."""

    def __init__(self, cfg: SprayActuatorConfig) -> None:
        self.cfg = cfg
        self.remain_kg = float(cfg.init_tank_kg)
        self.sprayed_total_kg = 0.0
        self.flow_l_min = 0.0
        self.nozzle_rpm = float(cfg.default_nozzle_rpm)
        self.pump_rpm = 0.0

    def reset(self, init_tank_kg: float | None = None) -> None:
        if init_tank_kg is not None:
            self.cfg.init_tank_kg = float(init_tank_kg)
        self.remain_kg = float(self.cfg.init_tank_kg)
        self.sprayed_total_kg = 0.0
        self.flow_l_min = 0.0
        self.nozzle_rpm = float(self.cfg.default_nozzle_rpm)
        self.pump_rpm = 0.0

    def step(
        self,
        dt_s: float,
        target_flow_l_min: float,
        target_nozzle_rpm: float,
    ) -> Dict[str, float]:
        if dt_s <= 0.0:
            return {
                'discharged_kg': 0.0,
                'flow_l_min': self.flow_l_min,
                'remain_kg': self.remain_kg,
                'nozzle_rpm': self.nozzle_rpm,
                'pump_rpm': self.pump_rpm,
                'dv50_um': centrifugal_vmd_um(self.nozzle_rpm, max(0.5, self.flow_l_min / self.cfg.n_nozzles)),
                'starved': 0.0,
            }

        q_cmd = float(max(0.0, min(target_flow_l_min, self.cfg.max_flow_l_min)))
        if self.remain_kg <= 1e-9:
            q_cmd = 0.0

        tau = self.cfg.tau_pump_rise_s if q_cmd >= self.flow_l_min else self.cfg.tau_pump_fall_s
        q_old = self.flow_l_min
        q_new = q_cmd if tau <= 1e-6 else (q_cmd + (q_old - q_cmd) * math.exp(-dt_s / tau))

        dm_req = 0.5 * (q_old + q_new) * (self.cfg.liquid_density_kg_l / 60.0) * dt_s
        starved = dm_req > self.remain_kg
        dm = min(self.remain_kg, max(0.0, dm_req))
        if starved:
            q_new = 0.0

        self.remain_kg -= dm
        self.sprayed_total_kg += dm
        self.flow_l_min = q_new
        self.pump_rpm = (q_new * self.cfg.liquid_density_kg_l / 60.0) / max(self.cfg.k_mass_per_pump_rpm, 1e-8)

        rpm_cmd = float(np.clip(target_nozzle_rpm, self.cfg.min_nozzle_rpm, self.cfg.max_nozzle_rpm))
        self.nozzle_rpm = rpm_cmd + (self.nozzle_rpm - rpm_cmd) * math.exp(-dt_s / max(0.05, self.cfg.tau_nozzle_s))

        dv50 = centrifugal_vmd_um(self.nozzle_rpm, max(0.5, self.flow_l_min / max(self.cfg.n_nozzles, 1)))
        residual = self.cfg.init_tank_kg - (self.remain_kg + self.sprayed_total_kg)
        if abs(residual) > 1e-9 * max(1.0, self.cfg.init_tank_kg):
            raise ArithmeticError(f'Tank mass conservation violated: residual={residual}')

        return {
            'discharged_kg': dm,
            'flow_l_min': self.flow_l_min,
            'remain_kg': self.remain_kg,
            'nozzle_rpm': self.nozzle_rpm,
            'pump_rpm': self.pump_rpm,
            'dv50_um': dv50,
            'starved': 1.0 if starved else 0.0,
        }
