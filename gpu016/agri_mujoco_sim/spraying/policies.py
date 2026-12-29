"""Pluggable Crop Protection Spraying Policies (Standard DJI Uniform vs Wind/VPD Drift-Mitigation)."""
from __future__ import annotations

import numpy as np


class BaseSprayPolicy:
    name: str = 'base_spray'

    def reset(self, scene, env_info: dict) -> None:
        pass

    def act(self, obs_dict: dict) -> np.ndarray:
        raise NotImplementedError


class UniformSprayPolicy(BaseSprayPolicy):
    """Standard DJI Agras speed-linked constant-RPM spraying policy."""
    name: str = 'dji_uniform_spray'

    def __init__(self, target_l_per_mu: float = 2.5, swath_m: float = 8.0, nozzle_rpm_ratio: float = 0.55) -> None:
        self.target_l_per_mu = float(target_l_per_mu)
        self.swath_m = float(swath_m)
        self.nozzle_rpm_ratio = float(nozzle_rpm_ratio)

    def act(self, obs_dict: dict) -> np.ndarray:
        if obs_dict.get('seg_kind') != 'pass':
            return np.array([0.5, 0.0, 0.0, self.nozzle_rpm_ratio], dtype=np.float32)
        vxy = float(obs_dict.get('vxy_ms', 4.5))
        max_flow = float(obs_dict.get('max_flow_l_min', 40.0))
        q_l_min = (self.target_l_per_mu / 666.6667) * self.swath_m * max(vxy, 1.0) * 60.0
        return np.array([0.5, 0.0, float(np.clip(q_l_min / max(max_flow, 0.1), 0.0, 1.0)), self.nozzle_rpm_ratio], dtype=np.float32)


class DriftMitigationAdaptivePolicy(BaseSprayPolicy):
    """Wind-, VPD-, and Boundary-Adaptive Spray Control Policy."""
    name: str = 'drift_mitigation_adaptive'

    def __init__(self, target_l_per_mu: float = 2.5, swath_m: float = 8.0) -> None:
        self.target_l_per_mu = float(target_l_per_mu)
        self.swath_m = float(swath_m)

    def act(self, obs_dict: dict) -> np.ndarray:
        if obs_dict.get('seg_kind') != 'pass':
            return np.array([0.5, 0.0, 0.0, 0.25], dtype=np.float32)

        in_crop = bool(obs_dict.get('pred_in_crop', True))
        d_bund = float(obs_dict.get('pred_dist_to_bund_m', 20.0))
        w_speed = float(np.hypot(*obs_dict.get('wind_xy', (0.0, 0.0))))
        rh_pct = float(obs_dict.get('rh_pct', 65.0))
        vxy = float(obs_dict.get('vxy_ms', 4.5))
        max_flow = float(obs_dict.get('max_flow_l_min', 40.0))

        drift_risk = float(np.clip(0.22 * w_speed + 0.008 * max(0.0, 75.0 - rh_pct), 0.0, 1.0))
        nozzle_rpm_ratio = float(np.clip(0.55 - 0.42 * drift_risk, 0.12, 0.60))
        alt_delta = float(np.clip(-0.55 * drift_risk, -0.65, 0.0))

        if (not in_crop) or d_bund < 1.8:
            return np.array([0.5, alt_delta, 0.0, nozzle_rpm_ratio], dtype=np.float32)

        q_l_min = (self.target_l_per_mu / 666.6667) * self.swath_m * max(vxy, 1.0) * 60.0
        if d_bund < 0.5 * self.swath_m:
            q_l_min *= float(np.clip(d_bund / (0.5 * self.swath_m), 0.35, 1.0))
        return np.array([0.5, alt_delta, float(np.clip(q_l_min / max(max_flow, 0.1), 0.0, 1.0)), nozzle_rpm_ratio], dtype=np.float32)
