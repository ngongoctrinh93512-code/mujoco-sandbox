"""3D Coupled Atmospheric Boundary Layer Wind + Live MuJoCo Rotor Downwash Velocity Field."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

RHO_AIR = 1.225


@dataclass
class WindConfig:
    wind_speed_ms: float = 1.5
    wind_dir_deg: float = 0.0
    z_ref_m: float = 2.0
    z0_roughness_m: float = 0.05
    gust_amp_ms: float = 0.4
    gust_tau_s: float = 3.0
    seed: int = 42


class CoupledWindDownwashField:
    """Vectorized 3D wind + rotor downwash evaluator for UAV aerodynamics and particle/droplet clouds."""

    def __init__(
        self,
        wind_cfg: Optional[WindConfig] = None,
        rotor_disk_area_m2: float = 6.514,
        arm_length_m: float = 1.25,
        rotor_radius_m: float = 0.72,
    ) -> None:
        self.cfg = wind_cfg or WindConfig()
        self.rotor_disk_area_m2 = float(rotor_disk_area_m2)
        self.arm_length_m = float(arm_length_m)
        self.rotor_radius_m = float(rotor_radius_m)
        self.r_wake_0 = math.sqrt(self.rotor_disk_area_m2 / math.pi)
        self._rng = np.random.default_rng(self.cfg.seed)
        self._gust_vec = np.zeros(3, dtype=np.float64)
        self._last_t = 0.0

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.cfg.seed = int(seed)
        self._rng = np.random.default_rng(self.cfg.seed)
        self._gust_vec[:] = 0.0
        self._last_t = 0.0

    def set_wind(self, wind_speed_ms: float, wind_dir_deg: Optional[float] = None, gust_amp_ms: Optional[float] = None) -> None:
        self.cfg.wind_speed_ms = max(0.0, float(wind_speed_ms))
        if wind_dir_deg is not None:
            self.cfg.wind_dir_deg = float(wind_dir_deg)
        if gust_amp_ms is not None:
            self.cfg.gust_amp_ms = max(0.0, float(gust_amp_ms))

    def step_gust(self, dt: float) -> np.ndarray:
        if dt <= 0.0 or self.cfg.gust_amp_ms <= 0.0:
            return self._gust_vec
        tau = max(0.2, self.cfg.gust_tau_s)
        alpha = math.exp(-dt / tau)
        sigma = self.cfg.gust_amp_ms * math.sqrt(max(0.0, 1.0 - alpha * alpha))
        noise = self._rng.normal(0.0, [sigma, sigma, 0.35 * sigma])
        self._gust_vec = alpha * self._gust_vec + noise
        self._last_t += dt
        return self._gust_vec

    def ambient_wind_at_z(self, z_m: np.ndarray | float) -> np.ndarray:
        z_arr = np.asarray(z_m, dtype=np.float64)
        scalar = z_arr.ndim == 0
        z_clip = np.maximum(z_arr, self.cfg.z0_roughness_m * 1.5)
        denom = math.log(max(self.cfg.z_ref_m, 0.2) / self.cfg.z0_roughness_m)
        prof = np.log(z_clip / self.cfg.z0_roughness_m) / max(denom, 0.2)
        prof = np.clip(prof, 0.15, 2.2)
        rad = math.radians(self.cfg.wind_dir_deg)
        wx = self.cfg.wind_speed_ms * math.cos(rad) * prof + self._gust_vec[0]
        wy = self.cfg.wind_speed_ms * math.sin(rad) * prof + self._gust_vec[1]
        wz = np.full_like(wx, self._gust_vec[2], dtype=np.float64)
        out = np.stack([wx, wy, wz], axis=-1)
        return out if not scalar else out.reshape(3)

    def induced_velocity_hover(self, thrust_N: float) -> float:
        return math.sqrt(max(thrust_N, 10.0) / (2.0 * RHO_AIR * max(self.rotor_disk_area_m2, 0.5)))

    def query_field_vectorized(
        self,
        pts_xyz: np.ndarray,
        uav_pos: Sequence[float],
        uav_vel: Sequence[float],
        uav_R: np.ndarray,
        thrust_N: float,
        canopy_height_m: float = 0.0,
    ) -> np.ndarray:
        pts = np.asarray(pts_xyz, dtype=np.float64)
        if pts.size == 0:
            return np.zeros((0, 3), dtype=np.float64)

        w_amb = self.ambient_wind_at_z(pts[:, 2])
        if canopy_height_m > 0.05:
            in_can = pts[:, 2] < canopy_height_m
            if np.any(in_can):
                frac = np.clip(pts[in_can, 2] / canopy_height_m, 0.0, 1.0)
                w_amb[in_can] *= np.exp(-2.2 * (1.0 - frac))[:, None]

        up = np.asarray(uav_pos, dtype=np.float64).reshape(3)
        uv = np.asarray(uav_vel, dtype=np.float64).reshape(3)
        v_h = self.induced_velocity_hover(thrust_N)

        w_uav = self.ambient_wind_at_z(float(max(up[2], 0.5)))
        v_air_xy = uv[:2] - w_uav[:2]
        v_air_horiz = float(np.hypot(v_air_xy[0], v_air_xy[1]))
        v_i = v_h / math.sqrt(1.0 + (v_air_horiz / max(v_h, 1.0)) ** 2)
        w0 = 1.75 * v_i

        dz = up[2] - pts[:, 2]
        below = dz > 0.0
        if not np.any(below):
            return w_amb

        dz_b = dz[below]
        body_down = -uav_R[:, 2]
        skew_xy = (w_uav[:2] - uv[:2]) / max(w0, 2.0)
        cx = up[0] + dz_b * (body_down[0] / max(-body_down[2], 0.5) + 0.55 * skew_xy[0])
        cy = up[1] + dz_b * (body_down[1] / max(-body_down[2], 0.5) + 0.55 * skew_xy[1])

        dx = pts[below, 0] - cx
        dy = pts[below, 1] - cy
        r = np.hypot(dx, dy)

        r_jet = self.r_wake_0 + 0.16 * dz_b
        axial_decay = (self.r_wake_0 / r_jet) ** 1.05
        gauss = np.exp(-1.35 * (r / r_jet) ** 2)

        z_b = np.maximum(pts[below, 2], 0.02)
        z_ge = max(1.0, 1.15 * self.r_wake_0)
        ge_factor = np.clip(z_b / z_ge, 0.0, 1.0)
        w_down = -w0 * axial_decay * gauss * np.sqrt(ge_factor)

        wall_jet_mag = 0.65 * w0 * axial_decay * (1.0 - ge_factor) * (r / r_jet) * np.exp(-0.55 * (r / r_jet) ** 2)
        vortex_up = 0.14 * w0 * axial_decay * np.exp(-4.0 * ((r / r_jet) - 1.38) ** 2) * (1.0 - 0.5 * ge_factor)

        inv_r = 1.0 / np.maximum(r, 1e-4)
        ux_dw = wall_jet_mag * dx * inv_r
        uy_dw = wall_jet_mag * dy * inv_r
        uz_dw = w_down + vortex_up

        if canopy_height_m > 0.05:
            in_can_b = pts[below, 2] < canopy_height_m
            if np.any(in_can_b):
                frac_c = np.clip(pts[below, 2][in_can_b] / canopy_height_m, 0.0, 1.0)
                atten = np.exp(-1.35 * (1.0 - frac_c))
                ux_dw[in_can_b] *= atten
                uy_dw[in_can_b] *= atten
                uz_dw[in_can_b] *= atten

        w_amb[below, 0] += ux_dw
        w_amb[below, 1] += uy_dw
        w_amb[below, 2] += uz_dw
        return w_amb

    def apply_uav_aero_drag(
        self,
        uav_pos: Sequence[float],
        uav_vel: Sequence[float],
        cd_area_xy: float = 0.85,
        cd_area_z: float = 1.40,
    ) -> np.ndarray:
        w = self.ambient_wind_at_z(float(max(uav_pos[2], 0.3)))
        v_rel = np.asarray(uav_vel, dtype=np.float64) - w
        v_xy = float(np.hypot(v_rel[0], v_rel[1]))
        fx = -0.5 * RHO_AIR * cd_area_xy * v_xy * v_rel[0]
        fy = -0.5 * RHO_AIR * cd_area_xy * v_xy * v_rel[1]
        fz = -0.5 * RHO_AIR * cd_area_z * abs(v_rel[2]) * v_rel[2]
        return np.array([fx, fy, fz], dtype=np.float64)
