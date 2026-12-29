"""3D Coupled MuJoCo-Lagrangian Droplet Transport, Ranz-Marshall Evaporation & 3-Layer Canopy Interception."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .atomizer_pump import sample_rosin_rammler_um

G = 9.81
RHO_AIR = 1.225
MU_AIR = 1.81e-5
RHO_WATER = 1000.0
D_VAPOR = 2.42e-5
M_WATER = 0.018015
R_GAS = 8.3145
SC_AIR = MU_AIR / (RHO_AIR * D_VAPOR)


def saturation_vapor_pressure_pa(temp_c: float) -> float:
    return 610.94 * math.exp((17.625 * temp_c) / (temp_c + 243.04))


@dataclass
class CanopyProfile:
    height_m: float = 0.90
    lai: float = 3.5
    extinction_k: float = 0.62
    downwash_penetration_gain: float = 0.045


@dataclass
class DropletConfig:
    temp_c: float = 26.0
    rh_pct: float = 65.0
    min_evap_diam_um: float = 15.0
    rosin_rammler_q: float = 2.65
    v_sheet_exit_ms: float = 4.2
    turbulence_intensity: float = 0.16
    substep_dt: float = 0.01
    max_flight_s: float = 10.0
    parcels_per_nozzle_step: int = 35
    seed: int = 42


class DropletCloud3D:
    """Vectorized 3D Lagrangian droplet cloud with evaporation, downwash, turbulence, and 3-layer canopy."""

    def __init__(self, cfg: Optional[DropletConfig] = None, canopy: Optional[CanopyProfile] = None) -> None:
        self.cfg = cfg or DropletConfig()
        self.canopy = canopy or CanopyProfile()
        self._rng = np.random.default_rng(self.cfg.seed)
        self.reset()

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.cfg.seed = int(seed)
        self._rng = np.random.default_rng(self.cfg.seed)
        self.pos = np.zeros((0, 3), dtype=np.float64)
        self.vel = np.zeros((0, 3), dtype=np.float64)
        self.mass = np.zeros((0,), dtype=np.float64)
        self.d_m = np.zeros((0,), dtype=np.float64)
        self.age = np.zeros((0,), dtype=np.float64)

        self.total_emitted_kg = 0.0
        self.canopy_upper_kg = 0.0
        self.canopy_mid_kg = 0.0
        self.canopy_lower_kg = 0.0
        self.ground_landed_kg = 0.0
        self.evaporated_kg = 0.0
        self.airborne_drift_escaped_kg = 0.0

    @property
    def airborne_mass_kg(self) -> float:
        return float(self.mass.sum()) if self.mass.size else 0.0

    @property
    def n_airborne(self) -> int:
        return int(self.mass.size)

    def _evap_coeff_base(self) -> float:
        t_k = self.cfg.temp_c + 273.15
        p_sat = saturation_vapor_pressure_pa(self.cfg.temp_c)
        rh = float(np.clip(self.cfg.rh_pct / 100.0, 0.05, 0.995))
        dp_v = p_sat * (1.0 - rh)
        return 8.0 * (D_VAPOR * M_WATER / (RHO_WATER * R_GAS * t_k)) * dp_v * 0.62

    def emit_from_nozzles(
        self,
        discharged_kg: float,
        nozzle_positions_world: Sequence[Sequence[float]],
        uav_vel_world: Sequence[float],
        uav_R: np.ndarray,
        dv50_um: float,
        active_nozzle_mask: Optional[Sequence[bool]] = None,
    ) -> int:
        if discharged_kg <= 1e-9 or not nozzle_positions_world:
            return 0
        nz_list = list(nozzle_positions_world)
        if active_nozzle_mask is not None:
            nz_list = [p for p, ok in zip(nz_list, active_nozzle_mask) if ok]
        if not nz_list:
            return 0

        n_per = int(self.cfg.parcels_per_nozzle_step)
        n_tot = n_per * len(nz_list)
        p0 = np.vstack([np.repeat(np.asarray(npos, dtype=np.float64).reshape(1, 3), n_per, axis=0) for npos in nz_list])

        phi = self._rng.uniform(0.0, 2.0 * math.pi, size=n_tot)
        elev = np.deg2rad(self._rng.normal(-12.0, 8.0, size=n_tot))
        v_s = self.cfg.v_sheet_exit_ms * np.clip(self._rng.normal(1.0, 0.15, size=n_tot), 0.3, 1.8)
        v_body = np.column_stack([
            v_s * np.cos(elev) * np.cos(phi),
            v_s * np.cos(elev) * np.sin(phi),
            v_s * np.sin(elev),
        ])
        v0 = np.asarray(uav_vel_world, dtype=np.float64).reshape(1, 3) + (v_body @ uav_R.T)

        d_um = sample_rosin_rammler_um(self._rng, dv50_um, n_tot, spread_q=self.cfg.rosin_rammler_q)
        d_m = d_um * 1e-6
        pm = np.full(n_tot, discharged_kg / n_tot, dtype=np.float64)

        self.pos = np.vstack([self.pos, p0]) if self.pos.size else p0
        self.vel = np.vstack([self.vel, v0]) if self.vel.size else v0
        self.mass = np.concatenate([self.mass, pm]) if self.mass.size else pm
        self.d_m = np.concatenate([self.d_m, d_m]) if self.d_m.size else d_m
        self.age = np.concatenate([self.age, np.zeros(n_tot, dtype=np.float64)]) if self.age.size else np.zeros(n_tot, dtype=np.float64)
        self.total_emitted_kg += float(discharged_kg)
        return n_tot

    def step(
        self,
        dt_s: float,
        wind_downwash: Any = None,
        uav_pos: Optional[Sequence[float]] = None,
        uav_vel: Optional[Sequence[float]] = None,
        uav_R: Optional[np.ndarray] = None,
        thrust_N: float = 0.0,
        crop_geom: Any = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.pos.shape[0] == 0 or dt_s <= 0.0:
            return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)

        n_sub = max(1, int(math.ceil(dt_s / self.cfg.substep_dt)))
        h = dt_s / n_sub
        k_evap_0 = self._evap_coeff_base()
        h_can = float(self.canopy.height_m)
        lai = float(self.canopy.lai)
        k_ext = float(self.canopy.extinction_k)
        d_min_m = self.cfg.min_evap_diam_um * 1e-6

        dep_xy_parts = []
        dep_m_parts = []

        for _ in range(n_sub):
            n_cur = self.pos.shape[0]
            if n_cur == 0:
                break

            if wind_downwash is not None:
                if uav_pos is not None and uav_R is not None and thrust_N > 10.0:
                    v_air = wind_downwash.query_field_vectorized(
                        self.pos, uav_pos, uav_vel if uav_vel is not None else (0.0, 0.0, 0.0),
                        uav_R, thrust_N, canopy_height_m=h_can,
                    )
                else:
                    v_air = wind_downwash.ambient_wind_at_z(self.pos[:, 2])
            else:
                v_air = np.zeros_like(self.vel)

            if self.cfg.turbulence_intensity > 0.0:
                v_air_mag = np.maximum(np.linalg.norm(v_air, axis=1, keepdims=True), 0.5)
                sigma_u = self.cfg.turbulence_intensity * v_air_mag
                v_air = v_air + self._rng.normal(0.0, 1.0, size=(n_cur, 3)) * sigma_u * math.sqrt(h / 0.05)

            v_rel = self.vel - v_air
            speed = np.linalg.norm(v_rel, axis=1)
            re = np.maximum(RHO_AIR * speed * self.d_m / MU_AIR, 1e-4)
            f_sn = np.where(re < 1000.0, 1.0 + 0.15 * (re ** 0.687), (0.44 / 24.0) * re)
            tau_p = (RHO_WATER * (self.d_m ** 2)) / (18.0 * MU_AIR * f_sn)
            exp_f = np.exp(-h / np.maximum(tau_p, 1e-6))
            v_eq = v_air.copy()
            v_eq[:, 2] -= G * tau_p
            prev_pos = self.pos.copy()
            self.vel = v_eq + (self.vel - v_eq) * exp_f[:, None]
            self.pos = prev_pos + self.vel * h
            self.age += h

            if k_evap_0 > 0.0:
                sh_factor = 1.0 + 0.30 * np.sqrt(re) * (SC_AIR ** (1.0 / 3.0))
                d2_old = self.d_m ** 2
                d2_new = np.maximum(0.0, d2_old - k_evap_0 * sh_factor * h)
                d_new = np.sqrt(d2_new)
                mass_ratio = np.where(d2_old > 1e-18, (d_new / np.maximum(self.d_m, 1e-9)) ** 3, 0.0)
                dm_evap = self.mass * (1.0 - mass_ratio)
                self.evaporated_kg += float(dm_evap.sum())
                self.mass *= mass_ratio
                self.d_m = d_new

            evap_gone = self.d_m <= d_min_m
            if np.any(evap_gone):
                self.evaporated_kg += float(self.mass[evap_gone].sum())

            intercepted = np.zeros(n_cur, dtype=bool)
            if h_can > 0.05 and lai > 0.1:
                in_can = (~evap_gone) & (self.pos[:, 2] > 0.0) & (self.pos[:, 2] < h_can)
                if np.any(in_can):
                    dz_step = np.maximum(0.0, prev_pos[in_can, 2] - self.pos[in_can, 2])
                    w_down_mag = np.maximum(0.0, -v_air[in_can, 2])
                    k_eff = k_ext / (1.0 + self.canopy.downwash_penetration_gain * w_down_mag)
                    p_hit = 1.0 - np.exp(-k_eff * (lai / h_can) * dz_step)
                    u_draw = self._rng.uniform(0.0, 1.0, size=int(in_can.sum()))
                    hit_local = u_draw < p_hit
                    if np.any(hit_local):
                        idx_can = np.where(in_can)[0][hit_local]
                        intercepted[idx_can] = True
                        z_hit = self.pos[idx_can, 2]
                        m_hit = self.mass[idx_can]
                        u_m = z_hit >= (2.0 / 3.0) * h_can
                        m_m = (z_hit >= (1.0 / 3.0) * h_can) & (~u_m)
                        l_m = (~u_m) & (~m_m)
                        self.canopy_upper_kg += float(m_hit[u_m].sum())
                        self.canopy_mid_kg += float(m_hit[m_m].sum())
                        self.canopy_lower_kg += float(m_hit[l_m].sum())
                        dep_xy_parts.append(self.pos[idx_can, :2].copy())
                        dep_m_parts.append(m_hit.copy())

            hit_ground = (~evap_gone) & (~intercepted) & (self.pos[:, 2] <= 0.0)
            if np.any(hit_ground):
                z0 = prev_pos[hit_ground, 2]
                z1 = self.pos[hit_ground, 2]
                frac = np.clip(z0 / np.maximum(z0 - z1, 1e-9), 0.0, 1.0)
                xy_g = prev_pos[hit_ground, :2] + frac[:, None] * (self.pos[hit_ground, :2] - prev_pos[hit_ground, :2])
                m_g = self.mass[hit_ground]
                self.ground_landed_kg += float(m_g.sum())
                dep_xy_parts.append(xy_g)
                dep_m_parts.append(m_g.copy())

            escaped = (~evap_gone) & (~intercepted) & (~hit_ground) & (self.age >= self.cfg.max_flight_s)
            if np.any(escaped):
                self.airborne_drift_escaped_kg += float(self.mass[escaped].sum())

            keep = (~evap_gone) & (~intercepted) & (~hit_ground) & (~escaped)
            if not np.all(keep):
                self.pos = self.pos[keep]
                self.vel = self.vel[keep]
                self.mass = self.mass[keep]
                self.d_m = self.d_m[keep]
                self.age = self.age[keep]

        if dep_xy_parts:
            return np.vstack(dep_xy_parts), np.concatenate(dep_m_parts)
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    def canopy_summary(self) -> Dict[str, float]:
        tot_dep = self.canopy_upper_kg + self.canopy_mid_kg + self.canopy_lower_kg + self.ground_landed_kg
        tot_em = max(self.total_emitted_kg, 1e-9)
        can_tot = self.canopy_upper_kg + self.canopy_mid_kg + self.canopy_lower_kg
        return {
            'total_emitted_kg': round(self.total_emitted_kg, 4),
            'canopy_upper_pct': round(100.0 * self.canopy_upper_kg / tot_em, 2),
            'canopy_mid_pct': round(100.0 * self.canopy_mid_kg / tot_em, 2),
            'canopy_lower_pct': round(100.0 * self.canopy_lower_kg / tot_em, 2),
            'canopy_total_pct': round(100.0 * can_tot / tot_em, 2),
            'ground_pct': round(100.0 * self.ground_landed_kg / tot_em, 2),
            'evaporated_pct': round(100.0 * self.evaporated_kg / tot_em, 2),
            'airborne_drift_escaped_pct': round(100.0 * self.airborne_drift_escaped_kg / tot_em, 2),
            'penetration_lower_to_upper_ratio': round(self.canopy_lower_kg / max(self.canopy_upper_kg, 1e-9), 3),
            'total_deposited_kg': round(tot_dep, 4),
        }
