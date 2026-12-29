"""3D Centrifugal Granule Ballistics Coupled to Live MuJoCo 6-DOF UAV State & Downwash/Wind.

Migrated directly from Mac `撒肥代码数据整合包_20261207/01_数学物理模型/01_参数化颗粒弹道/particle_model.py`
and `02_Blender粒子物理/legacy_fall_corrected.py`:
  - Preserves exact calibrated DJI anchor (H=3m, 1100rpm, eta=0.60, v_exit_cv=0.15, alpha_sigma=5deg
    -> effective_width_cv30 = 10.0 m).
  - Upgrades with live MuJoCo 6-DOF emitter pose & UAV attitude tilt R(t), live UAV velocity v_uav(t),
    coupled 3D ambient wind + rotor downwash drag, selectable fixed-Cd or Schiller-Naumann Cd(Re),
    polydisperse particle diameters, and an exact airborne + landed mass ledger.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

G = 9.81
RHO_AIR = 1.225
MU_AIR = 1.81e-5


@dataclass
class GranuleConfig:
    disc_R: float = 0.20              # Centrifugal disc effective radius (m)
    eta: float = 0.60                 # Tangential exit velocity efficiency (calibrated anchor)
    v_exit_cv: float = 0.15           # Relative exit speed dispersion (calibrated anchor)
    alpha_deg: float = 0.0            # Mean launch elevation angle (deg)
    alpha_sigma_deg: float = 5.0      # Elevation dispersion (deg, calibrated anchor)
    d_p_mean_m: float = 2.5e-3        # Granule diameter mean (m, 2.5mm compound / 3.375mm urea)
    d_p_std_m: float = 0.0            # Polydisperse std (m; 0 = monodisperse anchor)
    rho_fert: float = 1800.0          # True granule density kg/m^3 (1800 compound / 1320 urea)
    drag_mode: str = 'fixed_cd'       # 'fixed_cd' (0.47 anchor) or 'schiller_naumann'
    cd_fixed: float = 0.47
    substep_dt: float = 0.01          # Ballistic sub-integration dt (s)
    max_flight_s: float = 8.0
    parcels_per_step: int = 160       # Weighted parcels emitted per 10Hz step when active
    use_downwash: bool = True
    seed: int = 42


def _drag_accel(v_rel: np.ndarray, d_p: np.ndarray, rho_p: float, drag_mode: str, cd_fixed: float) -> np.ndarray:
    """Compute aerodynamic drag acceleration on (N, 3) parcels."""
    speed = np.linalg.norm(v_rel, axis=1)
    if drag_mode == 'schiller_naumann':
        re = np.maximum(RHO_AIR * speed * d_p / MU_AIR, 1e-3)
        cd = np.where(
            re < 1000.0,
            (24.0 / re) * (1.0 + 0.15 * (re ** 0.687)),
            0.44,
        )
    else:
        cd = cd_fixed
    k_drag = 0.75 * RHO_AIR * cd / (rho_p * d_p)
    return -k_drag[:, None] * speed[:, None] * v_rel


class GranuleCloud3D:
    """Stateful Lagrangian parcel cloud stepped alongside MuJoCo 6-DOF UAV dynamics."""

    def __init__(self, cfg: Optional[GranuleConfig] = None) -> None:
        self.terrain = None  # Optional first-contact surface, in world coordinates.
        self.cfg = cfg or GranuleConfig()
        self._rng = np.random.default_rng(self.cfg.seed)
        self.reset()

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.cfg.seed = int(seed)
        self._rng = np.random.default_rng(self.cfg.seed)
        self.pos = np.zeros((0, 3), dtype=np.float64)
        self.vel = np.zeros((0, 3), dtype=np.float64)
        self.mass = np.zeros((0,), dtype=np.float64)
        self.d_p = np.zeros((0,), dtype=np.float64)
        self.age = np.zeros((0,), dtype=np.float64)
        self.total_emitted_kg = 0.0
        self.total_landed_kg = 0.0
        self.total_expired_kg = 0.0
        # Material that did not cross the rim during the recorded DEM window.
        self.unresolved_kg = 0.0

    @property
    def airborne_mass_kg(self) -> float:
        return float(self.mass.sum()) if self.mass.size else 0.0

    @property
    def n_airborne(self) -> int:
        return int(self.mass.size)

    def emit_from_uav(
        self,
        discharged_kg: float,
        emitter_pos_world: Sequence[float],
        uav_vel_world: Sequence[float],
        uav_R: np.ndarray,
        disc_rpm: float,
        n_parcels: Optional[int] = None,
    ) -> int:
        """Emit weighted fertilizer parcels from the live MuJoCo tilted spinning disc."""
        if discharged_kg <= 1e-9:
            return 0
        n = int(n_parcels or self.cfg.parcels_per_step)
        omega = disc_rpm * 2.0 * math.pi / 60.0
        v_exit_nom = self.cfg.eta * omega * self.cfg.disc_R

        phi = self._rng.uniform(0.0, 2.0 * math.pi, size=n)
        if self.cfg.v_exit_cv > 0.0:
            v_e = v_exit_nom * np.clip(self._rng.normal(1.0, self.cfg.v_exit_cv, size=n), 0.15, 2.2)
        else:
            v_e = np.full(n, v_exit_nom, dtype=np.float64)

        if self.cfg.alpha_sigma_deg > 0.0:
            alpha = np.deg2rad(self._rng.normal(self.cfg.alpha_deg, self.cfg.alpha_sigma_deg, size=n))
        else:
            alpha = np.full(n, math.radians(self.cfg.alpha_deg), dtype=np.float64)

        # Initial position on tilted disc rim in body frame -> world frame
        r_body = np.column_stack([
            self.cfg.disc_R * np.cos(phi),
            self.cfg.disc_R * np.sin(phi),
            np.zeros(n, dtype=np.float64),
        ])
        # Exit velocity in body frame -> rotated by live MuJoCo attitude R(t) + UAV inertial velocity
        ca, sa = np.cos(alpha), np.sin(alpha)
        v_body = np.column_stack([
            v_e * ca * np.cos(phi),
            v_e * ca * np.sin(phi),
            v_e * sa,
        ])
        p0 = np.asarray(emitter_pos_world, dtype=np.float64).reshape(1, 3) + (r_body @ uav_R.T)
        v0 = np.asarray(uav_vel_world, dtype=np.float64).reshape(1, 3) + (v_body @ uav_R.T)

        if self.cfg.d_p_std_m > 0.0:
            dp = np.clip(self._rng.normal(self.cfg.d_p_mean_m, self.cfg.d_p_std_m, size=n), 0.5e-3, 8.0e-3)
            # Volume-weighted parcel masses preserve exact E[d^3] mass conservation
            w_vol = dp ** 3
            pm = discharged_kg * (w_vol / np.sum(w_vol))
        else:
            dp = np.full(n, self.cfg.d_p_mean_m, dtype=np.float64)
            pm = np.full(n, discharged_kg / n, dtype=np.float64)

        self.pos = np.vstack([self.pos, p0]) if self.pos.size else p0
        self.vel = np.vstack([self.vel, v0]) if self.vel.size else v0
        self.mass = np.concatenate([self.mass, pm]) if self.mass.size else pm
        self.d_p = np.concatenate([self.d_p, dp]) if self.d_p.size else dp
        self.age = np.concatenate([self.age, np.zeros(n, dtype=np.float64)]) if self.age.size else np.zeros(n, dtype=np.float64)
        self.total_emitted_kg += float(discharged_kg)
        return n

    def step(
        self,
        dt_s: float,
        wind_downwash: Any = None,
        uav_pos: Optional[Sequence[float]] = None,
        uav_vel: Optional[Sequence[float]] = None,
        uav_R: Optional[np.ndarray] = None,
        thrust_N: float = 0.0,
        ground_z: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Advance all airborne parcels by dt_s; return (landed_xy (M,2), landed_mass (M,))."""
        if self.pos.shape[0] == 0 or dt_s <= 0.0:
            return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)

        n_sub = max(1, int(math.ceil(dt_s / self.cfg.substep_dt)))
        h = dt_s / n_sub
        landed_xy_parts = []
        landed_m_parts = []

        for _ in range(n_sub):
            if self.pos.shape[0] == 0:
                break
            if wind_downwash is not None:
                if self.cfg.use_downwash and uav_pos is not None and uav_R is not None and thrust_N > 10.0:
                    v_air = wind_downwash.query_field_vectorized(
                        self.pos, uav_pos, uav_vel if uav_vel is not None else (0.0, 0.0, 0.0), uav_R, thrust_N
                    )
                else:
                    v_air = wind_downwash.ambient_wind_at_z(self.pos[:, 2])
            else:
                v_air = 0.0

            v_rel = self.vel - v_air
            a_drag = _drag_accel(v_rel, self.d_p, self.cfg.rho_fert, self.cfg.drag_mode, self.cfg.cd_fixed)
            prev_pos = self.pos.copy()
            self.vel[:, 0] += a_drag[:, 0] * h
            self.vel[:, 1] += a_drag[:, 1] * h
            self.vel[:, 2] += (a_drag[:, 2] - G) * h
            self.pos += self.vel * h
            self.age += h

            if self.terrain is None:
                hit = self.pos[:, 2] <= ground_z
                z0, z1 = prev_pos[hit, 2], self.pos[hit, 2]
                frac = np.clip((z0 - ground_z) / np.maximum(z0 - z1, 1e-9), 0.0, 1.0)
            else:
                times = self.terrain.first_contact(prev_pos, self.pos)
                hit = np.isfinite(times)
                frac = times[hit]
            if np.any(hit):
                xy_hit = prev_pos[hit, :2] + frac[:, None] * (self.pos[hit, :2] - prev_pos[hit, :2])
                m_hit = self.mass[hit]
                landed_xy_parts.append(xy_hit)
                landed_m_parts.append(m_hit)
                self.total_landed_kg += float(m_hit.sum())

            expired = (~hit) & (self.age >= self.cfg.max_flight_s)
            if np.any(expired):
                self.total_expired_kg += float(self.mass[expired].sum())

            keep = (~hit) & (~expired)
            if not np.all(keep):
                self.pos = self.pos[keep]
                self.vel = self.vel[keep]
                self.mass = self.mass[keep]
                self.d_p = self.d_p[keep]
                self.age = self.age[keep]

        if landed_xy_parts:
            return np.vstack(landed_xy_parts), np.concatenate(landed_m_parts)
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)


def effective_width_cv30(x_coords: np.ndarray, weights: Optional[np.ndarray] = None, cv_target: float = 0.30, bin_w: float = 0.25) -> Dict[str, float]:
    """Compute single-pass FWHM, P90 width, and multi-pass overlap effective width at CV<=30%.

    Exact mathematical equivalent of Mac `particle_model.py` (`lateral_stats` + `effective_width_cv30`).
    """
    x = np.asarray(x_coords, dtype=np.float64)
    w = np.ones_like(x) if weights is None else np.asarray(weights, dtype=np.float64)
    x0 = math.floor(float(x.min()) / bin_w) * bin_w
    nb = int(math.ceil((float(x.max()) - x0) / bin_w))
    edges = x0 + np.arange(nb + 1) * bin_w
    counts, _ = np.histogram(x, bins=edges, weights=w)
    centers = 0.5 * (edges[:-1] + edges[1:])

    # Outer FWHM
    half = counts.max() / 2.0
    above = counts >= half
    li = int(np.argmax(above))
    ri = len(counts) - 1 - int(np.argmax(above[::-1]))
    xl = centers[li] if li == 0 else centers[li] - (counts[li] - half) / max(counts[li] - counts[li - 1], 1e-12) * bin_w
    xr = centers[ri] if ri == len(counts) - 1 else centers[ri] + (counts[ri] - half) / max(counts[ri] - counts[ri + 1], 1e-12) * bin_w
    fwhm = float(xr - xl)

    # Multi-pass overlap CV(w) via circular bin folding
    n = counts.size
    def cv_of(m: int) -> float:
        pad = (-n) % m
        c_pad = np.pad(counts, (0, pad)) if pad else counts
        folded = c_pad.reshape(-1, m).sum(axis=0)
        mu = float(folded.mean())
        return float(folded.std() / mu) if mu > 0 else float('inf')

    m_ok = 1
    for m in range(1, max(2, n)):
        if cv_of(m) <= cv_target:
            m_ok = m
        else:
            break
    eff_w = float(m_ok * bin_w)
    return {
        'fwhm_m': round(fwhm, 3),
        'p90_width_m': round(float(np.percentile(x, 95) - np.percentile(x, 5)), 3),
        'effective_width_cv30_m': round(eff_w, 3),
        'cv_at_eff_width': round(cv_of(m_ok), 4),
    }


def evaluate_single_pass_anchor(
    H_m: float = 3.0,
    omega_rpm: float = 1100.0,
    v_forward: float = 5.0,
    n_parcels: int = 80_000,
    use_downwash: bool = False,
) -> Dict[str, float]:
    """Verify calibration anchor OFF-NEWGEN-EFFWIDTH-CV30-H3-1100RPM (target = 10.0 m)."""
    cfg = GranuleConfig(substep_dt=0.005, use_downwash=use_downwash, seed=42)
    cloud = GranuleCloud3D(cfg)
    cloud.emit_from_uav(
        discharged_kg=10.0,
        emitter_pos_world=(0.0, 0.0, H_m),
        uav_vel_world=(0.0, v_forward, 0.0),
        uav_R=np.eye(3),
        disc_rpm=omega_rpm,
        n_parcels=n_parcels,
    )
    xy, m = cloud.step(dt_s=6.0, wind_downwash=None, ground_z=0.0)
    stats = effective_width_cv30(xy[:, 0], weights=m)
    stats['H_m'] = H_m
    stats['omega_rpm'] = omega_rpm
    stats['mass_conservation_err_kg'] = round(abs(10.0 - float(m.sum())), 12)
    return stats
