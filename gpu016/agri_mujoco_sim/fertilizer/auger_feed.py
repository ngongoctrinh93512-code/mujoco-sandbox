"""10Hz-calibrated Auger / Gate Feed & Centrifugal Disc Spin Dynamics with Exact Mass Ledger.

Migrates Mac `03_供料流率/feed_model.py` and `06_分区控制与几何剂量/s5/boundary_control.py`,
upgraded with exact 10Hz step-response lags calibrated from 909 real DJI spreading flights
(T100S: k_auger=0.010439 kg/s/rpm, tau_rise=1.1s, tau_disc=0.8s; T60: k_auger=0.005225).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

from core.airframes import get_airframe_spec


@dataclass
class FeedConfig:
    airframe: str = 'T100S'
    init_mass_kg: float = 55.0
    max_rate_kg_s: float = 4.0
    tau_rise_s: float = 1.1
    tau_fall_s: float = 0.45
    tau_disc_s: float = 0.8
    default_disc_rpm: float = 1100.0
    min_disc_rpm: float = 400.0
    max_disc_rpm: float = 1300.0
    k_mass_per_auger_rpm: float = 0.010439  # kg/s per auger rpm (10Hz calibrated)

    @classmethod
    def from_airframe(cls, airframe: str, init_mass_kg: float | None = None) -> 'FeedConfig':
        spec = get_airframe_spec(airframe)
        sp = spec['spreader']
        cap = float(spec['spread_cap_kg'])
        return cls(
            airframe=airframe,
            init_mass_kg=float(init_mass_kg) if init_mass_kg is not None else min(60.0, 0.75 * cap),
            max_rate_kg_s=float(sp['max_discharge_kg_s']),
            tau_rise_s=float(sp['tau_feed_rise_s']),
            tau_fall_s=float(sp['tau_feed_fall_s']),
            tau_disc_s=float(sp['tau_disc_spinup_s']),
            default_disc_rpm=float(sp['default_disc_rpm']),
            min_disc_rpm=float(sp['min_disc_rpm']),
            max_disc_rpm=float(sp['max_disc_rpm']),
            k_mass_per_auger_rpm=float(sp.get('k_mass_per_auger_rpm_kg_s', 0.010439)),
        )


class AugerFeedDynamics:
    """First-order asymmetric-lag feed & spinning disc dynamics with strict mass conservation."""

    def __init__(self, cfg: FeedConfig) -> None:
        self.cfg = cfg
        self.remain_kg = float(cfg.init_mass_kg)
        self.discharged_total_kg = 0.0
        self.flow_kg_s = 0.0
        self.disc_rpm = 0.0
        self.auger_rpm = 0.0

    def reset(self, init_mass_kg: float | None = None) -> None:
        if init_mass_kg is not None:
            self.cfg.init_mass_kg = float(init_mass_kg)
        self.remain_kg = float(self.cfg.init_mass_kg)
        self.discharged_total_kg = 0.0
        self.flow_kg_s = 0.0
        self.disc_rpm = 0.0
        self.auger_rpm = 0.0

    def step(
        self,
        dt_s: float,
        target_rate_kg_s: float,
        target_disc_rpm: float,
    ) -> Dict[str, float]:
        """Advance feed rate & disc RPM by dt_s; guarantees exact mass conservation."""
        if dt_s <= 0.0:
            return {
                'discharged_kg': 0.0,
                'flow_kg_s': self.flow_kg_s,
                'remain_kg': self.remain_kg,
                'disc_rpm': self.disc_rpm,
                'auger_rpm': self.auger_rpm,
                'starved': 0.0,
            }

        q_cmd = float(max(0.0, min(target_rate_kg_s, self.cfg.max_rate_kg_s)))
        if self.remain_kg <= 1e-9:
            q_cmd = 0.0

        tau_q = self.cfg.tau_rise_s if q_cmd >= self.flow_kg_s else self.cfg.tau_fall_s
        q_old = self.flow_kg_s
        if tau_q <= 1e-6:
            q_new = q_cmd
        else:
            q_new = q_cmd + (q_old - q_cmd) * math.exp(-dt_s / tau_q)

        # Trapezoidal integration for exact step mass, capped by remaining inventory
        dm_req = 0.5 * (q_old + q_new) * dt_s
        starved = dm_req > self.remain_kg
        dm = min(self.remain_kg, max(0.0, dm_req))
        if starved:
            q_new = 0.0

        self.remain_kg -= dm
        self.discharged_total_kg += dm
        self.flow_kg_s = q_new
        self.auger_rpm = q_new / max(self.cfg.k_mass_per_auger_rpm, 1e-6)

        # First-order centrifugal disc RPM dynamics
        rpm_cmd = float(max(0.0, min(target_disc_rpm, self.cfg.max_disc_rpm)))
        tau_d = max(0.05, self.cfg.tau_disc_s)
        self.disc_rpm = rpm_cmd + (self.disc_rpm - rpm_cmd) * math.exp(-dt_s / tau_d)

        # Strict mass conservation check
        residual = self.cfg.init_mass_kg - (self.remain_kg + self.discharged_total_kg)
        if abs(residual) > 1e-9 * max(1.0, self.cfg.init_mass_kg):
            raise ArithmeticError(f'Hopper mass conservation violated: residual={residual}')

        return {
            'discharged_kg': dm,
            'flow_kg_s': self.flow_kg_s,
            'remain_kg': self.remain_kg,
            'disc_rpm': self.disc_rpm,
            'auger_rpm': self.auger_rpm,
            'starved': 1.0 if starved else 0.0,
        }


def fuse_f85_f89_10hz(
    flow_raw_gs,
    remain_kg,
    is_active=None,
    f87_valid=None,
    dt_s: float = 0.1,
    default_flow_scale: float = 1.1322,
):
    """Complementary fusion of 10 Hz instantaneous discharge flow (f8.5, g/s)
    and 10 Hz live hopper load-cell scale (f8.9, kg), gated by scale-valid flag (f8.7).

    Why fuse f8.5 + f8.9?
      - f8.9 (load cell) guarantees exact global mass conservation (start - end kg),
        but suffers short-term vibration/slosh lag during acceleration and turns.
      - f8.5 (instantaneous auger flow) captures crisp 0.1s turn-on/turn-off pulses
        (r = 0.907 vs delta-f8.9), but carries ~13% granule-density scale drift.
      - Fusing both preserves EXACT global mass conservation while restoring crisp
        0.1s discharge pulses for ballistic deposition and MuJoCo mass replay!

    Returns:
      (fused_remain_kg, fused_accum_kg, fused_flow_kg_s, meta_dict)
    """
    import numpy as np

    rem = np.asarray(remain_kg, dtype=np.float64)
    n = len(rem)
    fl = np.asarray(flow_raw_gs, dtype=np.float64) if flow_raw_gs is not None else np.full(n, np.nan)
    act = np.asarray(is_active, dtype=np.int8) if is_active is not None else np.ones(n, dtype=np.int8)
    v87 = np.asarray(f87_valid, dtype=np.int8) if f87_valid is not None else np.ones(n, dtype=np.int8)

    # 1. Clean scale anchor (f8.9 gated by f8.7)
    scale_ok = np.isfinite(rem) & (rem >= 0.0) & (v87 > 0)
    if scale_ok.sum() < 5:
        scale_ok = np.isfinite(rem) & (rem >= 0.0)
    if scale_ok.sum() >= 2:
        vr = rem[scale_ok]
        rem_start = float(np.median(vr[:min(15, len(vr))]))
        rem_end = float(np.median(vr[-min(15, len(vr)):]))
        d_scale_total = max(0.0, rem_start - rem_end)
        # Monotonic scale envelope (fallback trajectory)
        idx_all = np.arange(n)
        rem_interp = np.interp(idx_all, idx_all[scale_ok], rem[scale_ok])
        rem_env = np.minimum.accumulate(np.minimum(rem_interp, rem_start))
        acc_scale = np.maximum(0.0, rem_start - rem_env)
    else:
        rem_start = 0.0
        rem_end = 0.0
        d_scale_total = 0.0
        acc_scale = np.zeros(n, dtype=np.float64)

    # 2. Instantaneous f8.5 flow (g/s -> kg/s)
    fl_clean = np.where(np.isfinite(fl) & (fl > 0.0), fl, 0.0)
    if act is not None and (act == 1).sum() >= 3:
        # Respect explicit spreader active gate except allow 0.3s spin-down tail
        fl_clean = np.where((act == 1) | (fl_clean > 50.0), fl_clean, 0.0)
    int_f85_kg = float(np.sum(fl_clean) * dt_s / 1000.0)

    if int_f85_kg > 0.5 and d_scale_total > 0.5:
        # Exact per-flight granule-density calibration factor (clamped to physically plausible [0.5, 2.5])
        alpha_flight = float(np.clip(d_scale_total / int_f85_kg, 0.5, 2.5))
        q_f85_kg_s = (fl_clean / 1000.0) * alpha_flight
        # Cumulative mass strictly normalized to match d_scale_total (exact mass conservation!)
        dm_f85 = q_f85_kg_s * dt_s
        dm_f85 *= (d_scale_total / max(float(dm_f85.sum()), 1e-9))
        acc_f85 = np.cumsum(dm_f85)
        # Complementary blend: 85% crisp f8.5 pulse dynamics + 15% low-frequency f8.9 scale anchor
        acc_fused = 0.85 * acc_f85 + 0.15 * acc_scale
        # Re-normalize final endpoint to EXACT d_scale_total
        if acc_fused[-1] > 1e-9:
            acc_fused *= (d_scale_total / acc_fused[-1])
        acc_fused = np.maximum.accumulate(np.clip(acc_fused, 0.0, rem_start))
        rem_fused = np.maximum(0.0, rem_start - acc_fused)
        q_fused = np.gradient(acc_fused, dt_s)
        q_fused = np.maximum(0.0, q_fused)
        mode = 'fused_f85_f89'
    elif int_f85_kg > 0.5:
        q_fused = (fl_clean / 1000.0) * default_flow_scale
        acc_fused = np.cumsum(q_fused * dt_s)
        rem_start = float(acc_fused[-1])
        rem_fused = np.maximum(0.0, rem_start - acc_fused)
        alpha_flight = default_flow_scale
        mode = 'f85_only'
    else:
        acc_fused = acc_scale
        rem_fused = np.maximum(0.0, rem_start - acc_fused)
        q_fused = np.maximum(0.0, np.gradient(acc_fused, dt_s))
        alpha_flight = default_flow_scale
        mode = 'f89_scale_only'

    return rem_fused, acc_fused, q_fused, {
        'fusion_mode': mode,
        'rem_start_kg': round(rem_start, 3),
        'd_scale_total_kg': round(d_scale_total, 3),
        'f85_int_raw_kg': round(int_f85_kg, 3),
        'granule_density_alpha': round(alpha_flight, 4),
    }
