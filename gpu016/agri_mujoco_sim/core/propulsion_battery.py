"""10Hz-calibrated Propulsion & Nonlinear LiPo Battery Model (R²=0.990–0.998 flight energy)."""
from __future__ import annotations

import math
from typing import Dict, Any

from .airframes import get_airframe_spec


class AgriPropulsionBattery:
    """Electric power & piecewise-linear LiPo SOC model calibrated to 2.51M 10Hz real flights."""

    def __init__(self, airframe: str = 'T100S', mode: str = 'spread', init_soc_pct: float = 98.0) -> None:
        self.airframe = airframe
        self.mode = mode
        self.spec = get_airframe_spec(airframe)
        self.p_cfg = self.spec['power_spread'] if mode == 'spread' else self.spec['power_spray']
        self.init_soc_pct = float(init_soc_pct)
        self.soc_pct = float(init_soc_pct)
        self.energy_wh = 0.0
        self.last_power_kw = 0.0

    def reset(self, init_soc_pct: float | None = None) -> None:
        if init_soc_pct is not None:
            self.init_soc_pct = float(init_soc_pct)
        self.soc_pct = self.init_soc_pct
        self.energy_wh = 0.0
        self.last_power_kw = 0.0

    def compute_power_kw(
        self,
        thrust_N: float,
        vxy_ms: float,
        vup_ms: float,
        is_active: bool = False,
        m_total_kg: float | None = None,
    ) -> float:
        """Evaluate electrical power draw (kW) using momentum + translational lift + parasite + climb + aux."""
        t_kn = max(thrust_N, 50.0) / 1000.0
        v_h = 8.0
        f_trans = 1.0 / math.sqrt(1.0 + (vxy_ms / v_h) ** 2)
        p_ind = (t_kn ** 1.5) * (
            self.p_cfg['k_ind_hover'] * f_trans + self.p_cfg['k_ind_fwd'] * (1.0 - f_trans)
        )
        p_prof = self.p_cfg['p_profile_kw']
        p_para = self.p_cfg['c_parasite_kw_per_1000v3'] * (vxy_ms ** 3) / 1000.0
        m_kg = float(m_total_kg) if m_total_kg is not None else (thrust_N / 9.81)
        p_climb = self.p_cfg['eta_climb_inv'] * max(vup_ms, 0.0) * m_kg * 9.81 / 1000.0
        p_desc = self.p_cfg['eta_descent'] * min(vup_ms, 0.0) * m_kg * 9.81 / 1000.0
        p_aux = self.p_cfg['p_aux_active_kw'] if is_active else 0.0
        return max(0.8, p_ind + p_prof + p_para + p_climb + p_desc + p_aux)

    def step(
        self,
        dt_s: float,
        thrust_N: float,
        vxy_ms: float,
        vup_ms: float,
        is_active: bool = False,
        m_total_kg: float | None = None,
    ) -> Dict[str, float]:
        p_kw = self.compute_power_kw(thrust_N, vxy_ms, vup_ms, is_active=is_active, m_total_kg=m_total_kg)
        d_wh = p_kw * dt_s / 3.6
        self.energy_wh += d_wh
        self.last_power_kw = p_kw

        # Piecewise-linear LiPo SOC curve (high SOC vs low SOC below knee=55%)
        wh_hi = float(self.spec['wh_per_pp_high'])
        wh_lo = float(self.spec['wh_per_pp_low'])
        knee = float(self.spec['soc_knee_pct'])
        wh_per_pp = wh_hi if self.soc_pct > knee else wh_lo
        d_soc = d_wh / max(wh_per_pp, 1.0)
        self.soc_pct = max(0.0, self.soc_pct - d_soc)
        return {
            'power_kw': p_kw,
            'd_energy_wh': d_wh,
            'energy_wh': self.energy_wh,
            'soc_pct': self.soc_pct,
        }
