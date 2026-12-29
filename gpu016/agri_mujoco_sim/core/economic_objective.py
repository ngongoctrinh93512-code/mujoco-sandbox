"""Questionnaire- & Interview-Calibrated RMB Economic Objective for Agricultural Spreading.

Directly aligned to the QJE / 季刊 manuscript calibration (`在线附录A A.10`, `在线附录F 七`,
`t73_前沿规则对比.csv`, and `六月访谈/逐页文本.txt`):
  - Fertilizer price: c = 1.70 RMB/jin = 3.40 RMB/kg (farmer survey median)
  - Drone spreading fee (by weight): p_w = 0.25 RMB/jin = 0.50 RMB/kg (n=462 median)
  - Equivalent area fee: p_a = 10.0 RMB/mu at d_bar = 40 jin/mu = 20 kg/mu
  - Pilot/operator time value: w = 30.0 RMB/hour = 0.008333 RMB/s (interview)
  - Battery depreciation + diesel charging cost: 17 RMB / 2000 Wh = 0.0085 RMB/Wh
    (interview p.588: 7 RMB diesel + 10 RMB battery wear per 8-min full pack)
  - Rice gross output value: 1275 RMB/mu (wet paddy 1500 jin/mu, interview p.1601)
  - Under-fertilization (<50% target dose) yield/re-application loss: y_under = 255.0 RMB/mu (20% yield/rework)
  - Over-fertilization (>150% target dose) wasted fertilizer cost: c = 3.40 RMB/kg (t73 A1b convention)
  - Boundary vertex encoding cost: tau = 4.83 s/vertex * w = 0.04025 RMB/vertex
  - Theoretical internalization threshold under by-weight contract: theta* = p_w / c = 14.7%
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict

import numpy as np


@dataclass
class EconomicCostConfig:
    """Calibrated RMB economic parameters from farmer surveys & pilot recordings."""

    fertilizer_price_rmb_per_kg: float = 3.40        # c = 1.70 RMB/jin
    service_fee_rmb_per_kg: float = 0.50             # p_w = 0.25 RMB/jin (n=462)
    service_fee_rmb_per_mu: float = 10.0             # p_a = 10.0 RMB/mu
    pilot_time_value_rmb_per_hr: float = 30.0        # w = 30 RMB/hr
    battery_diesel_rmb_per_wh: float = 0.0085        # 17 RMB / 2000 Wh (7 diesel + 10 wear)
    rice_value_rmb_per_mu: float = 1275.0            # 1275 RMB/mu wet paddy
    under_fert_loss_frac: float = 0.20               # 20% yield/rework loss on severely missed area (<50% dose)
    under_dose_ratio_thresh: float = 0.50            # <50% of target_kg_per_mu counts as under-fertilized
    over_dose_ratio_thresh: float = 1.50             # >150% of target_kg_per_mu excess counts as wasted fertilizer
    encoding_sec_per_vertex: float = 4.83            # t54 empirical vertex digitization time
    # Principal-agent regime switch:
    #   mode='social' -> theta=1.0, minimize bilateral total social cost (farmer + pilot)
    #   mode='agent'  -> theta=0.0 (or custom theta in [0,1]), maximize pilot profit under pricing_contract
    objective_mode: str = 'social'                   # 'social' | 'agent'
    theta: float = 1.0                               # internalization share in [0, 1]
    pricing_contract: str = 'by_weight'              # 'by_weight' | 'fixed_area'

    @property
    def w_rmb_per_s(self) -> float:
        return self.pilot_time_value_rmb_per_hr / 3600.0

    @property
    def y_under_rmb_per_mu(self) -> float:
        return self.rice_value_rmb_per_mu * self.under_fert_loss_frac

    @property
    def theta_star_threshold(self) -> float:
        return self.service_fee_rmb_per_kg / max(self.fertilizer_price_rmb_per_kg, 1e-6)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d['w_rmb_per_s'] = round(self.w_rmb_per_s, 6)
        d['y_under_rmb_per_mu'] = round(self.y_under_rmb_per_mu, 2)
        d['theta_star_pct'] = round(self.theta_star_threshold * 100.0, 2)
        return d


def evaluate_grid_economics_rmb(
    grid,
    target_kg_per_mu: float,
    flight_time_s: float,
    energy_wh: float,
    cfg: EconomicCostConfig,
    n_boundary_vertices: int = 0,
    discharged_total_kg: float | None = None,
) -> Dict[str, float]:
    """Compute exact episode RMB accounting (total & per-mu) on a DepositionGrid2D."""
    cell_area_m2 = float(grid.dx) ** 2
    cell_area_mu = cell_area_m2 / 666.6667
    crop_mask = grid.crop_mask
    crop_cells = int(crop_mask.sum())
    crop_area_mu = max(crop_cells * cell_area_mu, 1e-4)

    target_cell_kg = target_kg_per_mu * cell_area_mu
    crop_mass_arr = grid.mass_grid_kg[crop_mask]

    crop_landed_kg = float(crop_mass_arr.sum())
    bund_landed_kg = float(grid.mass_grid_kg[grid.bund_mask].sum())
    outside_landed_kg = float(grid.mass_grid_kg[grid.outside_mask].sum()) + float(grid.out_of_bounds_mass_kg)
    off_target_kg = bund_landed_kg + outside_landed_kg
    total_landed_kg = crop_landed_kg + off_target_kg
    m_total_kg = float(discharged_total_kg) if discharged_total_kg is not None else total_landed_kg

    # 1. Off-target (bund + outside) fertilizer waste cost (RMB)
    off_target_fert_rmb = cfg.fertilizer_price_rmb_per_kg * off_target_kg
    bund_fert_rmb = cfg.fertilizer_price_rmb_per_kg * bund_landed_kg

    # 2. Over-fertilization (>150% target dose) excess fertilizer waste (RMB)
    over_thresh_kg = cfg.over_dose_ratio_thresh * target_cell_kg
    over_excess_kg = float(np.maximum(crop_mass_arr - over_thresh_kg, 0.0).sum())
    over_fert_rmb = cfg.fertilizer_price_rmb_per_kg * over_excess_kg

    # 3. Under-fertilization (<50% target dose) proportional yield/rework loss (RMB)
    # Continuous deficit inside severely under-fertilized cells: (1 - dose / thresh) * cell_area_mu * y_under
    under_thresh_kg = max(cfg.under_dose_ratio_thresh * target_cell_kg, 1e-9)
    under_deficit_frac = np.maximum(0.0, 1.0 - crop_mass_arr / under_thresh_kg)
    under_area_equiv_mu = float(under_deficit_frac.sum()) * cell_area_mu
    under_area_binary_pct = float(np.mean(crop_mass_arr < under_thresh_kg) * 100.0) if crop_cells > 0 else 100.0
    under_yield_loss_rmb = cfg.y_under_rmb_per_mu * under_area_equiv_mu

    # 4. Pilot operational costs: time + battery wear/diesel + encoding
    time_cost_rmb = cfg.w_rmb_per_s * float(flight_time_s)
    energy_cost_rmb = cfg.battery_diesel_rmb_per_wh * float(energy_wh)
    encoding_cost_rmb = cfg.encoding_sec_per_vertex * cfg.w_rmb_per_s * float(n_boundary_vertices)
    op_cost_rmb = time_cost_rmb + energy_cost_rmb + encoding_cost_rmb

    # 5. Mismatch loss borne by farmer/principal L = off-target + over-fert + under-fert
    mismatch_loss_rmb = off_target_fert_rmb + over_fert_rmb + under_yield_loss_rmb

    # 6. Service revenue R (capped at 1.35x nominal field fertilizer mass for realistic farmer bag supply)
    nominal_field_kg = target_kg_per_mu * crop_area_mu
    if cfg.pricing_contract == 'by_weight':
        billable_kg = min(m_total_kg, 1.35 * nominal_field_kg)
        revenue_rmb = cfg.service_fee_rmb_per_kg * billable_kg
    else:
        revenue_rmb = cfg.service_fee_rmb_per_mu * crop_area_mu

    # 7. Total social cost (bilateral: farmer mismatch + pilot operational cost)
    social_cost_rmb = mismatch_loss_rmb + op_cost_rmb
    # 8. Agent private objective: Pi^A(theta) = R - op_cost - theta * mismatch_loss
    agent_profit_rmb = revenue_rmb - op_cost_rmb - cfg.theta * mismatch_loss_rmb
    # 9. Farmer net cost = service fee + (1 - theta) * mismatch_loss + useful fertilizer cost
    farmer_mismatch_rmb = (1.0 - cfg.theta) * mismatch_loss_rmb

    return {
        'crop_area_mu': round(crop_area_mu, 3),
        'total_discharged_kg': round(m_total_kg, 3),
        'off_target_kg': round(off_target_kg, 3),
        'over_excess_kg': round(over_excess_kg, 3),
        'under_area_pct': round(under_area_binary_pct, 2),
        'under_area_equiv_mu': round(under_area_equiv_mu, 4),
        # Total RMB
        'off_target_fert_rmb': round(off_target_fert_rmb, 3),
        'bund_fert_rmb': round(bund_fert_rmb, 3),
        'over_fert_rmb': round(over_fert_rmb, 3),
        'under_yield_loss_rmb': round(under_yield_loss_rmb, 3),
        'mismatch_loss_rmb': round(mismatch_loss_rmb, 3),
        'time_cost_rmb': round(time_cost_rmb, 3),
        'energy_cost_rmb': round(energy_cost_rmb, 3),
        'encoding_cost_rmb': round(encoding_cost_rmb, 3),
        'op_cost_rmb': round(op_cost_rmb, 3),
        'revenue_rmb': round(revenue_rmb, 3),
        'social_cost_rmb': round(social_cost_rmb, 3),
        'agent_profit_rmb': round(agent_profit_rmb, 3),
        'farmer_mismatch_rmb': round(farmer_mismatch_rmb, 3),
        # Per-mu RMB (directly comparable across different field sizes!)
        'off_target_rmb_per_mu': round(off_target_fert_rmb / crop_area_mu, 3),
        'bund_rmb_per_mu': round(bund_fert_rmb / crop_area_mu, 3),
        'over_fert_rmb_per_mu': round(over_fert_rmb / crop_area_mu, 3),
        'under_loss_rmb_per_mu': round(under_yield_loss_rmb / crop_area_mu, 3),
        'mismatch_rmb_per_mu': round(mismatch_loss_rmb / crop_area_mu, 3),
        'op_cost_rmb_per_mu': round(op_cost_rmb / crop_area_mu, 3),
        'revenue_rmb_per_mu': round(revenue_rmb / crop_area_mu, 3),
        'social_cost_rmb_per_mu': round(social_cost_rmb / crop_area_mu, 3),
        'agent_profit_rmb_per_mu': round(agent_profit_rmb / crop_area_mu, 3),
    }
