#!/usr/bin/env python3
"""
AeroLift Field Flight Advisor (Zero-Dependency Pure-NumPy CLI + Python SDK)
===========================================================================
Real-drone pre-flight check & per-lap tactical dispatch advisor for mountain
heavy-lift sling UAV operations (DJI T70, T70P, T100, T100S, FlyCart 200,
Future120, or any custom airframe via --custom-spec JSON).

Key Properties:
  - Zero external dependencies beyond NumPy + Python 3.10 standard library.
  - < 1 ms CPU inference latency (runs on laptop, edge box, Android/Termux,
    or DJI PSDK companion computer).
  - Auto-loads `aerolift_v22_final_ensemble.npz` and
    `neurobem_conformal_cvar_params.npz` when present in `deploy_real_flight/`,
    and gracefully falls back to the T100 Momentum-Theory Physics Anchor +
    Exp 3 Universal Physics-Conditioned RL weights (clearly flagged).
  - Supports RAPTOR / Neural-Fly online Lap-1 calibration (`[alpha_power,
    delta_dwell_s]`) for battery degradation, micro-wind, and ground-crew pace.
  - Enforces Conformal CVaR-99 low-SOC shield, wind/swing envelope limits,
    canopy clearance floor, and ITU-R P.526/P.833 2.4 GHz RC link budget.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ==============================================================================
# Constants & Verified Airframe Datasheet Registry
# ==============================================================================
G_ACCEL: float = 9.80665
REF_NOMINAL_KWH: float = 2.1525
AIR_SCALE_HEIGHT_M: float = 8500.0

# DJI O3+/O4 2.4 GHz RC link budget constants (aligned with rc_link_model.py)
RC_TX_EIRP_DBM_24: float = 30.0
RC_MAX_ALLOWABLE_LOSS_DB: float = 122.0
RC_WARN_LOSS_DB: float = 112.0
LAMBDA_24_M: float = 0.125


@dataclass(frozen=True)
class AirframeSpec:
    name: str
    empty_kg: float
    cap_kg: float
    nominal_kwh: float
    v_cruise: float
    v_vert: float
    rotor_disc_scale: float
    p_hover_kw: float
    sling_len_m: float = 6.0
    battery_config: str = "standard"


# Official verified published datasheet registry (ex-ante specs only)
AIRFRAME_REGISTRY: Dict[str, AirframeSpec] = {
    "T70": AirframeSpec(
        name="T70",
        empty_kg=48.0,
        cap_kg=65.0,
        nominal_kwh=1.5400,
        v_cruise=10.0,
        v_vert=3.8,
        rotor_disc_scale=0.820,
        p_hover_kw=9.0,
        sling_len_m=6.0,
        battery_config="1x DB1560 (1.540 kWh)",
    ),
    "T70P": AirframeSpec(
        name="T70P",
        empty_kg=49.5,
        cap_kg=65.0,
        nominal_kwh=2.1525,
        v_cruise=10.0,
        v_vert=3.8,
        rotor_disc_scale=0.820,
        p_hover_kw=9.2,
        sling_len_m=6.0,
        battery_config="1x DB2160 (2.153 kWh)",
    ),
    "T100": AirframeSpec(
        name="T100",
        empty_kg=64.9,
        cap_kg=85.0,
        nominal_kwh=2.1525,
        v_cruise=11.5,
        v_vert=4.0,
        rotor_disc_scale=1.000,
        p_hover_kw=12.4,
        sling_len_m=6.0,
        battery_config="1x DB2160 (2.153 kWh)",
    ),
    "T100S": AirframeSpec(
        name="T100S",
        empty_kg=54.9,
        cap_kg=95.0,
        nominal_kwh=2.1525,
        v_cruise=12.5,
        v_vert=4.0,
        rotor_disc_scale=1.000,
        p_hover_kw=10.6,
        sling_len_m=6.0,
        battery_config="1x DB2160 (2.153 kWh)",
    ),
    "FC200": AirframeSpec(
        name="FC200",
        empty_kg=135.3,
        cap_kg=200.0,
        nominal_kwh=4.8040,
        v_cruise=13.5,
        v_vert=5.0,
        rotor_disc_scale=1.8044,
        p_hover_kw=22.5,
        sling_len_m=8.0,
        battery_config="2x DB2400 Dual-Bat (4.804 kWh, 6-arm Coax-12 x 68in)",
    ),
    "Future120": AirframeSpec(
        name="Future120",
        empty_kg=72.0,
        cap_kg=120.0,
        nominal_kwh=2.8000,
        v_cruise=12.5,
        v_vert=4.0,
        rotor_disc_scale=1.180,
        p_hover_kw=13.5,
        sling_len_m=6.5,
        battery_config="2.800 kWh High-Density Pack",
    ),
}

AIRFRAME_ALIASES: Dict[str, str] = {
    "t70": "T70",
    "t70p": "T70P",
    "t100": "T100",
    "t100s": "T100S",
    "fc200": "FC200",
    "flycart200": "FC200",
    "flycart 200": "FC200",
    "dji flycart 200": "FC200",
    "dji_flycart_200": "FC200",
    "future120": "Future120",
}

# T100-only fitted Momentum-Theory Physics Anchor (Exp 1 strict zero-leakage fit)
T100_PHYSICS_ANCHOR: Dict[str, float] = {
    "tau_0": 57.68848038071278,
    "c_d": 49.29644971551919,
    "c_dhp": 8.232310073760663,
    "c_dhn": 23.077521303844094,
    "c_lf": 8.562434749094292,
    "k_hov_w_per_kg15": 12.498353888224322,
    "k_trn_w_per_kg15": 10.726422816038115,
    "f_loaded_frac": 0.4703500621595018,
    "c_climb_inv_eta": 1.2197369616009088,
    "c_desc": -0.5284072014181065,
    "w_hi_ref_wh_per_pp": 20.4,
    "w_lo_ref_wh_per_pp": 18.275258491876887,
    "r_sag": 0.8958460045037691,
    "soc_knee": 55.0,
    "src_v_cruise": 11.5,
    "src_v_vert": 4.0,
}

# Strict zero-leakage T100-calibration-split Conformal Quantiles & CVaR-99
# Normalized score: s = (actual_dsoc - pred_dsoc) / sqrt(max(pred_dsoc, 5.0))
DEFAULT_CONFORMAL_PARAMS: Dict[str, float] = {
    "q95_std_exante": 1.841,
    "q98_std_exante": 2.715,
    "q99_std_exante": 3.639,
    "cvar99_std_exante": 5.078,
    "q95_std_adapted": 1.310,
    "q98_std_adapted": 2.083,
    "q99_std_adapted": 2.748,
    "cvar99_std_adapted": 4.241,
    "lap0_q98_std_exante": 3.415,
    "lap0_q99_std_exante": 4.363,
    "lap0_cvar99_std_exante": 6.374,
    "min_dsoc_scale_pp": 5.0,
    "epistemic_std_mult": 2.58,
}

# Trial-mode safety envelope presets
TRIAL_MODES: Dict[str, Dict[str, float]] = {
    "field_trial": {
        "rth_soc_floor_pct": 22.0,       # Conservative hard RTH floor (expected & Q95 >= 22%)
        "rth_q99_floor_pct": 22.0,       # Conformal Q99 floor (>= 22% for first real-drone tests)
        "rth_cvar99_floor_pct": 15.0,    # Conformal CVaR-99 worst-case tail floor (>= 15%)
        "wind_hard_max_ms": 6.5,         # Hard NO-FLY steady wind ceiling
        "wind_caution_ms": 4.0,          # Speed-derate & caution onset (0/4 swing breaches <= 4 m/s)
        "gust_hard_max_ms": 9.0,         # Hard NO-FLY gust ceiling
        "canopy_clearance_min_m": 7.0,   # Minimum bundle clearance above canopy top
        "max_speed_mult": 0.92,          # Gentle cruise speed ceiling in first real-drone trials
        "min_rc_margin_go_db": 10.0,     # Require >= +10 dB RC link margin for clean GO
    },
    "production": {
        "rth_soc_floor_pct": 15.0,       # Production operational RTH floor (expected & Q95 >= 15%)
        "rth_q99_floor_pct": 15.0,       # Conformal Q99 RTH floor (>= 15%, guarantees <=1% unflagged <15%)
        "rth_cvar99_floor_pct": 5.0,     # Conformal CVaR-99 crash-survival tail floor (>= 5%)
        "wind_hard_max_ms": 10.5,        # Hard NO-FLY steady wind ceiling
        "wind_caution_ms": 6.0,          # Swing > 25 deg onset at 6.0 m/s
        "gust_hard_max_ms": 14.0,        # Hard NO-FLY gust ceiling
        "canopy_clearance_min_m": 4.5,   # Production bundle clearance above canopy top
        "max_speed_mult": 1.20,          # Full tactical speed envelope
        "min_rc_margin_go_db": 6.0,      # Production RC margin threshold
    },
}


# ==============================================================================
# Airframe Resolution & Custom Spec Loader
# ==============================================================================
def resolve_airframe_spec(
    airframe: str,
    custom_spec: Optional[str] = None,
) -> AirframeSpec:
    """Resolve an AirframeSpec from the built-in registry or a custom JSON spec."""
    if custom_spec:
        raw_str = custom_spec.strip()
        if raw_str.startswith("{"):
            data = json.loads(raw_str)
        else:
            p = Path(raw_str)
            if not p.exists():
                raise FileNotFoundError(f"Custom spec JSON not found: {custom_spec}")
            data = json.loads(p.read_text(encoding="utf-8"))
        name = str(data.get("name", airframe or "CustomUAV"))
        empty_kg = float(data["empty_kg"])
        cap_kg = float(data["cap_kg"])
        nominal_kwh = float(data["nominal_kwh"])
        v_cruise = float(data.get("v_cruise", 11.5))
        v_vert = float(data.get("v_vert", 4.0))
        mtow = empty_kg + cap_kg
        default_disc = max(0.35, (mtow / 149.9) ** 0.85)
        rotor_disc_scale = float(data.get("rotor_disc_scale", default_disc))
        default_phov = 12.4 * ((mtow / 149.9) ** 1.5) / math.sqrt(rotor_disc_scale)
        p_hover_kw = float(data.get("p_hover_kw", default_phov))
        sling_len_m = float(data.get("sling_len_m", 6.0))
        battery_config = str(data.get("battery_config", f"Custom ({nominal_kwh:.3f} kWh)"))
        return AirframeSpec(
            name=name,
            empty_kg=empty_kg,
            cap_kg=cap_kg,
            nominal_kwh=nominal_kwh,
            v_cruise=v_cruise,
            v_vert=v_vert,
            rotor_disc_scale=rotor_disc_scale,
            p_hover_kw=p_hover_kw,
            sling_len_m=sling_len_m,
            battery_config=battery_config,
        )

    key = AIRFRAME_ALIASES.get(airframe.strip().lower())
    if key is None:
        if airframe in AIRFRAME_REGISTRY:
            key = airframe
        else:
            valid = ", ".join(sorted(AIRFRAME_REGISTRY.keys()))
            raise ValueError(f"Unknown airframe '{airframe}'. Valid: {valid}, or pass --custom-spec.")
    return AIRFRAME_REGISTRY[key]


# ==============================================================================
# Core First-Principles Physics & Nonlinear LiPo Sag Model (Pure NumPy)
# ==============================================================================
def soc_drop_lipo(
    e_wh: float,
    soc_pct: float,
    nominal_kwh: float,
    w_hi_ref: float = T100_PHYSICS_ANCHOR["w_hi_ref_wh_per_pp"],
    w_lo_ref: float = T100_PHYSICS_ANCHOR["w_lo_ref_wh_per_pp"],
    soc_knee: float = T100_PHYSICS_ANCHOR["soc_knee"],
) -> float:
    """Convert lap energy consumption (Wh) at current SOC (%) to SOC drop (pp)."""
    e = max(float(e_wh), 0.0)
    b = max(0.0, min(100.0, float(soc_pct)))
    scale = max(float(nominal_kwh), 1e-6) / REF_NOMINAL_KWH
    w_hi = w_hi_ref * scale
    w_lo = w_lo_ref * scale
    pp_above = max(b - soc_knee, 0.0)
    e_to_knee = pp_above * w_hi
    if e <= e_to_knee:
        return e / w_hi
    return pp_above + (e - e_to_knee) / w_lo


def soc_drop_to_wh(
    soc_start: float,
    soc_end: float,
    nominal_kwh: float,
    w_hi_ref: float = T100_PHYSICS_ANCHOR["w_hi_ref_wh_per_pp"],
    w_lo_ref: float = T100_PHYSICS_ANCHOR["w_lo_ref_wh_per_pp"],
    soc_knee: float = T100_PHYSICS_ANCHOR["soc_knee"],
) -> float:
    """Exact analytical inverse of soc_drop_lipo(): (soc_start, soc_end) -> Wh."""
    b0 = max(0.0, min(100.0, float(soc_start)))
    b1 = max(0.0, min(b0, float(soc_end)))
    scale = max(float(nominal_kwh), 1e-6) / REF_NOMINAL_KWH
    w_hi = w_hi_ref * scale
    w_lo = w_lo_ref * scale
    pp_hi = max(b0 - max(b1, soc_knee), 0.0)
    pp_lo = max(min(b0, soc_knee) - b1, 0.0)
    return pp_hi * w_hi + pp_lo * w_lo


def aero_speed_multipliers(
    d_m: float,
    tau_base_s: float,
    speed_mult: float,
    v_nom: float,
) -> Tuple[float, float]:
    """Aerodynamic cycle-time & energy multipliers vs nominal cruise speed."""
    sm = max(float(speed_mult), 0.45)
    f_raw = (2.0 * max(float(d_m), 1.0) / max(float(v_nom), 1.0)) / max(float(tau_base_s), 20.0)
    f_ct = max(0.05, min(0.85, 0.7732 * f_raw))
    f_ce = max(0.05, min(0.85, 1.0945 * f_raw))
    tau_mult = (1.0 - f_ct) + f_ct / sm
    k_drag = 0.065
    cruise_e = (1.0 - k_drag) / sm + k_drag * (sm * sm)
    e_mult = (1.0 - f_ce) + f_ce * cruise_e
    return max(0.55, tau_mult), max(0.75, e_mult)


def predict_lap_physics(
    spec: AirframeSpec,
    d_m: float,
    dh_m: float,
    payload_kg: float,
    soc_start_pct: float,
    wind_ms: float = 0.0,
    gust_ms: float = 0.0,
    elev_m: float = 350.0,
    slope_deg: float = 15.0,
    speed_mult: float = 1.0,
    alpha_power: float = 1.0,
    delta_dwell_s: float = 0.0,
) -> Dict[str, float]:
    """First-principles actuator-disc momentum + gravity + LiPo sag lap model."""
    p = T100_PHYSICS_ANCHOR
    d = max(float(d_m), 10.0)
    dh = float(dh_m)
    q = max(0.0, min(float(payload_kg), spec.cap_kg * 1.15))
    d3d = math.hypot(d, dh)
    ex_dhp = max(dh - 0.25 * d, 0.0)
    ex_dhn = max(-dh - 0.25 * d, 0.0)

    r_vc = p["src_v_cruise"] / max(spec.v_cruise, 2.0)
    r_vv = p["src_v_vert"] / max(spec.v_vert, 1.0)
    lf = q / max(spec.cap_kg, 1.0) - 0.78

    tau_hov_base = max(p["tau_0"] + p["c_lf"] * lf, 10.0)
    tau_trn_base = max(
        p["c_d"] * r_vc * (d3d / 300.0)
        + p["c_dhp"] * r_vv * (ex_dhp / 100.0)
        + p["c_dhn"] * r_vv * (ex_dhn / 100.0),
        1.0,
    )
    tau_base = max(tau_hov_base + tau_trn_base, 20.0)

    tau_m, e_m = aero_speed_multipliers(d, tau_base, speed_mult, spec.v_cruise)
    w_eff = max(0.0, float(wind_ms)) + 0.35 * max(0.0, float(gust_ms))
    wind_time_factor = 1.0 + 0.0085 * (w_eff ** 1.6)
    tau_trn = tau_trn_base * tau_m * wind_time_factor
    tau_hov = max(10.0, tau_hov_base + float(delta_dwell_s))
    tau_pred = max(20.0, tau_hov + tau_trn)

    m_e = spec.empty_kg
    phi = (
        p["f_loaded_frac"] * ((m_e + q) ** 1.5)
        + (1.0 - p["f_loaded_frac"]) * (m_e ** 1.5)
    ) / math.sqrt(max(spec.rotor_disc_scale, 0.1))

    rho_ratio = math.exp(-(float(elev_m) - 350.0) / AIR_SCALE_HEIGHT_M)
    alt_power_mult = 1.0 / math.sqrt(max(rho_ratio, 0.55))
    wind_power_mult = 1.0 + 0.0065 * (w_eff ** 1.8)
    slope_mult = 1.0 + 0.0006 * max(0.0, float(slope_deg) - 18.0)

    abs_dh = abs(dh)
    m_climb = (m_e + q) if dh >= 0.0 else m_e
    m_desc = m_e if dh >= 0.0 else (m_e + q)
    w_climb_wh = m_climb * G_ACCEL * abs_dh / 3600.0
    w_desc_wh = m_desc * G_ACCEL * abs_dh / 3600.0

    e_aero_wh = (
        (p["k_hov_w_per_kg15"] * tau_hov + p["k_trn_w_per_kg15"] * tau_trn_base)
        * phi
        / 3600.0
    ) * e_m * alt_power_mult * wind_power_mult * slope_mult

    e_grav_wh = p["c_climb_inv_eta"] * w_climb_wh + p["c_desc"] * w_desc_wh
    e_wh_raw = max(10.0, e_aero_wh + e_grav_wh)
    e_wh = max(10.0, e_wh_raw * float(alpha_power))

    dsoc_pp = soc_drop_lipo(e_wh, soc_start_pct, spec.nominal_kwh)
    return {
        "lap_time_s": float(tau_pred),
        "tau_hov_s": float(tau_hov),
        "tau_trn_s": float(tau_trn),
        "e_wh_uncalibrated": float(e_wh_raw),
        "e_wh": float(e_wh),
        "dsoc_pp": float(dsoc_pp),
        "alt_power_mult": float(alt_power_mult),
        "wind_power_mult": float(wind_power_mult),
    }


# ==============================================================================
# RAPTOR / Neural-Fly Online Lap-1 Calibration State
# ==============================================================================
@dataclass
class OnlineCalibrator:
    """Bayesian-shrunk recursive online estimator for [alpha_power, delta_dwell_s].

    Captures exact battery SoH / cold-pack sag, unmodeled micro-wind, and
    ground-crew hook/release speed immediately after Lap 1.
    """
    prior_w_power: float = 0.65
    prior_w_dwell: float = 1.00
    alpha_sum: float = 0.0
    alpha_w_sum: float = 0.0
    dwell_sum: float = 0.0
    dwell_w_sum: float = 0.0
    n_obs: int = 0

    @property
    def alpha_power(self) -> float:
        if self.alpha_w_sum <= 0.0:
            return 1.0
        raw = (self.prior_w_power * 1.0 + self.alpha_sum) / (self.prior_w_power + self.alpha_w_sum)
        return float(max(0.70, min(1.60, raw)))

    @property
    def delta_dwell_s(self) -> float:
        if self.dwell_w_sum <= 0.0:
            return 0.0
        raw = self.dwell_sum / (self.prior_w_dwell + self.dwell_w_sum)
        return float(max(-35.0, min(75.0, raw)))

    @property
    def is_calibrated(self) -> bool:
        return self.n_obs > 0

    def update(
        self,
        spec: AirframeSpec,
        d_m: float,
        dh_m: float,
        payload_kg: float,
        soc_start_pct: float,
        actual_dsoc_pp: float,
        actual_time_s: Optional[float] = None,
        wind_ms: float = 0.0,
        gust_ms: float = 0.0,
        elev_m: float = 350.0,
        slope_deg: float = 15.0,
        speed_mult: float = 1.0,
        is_first_lap_staging: bool = False,
    ) -> Dict[str, float]:
        """Update online calibration factors from an observed completed lap."""
        pred0 = predict_lap_physics(
            spec=spec,
            d_m=d_m,
            dh_m=dh_m,
            payload_kg=payload_kg,
            soc_start_pct=soc_start_pct,
            wind_ms=wind_ms,
            gust_ms=gust_ms,
            elev_m=elev_m,
            slope_deg=slope_deg,
            speed_mult=speed_mult,
            alpha_power=1.0,
            delta_dwell_s=0.0,
        )
        obs_dwell_delta = 0.0
        e_ref_wh = pred0["e_wh"]
        if actual_time_s is not None and actual_time_s > 10.0:
            obs_dwell_delta = float(max(-45.0, min(90.0, float(actual_time_s) - pred0["lap_time_s"])))
            # Orthogonalize: evaluate energy expected GIVEN observed dwell delta so hover time is not double-counted
            pred_dw = predict_lap_physics(
                spec=spec,
                d_m=d_m,
                dh_m=dh_m,
                payload_kg=payload_kg,
                soc_start_pct=soc_start_pct,
                wind_ms=wind_ms,
                gust_ms=gust_ms,
                elev_m=elev_m,
                slope_deg=slope_deg,
                speed_mult=speed_mult,
                alpha_power=1.0,
                delta_dwell_s=obs_dwell_delta,
            )
            e_ref_wh = pred_dw["e_wh"]

        soc_end = max(0.0, soc_start_pct - max(0.0, float(actual_dsoc_pp)))
        e_obs_wh = soc_drop_to_wh(soc_start_pct, soc_end, spec.nominal_kwh)
        ratio_e = float(max(0.55, min(1.85, e_obs_wh / max(e_ref_wh, 15.0))))

        w_lap = 0.65 if is_first_lap_staging else 1.0
        self.alpha_sum += w_lap * ratio_e
        self.alpha_w_sum += w_lap
        if actual_time_s is not None and actual_time_s > 10.0:
            self.dwell_sum += w_lap * obs_dwell_delta
            self.dwell_w_sum += w_lap

        self.n_obs += 1
        return {
            "obs_energy_ratio": ratio_e,
            "obs_dwell_delta_s": obs_dwell_delta,
            "alpha_power": self.alpha_power,
            "delta_dwell_s": self.delta_dwell_s,
            "n_obs": float(self.n_obs),
        }


# ==============================================================================
# 2.4 GHz Mountain RC Link Budget (ITU-R P.526 Knife-Edge + ITU-R P.833 Foliage)
# ==============================================================================
def evaluate_rc_link(
    d_m: float,
    dh_m: float,
    canopy_h_m: float,
    rc_mode: str = "direct_rc",
    rc_blocked_m: float = 0.0,
    cruise_alt_agl_m: float = 25.0,
) -> Dict[str, Any]:
    """Compute 2.4 GHz O3+/O4 RC link margin, latency, and go/no-go status."""
    mode = rc_mode.strip().lower()
    if mode not in ("direct_rc", "relay_node", "4g_dongle", "dual_rc_ab"):
        raise ValueError(f"Unsupported rc_mode: {rc_mode}")

    d3 = max(3.0, math.hypot(max(float(d_m), 1.0), float(dh_m)))
    fspl = 20.0 * math.log10(d3) + 20.0 * math.log10(2400.0) - 27.55

    blk = max(0.0, float(rc_blocked_m))
    if blk > 0.0:
        d1 = 0.5 * d3
        d2 = 0.5 * d3
        v = blk * math.sqrt(2.0 * (d1 + d2) / (LAMBDA_24_M * d1 * d2))
        ke_loss = max(0.0, 6.9 + 20.0 * math.log10(math.sqrt((v - 0.1) ** 2 + 1.0) + v - 0.1)) if v > -0.78 else 0.0
    else:
        ke_loss = 0.0

    fol_len = 0.0
    if canopy_h_m > 2.0:
        if blk > 0.5:
            fol_len = min(0.35 * d3, 25.0 + 2.5 * canopy_h_m)
        elif cruise_alt_agl_m < canopy_h_m + 5.0:
            fol_len = min(0.25 * d3, 20.0)
        else:
            fol_len = min(18.0, 0.04 * d3)
    fol_loss = min(35.0, 2.06 * (fol_len ** 0.6)) if fol_len > 0.0 else 0.0

    direct_loss = fspl + ke_loss + fol_loss
    direct_margin = RC_MAX_ALLOWABLE_LOSS_DB - direct_loss

    eff_loss = direct_loss
    eff_margin = direct_margin
    nlos_type = "TERRAIN_NLOS" if blk > 0.5 else ("FOLIAGE_NLOS" if fol_len > 15.0 else "LOS")
    via_relay = False
    advisory = "Direct 2.4 GHz LOS link healthy / 直连图传链路良好"

    if mode == "relay_node":
        rem_blk = max(0.0, blk - 18.0)
        if rem_blk > 0.0:
            d1r = 0.35 * d3
            d2r = 0.35 * d3
            vr = rem_blk * math.sqrt(2.0 * (d1r + d2r) / (LAMBDA_24_M * d1r * d2r))
            ke_r = max(0.0, 6.9 + 20.0 * math.log10(math.sqrt((vr - 0.1) ** 2 + 1.0) + vr - 0.1)) if vr > -0.78 else 0.0
            nlos_type = "RELAY_NLOS"
        else:
            ke_r = 0.0
            nlos_type = "RELAY_LOS"
        fspl_r = 20.0 * math.log10(max(3.0, 0.6 * d3)) + 20.0 * math.log10(2400.0) - 27.55
        relay_loss = fspl_r + ke_r + 0.4 * fol_loss
        relay_margin = RC_MAX_ALLOWABLE_LOSS_DB - relay_loss
        if relay_margin > eff_margin:
            eff_margin = relay_margin
            eff_loss = relay_loss
            via_relay = True
        if eff_margin < 0.0:
            advisory = (
                "Double-ridge/extreme obstruction exceeds single relay! Switch to dual_rc_ab or verified 4g_dongle. / "
                "双山脊/重度遮挡超出单中继能力，必须切换双控接力(dual_rc_ab)或实测有网的4G模块。"
            )
        else:
            advisory = "Ridge relay clears obstruction / 山脊中继已跨过遮挡"

    elif mode == "4g_dongle":
        if eff_margin < 12.0:
            eff_margin = 12.0
            eff_loss = RC_MAX_ALLOWABLE_LOSS_DB - 12.0
            nlos_type = "4G_FALLBACK"
            via_relay = True
            advisory = (
                "4G cellular hybrid active (+12 dB fallback, ~95 ms). MUST verify 4G RSRP on-site; if weak, use dual_rc_ab. / "
                "4G混合图传兜底已启用(+12 dB, ~95 ms)，起飞前必须现场确认4G信号满格，无公网山谷请改用dual_rc_ab。"
            )
        else:
            advisory = "Direct O4 LOS active with 4G cellular hot-standby / 直连LOS良好，4G模块热备"

    elif mode == "dual_rc_ab":
        d_half = max(3.0, 0.55 * d3)
        fspl_b = 20.0 * math.log10(d_half) + 20.0 * math.log10(2400.0) - 27.55
        rem_blk_b = max(0.0, blk - 35.0)
        ke_b = 0.0
        if rem_blk_b > 0.0:
            vb = rem_blk_b * math.sqrt(4.0 / (LAMBDA_24_M * d_half))
            ke_b = max(0.0, 6.9 + 20.0 * math.log10(math.sqrt((vb - 0.1) ** 2 + 1.0) + vb - 0.1)) if vb > -0.78 else 0.0
        dual_loss = fspl_b + ke_b + 0.3 * fol_loss
        dual_margin = max(11.5, RC_MAX_ALLOWABLE_LOSS_DB - dual_loss) if rem_blk_b <= 0.0 else (RC_MAX_ALLOWABLE_LOSS_DB - dual_loss)
        if dual_margin > eff_margin:
            eff_margin = dual_margin
            eff_loss = RC_MAX_ALLOWABLE_LOSS_DB - eff_margin
            nlos_type = "DUAL_RC_HANDOFF_LOS" if rem_blk_b <= 0.0 else "DUAL_RC_MARGINAL"
            via_relay = True
        advisory = "Dual-RC Pad A/B handoff physically clears ridge NLOS (30 ms) / AB双控接力物理跨脊，低时延可靠"

    else:
        if eff_margin < 0.0:
            advisory = (
                "DIRECT RC LINK LOST behind ridge! Switch to dual_rc_ab, verified 4g_dongle, or ridge relay_node. / "
                "山脊遮挡导致直连遥控失联！严禁起飞，请切换双控(dual_rc_ab)、4G模块或山脊中继。"
            )
        elif eff_margin < 10.0:
            advisory = (
                "Marginal direct RC link (< +10 dB). Climb higher or deploy relay/dual_rc_ab. / "
                "直连信号裕量偏低(<+10 dB)，建议抬升巡航高度或启用中继/双控。"
            )

    if mode == "4g_dongle" and nlos_type == "4G_FALLBACK":
        latency_ms = 95.0
    elif eff_margin >= 12.0:
        latency_ms = 30.0
    elif eff_margin >= 0.0:
        latency_ms = 30.0 + (12.0 - eff_margin) * 14.0
    else:
        latency_ms = min(400.0, 200.0 + (-eff_margin) * 10.0)

    quality = float(max(0.0, min(1.0, (eff_margin + 5.0) / 27.0)))
    return {
        "rc_mode": mode,
        "d3_m": round(d3, 2),
        "rc_blocked_m": round(blk, 2),
        "direct_margin_db": round(direct_margin, 2),
        "link_margin_db": round(eff_margin, 2),
        "rssi_dbm": round(RC_TX_EIRP_DBM_24 - eff_loss, 2),
        "rc_link_quality": round(quality, 3),
        "rc_latency_ms": round(latency_ms, 1),
        "nlos_type": nlos_type,
        "via_relay": via_relay,
        "link_lost": bool(eff_margin < 0.0),
        "advisory": advisory,
    }


# ==============================================================================
# Pure-NumPy Actor / Ensemble & Conformal Parameter Loader
# ==============================================================================
def _sigmoid_scalar(x: float) -> float:
    xc = max(-20.0, min(20.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc))


class PureNumpyPolicyEnsemble:
    """Loads AeroLift v2.2 ensemble, Exp 3 universal RL, or falls back to analytical physics."""

    def __init__(self, script_dir: Path) -> None:
        self.script_dir = script_dir
        self.actors: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.model_version: str = "T100-PhysicsAnchor-Analytical (standalone fallback)"
        self.policy_source: str = "embedded_analytical_fallback"
        self.is_v22_ensemble: bool = False
        self.obs_dim: int = 13
        self._try_load()

    def _extract_actors_from_npz(self, data: Dict[str, np.ndarray]) -> List[Tuple[np.ndarray, ...]]:
        actors: List[Tuple[np.ndarray, ...]] = []
        for pfx in ("a_", "actor_", ""):
            k_w1 = f"{pfx}W1"
            k_b1 = f"{pfx}b1"
            k_w2 = f"{pfx}W2"
            k_b2 = f"{pfx}b2"
            k_w3 = f"{pfx}W3"
            k_b3 = f"{pfx}b3"
            if all(k in data for k in (k_w1, k_b1, k_w2, k_b2, k_w3, k_b3)):
                w1 = np.asarray(data[k_w1], dtype=np.float64)
                if w1.ndim == 3:
                    k_ens = w1.shape[0]
                    for i in range(k_ens):
                        actors.append((
                            w1[i],
                            np.asarray(data[k_b1][i], dtype=np.float64),
                            np.asarray(data[k_w2][i], dtype=np.float64),
                            np.asarray(data[k_b2][i], dtype=np.float64),
                            np.asarray(data[k_w3][i], dtype=np.float64),
                            np.asarray(data[k_b3][i], dtype=np.float64),
                        ))
                    return actors
                if w1.ndim == 2:
                    actors.append((
                        w1,
                        np.asarray(data[k_b1], dtype=np.float64),
                        np.asarray(data[k_w2], dtype=np.float64),
                        np.asarray(data[k_b2], dtype=np.float64),
                        np.asarray(data[k_w3], dtype=np.float64),
                        np.asarray(data[k_b3], dtype=np.float64),
                    ))
                    return actors

        for template in ("m{i}_a_", "member_{i}_a_", "seed{i}_a_", "ens{i}_a_", "m{i}_", "member_{i}_", "actor_{i}_"):
            found: List[Tuple[np.ndarray, ...]] = []
            for i in range(32):
                pfx = template.format(i=i)
                keys = [f"{pfx}{k}" for k in ("W1", "b1", "W2", "b2", "W3", "b3")]
                if all(k in data for k in keys):
                    found.append(tuple(np.asarray(data[k], dtype=np.float64) for k in keys))
                else:
                    if i > 0:
                        break
            if found:
                return found

        return actors

    def _try_load(self) -> None:
        v22_path = self.script_dir / "aerolift_v22_final_ensemble.npz"
        if v22_path.exists():
            try:
                z = np.load(v22_path, allow_pickle=False)
                sd = {k: z[k] for k in z.files}
                actors = self._extract_actors_from_npz(sd)
                if actors:
                    self.actors = actors
                    self.obs_dim = int(actors[0][0].shape[0])
                    self.is_v22_ensemble = True
                    self.model_version = f"AeroLift-v2.2-Final-Ensemble (K={len(actors)})"
                    self.policy_source = str(v22_path)
                    return
            except Exception:
                pass

        exp3_candidates = [
            self.script_dir / "ours_physics_conditioned_universal_rl.npz",
            self.script_dir.parent / "experiments" / "icml2027_benchmark" / "exp3_universal_rl_baselines" / "ours_physics_conditioned_universal_rl.npz",
        ]
        for cand in exp3_candidates:
            if cand.exists():
                try:
                    z = np.load(cand, allow_pickle=False)
                    sd = {k: z[k] for k in z.files}
                    actors = self._extract_actors_from_npz(sd)
                    if actors:
                        self.actors = actors
                        self.obs_dim = int(actors[0][0].shape[0])
                        self.model_version = "Exp3-PhysicsConditioned-UniversalRL + T100-PhysicsAnchor (fallback)"
                        self.policy_source = str(cand)
                        return
                except Exception:
                    pass

    def predict_action(self, obs13: np.ndarray, spec: AirframeSpec) -> Dict[str, float]:
        """Forward pass through ensemble/actor; returns proposal & epistemic uncertainty."""
        if not self.actors:
            return {
                "continue_logit": 1.0,
                "payload_kg": 0.90 * spec.cap_kg,
                "v_cruise_ms": 1.00 * spec.v_cruise,
                "epistemic_std": 0.0,
            }

        x = np.asarray(obs13, dtype=np.float64)
        if x.shape[0] < self.obs_dim:
            pad = np.zeros(self.obs_dim - x.shape[0], dtype=np.float64)
            x = np.concatenate([x, pad])
        elif x.shape[0] > self.obs_dim:
            x = x[: self.obs_dim]

        outs = []
        for W1, b1, W2, b2, W3, b3 in self.actors:
            a1 = np.tanh(x @ W1 + b1)
            a2 = np.tanh(a1 @ W2 + b2)
            outs.append(a2 @ W3 + b3)
        arr = np.stack(outs, axis=0)
        mean_z = arr.mean(axis=0)
        epistemic = float(arr.std(axis=0).mean()) if arr.shape[0] > 1 else 0.0

        cont_logit = float(math.tanh(float(mean_z[0])))
        pay_r = _sigmoid_scalar(float(mean_z[1]))
        spd_r = _sigmoid_scalar(float(mean_z[2]))
        q_kg = (0.52 + 0.48 * pay_r) * spec.cap_kg
        v_cr = (0.75 + 0.45 * spd_r) * spec.v_cruise
        return {
            "continue_logit": cont_logit,
            "payload_kg": float(q_kg),
            "v_cruise_ms": float(v_cr),
            "epistemic_std": epistemic,
        }


class ConformalCVaRModel:
    """Loads `neurobem_conformal_cvar_params.npz` (heteroscedastic Laplace-NLL Conformal CVaR)
    or falls back cleanly to embedded T100 zero-leakage quantiles."""

    def __init__(self, script_dir: Path) -> None:
        self.script_dir = script_dir
        self.params: Dict[str, float] = dict(DEFAULT_CONFORMAL_PARAMS)
        self.conformal_source: str = "T100-ZeroLeakage-ConformalCVaR99 (embedded fallback)"
        self.is_neurobem: bool = False
        self.nb_cal: Optional[Dict[str, Any]] = None
        self._try_load()

    def _try_load(self) -> None:
        p = self.script_dir / "neurobem_conformal_cvar_params.npz"
        if not p.exists():
            return
        try:
            z = np.load(p, allow_pickle=False)
            # Pattern 1: Track 1 full NeuroBEM heteroscedastic ConformalCVaRCalibrator arrays
            req_nb = ("cal_z_mu", "cal_z_sd", "cal_w", "cal_b", "cal_sigma_bounds", "cal_alphas", "cal_q", "cal_cvar")
            if all(k in z.files for k in req_nb):
                alphas = [float(a) for a in np.asarray(z["cal_alphas"], dtype=np.float64).ravel()]
                q_arr = np.asarray(z["cal_q"], dtype=np.float64).ravel()
                c_arr = np.asarray(z["cal_cvar"], dtype=np.float64).ravel()
                q_map = {round(a, 2): float(q_arr[i]) for i, a in enumerate(alphas)}
                c_map = {round(a, 2): float(c_arr[i]) for i, a in enumerate(alphas)}
                bounds = np.asarray(z["cal_sigma_bounds"], dtype=np.float64).ravel()
                self.nb_cal = {
                    "z_mu": np.asarray(z["cal_z_mu"], dtype=np.float64).ravel(),
                    "z_sd": np.maximum(np.asarray(z["cal_z_sd"], dtype=np.float64).ravel(), 1e-6),
                    "w": np.asarray(z["cal_w"], dtype=np.float64).ravel(),
                    "b": float(np.asarray(z["cal_b"], dtype=np.float64).ravel()[0]),
                    "log_min": math.log(max(float(bounds[0]), 0.1)),
                    "log_max": math.log(max(float(bounds[1]), 1.0)),
                    "q95": q_map.get(0.95, 2.605),
                    "q99": q_map.get(0.99, 4.995),
                    "cvar99": c_map.get(0.99, 7.060),
                    "n_cal": int(np.asarray(z["cal_n_cal"]).ravel()[0]) if "cal_n_cal" in z.files else 0,
                }
                self.is_neurobem = True
                self.conformal_source = f"{p} (NeuroBEM-Heteroscedastic-CVaR99, n_cal={self.nb_cal['n_cal']})"
                return

            # Pattern 2: Scalar quantile dictionary npz
            loaded_any = False
            key_map = {
                "q95_std_exante": ("q95_std_exante", "q95_exante", "q95_base"),
                "q99_std_exante": ("q99_std_exante", "q99_exante", "q99_base"),
                "cvar99_std_exante": ("cvar99_std_exante", "cvar99_exante", "cvar99_base"),
                "q95_std_adapted": ("q95_std_adapted", "q95_adapted", "q95_online"),
                "q99_std_adapted": ("q99_std_adapted", "q99_adapted", "q99_online"),
                "cvar99_std_adapted": ("cvar99_std_adapted", "cvar99_adapted", "cvar99_online"),
            }
            for dst, aliases in key_map.items():
                for a in aliases:
                    if a in z.files:
                        val = float(np.asarray(z[a]).reshape(-1)[0])
                        if math.isfinite(val) and val > 0.0:
                            self.params[dst] = val
                            loaded_any = True
                            break
            if loaded_any:
                self.is_neurobem = True
                self.conformal_source = str(p)
        except Exception:
            pass

    def uncertainty_bounds(
        self,
        pred_dsoc_pp: float,
        calibrated: bool,
        lap_idx: int = 0,
        wind_ms: float = 0.0,
        gust_ms: float = 0.0,
        epistemic_std: float = 0.0,
        d_m: float = 250.0,
        dh_m: float = 0.0,
        lap_time_s: float = 100.0,
        v_cruise_nom: float = 12.0,
    ) -> Dict[str, float]:
        """Compute heteroscedastic Conformal Q95, Q98, Q99, and CVaR-99 upper bounds on lap dSOC."""
        wind_inflate = 1.0 + 0.025 * max(0.0, float(wind_ms) - 3.0) + 0.030 * max(0.0, float(gust_ms) - 1.5)
        scale_fb = math.sqrt(max(float(pred_dsoc_pp), self.params["min_dsoc_scale_pp"]))

        if self.nb_cal is not None:
            nb = self.nb_cal
            d3d = math.hypot(max(float(d_m), 1.0), float(dh_m))
            slope_sin = float(dh_m) / max(d3d, 1.0)
            dh_ratio = min(3.0, abs(float(dh_m)) / max(float(d_m), 1.0))
            v_ratio = min(2.0, max(0.0, (2.0 * d3d / max(float(lap_time_s), 1.0)) / max(float(v_cruise_nom), 1.0)))
            is_first = 1.0 if lap_idx == 0 else 0.0
            z_vec = np.array([math.log(max(float(pred_dsoc_pp), 1.0)), slope_sin, dh_ratio, v_ratio, is_first], dtype=np.float64)
            z_norm = np.clip((z_vec - nb["z_mu"]) / nb["z_sd"], -6.0, 6.0)
            log_s = float(np.clip(float(np.dot(z_norm, nb["w"])) + nb["b"], nb["log_min"], nb["log_max"]))
            sigma_hat = math.exp(log_s)
            # Online RAPTOR adaptation shrinks residual scale by empirically verified T100 ratio (0.755)
            adapt_shrink = 0.755 if calibrated else 1.0
            sig_eff = sigma_hat * adapt_shrink * wind_inflate
            q95_m = nb["q95"] * sig_eff
            q99_m = nb["q99"] * sig_eff
            q98_m = (0.45 * nb["q95"] + 0.55 * nb["q99"]) * sig_eff
            cvar99_m = nb["cvar99"] * sig_eff
        else:
            if calibrated:
                q95_m = self.params["q95_std_adapted"] * scale_fb * wind_inflate
                q98_m = self.params["q98_std_adapted"] * scale_fb * wind_inflate
                q99_m = self.params["q99_std_adapted"] * scale_fb * wind_inflate
                cvar99_m = self.params["cvar99_std_adapted"] * scale_fb * wind_inflate
            else:
                if lap_idx == 0:
                    q95_m = self.params["q95_std_exante"] * scale_fb * wind_inflate
                    q98_m = self.params["lap0_q98_std_exante"] * scale_fb * wind_inflate
                    q99_m = self.params["lap0_q99_std_exante"] * scale_fb * wind_inflate
                    cvar99_m = self.params["lap0_cvar99_std_exante"] * scale_fb * wind_inflate
                else:
                    q95_m = self.params["q95_std_exante"] * scale_fb * wind_inflate
                    q98_m = self.params["q98_std_exante"] * scale_fb * wind_inflate
                    q99_m = self.params["q99_std_exante"] * scale_fb * wind_inflate
                    cvar99_m = self.params["cvar99_std_exante"] * scale_fb * wind_inflate

        ep_add = float(epistemic_std) * self.params["epistemic_std_mult"] * scale_fb
        return {
            "q95_margin_pp": float(q95_m + 0.65 * ep_add),
            "q98_margin_pp": float(q98_m + 0.85 * ep_add),
            "q99_margin_pp": float(q99_m + ep_add),
            "cvar99_margin_pp": float(cvar99_m + 1.25 * ep_add),
            "q95_dsoc_pp": float(pred_dsoc_pp + q95_m + 0.65 * ep_add),
            "q98_dsoc_pp": float(pred_dsoc_pp + q98_m + 0.85 * ep_add),
            "q99_dsoc_pp": float(pred_dsoc_pp + q99_m + ep_add),
            "cvar99_dsoc_pp": float(pred_dsoc_pp + cvar99_m + 1.25 * ep_add),
        }


# ==============================================================================
# Main FlightAdvisor SDK
# ==============================================================================
class FlightAdvisor:
    """Production real-drone tactical dispatch & Conformal CVaR-99 safety advisor."""

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else Path(__file__).resolve().parent
        self.policy = PureNumpyPolicyEnsemble(self.model_dir)
        self.conformal = ConformalCVaRModel(self.model_dir)

    def _build_obs13(
        self,
        spec: AirframeSpec,
        soc_pct: float,
        lap_idx: int,
        max_laps: int,
        d_m: float,
        dh_m: float,
        slope_deg: float,
        elev_m: float,
        wind_ms: float,
        gust_ms: float,
        rc_margin_db: float,
        sky_occlusion_frac: float,
        rth_floor_pct: float,
        alpha_power: float,
        delta_dwell_s: float,
    ) -> Tuple[np.ndarray, float, float]:
        p_full = predict_lap_physics(
            spec, d_m, dh_m, 0.98 * spec.cap_kg, soc_pct,
            wind_ms=wind_ms, gust_ms=gust_ms, elev_m=elev_m, slope_deg=slope_deg,
            speed_mult=1.15, alpha_power=alpha_power, delta_dwell_s=delta_dwell_s,
        )
        p_shed = predict_lap_physics(
            spec, d_m, dh_m, 0.52 * spec.cap_kg, soc_pct,
            wind_ms=wind_ms, gust_ms=gust_ms, elev_m=elev_m, slope_deg=slope_deg,
            speed_mult=1.00, alpha_power=alpha_power, delta_dwell_s=delta_dwell_s,
        )
        dsoc_full = p_full["dsoc_pp"]
        dsoc_shed = p_shed["dsoc_pp"]
        rem_safe_laps = max(-1.0, min(8.0, (soc_pct - rth_floor_pct) / max(dsoc_full, 1.0)))
        laps_left = max(0.0, min(1.0, (max_laps - lap_idx) / max(float(max_laps), 1.0)))
        cap_ratio = spec.cap_kg / max(spec.empty_kg + spec.cap_kg, 1.0)

        obs = np.array([
            max(0.0, min(1.0, soc_pct / 100.0)),
            max(-0.5, min(1.0, (soc_pct - rth_floor_pct) / max(100.0 - rth_floor_pct, 1.0))),
            max(0.0, min(2.5, dsoc_full / max(soc_pct, 1.0))),
            max(0.0, min(2.5, dsoc_shed / max(soc_pct, 1.0))),
            rem_safe_laps / 8.0,
            laps_left,
            cap_ratio,
            max(0.0, min(2.0, d_m / 600.0)),
            max(-1.5, min(1.5, dh_m / 200.0)),
            max(0.0, min(1.5, slope_deg / 45.0)),
            max(0.0, min(1.5, wind_ms / 10.0)),
            max(0.0, min(1.0, sky_occlusion_frac)),
            max(0.0, min(1.0, (rc_margin_db + 10.0) / 40.0)),
        ], dtype=np.float64)
        return obs, dsoc_full, dsoc_shed

    def advise(
        self,
        airframe: str = "T100S",
        d_m: float = 250.0,
        dh_m: float = 40.0,
        slope_deg: float = 20.0,
        elev_m: float = 400.0,
        wind_ms: float = 2.5,
        gust_ms: Optional[float] = None,
        canopy_h_m: float = 15.0,
        soc_pct: float = 95.0,
        lap_idx: int = 0,
        rc_mode: str = "direct_rc",
        rc_blocked_m: float = 0.0,
        trial_mode: str = "field_trial",
        max_laps: int = 6,
        custom_spec: Optional[str] = None,
        calibrator: Optional[OnlineCalibrator] = None,
        target_payload_kg: Optional[float] = None,
        strict_cvar99_rth: bool = False,
    ) -> Dict[str, Any]:
        """Run full pre-flight / per-lap tactical check and return mission card dict."""
        t0 = time.perf_counter()

        spec = resolve_airframe_spec(airframe, custom_spec=custom_spec)
        tmode = trial_mode.strip().lower()
        if tmode not in TRIAL_MODES:
            raise ValueError(f"Invalid trial_mode '{trial_mode}'. Use 'field_trial' or 'production'.")
        limits = TRIAL_MODES[tmode]

        gust = float(gust_ms) if gust_ms is not None else round(0.35 * max(0.0, float(wind_ms)), 2)
        alpha_p = calibrator.alpha_power if calibrator is not None else 1.0
        delta_dw = calibrator.delta_dwell_s if calibrator is not None else 0.0
        is_cal = calibrator.is_calibrated if calibrator is not None else False

        overrides: List[str] = []
        decision = "GO"
        action_code = "CONTINUE"

        # 1. Compute required canopy clearance & aircraft AGL altitude
        wind_extra_clr = 0.55 * max(0.0, wind_ms - 3.5) + 0.35 * max(0.0, gust - 1.5)
        slope_extra_clr = 0.08 * max(0.0, slope_deg - 20.0)
        clearance_above_canopy_m = max(
            limits["canopy_clearance_min_m"],
            limits["canopy_clearance_min_m"] + wind_extra_clr + slope_extra_clr,
        )
        aircraft_agl_m = max(12.0, float(canopy_h_m) + spec.sling_len_m + clearance_above_canopy_m)
        cruise_alt_above_pad_m = max(aircraft_agl_m, max(0.0, float(dh_m)) + aircraft_agl_m)

        # 2. Evaluate 2.4 GHz RC link budget
        rc_info = evaluate_rc_link(
            d_m=d_m,
            dh_m=dh_m,
            canopy_h_m=canopy_h_m,
            rc_mode=rc_mode,
            rc_blocked_m=rc_blocked_m,
            cruise_alt_agl_m=aircraft_agl_m,
        )

        # 3. Build 13D dimensionless physics state & query RL policy ensemble
        sky_occ = min(0.85, max(0.10, (canopy_h_m / 30.0) * 0.45 + (slope_deg / 45.0) * 0.30))
        obs13, _, _ = self._build_obs13(
            spec=spec,
            soc_pct=soc_pct,
            lap_idx=lap_idx,
            max_laps=max_laps,
            d_m=d_m,
            dh_m=dh_m,
            slope_deg=slope_deg,
            elev_m=elev_m,
            wind_ms=wind_ms,
            gust_ms=gust,
            rc_margin_db=rc_info["link_margin_db"],
            sky_occlusion_frac=sky_occ,
            rth_floor_pct=limits["rth_soc_floor_pct"],
            alpha_power=alpha_p,
            delta_dwell_s=delta_dw,
        )
        prop = self.policy.predict_action(obs13, spec)

        if target_payload_kg is not None:
            rec_payload_kg = max(0.0, min(spec.cap_kg, float(target_payload_kg)))
        else:
            rec_payload_kg = max(0.50 * spec.cap_kg, min(0.98 * spec.cap_kg, prop["payload_kg"]))
        rec_v_ms = max(0.70 * spec.v_cruise, min(limits["max_speed_mult"] * spec.v_cruise, prop["v_cruise_ms"]))

        # 4. Wind & Swing Envelope Shield
        if wind_ms > limits["wind_hard_max_ms"] or gust > limits["gust_hard_max_ms"]:
            decision = "NO-FLY"
            action_code = "ABORT_WEATHER"
            overrides.append(
                f"WIND_HARD_LIMIT: steady {wind_ms:.1f} m/s (limit <= {limits['wind_hard_max_ms']:.1f}) "
                f"or gust {gust:.1f} m/s (limit <= {limits['gust_hard_max_ms']:.1f}) — swing/canopy clip risk"
            )
            rec_v_ms = min(rec_v_ms, 0.70 * spec.v_cruise)
        elif wind_ms > limits["wind_caution_ms"]:
            if decision == "GO":
                decision = "CAUTION"
            v_cap = max(5.5, spec.v_cruise * (1.0 - 0.045 * (wind_ms - limits["wind_caution_ms"])))
            if rec_v_ms > v_cap:
                rec_v_ms = v_cap
            overrides.append(
                f"WIND_SWING_DERATE: wind {wind_ms:.1f} m/s > {limits['wind_caution_ms']:.1f} m/s -> "
                f"capped speed to {rec_v_ms:.1f} m/s & boosted canopy clearance to {clearance_above_canopy_m:.1f} m"
            )

        # 5. RC Link Shield
        if rc_info["link_lost"]:
            decision = "NO-FLY"
            action_code = "ABORT_RC_LINK"
            overrides.append(
                f"RC_LINK_LOSS_BLOCKED: {rc_info['rc_mode']} margin {rc_info['link_margin_db']:+.1f} dB < 0 dB "
                f"(ridge {rc_blocked_m:.1f} m) -> switch to dual_rc_ab or verified 4g_dongle"
            )
        elif rc_info["link_margin_db"] < limits["min_rc_margin_go_db"]:
            if decision == "GO":
                decision = "CAUTION"
            rec_v_ms = min(rec_v_ms, 8.0)
            overrides.append(
                f"RC_LINK_MARGINAL: margin {rc_info['link_margin_db']:+.1f} dB < +{limits['min_rc_margin_go_db']:.0f} dB -> "
                f"capped speed to {rec_v_ms:.1f} m/s"
            )
        elif rc_info["rc_mode"] == "4g_dongle" and rc_info["nlos_type"] == "4G_FALLBACK":
            overrides.append(
                "4G_CELLULAR_VERIFY: direct O4 NLOS bypassed by 4G dongle (+12 dB fallback) — confirm live 4G signal before launch"
            )

        # 6. Conformal CVaR-99 Battery Shield & Organic Tail-Lap Payload Shedding
        def _eval_candidate(q_kg: float, v_ms: float) -> Tuple[Dict[str, float], Dict[str, float]]:
            sm = v_ms / max(spec.v_cruise, 2.0)
            ph = predict_lap_physics(
                spec=spec,
                d_m=d_m,
                dh_m=dh_m,
                payload_kg=q_kg,
                soc_start_pct=soc_pct,
                wind_ms=wind_ms,
                gust_ms=gust,
                elev_m=elev_m,
                slope_deg=slope_deg,
                speed_mult=sm,
                alpha_power=alpha_p,
                delta_dwell_s=delta_dw,
            )
            ub = self.conformal.uncertainty_bounds(
                pred_dsoc_pp=ph["dsoc_pp"],
                calibrated=is_cal,
                lap_idx=lap_idx,
                wind_ms=wind_ms,
                gust_ms=gust,
                epistemic_std=prop["epistemic_std"],
                d_m=d_m,
                dh_m=dh_m,
                lap_time_s=ph["lap_time_s"],
                v_cruise_nom=spec.v_cruise,
            )
            return ph, ub

        phys, ubound = _eval_candidate(rec_payload_kg, rec_v_ms)
        exp_end_soc = soc_pct - phys["dsoc_pp"]
        q95_end_soc = soc_pct - ubound["q95_dsoc_pp"]
        q98_end_soc = soc_pct - ubound["q98_dsoc_pp"]
        q99_end_soc = soc_pct - ubound["q99_dsoc_pp"]
        cvar99_end_soc = soc_pct - ubound["cvar99_dsoc_pp"]

        rth_floor = limits["rth_soc_floor_pct"]
        q99_floor = rth_floor if strict_cvar99_rth else limits["rth_q99_floor_pct"]
        cvar_floor = rth_floor if strict_cvar99_rth else limits["rth_cvar99_floor_pct"]

        soc_violation = (
            soc_pct <= rth_floor
            or exp_end_soc < rth_floor
            or q98_end_soc < rth_floor
            or q99_end_soc < q99_floor
            or cvar99_end_soc < cvar_floor
        )

        shed_applied = False
        if soc_violation:
            found_shed = False
            if target_payload_kg is None and soc_pct > rth_floor + 4.0:
                v_eco = min(rec_v_ms, 0.85 * spec.v_cruise)
                for frac in (0.85, 0.75, 0.65, 0.55, 0.45):
                    q_try = round(frac * spec.cap_kg, 1)
                    if q_try >= rec_payload_kg - 1.0:
                        continue
                    ph_t, ub_t = _eval_candidate(q_try, v_eco)
                    e_end = soc_pct - ph_t["dsoc_pp"]
                    q98_end = soc_pct - ub_t["q98_dsoc_pp"]
                    q99_end = soc_pct - ub_t["q99_dsoc_pp"]
                    cv_end = soc_pct - ub_t["cvar99_dsoc_pp"]
                    if e_end >= rth_floor and q98_end >= rth_floor and q99_end >= q99_floor and cv_end >= cvar_floor:
                        orig_q = rec_payload_kg
                        rec_payload_kg = q_try
                        rec_v_ms = v_eco
                        phys, ubound = ph_t, ub_t
                        exp_end_soc = e_end
                        q95_end_soc = soc_pct - ub_t["q95_dsoc_pp"]
                        q99_end_soc = q99_end
                        cvar99_end_soc = cv_end
                        found_shed = True
                        shed_applied = True
                        if decision == "GO":
                            decision = "CAUTION"
                        if action_code == "CONTINUE":
                            action_code = "SHED_PAYLOAD"
                        overrides.append(
                            f"CONFORMAL_TAIL_SHED: shed payload {orig_q:.1f} -> {rec_payload_kg:.1f} kg "
                            f"(eco {rec_v_ms:.1f} m/s) to hold Q99 end SOC {q99_end_soc:.1f}% >= {rth_floor:.0f}% "
                            f"& CVaR-99 {cvar99_end_soc:.1f}% >= {cvar_floor:.0f}%"
                        )
                        break

            if not found_shed:
                decision = "NO-FLY"
                action_code = "RTH_LOW_SOC"
                overrides.append(
                    f"CVAR99_LOW_SOC_RTH: expected end SOC {exp_end_soc:.1f}%, Q99 {q99_end_soc:.1f}% "
                    f"(< {rth_floor:.0f}% floor), CVaR-99 {cvar99_end_soc:.1f}% (< {cvar_floor:.0f}% hard floor) -> RETURN TO HOME & SWAP BATTERY"
                )
        elif prop["continue_logit"] < 0.0 and lap_idx >= 1 and q95_end_soc < rth_floor + 2.0:
            decision = "NO-FLY"
            action_code = "RTH_POLICY_OPTIMAL"
            overrides.append(
                f"POLICY_OPTIMAL_RTH: RL policy recommends battery swap (Q95 end SOC {q95_end_soc:.1f}%)"
            )

        if is_cal and alpha_p >= 1.22:
            if decision == "GO":
                decision = "CAUTION"
            overrides.append(
                f"BATTERY_DEGRADATION_ALERT: Lap-1 online alpha_power={alpha_p:.2f}x (+{(alpha_p - 1.0) * 100.0:.0f}% drain) "
                f"— inspect pack SoH / cell imbalance / headwind"
            )

        if not overrides:
            overrides.append("NONE (Nominal Envelope / 所有安全包线正常)")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        est_rem_laps = max(0.0, (soc_pct - rth_floor) / max(phys["dsoc_pp"], 1.0))

        wpml_params = {
            "airframe": spec.name,
            "go_no_go": decision,
            "action_code": action_code,
            "v_cruise_ms": round(rec_v_ms, 2),
            "rth_soc_pct": round(rth_floor, 1),
            "cruise_alt_above_pad_m": round(cruise_alt_above_pad_m, 1),
            "aircraft_agl_m": round(aircraft_agl_m, 1),
            "canopy_clearance_m": round(clearance_above_canopy_m, 1),
            "payload_kg": round(rec_payload_kg, 1),
            "comm_mode": rc_info["rc_mode"],
            "wpml_heading_angle_rule": "normalize_to_[-180,180]",
            "trial_mode": tmode,
        }

        return {
            "decision": decision,
            "action_code": action_code,
            "trial_mode": tmode,
            "airframe": asdict(spec),
            "inputs": {
                "d_m": float(d_m),
                "dh_m": float(dh_m),
                "slope_deg": float(slope_deg),
                "elev_m": float(elev_m),
                "wind_ms": float(wind_ms),
                "gust_ms": float(gust),
                "canopy_h_m": float(canopy_h_m),
                "soc_pct": float(soc_pct),
                "lap_idx": int(lap_idx),
                "rc_mode": rc_info["rc_mode"],
                "rc_blocked_m": float(rc_blocked_m),
            },
            "recommendations": {
                "payload_kg": round(rec_payload_kg, 1),
                "payload_fill_pct": round(100.0 * rec_payload_kg / max(spec.cap_kg, 1.0), 1),
                "v_cruise_ms": round(rec_v_ms, 2),
                "canopy_clearance_m": round(clearance_above_canopy_m, 1),
                "aircraft_agl_m": round(aircraft_agl_m, 1),
                "cruise_alt_above_pad_m": round(cruise_alt_above_pad_m, 1),
                "shed_applied": shed_applied,
            },
            "battery_forecast": {
                "current_soc_pct": round(soc_pct, 1),
                "expected_dsoc_pp": round(phys["dsoc_pp"], 2),
                "q95_dsoc_pp": round(ubound["q95_dsoc_pp"], 2),
                "q99_dsoc_pp": round(ubound["q99_dsoc_pp"], 2),
                "cvar99_dsoc_pp": round(ubound["cvar99_dsoc_pp"], 2),
                "expected_end_soc_pct": round(exp_end_soc, 1),
                "q95_end_soc_pct": round(q95_end_soc, 1),
                "q99_end_soc_pct": round(q99_end_soc, 1),
                "cvar99_end_soc_pct": round(cvar99_end_soc, 1),
                "rth_soc_floor_pct": round(rth_floor, 1),
                "rth_cvar99_floor_pct": round(cvar_floor, 1),
                "expected_lap_time_s": round(phys["lap_time_s"], 1),
                "expected_energy_wh": round(phys["e_wh"], 1),
                "est_remaining_laps": round(est_rem_laps, 2),
            },
            "rc_link": rc_info,
            "online_calibration": {
                "calibrated": is_cal,
                "n_obs_laps": calibrator.n_obs if calibrator is not None else 0,
                "alpha_power": round(alpha_p, 4),
                "delta_dwell_s": round(delta_dw, 2),
            },
            "model_provenance": {
                "model_version": self.policy.model_version,
                "policy_source": self.policy.policy_source,
                "is_v22_ensemble": self.policy.is_v22_ensemble,
                "conformal_source": self.conformal.conformal_source,
                "is_neurobem_conformal": self.conformal.is_neurobem,
            },
            "active_shield_overrides": overrides,
            "wpml_params": wpml_params,
            "inference_latency_ms": round(latency_ms, 4),
        }


# ==============================================================================
# Bilingual Field Flight Card Formatter (Chinese + English)
# ==============================================================================
def format_flight_card(card: Dict[str, Any]) -> str:
    """Format mission card as a crisp terminal-friendly Chinese + English flight card."""
    dec = card["decision"]
    if dec == "GO":
        badge = "[ GO / 准许起飞 ]"
    elif dec == "CAUTION":
        badge = "[ CAUTION / 谨慎放飞·降额执行 ]"
    else:
        badge = "[ NO-FLY / 严禁起飞·立即返航换电 ]"

    af = card["airframe"]
    inp = card["inputs"]
    rec = card["recommendations"]
    bat = card["battery_forecast"]
    rc = card["rc_link"]
    cal = card["online_calibration"]
    prov = card["model_provenance"]

    cal_tag = (
        f"ACTIVE (n={cal['n_obs_laps']}, alpha_power={cal['alpha_power']:.3f}x, delta_dwell={cal['delta_dwell_s']:+.1f}s)"
        if cal["calibrated"]
        else "EX-ANTE (Pre-Lap-1 / 尚未输入第1趟实测校准)"
    )
    rc_state = "LINK LOST!" if rc["link_lost"] else "OK"

    lines = [
        "=" * 76,
        f"  AEROLIFT FIELD FLIGHT CARD / 山地重载吊运现场飞控建议卡  {badge}",
        "=" * 76,
        f"  Airframe 机型       : {af['name']}  |  Cap {af['cap_kg']:.0f} kg  |  Empty {af['empty_kg']:.1f} kg  |  {af['battery_config']}",
        f"  Trial Mode 模式     : {card['trial_mode'].upper()}  |  Action: {card['action_code']}  |  Lap #{inp['lap_idx'] + 1}",
        f"  Corridor 航线地形   : d={inp['d_m']:.0f} m, dh={inp['dh_m']:+.0f} m, slope={inp['slope_deg']:.0f} deg, elev={inp['elev_m']:.0f} m ASL",
        f"  Weather & Canopy    : wind={inp['wind_ms']:.1f} m/s, gust={inp['gust_ms']:.1f} m/s, canopy={inp['canopy_h_m']:.1f} m",
        "-" * 76,
        "  [1] TACTICAL DISPATCH / 战术派遣建议",
        f"      Recommended Payload 推荐载重     : {rec['payload_kg']:.1f} kg  ({rec['payload_fill_pct']:.1f}% of {af['cap_kg']:.0f} kg cap)",
        f"      Cruise Speed 推荐巡航速度        : {rec['v_cruise_ms']:.2f} m/s",
        f"      Canopy Clearance 吊物距树冠净空  : {rec['canopy_clearance_m']:.1f} m above canopy",
        f"      Aircraft Altitude 飞机巡航高度   : {rec['aircraft_agl_m']:.1f} m AGL  ({rec['cruise_alt_above_pad_m']:.1f} m above Pad A)",
        f"      Expected Cycle Time 预计单趟耗时 : {bat['expected_lap_time_s']:.1f} s  ({bat['expected_energy_wh']:.0f} Wh)",
        "-" * 76,
        "  [2] BATTERY & CONFORMAL CVaR-99 SAFETY / 电量与共形CVaR-99尾险包线",
        f"      Current SOC 当前电量             : {bat['current_soc_pct']:.1f}%  (RTH Floor: {bat['rth_soc_floor_pct']:.0f}% / CVaR Floor: {bat['rth_cvar99_floor_pct']:.0f}%)",
        f"      Expected End SOC 预计落地电量    : {bat['expected_end_soc_pct']:.1f}%  (pred dSOC = {bat['expected_dsoc_pp']:.1f} pp)",
        f"      Conformal Q99 End SOC (99%下界)  : {bat['q99_end_soc_pct']:.1f}%  (Q99 dSOC = {bat['q99_dsoc_pp']:.1f} pp)",
        f"      Conformal CVaR-99 Worst-Case SOC : {bat['cvar99_end_soc_pct']:.1f}%  (CVaR-99 dSOC = {bat['cvar99_dsoc_pp']:.1f} pp)",
        f"      Est. Remaining Laps 预估剩余趟数 : {bat['est_remaining_laps']:.2f} laps",
        "-" * 76,
        "  [3] RC RADIO LINK STATUS / 遥控与图传链路评估 (2.4 GHz O3+/O4)",
        f"      Mode & State 模式与状态          : {rc['rc_mode']}  |  {rc['nlos_type']}  |  {rc_state}",
        f"      Link Margin & Latency 裕量/时延  : {rc['link_margin_db']:+.1f} dB (direct {rc['direct_margin_db']:+.1f} dB)  |  {rc['rc_latency_ms']:.0f} ms  |  RSSI {rc['rssi_dbm']:.1f} dBm",
        f"      Advisory 链路建议                : {rc['advisory']}",
        "-" * 76,
        "  [4] ONLINE CALIBRATION & ACTIVE SHIELD OVERRIDES / 在线校准与安全护盾",
        f"      RAPTOR Lap-1 Calibration         : {cal_tag}",
        f"      Active Model 模型版本            : {prov['model_version']}",
        f"      Conformal Calib 共形校准源       : {prov['conformal_source']}",
        f"      CPU Latency 推理耗时             : {card['inference_latency_ms']:.3f} ms",
        "      Shield Overrides 护盾触发记录    :",
    ]
    for ov in card["active_shield_overrides"]:
        lines.append(f"        * {ov}")
    lines.append("=" * 76)
    return "\n".join(lines)


# ==============================================================================
# CLI Entrypoint
# ==============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="AeroLift Zero-Dependency Pure-NumPy Real-Drone Flight Advisor (CLI + SDK)"
    )
    p.add_argument("--airframe", type=str, default="T100S", help="Airframe: T70, T70P, T100, T100S, FC200, Future120")
    p.add_argument("--custom-spec", type=str, default=None, help="Path to custom airframe JSON spec (or inline JSON)")
    p.add_argument("--d-m", type=float, default=250.0, help="Horizontal corridor distance (m)")
    p.add_argument("--dh-m", type=float, default=40.0, help="Elevation gain Pad A -> Pad B (m, +climb / -descent)")
    p.add_argument("--slope-deg", type=float, default=20.0, help="Terrain slope angle (deg)")
    p.add_argument("--elev-m", type=float, default=400.0, help="Site altitude ASL (m)")
    p.add_argument("--wind-ms", type=float, default=2.5, help="Steady wind speed (m/s)")
    p.add_argument("--gust-ms", type=float, default=None, help="Gust speed (m/s, default 0.35 * wind_ms)")
    p.add_argument("--canopy-h-m", type=float, default=15.0, help="Max bamboo canopy height along corridor (m)")
    p.add_argument("--soc-pct", type=float, default=95.0, help="Current battery SOC (%)")
    p.add_argument("--lap-idx", type=int, default=0, help="0-indexed lap index (0=Lap 1, 1=Lap 2, ...)")
    p.add_argument("--max-laps", type=int, default=6, help="Maximum planned laps per battery")
    p.add_argument("--target-payload-kg", type=float, default=None, help="Optional fixed bundle weight to evaluate (kg)")
    p.add_argument(
        "--rc-mode",
        type=str,
        default="direct_rc",
        choices=["direct_rc", "relay_node", "4g_dongle", "dual_rc_ab"],
        help="Field RC communication mode",
    )
    p.add_argument("--rc-blocked-m", type=float, default=0.0, help="Ridge terrain obstruction height penetrating LOS ray (m)")
    p.add_argument(
        "--trial-mode",
        type=str,
        default="field_trial",
        choices=["field_trial", "production"],
        help="field_trial (22%% RTH, <=6.5 m/s wind, >=7m canopy) or production (15%% RTH, <=10.5 m/s wind)",
    )
    p.add_argument("--lap1-actual-dsoc", type=float, default=None, help="Observed Lap-1 actual SOC drop (pp)")
    p.add_argument("--lap1-actual-time-s", type=float, default=None, help="Observed Lap-1 actual cycle time (s)")
    p.add_argument("--lap1-payload-kg", type=float, default=None, help="Actual payload carried on Lap 1 (kg)")
    p.add_argument("--lap1-start-soc", type=float, default=None, help="Lap-1 starting SOC (%%, default min(100, soc+dsoc))")

    p.add_argument("--export-json", nargs="?", const="-", default=None, help="Export full mission card JSON (file path or '-' for stdout)")
    p.add_argument("--export-wpml-params", nargs="?", const="-", default=None, help="Export DJI WPML parameter block JSON (file path or '-' for stdout)")
    p.add_argument("--quiet", action="store_true", help="Suppress human-readable flight card on stdout")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    advisor = FlightAdvisor()
    calibrator: Optional[OnlineCalibrator] = None

    if args.lap1_actual_dsoc is not None:
        spec = resolve_airframe_spec(args.airframe, custom_spec=args.custom_spec)
        calibrator = OnlineCalibrator()
        lap1_q = float(args.lap1_payload_kg) if args.lap1_payload_kg is not None else 0.78 * spec.cap_kg
        lap1_soc0 = (
            float(args.lap1_start_soc)
            if args.lap1_start_soc is not None
            else min(100.0, float(args.soc_pct) + float(args.lap1_actual_dsoc))
        )
        gust_v = float(args.gust_ms) if args.gust_ms is not None else round(0.35 * max(0.0, float(args.wind_ms)), 2)
        calibrator.update(
            spec=spec,
            d_m=args.d_m,
            dh_m=args.dh_m,
            payload_kg=lap1_q,
            soc_start_pct=lap1_soc0,
            actual_dsoc_pp=args.lap1_actual_dsoc,
            actual_time_s=args.lap1_actual_time_s,
            wind_ms=args.wind_ms,
            gust_ms=gust_v,
            elev_m=args.elev_m,
            slope_deg=args.slope_deg,
            is_first_lap_staging=False,
        )
        effective_lap_idx = max(1, int(args.lap_idx))
    else:
        effective_lap_idx = int(args.lap_idx)

    card = advisor.advise(
        airframe=args.airframe,
        d_m=args.d_m,
        dh_m=args.dh_m,
        slope_deg=args.slope_deg,
        elev_m=args.elev_m,
        wind_ms=args.wind_ms,
        gust_ms=args.gust_ms,
        canopy_h_m=args.canopy_h_m,
        soc_pct=args.soc_pct,
        lap_idx=effective_lap_idx,
        rc_mode=args.rc_mode,
        rc_blocked_m=args.rc_blocked_m,
        trial_mode=args.trial_mode,
        max_laps=args.max_laps,
        custom_spec=args.custom_spec,
        calibrator=calibrator,
        target_payload_kg=args.target_payload_kg,
    )

    stdout_json_mode = (args.export_json == "-") or (args.export_wpml_params == "-")
    if not args.quiet and not stdout_json_mode:
        print(format_flight_card(card))

    if args.export_json is not None:
        txt = json.dumps(card, indent=2, ensure_ascii=False)
        if args.export_json == "-":
            print(txt)
        else:
            Path(args.export_json).write_text(txt, encoding="utf-8")
            if not args.quiet:
                print(f"[Saved JSON mission card -> {args.export_json}]")

    if args.export_wpml_params is not None:
        wtxt = json.dumps(card["wpml_params"], indent=2, ensure_ascii=False)
        if args.export_wpml_params == "-":
            print(wtxt)
        else:
            Path(args.export_wpml_params).write_text(wtxt, encoding="utf-8")
            if not args.quiet:
                print(f"[Saved WPML parameter block -> {args.export_wpml_params}]")

    return 0


if __name__ == "__main__":
    sys.exit(main())
