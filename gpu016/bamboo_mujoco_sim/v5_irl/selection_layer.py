"""Layer 3: Endogenous UAV vs Ground Site Selection & Service Distance Band.

Compares endogenous Layer 2 Bellman UAV cost (RMB/ton) against engineering
ground-haul alternatives (tricycle on road + manual carry / bamboo chute on
off-road trail) calibrated strictly from table4_eng_params.csv and dry-sunny
training sorties (weather_regime == '前干今晴').
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

DEFAULT_TABLE4_PATH = Path("/data/bamboo_mujoco_sim/inputs/zhushan_v2/table4_eng_params.csv")


def load_eng_params(csv_path: Union[str, Path] = DEFAULT_TABLE4_PATH) -> Dict[str, Any]:
    """Load and validate frozen engineering parameters from table4_eng_params.csv."""
    rows: Dict[str, Dict[str, Any]] = {}
    p = Path(csv_path)
    if p.exists():
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                pid = (row.get("param_id") or "").strip()
                if pid:
                    rows[pid] = row

    def _num(pid: str, fallback: float) -> float:
        r = rows.get(pid)
        if not r:
            return fallback
        try:
            v = float(r["point_val_num"])
            return v if math.isfinite(v) else fallback
        except (TypeError, ValueError, KeyError):
            return fallback

    tri_cap_kg = _num("B3-21", 500.0)
    tri_daily_yuan = 400.0
    tri_hours_day = 8.0
    pilot_daily_yuan = _num("B3-13", 400.0)
    pilot_hours_day = 7.0
    c_fuel_yuan = _num("B3-10", 8.0)
    c_bat_yuan = 10.66  # Frozen in CONTRACT_V5.md

    return {
        # UAV engineering references (B3-01 .. B3-14)
        "tau_0_s": _num("B3-01", 74.6),
        "v_student_ms": _num("B3-02", 11.98),
        "q_student_kg": _num("B3-03", 70.4),
        "p_eff_kw": _num("B3-04", 11.0),
        "usable_kwh_student": _num("B3-05", 1.919),
        "tau_lap_ref_s": _num("B3-06", 116.3),
        "ref_uav_250m_yuan_t": _num("B3-08", 76.2),
        "ref_aircraft_yuan_t": 35.0,
        "ref_pilot_yuan_t": 26.2,
        "c_crew_yuan_t": _num("B3-14", 15.0),
        "c_fuel_yuan": c_fuel_yuan,
        "c_bat_yuan": c_bat_yuan,
        "c_swap_yuan": c_bat_yuan + c_fuel_yuan,  # 18.66 RMB/cycle
        "uav_price_yuan": _num("B3-11", 30000.0),
        "uav_life_h": 3000.0,
        "pilot_daily_yuan": pilot_daily_yuan,
        "pilot_hours_day": pilot_hours_day,
        "tau_swap_s": 90.0,
        # Ground tricycle parameters (B3-21)
        "tri_cap_kg": tri_cap_kg,
        "tri_v_loaded_ms": 20.0 / 3.6,
        "tri_v_empty_ms": 8.0 / 3.6,
        "tri_daily_yuan": tri_daily_yuan,
        "tri_hours_day": tri_hours_day,
        "tri_load_s": 180.0,
        "tri_unload_s": 120.0,
        "tri_road_winding": 1.80,
        "tri_base_depot_m": 300.0,
        # Manual carry / bamboo chute off-road parameters (B3-22)
        "b_M0": 0.169,
        "k_M": 0.046,
        "mu_chute": 0.35,
        "slope_clip_deg": 45.0,
        "path_tortuosity": 1.25,
        # Exogenous weather / wet-trail shock parameters
        "tri_mud_mult": 2.0,
        "manual_wet_mult": 1.65,
        "rain_halt_prob": 0.45,
        # Battery hard single-lap feasibility reserve (%)
        "b_start_default": 98.0,
        "b_min_hard_pct": 8.0,
    }


def _lazy_layer1_2():
    import physics_layer as pl
    import rust_irl as ri
    return pl, ri


def compute_ground_cost(
    d_m: Union[float, np.ndarray],
    road_dist_m: Union[float, np.ndarray],
    slope_deg: Union[float, np.ndarray],
    dh_m: Union[float, np.ndarray] = 63.0,
    wet: Union[int, float, np.ndarray] = 0,
    params: Optional[Dict[str, Any]] = None,
    return_breakdown: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, np.ndarray]]]:
    """Compute ground bamboo-hauling cost (RMB/ton) = manual/chute off-road + tricycle road."""
    p = params if params is not None else load_eng_params()

    d_arr = np.maximum(np.asarray(d_m, dtype=np.float64), 0.0)
    road_arr = np.maximum(np.asarray(road_dist_m, dtype=np.float64), 0.0)
    slope_arr = np.asarray(slope_deg, dtype=np.float64)
    dh_arr = np.asarray(dh_m, dtype=np.float64)
    wet_arr = np.clip(np.asarray(wet, dtype=np.float64), 0.0, 1.0)

    d_arr, road_arr, slope_arr, dh_arr, wet_arr = np.broadcast_arrays(
        d_arr, road_arr, slope_arr, dh_arr, wet_arr
    )

    slope_clip = np.clip(slope_arr, 0.0, p["slope_clip_deg"])
    d_offroad_eff = np.minimum(road_arr, p["path_tortuosity"] * d_arr + 10.0)

    cos_slope = np.cos(np.deg2rad(np.minimum(slope_clip, 40.0)))
    path_3d = p["path_tortuosity"] / np.maximum(cos_slope, 0.6)
    slope_pen = 1.0 + p["k_M"] * slope_clip

    tan_slope = np.tan(np.deg2rad(np.minimum(slope_clip, 38.0)))
    chute_eligible = (dh_arr >= -10.0) & (tan_slope > p["mu_chute"])
    excess_tan = np.clip(tan_slope - p["mu_chute"], 0.0, 0.45)
    chute_relief = np.where(chute_eligible, 1.0 - 0.18 * excess_tan, 1.0)
    chute_relief = np.where(dh_arr < -10.0, 1.25, chute_relief)

    wet_manual_mult = 1.0 + (p["manual_wet_mult"] - 1.0) * wet_arr
    c_manual = (
        p["b_M0"]
        * d_offroad_eff
        * path_3d
        * slope_pen
        * chute_relief
        * wet_manual_mult
    )

    d_road_eff = np.maximum(p["tri_road_winding"] * d_arr - d_offroad_eff, 0.0) + p["tri_base_depot_m"]
    tri_cycle_s = (
        (p["tri_load_s"] + p["tri_unload_s"])
        + d_road_eff / p["tri_v_loaded_ms"]
        + d_road_eff / p["tri_v_empty_ms"]
    )
    tri_rate_yuan_s = p["tri_daily_yuan"] / (p["tri_hours_day"] * 3600.0)
    tri_tons_trip = p["tri_cap_kg"] / 1000.0
    wet_tri_mult = 1.0 + (p["tri_mud_mult"] - 1.0) * wet_arr
    c_tricycle = (tri_cycle_s * tri_rate_yuan_s / tri_tons_trip) * wet_tri_mult

    c_total = c_manual + c_tricycle
    if return_breakdown:
        return c_total, {
            "c_manual_yuan_t": c_manual,
            "c_tricycle_yuan_t": c_tricycle,
            "d_offroad_eff_m": d_offroad_eff,
            "d_road_eff_m": d_road_eff,
        }
    return c_total


def compute_uav_cost(
    bellman_out: Dict[str, np.ndarray],
    tau_s: Union[float, np.ndarray],
    e_wh: Union[float, np.ndarray],
    payload_kg: Union[float, np.ndarray],
    theta: Dict[str, Any],
    airframe_spec: Optional[Dict[str, Any]] = None,
    rain_today: Union[int, float, np.ndarray] = 0,
    params: Optional[Dict[str, Any]] = None,
    single_lap_soc_drop: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Compute endogenous UAV unit cost (RMB/ton) from Layer 2 Bellman solution."""
    p = params if params is not None else load_eng_params()

    exp_laps = np.maximum(np.asarray(bellman_out["expected_laps"], dtype=np.float64), 1e-4)
    tau_arr = np.asarray(tau_s, dtype=np.float64)
    e_arr = np.asarray(e_wh, dtype=np.float64)
    q_arr = np.asarray(payload_kg, dtype=np.float64)
    rain_arr = np.clip(np.asarray(rain_today, dtype=np.float64), 0.0, 1.0)

    exp_energy_wh = np.asarray(
        bellman_out.get("expected_energy_wh", exp_laps * e_arr), dtype=np.float64
    )
    exp_tons_sortie = np.maximum(exp_laps * q_arr / 1000.0, 1e-5)

    tau_flight_s = exp_laps * tau_arr + float(p.get("sortie_overhead_s", 45.0))
    tau_swap_s = float(theta.get("tau_swap_s", p["tau_swap_s"]))
    tau_total_s = tau_flight_s + tau_swap_s

    w_time = float(theta.get("w_time", p["pilot_daily_yuan"] / p["pilot_hours_day"]))
    c_swap = float(theta.get("c_swap", p["c_swap_yuan"]))
    c_elec = float(theta.get("c_elec", 0.0))

    cap_scale = (float(airframe_spec["empty_kg"]) / 54.9) if airframe_spec else 1.0
    airframe_hourly = (p["uav_price_yuan"] / p["uav_life_h"]) * cap_scale

    downtime_mult = 1.0 / np.maximum(1.0 - p["rain_halt_prob"] * rain_arr, 0.15)

    cost_pilot_sortie = w_time * (tau_total_s / 3600.0) * downtime_mult
    cost_airframe_sortie = airframe_hourly * (tau_flight_s / 3600.0) * downtime_mult
    cost_swap_sortie = c_swap + c_elec * (exp_energy_wh / 1000.0)
    cost_crew_sortie = p["c_crew_yuan_t"] * exp_tons_sortie

    total_sortie_cost = (
        cost_pilot_sortie + cost_airframe_sortie + cost_swap_sortie + cost_crew_sortie
    )
    c_uav_yuan_t = total_sortie_cost / exp_tons_sortie
    utilization_t_hr = exp_tons_sortie / np.maximum(tau_total_s / 3600.0, 1e-5)

    b_start = float(theta.get("b_start", p["b_start_default"]))
    if single_lap_soc_drop is not None:
        drop_1 = np.asarray(single_lap_soc_drop, dtype=np.float64)
        battery_feasible = (b_start - drop_1) >= p["b_min_hard_pct"]
    else:
        nom_wh = float(airframe_spec["nominal_kwh"]) * 1000.0 if airframe_spec else 2152.5
        battery_feasible = (e_arr <= 0.90 * nom_wh) & (exp_laps >= 0.75)

    return {
        "c_uav_yuan_t": c_uav_yuan_t,
        "c_pilot_yuan_t": cost_pilot_sortie / exp_tons_sortie,
        "c_airframe_yuan_t": cost_airframe_sortie / exp_tons_sortie,
        "c_swap_yuan_t": cost_swap_sortie / exp_tons_sortie,
        "c_crew_yuan_t": np.full_like(c_uav_yuan_t, p["c_crew_yuan_t"]),
        "expected_laps": exp_laps,
        "expected_tons_per_sortie": exp_tons_sortie,
        "expected_sortie_time_s": tau_total_s,
        "utilization_t_hr": utilization_t_hr,
        "battery_feasible": battery_feasible,
    }


def predict_uav_adoption(
    c_ground: np.ndarray,
    c_uav: np.ndarray,
    gamma: float,
    battery_feasible: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Random utility logit probability P(UAV | z, wet) = sigmoid(gamma * (c_ground - c_uav))."""
    diff = np.clip(float(gamma) * (np.asarray(c_ground) - np.asarray(c_uav)), -30.0, 30.0)
    p = expit(diff)
    if battery_feasible is not None:
        p = np.where(np.asarray(battery_feasible, dtype=bool), p, 0.0)
    return p


def _call_solve_bellman(
    solve_bellman_fn: Callable,
    d_m: np.ndarray,
    dh_m: np.ndarray,
    slope_deg: np.ndarray,
    elev_base_m: np.ndarray,
    wind_ms: np.ndarray,
    payload_kg: np.ndarray,
    tau_s: np.ndarray,
    e_wh: np.ndarray,
    model: str,
    phi: Dict[str, Any],
    theta: Dict[str, Any],
    nominal_kwh: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Build canonical z_batch DataFrame compatible with CONTRACT_V5 solve_bellman."""
    z_df = pd.DataFrame({
        "range_m": np.asarray(d_m, dtype=np.float64),
        "d_m": np.asarray(d_m, dtype=np.float64),
        "dh_m": np.asarray(dh_m, dtype=np.float64),
        "slope_far": np.asarray(slope_deg, dtype=np.float64),
        "slope_far_deg": np.asarray(slope_deg, dtype=np.float64),
        "elev_base": np.asarray(elev_base_m, dtype=np.float64),
        "elev_base_m": np.asarray(elev_base_m, dtype=np.float64),
        "wind_ms": np.asarray(wind_ms, dtype=np.float64),
        "payload_per_lap_kg": np.asarray(payload_kg, dtype=np.float64),
        "payload_kg": np.asarray(payload_kg, dtype=np.float64),
        "tau_s": np.asarray(tau_s, dtype=np.float64),
        "e_wh": np.asarray(e_wh, dtype=np.float64),
        "model": model,
    })
    kwargs: Dict[str, Any] = {}
    if nominal_kwh is not None:
        kwargs["nominal_kwh"] = float(nominal_kwh)
    try:
        return solve_bellman_fn(z_df, phi, theta, **kwargs)
    except TypeError:
        return solve_bellman_fn(z_df, phi, theta)


def fit_selection_logit(
    df_dry: pd.DataFrame,
    phi: Dict[str, Any],
    theta: Dict[str, Any],
    solve_bellman_fn: Optional[Callable] = None,
    predict_physics_fn: Optional[Callable] = None,
    soc_drop_fn: Optional[Callable] = None,
    airframes: Optional[Dict[str, Any]] = None,
    model: str = "T100S",
    params: Optional[Dict[str, Any]] = None,
    max_obs_sample: int = 8000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Calibrate logit scale gamma & manual friction b_M0 strictly on dry-sunny sorties.

    Contrasts observed dry-sunny UAV sorties (y=1) against realistic non-UAV
    landscape background plots (y=0: half near-road shallow plots, half ultra-far /
    roadside-accessible plots) strictly on weather_regime=='前干今晴'.
    """
    p = dict(params) if params is not None else load_eng_params()
    if solve_bellman_fn is None or predict_physics_fn is None or airframes is None:
        pl, ri = _lazy_layer1_2()
        predict_physics_fn = predict_physics_fn or pl.predict_lap_physics
        soc_drop_fn = soc_drop_fn or pl.soc_drop
        airframes = airframes or pl.AIRFRAMES
        solve_bellman_fn = solve_bellman_fn or ri.solve_bellman

    rng = np.random.default_rng(seed)
    work = df_dry.copy()
    if "weather_regime" in work.columns:
        work = work[work["weather_regime"] == "前干今晴"]
    if len(work) > max_obs_sample:
        work = work.sample(n=max_obs_sample, random_state=seed)

    spec = airframes[model]
    d_obs = work["range_m"].to_numpy(dtype=np.float64)
    dh_obs = work["dh_m"].to_numpy(dtype=np.float64)
    slope_obs = work["slope_far"].to_numpy(dtype=np.float64)
    elev_obs = work["elev_base"].to_numpy(dtype=np.float64)
    wind_obs = work["wind_ms"].fillna(1.13).to_numpy(dtype=np.float64)
    q_col = "payload_per_lap_kg" if "payload_per_lap_kg" in work.columns else "payload_kg"
    q_obs = work[q_col].fillna(spec["cap_kg"] * 0.78).clip(20.0, spec["cap_kg"]).to_numpy(dtype=np.float64)
    road_obs = work["road_far_any_m"].to_numpy(dtype=np.float64)

    n_bg = len(work)
    n1 = n_bg // 2
    n2 = n_bg - n1
    idx_bg = rng.integers(0, len(work), size=n_bg)
    d_bg = np.concatenate([rng.uniform(15.0, 130.0, n1), rng.uniform(620.0, 1250.0, n2)])
    road_bg = np.concatenate([np.minimum(rng.uniform(5.0, 70.0, n1), 1.1 * d_bg[:n1]), rng.uniform(20.0, 180.0, n2)])
    slope_bg = np.concatenate([rng.uniform(5.0, 22.0, n1), slope_obs[idx_bg[n1:]]])
    dh_bg = dh_obs[idx_bg]
    elev_bg = elev_obs[idx_bg]
    wind_bg = wind_obs[idx_bg]
    q_bg = q_obs[idx_bg]

    d_all = np.concatenate([d_obs, d_bg])
    dh_all = np.concatenate([dh_obs, dh_bg])
    slope_all = np.concatenate([slope_obs, slope_bg])
    elev_all = np.concatenate([elev_obs, elev_bg])
    wind_all = np.concatenate([wind_obs, wind_bg])
    q_all = np.concatenate([q_obs, q_bg])
    road_all = np.concatenate([road_obs, road_bg])
    y_all = np.concatenate([np.ones(len(d_obs)), np.zeros(n_bg)])

    tau_s, e_wh = predict_physics_fn(d_all, dh_all, slope_all, elev_all, wind_all, q_all, phi)
    b_out = _call_solve_bellman(
        solve_bellman_fn,
        d_all, dh_all, slope_all, elev_all, wind_all, q_all,
        tau_s, e_wh, model, phi, theta, nominal_kwh=spec["nominal_kwh"],
    )
    drop_1 = soc_drop_fn(
        e_wh, np.full_like(e_wh, p["b_start_default"]), nominal_kwh=spec["nominal_kwh"]
    )
    uav_info = compute_uav_cost(
        b_out, tau_s, e_wh, q_all, theta, airframe_spec=spec,
        rain_today=0, params=p, single_lap_soc_drop=drop_1,
    )
    c_uav = uav_info["c_uav_yuan_t"]
    feas = uav_info["battery_feasible"]

    mask_eval = feas | (y_all == 1.0)
    y_m = y_all[mask_eval]

    def _nll(vec: np.ndarray) -> float:
        g_val, bm0_val = float(vec[0]), float(vec[1])
        p_tmp = dict(p)
        p_tmp["b_M0"] = bm0_val
        cg = compute_ground_cost(d_all, road_all, slope_all, dh_m=dh_all, wet=0, params=p_tmp)
        diff = np.where(feas[mask_eval], cg[mask_eval] - c_uav[mask_eval], -150.0)
        logits = np.clip(g_val * diff, -30.0, 30.0)
        loss = float(np.mean(np.logaddexp(0.0, logits) - y_m * logits))
        # Mild prior centering b_M0 inside B3-22 [0.08, 0.35] interval
        return loss + 1e-4 * g_val * g_val + 5e-2 * (bm0_val - 0.25) ** 2

    res = minimize(
        _nll,
        x0=np.array([0.03, 0.28]),
        method="L-BFGS-B",
        bounds=[(0.004, 0.15), (0.169, 0.35)],
    )
    gamma_hat = float(res.x[0])
    b_M0_hat = float(res.x[1])
    p_cal = dict(p)
    p_cal["b_M0"] = b_M0_hat

    c_ground = compute_ground_cost(d_all, road_all, slope_all, dh_m=dh_all, wet=0, params=p_cal)
    p_obs = predict_uav_adoption(c_ground[: len(d_obs)], c_uav[: len(d_obs)], gamma_hat, feas[: len(d_obs)])
    p_bg = predict_uav_adoption(c_ground[len(d_obs) :], c_uav[len(d_obs) :], gamma_hat, feas[len(d_obs) :])

    return {
        "gamma": gamma_hat,
        "b_M0": b_M0_hat,
        "calibrated_params": p_cal,
        "nll": float(res.fun),
        "n_dry_obs": int(len(d_obs)),
        "n_bg": int(n_bg),
        "mean_c_uav_dry_obs": float(np.mean(c_uav[: len(d_obs)])),
        "mean_c_ground_dry_obs": float(np.mean(c_ground[: len(d_obs)])),
        "mean_p_uav_dry_obs": float(np.mean(p_obs)),
        "mean_p_uav_dry_bg": float(np.mean(p_bg)),
        "share_cost_beat_obs": float(np.mean(c_uav[: len(d_obs)] <= c_ground[: len(d_obs)])),
        "share_cost_beat_bg": float(np.mean(c_uav[len(d_obs) :] <= c_ground[len(d_obs) :])),
    }


def compute_service_distance_band(
    slope_deg: float,
    road_dist_m: float,
    wet: int,
    phi: Dict[str, Any],
    theta: Dict[str, Any],
    solve_bellman_fn: Optional[Callable] = None,
    predict_physics_fn: Optional[Callable] = None,
    soc_drop_fn: Optional[Callable] = None,
    airframes: Optional[Dict[str, Any]] = None,
    model: str = "T100S",
    payload_kg: Optional[float] = None,
    dh_m: float = 63.0,
    elev_base_m: float = 578.0,
    wind_ms: float = 1.13,
    rain_today: int = 0,
    gamma: float = 0.03,
    p_thresh: float = 0.5,
    d_grid: Optional[np.ndarray] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Solve endogenous UAV service distance band [d_min_m, d_max_m] for terrain cell."""
    p = params if params is not None else load_eng_params()
    if solve_bellman_fn is None or predict_physics_fn is None or airframes is None:
        pl, ri = _lazy_layer1_2()
        predict_physics_fn = predict_physics_fn or pl.predict_lap_physics
        soc_drop_fn = soc_drop_fn or pl.soc_drop
        airframes = airframes or pl.AIRFRAMES
        solve_bellman_fn = solve_bellman_fn or ri.solve_bellman

    spec = dict(airframes[model])
    if "nominal_kwh" in phi:
        spec["nominal_kwh"] = float(phi["nominal_kwh"])
    q_val = float(payload_kg) if payload_kg is not None else min(72.7, float(spec["cap_kg"]))
    grid = np.linspace(20.0, 1400.0, 139) if d_grid is None else np.asarray(d_grid, dtype=np.float64)
    n = len(grid)

    dh_arr = np.full(n, float(dh_m), dtype=np.float64)
    slope_arr = np.full(n, float(slope_deg), dtype=np.float64)
    elev_arr = np.full(n, float(elev_base_m), dtype=np.float64)
    wind_arr = np.full(n, float(wind_ms), dtype=np.float64)
    q_arr = np.full(n, q_val, dtype=np.float64)
    road_arr = np.full(n, float(road_dist_m), dtype=np.float64)

    tau_s, e_wh = predict_physics_fn(grid, dh_arr, slope_arr, elev_arr, wind_arr, q_arr, phi)
    b_out = _call_solve_bellman(
        solve_bellman_fn,
        grid, dh_arr, slope_arr, elev_arr, wind_arr, q_arr,
        tau_s, e_wh, model, phi, theta, nominal_kwh=spec["nominal_kwh"],
    )
    drop_1 = soc_drop_fn(
        e_wh, np.full(n, p["b_start_default"]), nominal_kwh=spec["nominal_kwh"]
    )
    uav_info = compute_uav_cost(
        b_out, tau_s, e_wh, q_arr, theta, airframe_spec=spec,
        rain_today=rain_today, params=p, single_lap_soc_drop=drop_1,
    )
    c_uav = uav_info["c_uav_yuan_t"]
    feas = uav_info["battery_feasible"]
    c_ground = compute_ground_cost(grid, road_arr, slope_arr, dh_m=dh_arr, wet=wet, params=p)
    p_uav = predict_uav_adoption(c_ground, c_uav, gamma=gamma, battery_feasible=feas)

    active = feas & (p_uav >= p_thresh)
    feas_idx = np.flatnonzero(feas)
    battery_d_max = float(grid[feas_idx[-1]]) if len(feas_idx) > 0 else 0.0

    idx = np.flatnonzero(active)
    if len(idx) == 0:
        d_min_m = None
        d_max_m = None
        band_width = 0.0
    else:
        breaks = np.where(np.diff(idx) > 1)[0]
        segments = np.split(idx, breaks + 1)
        best_seg = max(segments, key=len)
        d_min_m = float(grid[best_seg[0]])
        d_max_m = float(grid[best_seg[-1]])
        band_width = d_max_m - d_min_m

    idx_250 = int(np.argmin(np.abs(grid - 250.0)))
    return {
        "model": model,
        "payload_kg": q_val,
        "nominal_kwh": float(spec["nominal_kwh"]),
        "slope_deg": float(slope_deg),
        "road_dist_m": float(road_dist_m),
        "wet": int(wet),
        "rain_today": int(rain_today),
        "d_min_m": d_min_m,
        "d_max_m": d_max_m,
        "band_width_m": band_width,
        "battery_d_max_m": battery_d_max,
        "c_uav_at_250": float(c_uav[idx_250]),
        "c_ground_at_250": float(c_ground[idx_250]),
        "p_uav_at_250": float(p_uav[idx_250]),
        "expected_laps_at_250": float(uav_info["expected_laps"][idx_250]),
        "end_soc_at_250": float(b_out["expected_soc_end"][idx_250]),
        "utilization_t_hr_at_250": float(uav_info["utilization_t_hr"][idx_250]),
        "c_uav_min_yuan_t": float(np.min(c_uav[feas])) if len(feas_idx) > 0 else float(np.min(c_uav)),
    }
