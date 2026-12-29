"""AeroLift-Foundation-RL v2.3 Standalone Production Policy (Pure NumPy).

Extends AeroLift v2.2 with:
  1. 22D Observation Space = 18D Buckingham-Pi physics state + 4D zhushan_env v2.4
     onboard downward-radar, sling-tension jitter (q_std), and altitude-headroom channels:
       [radar_obs_norm, radar_locked, prev_lap_q_std_norm, alt_headroom_norm]
  2. 3-Channel Online RAPTOR / Neural-Fly Adaptation after Lap 1:
       - Channel 1: Power & effective battery SoH (alpha_power_ema, inv_soh_ema)
       - Channel 2: Ground-crew dwell shift (delta_dwell_s_ema)
       - Channel 3 (NEW): Sling-load tension jitter EMA (q_std_ema_kg) from real DJI
         load-cell telemetry (f5.4), adapting speed & clearance to bamboo/turbulence whip
         without wasting battery capacity.
  3. 5-Invariant Real-Flight Safety Shield (v2.2's 4 invariants + Invariant #5):
       - Invariant #5: DJI Altitude-Limit & Radar-Lock Shield honoring alt_limit_regime
         ('t100s_120m_soft60', 't100_asym60_cap120', 'caac_agri_30m', 'none'),
         protecting 120 m true-AGL legal ceiling and tempering speed under >58.8 m
         mmWave radar unlock in wind.
  4. Tier-3 20 Hz Mocap-Free Onboard-Sensor-Only Residual Controller ('tension_radar_nn'):
       - Uses ONLY real DJI onboard sensors (uav_vel, rel_target_xyz, radar_obs_m,
         radar_locked, tension_q_std_2s_kg, tension_N, is_loaded, phase) — ZERO oracle
         swing_deg and ZERO oracle bundle_rel_xyz!
       - Runs a compact 3-seed pure-NumPy MLP ensemble trained on GPU 2 to predict
         swing/gust risk and bounded DJI-SDK residual actions [dvx, dvy, dvz, gain_cmd].
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

SIM_ROOT = Path("/data/bamboo_mujoco_sim")
V22_DIR = SIM_ROOT / "zhushan_env" / "deploy_real_flight"
for _p in (str(SIM_ROOT), str(SIM_ROOT / "v5_irl"), str(V22_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from aerolift_v22_policy import (
    ACT_DIM_V22,
    AIRFRAME_DATASHEETS,
    C_ELEC_YUAN_KWH,
    C_SWAP_YUAN,
    DEFAULT_EMP_DWELL,
    LOW_SOC_THRESHOLD_PCT,
    REV_YUAN_PER_TON,
    TAU_SWAP_S,
    W_TIME_YUAN_H,
    compute_cvar99_dsoc,
    decode_v22_action,
    dwell_hover_powers_kw,
    load_t100_anchor_phi,
    pack_buckingham_pi_obs18,
    predict_lap_full,
    transfer_phi_from_t100_anchor,
)
from v5_irl import physics_layer as pl
from zhushan_env.policy_api import BasePilotPolicy
from zhushan_env.spaces import RADAR_MMWAVE_MAX_RANGE_M

OBS_DIM_V23: int = 22
ACT_DIM_V23: int = 4
CTRL20_OBS_DIM: int = 22
CTRL20_OUT_DIM: int = 6  # [pred_swing_norm, pred_wxy_norm, dvx, dvy, dvz, gain_cmd]

REGIME_SPECS_V23: Dict[str, Dict[str, Any]] = {
    "none": {
        "alt_hard_cap_m": 250.0,
        "climb_cap_m": 250.0,
        "radar_soft_start_m": None,
        "radar_soft_pen": 0.0,
    },
    "t100s_120m_soft60": {
        "alt_hard_cap_m": 120.0,
        "climb_cap_m": 120.0,
        "radar_soft_start_m": 60.0,
        "radar_soft_pen": 0.015,
    },
    "t100_asym60_cap120": {
        "alt_hard_cap_m": 120.0,
        "climb_cap_m": 60.0,
        "radar_soft_start_m": 60.0,
        "radar_soft_pen": 0.015,
    },
    "caac_agri_30m": {
        "alt_hard_cap_m": 30.0,
        "climb_cap_m": 30.0,
        "radar_soft_start_m": None,
        "radar_soft_pen": 0.0,
    },
}


class _PureNumpyActor3L:
    """Pure-NumPy 2-hidden-layer Tanh/SiLU MLP for standalone inference."""

    def __init__(
        self,
        W1: np.ndarray,
        b1: np.ndarray,
        W2: np.ndarray,
        b2: np.ndarray,
        W3: np.ndarray,
        b3: np.ndarray,
        act: str = "tanh",
    ) -> None:
        self.W1 = np.asarray(W1, dtype=np.float64)
        self.b1 = np.asarray(b1, dtype=np.float64)
        self.W2 = np.asarray(W2, dtype=np.float64)
        self.b2 = np.asarray(b2, dtype=np.float64)
        self.W3 = np.asarray(W3, dtype=np.float64)
        self.b3 = np.asarray(b3, dtype=np.float64)
        self.act = str(act)

    def _nl(self, z: np.ndarray) -> np.ndarray:
        if self.act == "silu":
            return z / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        return np.tanh(z)

    def forward(self, x: np.ndarray) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        a1 = self._nl(x64 @ self.W1 + self.b1)
        a2 = self._nl(a1 @ self.W2 + self.b2)
        return a2 @ self.W3 + self.b3


class _PureNumpyCtrl20Net:
    """Pure-NumPy 3-hidden-layer SiLU Residual MLP for 20 Hz onboard-sensor-only control."""

    def __init__(self, weights: Dict[str, np.ndarray], prefix: str) -> None:
        self.W1 = np.asarray(weights[f"{prefix}W1"], dtype=np.float64)
        self.b1 = np.asarray(weights[f"{prefix}b1"], dtype=np.float64)
        self.W2 = np.asarray(weights[f"{prefix}W2"], dtype=np.float64)
        self.b2 = np.asarray(weights[f"{prefix}b2"], dtype=np.float64)
        self.W3 = np.asarray(weights[f"{prefix}W3"], dtype=np.float64)
        self.b3 = np.asarray(weights[f"{prefix}b3"], dtype=np.float64)
        self.W4 = np.asarray(weights[f"{prefix}W4"], dtype=np.float64)
        self.b4 = np.asarray(weights[f"{prefix}b4"], dtype=np.float64)
        self.x_mean = np.asarray(weights["x_mean"], dtype=np.float64)
        self.x_std = np.asarray(weights["x_std"], dtype=np.float64)

    @staticmethod
    def _silu(z: np.ndarray) -> np.ndarray:
        return z / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

    def forward(self, x: np.ndarray) -> np.ndarray:
        xn = (np.asarray(x, dtype=np.float64) - self.x_mean) / np.maximum(self.x_std, 1e-6)
        h1 = self._silu(xn @ self.W1 + self.b1)
        h2 = self._silu(h1 @ self.W2 + self.b2) + h1  # residual block (same dim)
        h3 = self._silu(h2 @ self.W3 + self.b3)
        return h3 @ self.W4 + self.b4


def pack_ctrl20_onboard_obs(
    rt_obs: Dict[str, Any],
    cap_kg: float = 93.4,
    prev_state: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Extract strictly onboard DJI 22D sensor features (IMU + ESC power + load-cell + downward radar).

    ZERO access to oracle swing_deg, bundle_rel_xyz, or wind_vec_xyz!
    """
    uav_vel = np.asarray(rt_obs.get("uav_vel", [0.0, 0.0, 0.0]), dtype=np.float64).ravel()
    if uav_vel.size < 3:
        uav_vel = np.zeros(3, dtype=np.float64)
    rel_t = np.asarray(rt_obs.get("rel_target_xyz", [0.0, 0.0, 0.0]), dtype=np.float64).ravel()
    if rel_t.size < 3:
        rel_t = np.zeros(3, dtype=np.float64)

    dist_xy = float(np.hypot(rel_t[0], rel_t[1]))
    dist_3d = float(np.linalg.norm(rel_t))
    if dist_3d > 0.25:
        ux, uy, uz = float(rel_t[0] / dist_3d), float(rel_t[1] / dist_3d), float(rel_t[2] / dist_3d)
    else:
        ux, uy, uz = 0.0, 0.0, 0.0

    # Strictly onboard radar (<=58.8 m mmWave f14=6 -> 30 m DEM f14=8), load cell (f5.4), ESC power, and IMU attitude
    radar_obs_m = float(rt_obs.get("radar_obs_m", rt_obs.get("clearance_m", 20.0)))
    radar_locked = 1.0 if bool(rt_obs.get("radar_locked", radar_obs_m <= RADAR_MMWAVE_MAX_RANGE_M)) else 0.0
    q_std_2s = float(rt_obs.get("tension_q_std_2s_kg", 0.0))
    tension_N = float(rt_obs.get("tension_N", 0.0))
    power_kw = float(rt_obs.get("power_kw", 12.0))
    roll_rad = float(rt_obs.get("uav_roll_rad", 0.0))
    pitch_rad = float(rt_obs.get("uav_pitch_rad", 0.0))
    angvel = np.asarray(rt_obs.get("uav_angvel_rad_s", [0.0, 0.0, 0.0]), dtype=np.float64).ravel()
    if angvel.size < 3:
        angvel = np.zeros(3, dtype=np.float64)

    is_loaded = 1.0 if bool(rt_obs.get("is_loaded", False)) else 0.0
    phase = str(rt_obs.get("phase", ""))
    is_climb_loaded = 1.0 if (is_loaded > 0.5 and phase in ("CLIMB_CRUISE_TO_A", "LIFT_OFF_B", "SETTLE_RELEASE_A")) else 0.0

    # Project horizontal velocity into target-heading frame for rotation invariance
    if dist_xy > 0.5:
        hx, hy = float(rel_t[0] / dist_xy), float(rel_t[1] / dist_xy)
        v_along = float(uav_vel[0] * hx + uav_vel[1] * hy)
        v_perp = float(-uav_vel[0] * hy + uav_vel[1] * hx)
    else:
        v_along = float(np.hypot(uav_vel[0], uav_vel[1]))
        v_perp = 0.0

    v_xy = float(np.hypot(uav_vel[0], uav_vel[1]))
    tension_ratio = float(tension_N / max(cap_kg * 9.80665, 200.0))
    tilt_rad = float(math.hypot(roll_rad, pitch_rad))

    # Temporal onboard deltas (20 Hz -> smooth EMA derivatives of tension & velocity)
    if prev_state is not None and "tension_ratio" in prev_state:
        dt_r = tension_ratio - float(prev_state["tension_ratio"])
        dv_a = v_along - float(prev_state["v_along"])
        ten_ema = 0.85 * float(prev_state["ten_ema"]) + 0.15 * tension_ratio
    else:
        dt_r, dv_a, ten_ema = 0.0, 0.0, tension_ratio
    next_state = {"tension_ratio": tension_ratio, "v_along": v_along, "ten_ema": ten_ema}

    feat = np.array(
        [
            float(np.clip(v_along / 15.0, -1.5, 1.5)),
            float(np.clip(v_perp / 10.0, -1.5, 1.5)),
            float(np.clip(uav_vel[2] / 6.0, -1.5, 1.5)),
            float(np.clip(v_xy / 15.0, 0.0, 1.5)),
            float(np.clip(ux, -1.0, 1.0)),
            float(np.clip(uy, -1.0, 1.0)),
            float(np.clip(uz, -1.0, 1.0)),
            float(np.clip(dist_xy / 500.0, 0.0, 2.0)),
            float(np.clip(rel_t[2] / 150.0, -1.5, 1.5)),
            float(np.clip(radar_obs_m / 120.0, 0.0, 2.0)),
            radar_locked,
            float(np.clip(q_std_2s / 15.0, 0.0, 2.0)),
            float(np.clip(tension_ratio, 0.0, 2.0)),
            is_climb_loaded,
            # 8D IMU attitude + ESC power + onboard load-cell/accel dynamics (ZERO mocap!)
            float(np.clip(roll_rad / 0.6, -2.0, 2.0)),
            float(np.clip(pitch_rad / 0.6, -2.0, 2.0)),
            float(np.clip(tilt_rad / 0.6, 0.0, 2.0)),
            float(np.clip(angvel[0] / 2.0, -2.0, 2.0)),
            float(np.clip(angvel[1] / 2.0, -2.0, 2.0)),
            float(np.clip(power_kw / 25.0, 0.0, 2.0)),
            float(np.clip((tension_ratio - ten_ema) * 8.0, -2.0, 2.0)),
            float(np.clip(dv_a * 2.0, -2.0, 2.0)),
        ],
        dtype=np.float32,
    )
    return feat, next_state


def estimate_route_peak_agl_m(dh_m: float, slope_deg: float, h_margin_m: float) -> Tuple[float, float]:
    """Estimate (est_peak_valley_agl_m, est_uphill_agl_m) for altitude-regime planning."""
    valley_drop = 0.25 * max(0.0, abs(float(dh_m))) + 0.35 * max(0.0, float(slope_deg) - 10.0)
    est_peak_agl = float(h_margin_m) + valley_drop
    est_uphill_agl = float(h_margin_m) + 0.12 * max(0.0, float(dh_m)) + 0.20 * max(0.0, float(slope_deg) - 10.0)
    return est_peak_agl, est_uphill_agl


class AeroLiftV23Policy(BasePilotPolicy):
    """AeroLift-Foundation-RL v2.3 Policy with Radar/Tension Awareness & Altitude Regimes.

    Args:
        weights_path: Path to 5-seed high-level actor .npz ensemble.
        ctrl20_weights_path: Optional path to 3-seed TensionRadar-20Hz onboard-sensor-only .npz.
        alt_limit_regime: One of 't100s_120m_soft60', 't100_asym60_cap120', 'caac_agri_30m', 'none'.
        enable_shield: Enable 5-invariant safety shield (SOC, canopy, wind/q_std, go/no-go, altitude).
        enable_ctrl_20hz: Enable 20 Hz residual controller.
        ctrl_20hz_mode: 'tension_radar_nn' (100% onboard sensors, zero oracle swing!) or 'none'.
        soc_rth_floor_pct: Conformal CVaR-99 SOC floor (15.0% benchmark / 22.0% conservative trial).
        allow_extreme_wind_override: Allow flying >10.5 m/s in envelope stress tests.
    """

    name: str = "AeroLift_v2.3"

    def __init__(
        self,
        weights_path: Union[str, Path],
        ctrl20_weights_path: Optional[Union[str, Path]] = None,
        alt_limit_regime: str = "t100s_120m_soft60",
        enable_shield: bool = True,
        enable_ctrl_20hz: bool = True,
        ctrl_20hz_mode: str = "tension_radar_nn",
        soc_rth_floor_pct: float = 15.0,
        allow_extreme_wind_override: bool = False,
        name: Optional[str] = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.ctrl20_weights_path = Path(ctrl20_weights_path) if ctrl20_weights_path is not None else None
        self.alt_limit_regime = str(alt_limit_regime)
        self.regime_cfg = REGIME_SPECS_V23.get(self.alt_limit_regime, REGIME_SPECS_V23["t100s_120m_soft60"])
        self.enable_shield = bool(enable_shield)
        self.enable_ctrl_20hz = bool(enable_ctrl_20hz)
        self.ctrl_20hz_mode = str(ctrl_20hz_mode)
        self.soc_rth_floor_pct = float(soc_rth_floor_pct)
        self.allow_extreme_wind_override = bool(allow_extreme_wind_override)
        if name is not None:
            self.name = str(name)

        self.actors: List[_PureNumpyActor3L] = []
        self.seeds: List[int] = []
        self._load_ensemble(self.weights_path)

        self.ctrl20_nets: List[_PureNumpyCtrl20Net] = []
        if self.ctrl20_weights_path is not None and self.ctrl20_weights_path.exists():
            self._load_ctrl20(self.ctrl20_weights_path)

        self._phi_t100 = load_t100_anchor_phi()
        self._phi_cache: Dict[str, Dict[str, Any]] = {}

        # 3-channel online adaptation state
        self.alpha_power_ema: float = 1.0
        self.inv_soh_ema: float = 1.0
        self.delta_dwell_s_ema: float = 0.0
        self.q_std_ema_kg: float = 0.0
        self._last_pred_e_wh: Optional[float] = None
        self._last_pred_t_s: Optional[float] = None
        self._last_soc_pct: Optional[float] = None
        self._last_nom_kwh: Optional[float] = None
        self._site_wind_ms: float = 3.5
        self._cap_kg_active: float = 93.4
        self._ctrl20_prev_state: Optional[Dict[str, float]] = None

        # Diagnostics
        self.shield_soc_overrides: int = 0
        self.shield_payload_sheds: int = 0
        self.shield_speed_caps: int = 0
        self.shield_alt_caps: int = 0
        self.ctrl20_calls: int = 0
        self.ctrl20_pred_swing_max: float = 0.0

    def _load_ensemble(self, wpath: Path) -> None:
        data = np.load(wpath, allow_pickle=False)
        n_members = int(data["n_members"])
        self.seeds = [int(s) for s in data["seeds"].tolist()]
        act = str(data["activation"].item()) if "activation" in data else "tanh"
        self.actors = []
        for k in range(n_members):
            self.actors.append(
                _PureNumpyActor3L(
                    W1=data[f"m{k}_W1"],
                    b1=data[f"m{k}_b1"],
                    W2=data[f"m{k}_W2"],
                    b2=data[f"m{k}_b2"],
                    W3=data[f"m{k}_W3"],
                    b3=data[f"m{k}_b3"],
                    act=act,
                )
            )

    def _load_ctrl20(self, cpath: Path) -> None:
        data = np.load(cpath, allow_pickle=False)
        n_members = int(data["n_members"])
        wdict = {k: data[k] for k in data.files}
        self.ctrl20_nets = [_PureNumpyCtrl20Net(wdict, f"m{k}_") for k in range(n_members)]

    def _get_spec_and_phi(self, airframe: str, lap_obs: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, Any]]:
        base = AIRFRAME_DATASHEETS.get(airframe, AIRFRAME_DATASHEETS["T100"])
        spec = {
            "empty_kg": float(lap_obs.get("empty_kg", base["empty_kg"])),
            "cap_kg": float(lap_obs.get("cap_kg", base["cap_kg"])),
            "nominal_kwh": float(lap_obs.get("nominal_kwh", base["nominal_kwh"])),
            "v_cruise": float(lap_obs.get("v_cruise", base["v_cruise"])),
            "v_up": float(lap_obs.get("v_up", base["v_up"])),
            "v_dn": float(lap_obs.get("v_dn", base["v_dn"])),
            "p_hover_kw": float(lap_obs.get("p_hover_kw", base["p_hover_kw"])),
        }
        cache_key = f"{airframe}_{spec['cap_kg']:.1f}_{spec['nominal_kwh']:.3f}"
        if cache_key not in self._phi_cache:
            self._phi_cache[cache_key] = transfer_phi_from_t100_anchor(self._phi_t100, spec, airframe)
        return spec, self._phi_cache[cache_key]

    def reset(self, site_info: Optional[Dict[str, Any]] = None) -> None:
        self.alpha_power_ema = 1.0
        self.inv_soh_ema = 1.0
        self.delta_dwell_s_ema = 0.0
        self.q_std_ema_kg = 0.0
        self._last_pred_e_wh = None
        self._last_pred_t_s = None
        self._last_soc_pct = None
        self._last_nom_kwh = None
        self._site_wind_ms = float((site_info or {}).get("wind_ms", 3.5))
        af = str((site_info or {}).get("airframe", "T100S"))
        self._cap_kg_active = float(AIRFRAME_DATASHEETS.get(af, AIRFRAME_DATASHEETS["T100S"])["cap_kg"])
        self._ctrl20_prev_state = None
        self.ctrl20_calls = 0
        self.ctrl20_pred_swing_max = 0.0

    def select_start_pad(self, site_info: Dict[str, Any]) -> Dict[str, Any]:
        wind_ms = float(site_info.get("wind_ms", self._site_wind_ms))
        if self.enable_shield and (not self.allow_extreme_wind_override) and wind_ms > 10.5:
            return {"start_pad": "A", "go_no_go": "NO_FLY", "reason": f"wind={wind_ms:.1f}>10.5m/s"}
        return {"start_pad": "A", "go_no_go": "GO"}

    def _update_online_adaptation(self, lap_obs: Dict[str, Any], soc_pct: float) -> None:
        prev = lap_obs.get("last_lap_stats")
        if not isinstance(prev, dict):
            return
        # Channel 1 & 2: Power/SoH & Dwell
        if self._last_pred_e_wh is not None and self._last_pred_t_s is not None and self._last_soc_pct is not None:
            act_e = float(prev.get("energy_wh", self._last_pred_e_wh))
            act_t = float(prev.get("duration_s", self._last_pred_t_s))
            obs_dsoc = float(max(0.5, self._last_soc_pct - soc_pct))
            nom_kwh = float(self._last_nom_kwh or 2.1525)
            pred_dsoc_at_act_e = float(max(0.5, pl.soc_drop(act_e, self._last_soc_pct, nominal_kwh=nom_kwh)))
            ratio_e = float(np.clip(act_e / max(self._last_pred_e_wh, 20.0), 0.72, 1.55))
            ratio_soh = float(np.clip(obs_dsoc / pred_dsoc_at_act_e, 0.85, 1.45))
            delta_dw = float(np.clip(act_t - self._last_pred_t_s, -15.0, 75.0))
            self.alpha_power_ema = 0.55 * self.alpha_power_ema + 0.45 * ratio_e
            self.inv_soh_ema = 0.55 * self.inv_soh_ema + 0.45 * ratio_soh
            self.delta_dwell_s_ema = 0.50 * self.delta_dwell_s_ema + 0.50 * delta_dw

        # Channel 3 (NEW): Real DJI load-cell sling-jitter q_std EMA
        prev_q_std = float(prev.get("loaded_q_std_kg", lap_obs.get("prev_lap_q_std_kg", 0.0)))
        if prev_q_std > 0.05:
            if self.q_std_ema_kg <= 0.05:
                self.q_std_ema_kg = prev_q_std
            else:
                self.q_std_ema_kg = 0.45 * self.q_std_ema_kg + 0.55 * prev_q_std

    def plan_next_lap(self, lap_obs: Dict[str, Any]) -> Dict[str, Any]:
        airframe = str(lap_obs.get("airframe", "T100S"))
        spec, phi_est = self._get_spec_and_phi(airframe, lap_obs)
        cap_kg = float(spec["cap_kg"])
        nom_kwh = float(spec["nominal_kwh"])
        v_nom = float(spec["v_cruise"])
        self._cap_kg_active = cap_kg

        soc_pct = float(lap_obs.get("soc_pct", 98.0))
        lap_idx = int(lap_obs.get("lap_idx", 0))
        max_laps = int(lap_obs.get("max_laps", 8))
        d_m = float(lap_obs.get("d_m", 320.0))
        dh_m = float(lap_obs.get("dh_m", -90.0))
        slope_deg = float(lap_obs.get("slope_far_deg", 16.0))
        elev_m = float(lap_obs.get("elev_base_m", 600.0))
        wind_ms = float(lap_obs.get("wind_ms", self._site_wind_ms))
        gust_amp_ms = float(lap_obs.get("gust_amp_ms", 0.25 * wind_ms))
        sky_occ = float(lap_obs.get("sky_occlusion_frac", 0.15))
        rc_db = float(lap_obs.get("rc_link_margin_db", 20.0))

        self._update_online_adaptation(lap_obs, soc_pct)

        if self.enable_shield and (not self.allow_extreme_wind_override) and wind_ms > 10.5:
            return {
                "action": "swap_battery",
                "payload_kg": 0.5 * cap_kg,
                "v_cruise_ms": 0.65 * v_nom,
                "h_margin_m": 22.0,
                "waypoints_xyz": None,
            }

        # 18D Buckingham-Pi base features
        obs18, _ = pack_buckingham_pi_obs18(
            soc_pct=soc_pct,
            lap_idx=lap_idx,
            max_laps=max_laps,
            d_m=d_m,
            dh_m=dh_m,
            slope_deg=slope_deg,
            elev_m=elev_m,
            wind_ms=wind_ms,
            gust_amp_ms=gust_amp_ms,
            sky_occlusion_frac=sky_occ,
            rc_margin_db=rc_db,
            spec=spec,
            phi_est=phi_est,
            soc_rth_floor_pct=self.soc_rth_floor_pct,
            alpha_power_ema=self.alpha_power_ema,
            inv_soh_ema=self.inv_soh_ema,
            delta_dwell_s_ema=self.delta_dwell_s_ema,
        )

        # 4D v2.4 radar / sling-jitter / altitude-headroom features
        est_peak_agl, est_uphill_agl = estimate_route_peak_agl_m(dh_m, slope_deg, 16.0)
        radar_obs_m = float(lap_obs.get("radar_obs_m", est_peak_agl))
        radar_locked = 1.0 if bool(lap_obs.get("radar_locked", radar_obs_m <= RADAR_MMWAVE_MAX_RANGE_M)) else 0.0
        q_std_obs = self.q_std_ema_kg if self.q_std_ema_kg > 0.05 else float(lap_obs.get("prev_lap_q_std_kg", 0.0))
        if q_std_obs <= 0.05:
            # Cold-start prior on Lap 1 from terrain slope + wind
            q_std_obs = 0.75 + 0.11 * max(0.0, slope_deg - 6.0) + 0.28 * wind_ms + 0.35 * gust_amp_ms

        cap_alt_m = float(self.regime_cfg["alt_hard_cap_m"])
        climb_cap_m = float(self.regime_cfg["climb_cap_m"])
        eff_headroom = min(cap_alt_m - est_peak_agl, climb_cap_m - est_uphill_agl)
        obs4 = np.array(
            [
                float(np.clip(radar_obs_m / 120.0, 0.0, 2.0)),
                radar_locked,
                float(np.clip(q_std_obs / 15.0, 0.0, 2.0)),
                float(np.clip(eff_headroom / 60.0, -1.0, 1.5)),
            ],
            dtype=np.float32,
        )
        obs22 = np.concatenate([obs18, obs4], axis=0)

        # 5-seed ensemble forward pass
        zs = np.stack([a.forward(obs22) for a in self.actors], axis=0)
        z_mean = np.mean(zs, axis=0)
        epistemic_std = float(np.mean(np.std(zs, axis=0)))

        cont, _, q_kg, sm, h_margin_m = decode_v22_action(z_mean, cap_kg=cap_kg, v_nom=v_nom)
        if lap_idx == 0:
            cont = True

        # 5-Invariant Real-Flight Safety Shield
        if self.enable_shield:
            # Invariant 2: CHM Canopy + Swing-Envelope Clearance Floor
            h_floor = float(np.clip(14.5 + 1.15 * max(0.0, wind_ms - 4.0) + 0.35 * max(0.0, q_std_obs - 3.0), 14.5, 28.0))
            if h_margin_m < h_floor:
                h_margin_m = h_floor

            # Invariant 5 (NEW): Altitude-Limit & Radar-Lock Shield
            est_peak_cand, est_up_cand = estimate_route_peak_agl_m(dh_m, slope_deg, h_margin_m)
            if est_peak_cand > cap_alt_m - 4.0:
                max_h = max(14.5, cap_alt_m - 4.0 - (est_peak_cand - h_margin_m))
                if h_margin_m > max_h:
                    h_margin_m = max_h
                    self.shield_alt_caps += 1
            if climb_cap_m < cap_alt_m and est_up_cand > climb_cap_m - 3.0:
                max_h_up = max(14.5, climb_cap_m - 3.0 - (est_up_cand - h_margin_m))
                if h_margin_m > max_h_up:
                    h_margin_m = max_h_up
                    self.shield_alt_caps += 1

            # Invariant 3: Wind + Sling-Jitter (q_std) + Radar-Unlock Speed Envelope
            sm_cap = float(np.clip(1.22 - 0.068 * max(0.0, wind_ms - 4.0) - 0.028 * max(0.0, q_std_obs - 3.2), 0.58, 1.25))
            if radar_locked < 0.5 and wind_ms > 5.0:
                sm_cap = min(sm_cap, 0.92)
            if sm > sm_cap:
                sm = sm_cap
                self.shield_speed_caps += 1

            # Invariant 1: Conformal CVaR-99 SOC-RTH Shield with Auto-Load-Shedding
            if cont:
                dsoc99, _, _ = compute_cvar99_dsoc(
                    soc_pct=soc_pct, d_m=d_m, dh_m=dh_m, slope_deg=slope_deg, elev_m=elev_m,
                    wind_ms=wind_ms, gust_amp_ms=gust_amp_ms, q_kg=q_kg, speed_mult=sm,
                    h_margin_m=h_margin_m, phi_est=phi_est, nom_kwh=nom_kwh, lap_idx=lap_idx,
                    alpha_power_ema=self.alpha_power_ema, inv_soh_ema=self.inv_soh_ema,
                    delta_dwell_s_ema=self.delta_dwell_s_ema, epistemic_std=epistemic_std,
                )
                if soc_pct - dsoc99 < self.soc_rth_floor_pct:
                    # Try shedding payload to 0.48 * cap_kg before forcing swap
                    q_min = 0.48 * cap_kg
                    dsoc99_min, t_min, e_min = compute_cvar99_dsoc(
                        soc_pct=soc_pct, d_m=d_m, dh_m=dh_m, slope_deg=slope_deg, elev_m=elev_m,
                        wind_ms=wind_ms, gust_amp_ms=gust_amp_ms, q_kg=q_min, speed_mult=sm,
                        h_margin_m=h_margin_m, phi_est=phi_est, nom_kwh=nom_kwh, lap_idx=lap_idx,
                        alpha_power_ema=self.alpha_power_ema, inv_soh_ema=self.inv_soh_ema,
                        delta_dwell_s_ema=self.delta_dwell_s_ema, epistemic_std=epistemic_std,
                    )
                    if soc_pct - dsoc99_min >= self.soc_rth_floor_pct:
                        lo, hi = q_min, q_kg
                        for _ in range(10):
                            mid = 0.5 * (lo + hi)
                            dm, _, _ = compute_cvar99_dsoc(
                                soc_pct=soc_pct, d_m=d_m, dh_m=dh_m, slope_deg=slope_deg, elev_m=elev_m,
                                wind_ms=wind_ms, gust_amp_ms=gust_amp_ms, q_kg=mid, speed_mult=sm,
                                h_margin_m=h_margin_m, phi_est=phi_est, nom_kwh=nom_kwh, lap_idx=lap_idx,
                                alpha_power_ema=self.alpha_power_ema, inv_soh_ema=self.inv_soh_ema,
                                delta_dwell_s_ema=self.delta_dwell_s_ema, epistemic_std=epistemic_std,
                            )
                            if soc_pct - dm >= self.soc_rth_floor_pct:
                                lo = mid
                            else:
                                hi = mid
                        marg_prof = REV_YUAN_PER_TON * (lo / 1000.0) - W_TIME_YUAN_H * (t_min / 3600.0) - C_ELEC_YUAN_KWH * (e_min / 1000.0)
                        if marg_prof > 0.5:
                            q_kg = float(lo)
                            self.shield_payload_sheds += 1
                        else:
                            cont = False
                            self.shield_soc_overrides += 1
                    else:
                        cont = False
                        self.shield_soc_overrides += 1

        q_kg = float(np.clip(q_kg, 0.45 * cap_kg, cap_kg))
        sm = float(np.clip(sm, 0.55, 1.25))
        h_margin_m = float(np.clip(h_margin_m, 14.5, 28.0))
        v_cr = float(sm * v_nom)

        if cont:
            t_raw, e_raw = predict_lap_full(
                d_m, dh_m, slope_deg, elev_m, wind_ms, q_kg, sm,
                phi_est, lap_idx_next=lap_idx + 1, h_margin_m=h_margin_m,
            )
            self._last_pred_t_s = float(t_raw)
            self._last_pred_e_wh = float(e_raw)
            self._last_soc_pct = float(soc_pct)
            self._last_nom_kwh = float(nom_kwh)

        return {
            "action": "continue" if cont else "swap_battery",
            "payload_kg": q_kg,
            "v_cruise_ms": v_cr,
            "h_margin_m": h_margin_m,
            "waypoints_xyz": None,
            "alpha_power_ema": float(self.alpha_power_ema),
            "inv_soh_ema": float(self.inv_soh_ema),
            "delta_dwell_s_ema": float(self.delta_dwell_s_ema),
            "q_std_ema_kg": float(self.q_std_ema_kg),
            "epistemic_std": float(epistemic_std),
        }

    def step_control(self, rt_obs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Tier-3 20 Hz 100% Mocap-Free Onboard-Sensor-Only Residual Controller.

        Uses ONLY real DJI onboard sensors (uav_vel, rel_target_xyz, radar_obs_m,
        radar_locked, tension_q_std_2s_kg, tension_N, is_loaded, phase).
        ZERO access to oracle swing_deg, bundle_rel_xyz, or wind_vec_xyz!
        """
        if not self.enable_ctrl_20hz or self.ctrl_20hz_mode == "none":
            return None

        phase = str(rt_obs.get("phase", ""))
        if phase not in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A", "LIFT_OFF_B", "SETTLE_RELEASE_A"):
            return None

        radar_obs_m = float(rt_obs.get("radar_obs_m", 20.0))
        radar_locked = bool(rt_obs.get("radar_locked", radar_obs_m <= RADAR_MMWAVE_MAX_RANGE_M))
        q_std_2s = float(rt_obs.get("tension_q_std_2s_kg", 0.0))
        is_loaded = bool(rt_obs.get("is_loaded", False))
        cap_alt_m = float(self.regime_cfg["alt_hard_cap_m"])

        if self.ctrl20_nets:
            x22, self._ctrl20_prev_state = pack_ctrl20_onboard_obs(
                rt_obs, cap_kg=self._cap_kg_active, prev_state=self._ctrl20_prev_state
            )
            outs = np.stack([net.forward(x22) for net in self.ctrl20_nets], axis=0)
            out_m = np.mean(outs, axis=0)
            pred_swing_deg = float(np.clip(out_m[0] * 35.0, 0.0, 40.0))
            dv_along = float(np.clip(np.tanh(out_m[2]) * 0.45, -0.45, 0.45))
            dv_perp = float(np.clip(np.tanh(out_m[3]) * 0.45, -0.45, 0.45))
            dvz_cmd = float(np.clip(np.tanh(out_m[4]) * 0.55, -0.35, 0.55))
            gain_cmd = float(np.clip(np.tanh(out_m[5]), 0.0, 1.0))

            # Rotate target-frame (dv_along, dv_perp) back to world ENU (dvx, dvy)
            rel_t = np.asarray(rt_obs.get("rel_target_xyz", [1.0, 0.0, 0.0]), dtype=np.float64).ravel()
            dist_xy = float(np.hypot(rel_t[0], rel_t[1])) if rel_t.size >= 2 else 0.0
            if dist_xy > 0.5:
                hx, hy = float(rel_t[0] / dist_xy), float(rel_t[1] / dist_xy)
                dvx_cmd = float(np.clip(dv_along * hx - dv_perp * hy, -0.48, 0.48))
                dvy_cmd = float(np.clip(dv_along * hy + dv_perp * hx, -0.48, 0.48))
            else:
                dvx_cmd, dvy_cmd = 0.0, 0.0

            # Hard onboard-sensor safety invariants:
            # 1) Never climb past regime altitude ceiling (e.g., 120 m)
            if radar_obs_m > cap_alt_m - 10.0:
                dvz_cmd = min(dvz_cmd, -0.15)
            # 2) If mmWave radar locked & canopy clearance tight (<14 m), lift smoothly
            if radar_locked and radar_obs_m < 14.0 and phase in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A"):
                dvz_cmd = max(dvz_cmd, float(np.clip((14.0 - radar_obs_m) / 7.0, 0.0, 0.50)))
            # 3) Onboard load-cell jitter guard: boost anti-swing damping when q_std_2s spikes
            if is_loaded and q_std_2s > 3.0:
                gain_cmd = max(gain_cmd, float(np.clip(0.50 + 0.12 * (q_std_2s - 3.0), 0.50, 1.0)))

            self.ctrl20_calls += 1
            self.ctrl20_pred_swing_max = max(self.ctrl20_pred_swing_max, pred_swing_deg)
            return {
                "residual_action": np.array([dvx_cmd, dvy_cmd, dvz_cmd, gain_cmd], dtype=np.float32)
            }

        # Fallback rule-based onboard-sensor-only guard if no NN weights loaded
        gain_cmd = 0.0
        if is_loaded:
            gain_cmd = float(np.clip(0.45 + 0.14 * max(0.0, q_std_2s - 2.0), 0.45, 1.0))
        dvz_cmd = 0.0
        if radar_locked and radar_obs_m < 14.5 and phase in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A"):
            dvz_cmd = float(np.clip((14.5 - radar_obs_m) / 7.0, 0.0, 0.55))
        if radar_obs_m > cap_alt_m - 10.0:
            dvz_cmd = min(dvz_cmd, -0.15)
        return {
            "residual_action": np.array([0.0, 0.0, dvz_cmd, gain_cmd], dtype=np.float32)
        }
