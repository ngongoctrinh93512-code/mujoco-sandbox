"""20 Hz Continuous Trajectory, Glideslope & Active Anti-Swing Residual Controller (v3).

Operates strictly through official ZhushanSlingEnv interfaces:
  - 22D 20 Hz MuJoCo observation (obs)
  - set_live_params(v_cruise_ms=..., h_margin_m=...)
  - 4D normalized residual action step([dvx, dvy, dvz, anti_swing_gain_scale]) in [-1, 1]^4
"""
from __future__ import annotations

import math
from typing import Dict, Any
import numpy as np

from zhushan_env.spaces import ID_TO_PHASE

# 18D continuous control parameter specification
PARAM_SPEC = [
    ("v_out_ms",          12.0, 17.1),   # 0:  Unloaded outbound cruise speed (CRUISE_TO_B)
    ("v_in_ms",           10.5, 16.5),   # 1:  Loaded inbound cruise speed (CLIMB_CRUISE_TO_A)
    ("h_out_m",           18.5, 25.5),   # 2:  Unloaded outbound terrain margin (h_out_active)
    ("h_in_m",            21.5, 27.0),   # 3:  Loaded inbound terrain margin (h_in_active)
    ("k_uphill_brake",     0.0,  0.40),  # 4:  Uphill cliff speed throttle (only when clearance low & z_gap large)
    ("d_brake_B_m",       10.0, 55.0),   # 5:  Proactive braking distance before Pad B
    ("v_app_B_ms",         4.0, 12.5),   # 6:  Approach speed entering Pad B
    ("d_brake_A_m",       12.0, 90.0),   # 7:  Proactive braking / glideslope zone before Pad A
    ("v_app_A_ms",         4.0, 12.5),   # 8:  Approach speed entering Pad A
    ("glideslope_k",       0.0,  0.70),  # 9:  Steep-downhill glideslope speed coupling near Pad A
    ("gain_transit",      -0.6,  1.00),  # 10: act[3] anti-swing gain boost during loaded cruise (1..1.5x)
    ("gain_settle",        0.0,  1.00),  # 11: act[3] anti-swing gain boost during WAIT_SETTLE (1..1.5x)
    ("k_sw_p",            -0.80, 2.00),  # 12: 20 Hz pendulum-angle XY damping residual
    ("k_sw_d",            -0.80, 2.00),  # 13: 20 Hz pendulum-rate XY damping residual
    ("k_center_A",         0.0,  0.90),  # 14: ZVD-lag-canceling Pad A centering residual in WAIT_SETTLE
    ("k_hook_xy",         -0.60, 0.60),  # 15: Active hook anti-swing residual in DESCEND_HOOK_B
    ("dvz_liftoff",        0.0,  1.00),  # 16: Vertical climb assist in TAKEOFF/CRUISE_TO_B/LIFT_OFF_B
    ("dvz_descend",        0.0,  1.00),  # 17: Smooth vertical descent assist in transit/DESCEND_RELEASE/LAND
]

PARAM_NAMES = [p[0] for p in PARAM_SPEC]
PARAM_LOW = np.array([p[1] for p in PARAM_SPEC], dtype=np.float64)
PARAM_HIGH = np.array([p[2] for p in PARAM_SPEC], dtype=np.float64)
PARAM_DIM = len(PARAM_SPEC)


def clip_params(theta: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(theta, dtype=np.float64).reshape(PARAM_DIM), PARAM_LOW, PARAM_HIGH)


def params_to_dict(theta: np.ndarray) -> Dict[str, float]:
    t = clip_params(theta)
    return {name: round(float(val), 4) for name, val in zip(PARAM_NAMES, t)}


class LowLevelTrajectoryController:
    """Closed-loop 20 Hz continuous controller with built-in clearance & swing shields."""

    def __init__(self, theta: np.ndarray, pad_A_pos: np.ndarray, pad_B_pos: np.ndarray):
        self.theta = clip_params(theta)
        self.p = {name: float(val) for name, val in zip(PARAM_NAMES, self.theta)}
        self.pad_A = np.asarray(pad_A_pos, dtype=np.float64).reshape(3)
        self.pad_B = np.asarray(pad_B_pos, dtype=np.float64).reshape(3)
        self._prev_theta_xy = np.zeros(2, dtype=np.float64)
        self._dtheta_filt = np.zeros(2, dtype=np.float64)
        self._has_prev = False
        self._last_v_cmd = -1.0
        self._last_hm_cmd = -1.0

    def reset_state(self) -> None:
        self._prev_theta_xy[:] = 0.0
        self._dtheta_filt[:] = 0.0
        self._has_prev = False
        self._last_v_cmd = -1.0
        self._last_hm_cmd = -1.0

    def _update_live_params(self, env: Any, v_ms: float, h_margin_arg: float) -> None:
        kwargs = {}
        if abs(v_ms - self._last_v_cmd) > 0.08:
            kwargs["v_cruise_ms"] = float(v_ms)
            self._last_v_cmd = float(v_ms)
        if abs(h_margin_arg - self._last_hm_cmd) > 0.08:
            kwargs["h_margin_m"] = float(h_margin_arg)
            self._last_hm_cmd = float(h_margin_arg)
        if kwargs:
            env.set_live_params(**kwargs)

    def compute_action(self, env: Any, obs: np.ndarray) -> np.ndarray:
        """Compute 4D residual action [-1, 1]^4 and update live params at 20 Hz."""
        uav_pos = obs[0:3].astype(np.float64)
        rel_tgt = obs[6:9].astype(np.float64)
        b_rel = obs[9:12].astype(np.float64)
        swing_deg = float(obs[12])
        clearance_m = float(obs[14])
        phase_id = int(round(float(obs[18])))
        phase = ID_TO_PHASE.get(phase_id, "ARMING")

        dt = 0.05  # 20 Hz
        dz_b = max(-float(b_rel[2]), 1.0)
        theta_xy = np.array([math.atan2(float(b_rel[0]), dz_b), math.atan2(float(b_rel[1]), dz_b)], dtype=np.float64)
        if not self._has_prev:
            self._prev_theta_xy = theta_xy.copy()
            self._dtheta_filt[:] = 0.0
            self._has_prev = True
        else:
            raw_dt = (theta_xy - self._prev_theta_xy) / dt
            self._dtheta_filt = 0.55 * self._dtheta_filt + 0.45 * np.clip(raw_dt, -3.5, 3.5)
            self._prev_theta_xy = theta_xy.copy()

        p = self.p
        dvx, dvy, dvz, gain_act = 0.0, 0.0, 0.0, 0.0

        d_to_A = float(math.hypot(self.pad_A[0] - uav_pos[0], self.pad_A[1] - uav_pos[1]))
        d_to_B = float(math.hypot(self.pad_B[0] - uav_pos[0], self.pad_B[1] - uav_pos[1]))

        if phase == "ARMING":
            self._update_live_params(env, p["v_out_ms"], p["h_out_m"])
            return np.zeros(4, dtype=np.float32)

        elif phase in ("TAKEOFF_A", "RECLIMB_A"):
            self._update_live_params(env, p["v_out_ms"], p["h_out_m"])
            if rel_tgt[2] > 3.2:
                dvz = 0.75 * p["dvz_liftoff"]
            elif rel_tgt[2] > 1.3:
                dvz = 0.25 * p["dvz_liftoff"]

        elif phase == "CRUISE_TO_B":
            # Outbound empty flight: full speed on flats/moderate slopes; cliff-aware climb shield only when actually near cliff!
            v_cmd_live = p["v_out_ms"]
            h_out_cmd = p["h_out_m"]

            z_gap = max(0.0, float(rel_tgt[2]))
            # Forward 58m terrain-radar cliff protection: z_gap = z_corridor_lookahead - uav_z.
            # On 35-49 deg cliffs, brake proactively before clearance drops!
            if z_gap > 3.0 and d_to_B > 20.0:
                v_cmd_live = v_cmd_live / (1.0 + p["k_uphill_brake"] * (z_gap - 3.0))
                if z_gap > 9.0 or clearance_m < 6.0:
                    v_cmd_live = min(v_cmd_live, max(4.2, 12.2 - 0.35 * z_gap))
                    h_out_cmd = max(h_out_cmd, 23.5)

            if d_to_B < p["d_brake_B_m"]:
                frac = float(np.clip(d_to_B / max(p["d_brake_B_m"], 1.0), 0.0, 1.0))
                v_app = p["v_app_B_ms"] + frac * (p["v_out_ms"] - p["v_app_B_ms"])
                v_cmd_live = min(v_cmd_live, v_app)

            self._update_live_params(env, v_cmd_live, h_out_cmd)

            # Vertical climb assist ONLY when actually climbing (z_gap > 2.5) or low clearance,
            # keeping act[:3]=0 on high-speed flats so v_out_ms up to 17.1 m/s isn't clipped to 15.75 m/s!
            if z_gap > 2.8 and d_to_B > 20.0:
                dvz = float(np.clip(0.32 * z_gap * p["dvz_liftoff"], 0.15, 1.0))
            elif clearance_m < 4.8 and d_to_B > 20.0:
                dvz = 0.90

        elif phase == "DESCEND_HOOK_B":
            self._update_live_params(env, p["v_app_B_ms"], p["h_out_m"])
            sub = getattr(env, "_hook_substage", "APPROACH_HOVER")
            if sub == "APPROACH_HOVER":
                if rel_tgt[2] < -2.0:
                    dvz = -0.90 * p["dvz_descend"]
                elif rel_tgt[2] < -0.8:
                    dvz = -0.35 * p["dvz_descend"]
                if abs(p["k_hook_xy"]) > 1e-4:
                    dv_h = 0.18 * np.clip(rel_tgt[:2], -2.0, 2.0) * abs(p["k_hook_xy"]) + p["k_hook_xy"] * (0.45 * theta_xy + 0.25 * self._dtheta_filt)
                    dvx = float(np.clip(dv_h[0], -0.45, 0.45))
                    dvy = float(np.clip(dv_h[1], -0.45, 0.45))
            else:
                if rel_tgt[2] < -1.0:
                    dvz = -0.45 * p["dvz_descend"]

        elif phase == "LIFT_OFF_B":
            self._update_live_params(env, p["v_in_ms"], max(17.0, p["h_in_m"] - 2.0))
            gain_act = p["gain_transit"]
            if clearance_m > 1.2 and rel_tgt[2] > 2.2:
                dvz = 0.90 * p["dvz_liftoff"]
            elif clearance_m > 1.2 and rel_tgt[2] > 0.7:
                dvz = 0.35 * p["dvz_liftoff"]

        elif phase == "CLIMB_CRUISE_TO_A":
            v_cmd_live = p["v_in_ms"]
            h_in_cmd = p["h_in_m"]

            if d_to_A < p["d_brake_A_m"]:
                frac = float(np.clip(d_to_A / max(p["d_brake_A_m"], 1.0), 0.0, 1.0))
                v_cmd_live = p["v_app_A_ms"] + frac * (p["v_in_ms"] - p["v_app_A_ms"])

            # Optional steep-downhill glideslope coupling
            alt_above_padA_hold = uav_pos[2] - (self.pad_A[2] + p["h_in_m"])
            if alt_above_padA_hold > 6.0 and d_to_A > 10.0 and p["glideslope_k"] > 1e-4:
                t_desc_req = alt_above_padA_hold / 3.85
                t_horiz = d_to_A / max(v_cmd_live, 2.5)
                if t_desc_req > t_horiz:
                    v_glide = d_to_A / t_desc_req
                    blend = float(np.clip(p["glideslope_k"], 0.0, 1.0))
                    v_target_g = (1.0 - blend) * v_cmd_live + blend * max(4.0, v_glide)
                    v_cmd_live = min(v_cmd_live, v_target_g)

            # Keep h_in_cmd CONSTANT during CLIMB_CRUISE_TO_A so env_gym's climb_throttle never
            # step-brakes over ridge crests (preventing 7s pendulum resonance excitation!).
            self._update_live_params(env, v_cmd_live, max(17.0, h_in_cmd - 2.0))
            gain_act = p["gain_transit"]

            # Smooth 20 Hz upward-only clearance/climb assist (never snap between -1 and +1 mid-cruise)
            if clearance_m < 9.4:
                dvz = float(np.clip((9.6 - clearance_m) * 0.55, 0.15, 0.90))
            elif rel_tgt[2] > 2.2:
                dvz = float(np.clip(0.25 * (rel_tgt[2] - 1.5) * p["dvz_liftoff"], 0.0, 0.85))

            # 20 Hz direct pendulum anti-swing velocity feedback (early smooth engagement >= 5 deg)
            if d_to_A < p["d_brake_A_m"] or swing_deg > 5.0:
                sw_weight = 1.0 if d_to_A < p["d_brake_A_m"] else float(np.clip((swing_deg - 5.0) / 4.5, 0.0, 1.0))
                dv_sw = sw_weight * (p["k_sw_p"] * theta_xy + p["k_sw_d"] * self._dtheta_filt)
                dvx = float(np.clip(dv_sw[0], -0.75, 0.75))
                dvy = float(np.clip(dv_sw[1], -0.75, 0.75))

        elif phase == "SETTLE_RELEASE_A":
            self._update_live_params(env, p["v_app_A_ms"], max(17.0, p["h_in_m"] - 2.0))
            sub = getattr(env, "_settle_substage", "WAIT_SETTLE")
            if sub == "WAIT_SETTLE":
                gain_act = p["gain_settle"]
                err_A_xy = self.pad_A[:2] - uav_pos[:2]
                dv_center = np.clip(p["k_center_A"] * err_A_xy * 0.30, -0.60, 0.60)
                dv_sw = p["k_sw_p"] * theta_xy + p["k_sw_d"] * self._dtheta_filt
                dv_tot = np.clip(dv_center + dv_sw, -0.75, 0.75)
                dvx, dvy = float(dv_tot[0]), float(dv_tot[1])
                if clearance_m > 12.0 and rel_tgt[2] < -1.0:
                    clr_room = float(np.clip((clearance_m - 11.0) / 3.5, 0.0, 1.0))
                    dvz = -float(np.clip(0.95 * p["dvz_descend"] * clr_room, 0.0, 1.0))
            elif sub == "DESCEND_RELEASE":
                gain_act = 0.5 * p["gain_settle"]
                if clearance_m > 2.6:
                    dvz = -float(np.clip(0.98 * p["dvz_descend"], 0.0, 1.0))
                elif clearance_m > 1.4:
                    frac = (clearance_m - 1.4) / 1.2
                    dvz = -float(np.clip(0.60 * p["dvz_descend"] * frac, 0.0, 0.65))
            else:
                dvx, dvy, dvz, gain_act = 0.0, 0.0, 0.0, 0.0

        elif phase == "LAND_A":
            self._update_live_params(env, p["v_out_ms"], p["h_out_m"])
            sub = getattr(env, "_land_substage", "CLEAR_HOOK")
            if sub == "DESCEND_LAND":
                if clearance_m > 4.8:
                    dvz = -float(np.clip(0.85 * p["dvz_descend"], 0.0, 0.90))
                elif clearance_m > 3.5:
                    dvz = -float(np.clip(0.30 * p["dvz_descend"], 0.0, 0.35))

        return np.clip(np.array([dvx, dvy, dvz, gain_act], dtype=np.float32), -1.0, 1.0)
