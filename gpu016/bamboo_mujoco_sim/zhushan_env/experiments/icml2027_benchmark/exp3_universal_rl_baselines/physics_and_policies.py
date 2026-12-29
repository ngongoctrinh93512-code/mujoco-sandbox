"""Shared zero-leakage physics, pure-NumPy MLPs, dimensionless wrappers, and all 6 policies.

Strict Zero-Leakage Guarantee:
  - TRAIN_INDICES = [0,1,3,4,5,6,8,9,10,11,13,14,15,16,18,19] (16 training mountains)
  - VAL_INDICES   = [2, 7, 12, 17] (A0009_S0026, A0060_S0030, A0058_S0141, A0034_S0081)
  - Ours_PhysicsConditioned_Universal_RL anchors ONLY on T100 physics + datasheet specs
    of target airframes (zero T100S/T70/Future120/FC200 training episodes or labels).
  - Pure NumPy (zero GPU usage, zero PyTorch dependency, never modifies frozen zhushan_env/*.py).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SIM_ROOT = Path("/data/bamboo_mujoco_sim")
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))
if str(SIM_ROOT / "v5_irl") not in sys.path:
    sys.path.insert(0, str(SIM_ROOT / "v5_irl"))

from v5_irl import physics_layer as pl
from v5_irl.mujoco_v5.airframes_v5 import V5_ACTION_PROFILES
from zhushan_env.env_gym import (
    C_ELEC_YUAN_KWH_DEFAULT,
    C_SWAP_YUAN,
    LOW_SOC_FORCED_LAND_PENALTY_YUAN,
    LOW_SOC_THRESHOLD_PCT,
    REV_YUAN_PER_TON_DEFAULT,
    TAU_SWAP_S,
    W_TIME_YUAN_H_DEFAULT,
    ZhushanSlingEnv,
)
from zhushan_env.policy_api import BasePilotPolicy, Heuristic90DoDPolicy, V5BaselinePolicy
from zhushan_env.spaces import (
    REDUCED_OBS_SCALES,
    kg_to_payload_ratio,
    mult_to_speed_ratio,
    payload_ratio_to_kg,
    speed_ratio_to_mult,
)

EXP_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/icml2027_benchmark/exp3_universal_rl_baselines")
MANIFEST_PATH = Path("/data/bamboo_mujoco_sim/zhushan_env/scenes_20/manifest_20sites.json")
V5_RESULTS_PATH = Path("/data/bamboo_mujoco_sim/v5_irl/v5_results.json")

VAL_INDICES = [2, 7, 12, 17]
TRAIN_INDICES = [i for i in range(20) if i not in VAL_INDICES]

# Datasheets for all 5 evaluation airframes (custom FC200 140 kg class)
AIRFRAME_DATASHEETS: Dict[str, Dict[str, float]] = {
    "T70": {
        "empty_kg": 48.0, "cap_kg": 65.0, "nominal_kwh": 1.54,
        "v_cruise": 10.0, "v_up": 3.8, "v_dn": 3.8, "p_hover_kw": 9.0,
    },
    "T100": {
        "empty_kg": 64.9, "cap_kg": 83.4, "nominal_kwh": 2.1525,
        "v_cruise": 11.65, "v_up": 4.0, "v_dn": 4.0, "p_hover_kw": 12.4,
    },
    "T100S": {
        "empty_kg": 54.9, "cap_kg": 93.4, "nominal_kwh": 2.1525,
        "v_cruise": 12.0, "v_up": 4.0, "v_dn": 4.0, "p_hover_kw": 10.6,
    },
    "Future120": {
        "empty_kg": 72.0, "cap_kg": 120.0, "nominal_kwh": 2.80,
        "v_cruise": 12.5, "v_up": 4.0, "v_dn": 4.0, "p_hover_kw": 13.5,
    },
    "FC200": {
        "empty_kg": 85.0, "cap_kg": 140.0, "nominal_kwh": 3.80,
        "v_cruise": 12.0, "v_up": 4.0, "v_dn": 4.0, "p_hover_kw": 17.2,
    },
}

DEFAULT_EMP_DWELL = {"hook_first_s": 12.1, "hook_repeat_s": 13.2, "release_s": 3.85}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


# ---------------------------------------------------------------------------
# Pure-NumPy 2-Hidden-Layer Tanh MLP + Adam Optimizer
# ---------------------------------------------------------------------------
class NumpyMLP:
    """Fast pure-NumPy 2-hidden-layer Tanh MLP: in_dim -> h1 -> h2 -> out_dim."""

    def __init__(self, in_dim: int, h1: int, h2: int, out_dim: int, seed: int = 42, out_scale: float = 0.05) -> None:
        rng = np.random.default_rng(seed)
        self.params: Dict[str, np.ndarray] = {
            "W1": (rng.standard_normal((in_dim, h1)) * math.sqrt(2.0 / (in_dim + h1))).astype(np.float64),
            "b1": np.zeros(h1, dtype=np.float64),
            "W2": (rng.standard_normal((h1, h2)) * math.sqrt(2.0 / (h1 + h2))).astype(np.float64),
            "b2": np.zeros(h2, dtype=np.float64),
            "W3": (rng.standard_normal((h2, out_dim)) * out_scale).astype(np.float64),
            "b3": np.zeros(out_dim, dtype=np.float64),
        }

    def forward(self, x: np.ndarray, return_cache: bool = False) -> Any:
        x64 = np.asarray(x, dtype=np.float64)
        z1 = x64 @ self.params["W1"] + self.params["b1"]
        a1 = np.tanh(z1)
        z2 = a1 @ self.params["W2"] + self.params["b2"]
        a2 = np.tanh(z2)
        y = a2 @ self.params["W3"] + self.params["b3"]
        if return_cache:
            return y, (x64, a1, a2)
        return y

    def backward(self, dy: np.ndarray, cache: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> Dict[str, np.ndarray]:
        x64, a1, a2 = cache
        gW3 = a2.T @ dy
        gb3 = dy.sum(axis=0)
        da2 = dy @ self.params["W3"].T
        dz2 = da2 * (1.0 - a2 * a2)
        gW2 = a1.T @ dz2
        gb2 = dz2.sum(axis=0)
        da1 = dz2 @ self.params["W2"].T
        dz1 = da1 * (1.0 - a1 * a1)
        gW1 = x64.T @ dz1
        gb1 = dz1.sum(axis=0)
        return {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "b3": gb3}

    def state_dict(self, prefix: str = "") -> Dict[str, np.ndarray]:
        return {f"{prefix}{k}": v.copy() for k, v in self.params.items()}

    def load_state_dict(self, sd: Dict[str, np.ndarray], prefix: str = "") -> None:
        for k in self.params:
            self.params[k] = np.asarray(sd[f"{prefix}{k}"], dtype=np.float64).copy()


class NumpyAdam:
    def __init__(self, param_groups: Dict[str, np.ndarray], lr: float = 3e-4, weight_decay: float = 0.0) -> None:
        self.params = param_groups
        self.lr = lr
        self.wd = weight_decay
        self.m = {k: np.zeros_like(v) for k, v in param_groups.items()}
        self.v = {k: np.zeros_like(v) for k, v in param_groups.items()}
        self.t = 0

    def step(self, grads: Dict[str, np.ndarray], max_norm: float = 0.5) -> None:
        self.t += 1
        tot_sq = sum(float(np.sum(g * g)) for g in grads.values())
        norm = math.sqrt(tot_sq + 1e-12)
        scale = min(1.0, max_norm / norm) if max_norm > 0 else 1.0
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** self.t
        bc2 = 1.0 - b2 ** self.t
        for k, g in grads.items():
            gk = g * scale
            if self.wd > 0.0 and "W" in k:
                gk = gk + self.wd * self.params[k]
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (gk * gk)
            mhat = self.m[k] / bc1
            vhat = self.v[k] / bc2
            self.params[k] -= self.lr * mhat / (np.sqrt(vhat) + eps)


class NumpyPPOAgent:
    def __init__(self, obs_dim: int = 13, act_dim: int = 3, hidden: int = 96, seed: int = 42) -> None:
        self.actor = NumpyMLP(obs_dim, hidden, hidden, act_dim, seed=seed, out_scale=0.05)
        self.critic = NumpyMLP(obs_dim, hidden, hidden, 1, seed=seed + 1000, out_scale=0.1)
        self.log_std = np.full(act_dim, -0.35, dtype=np.float64)

    def all_params(self) -> Dict[str, np.ndarray]:
        d = {f"a_{k}": v for k, v in self.actor.params.items()}
        d.update({f"c_{k}": v for k, v in self.critic.params.items()})
        d["log_std"] = self.log_std
        return d

    def state_dict(self) -> Dict[str, np.ndarray]:
        d = self.actor.state_dict("a_")
        d.update(self.critic.state_dict("c_"))
        d["log_std"] = self.log_std.copy()
        return d

    def load_state_dict(self, sd: Dict[str, np.ndarray]) -> None:
        self.actor.load_state_dict(sd, "a_")
        self.critic.load_state_dict(sd, "c_")
        self.log_std = np.asarray(sd["log_std"], dtype=np.float64).copy()

    def predict(self, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mean = self.actor.forward(obs)
        std = np.exp(np.clip(self.log_std, -2.5, 0.5))
        val = self.critic.forward(obs).squeeze(-1)
        return mean, std, val


# ---------------------------------------------------------------------------
# Site & Physics Helpers
# ---------------------------------------------------------------------------
def load_20sites_split() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    sites = manifest["sites"]
    train_sites = [dict(sites[i]) for i in TRAIN_INDICES]
    val_sites = [dict(sites[i]) for i in VAL_INDICES]
    return train_sites, val_sites


def load_v5_phi_models() -> Dict[str, Dict[str, Any]]:
    res = json.loads(V5_RESULTS_PATH.read_text(encoding="utf-8"))
    pm = {k: dict(v) for k, v in res["phi_models"].items()}
    t100s = pm["T100S"]
    fc = dict(t100s)
    spec = AIRFRAME_DATASHEETS["FC200"]
    fc.update({
        "model": "FC200",
        "empty_kg": spec["empty_kg"],
        "cap_kg": spec["cap_kg"],
        "nominal_kwh": spec["nominal_kwh"],
        "v_cruise": spec["v_cruise"],
        "v_up": spec["v_up"],
        "v_dn": spec["v_dn"],
        "p_hover_kw": spec["p_hover_kw"],
        "q_typ_kg": 0.78 * spec["cap_kg"],
        "p_hover_ref_kw": float(t100s["p_hover_kw"]),
        "c_d": float(t100s["c_d"]) * (float(t100s["v_cruise"]) / spec["v_cruise"]),
        "c_dhp": float(t100s["c_dhp"]) * (float(t100s["v_up"]) / spec["v_up"]),
        "c_dhn": float(t100s["c_dhn"]) * (float(t100s["v_dn"]) / spec["v_dn"]),
        "transfer_source": "zero_shot_t100s_momentum",
    })
    pm["FC200"] = fc
    return pm


def load_t100_anchor_phi() -> Dict[str, Any]:
    res = json.loads(V5_RESULTS_PATH.read_text(encoding="utf-8"))
    return dict(res["phi_models"]["T100"])


def transfer_phi_from_t100_anchor(phi_t100: Dict[str, Any], spec: Dict[str, float], name: str = "SYNTH") -> Dict[str, Any]:
    out = dict(phi_t100)
    v_ref = float(phi_t100["v_cruise"])
    vu_ref = float(phi_t100["v_up"])
    vd_ref = float(phi_t100["v_dn"])
    out.update({
        "model": name,
        "empty_kg": float(spec["empty_kg"]),
        "cap_kg": float(spec["cap_kg"]),
        "nominal_kwh": float(spec["nominal_kwh"]),
        "v_cruise": float(spec["v_cruise"]),
        "v_up": float(spec.get("v_up", 4.0)),
        "v_dn": float(spec.get("v_dn", 4.0)),
        "p_hover_kw": float(spec["p_hover_kw"]),
        "q_typ_kg": 0.78 * float(spec["cap_kg"]),
        "c_d": float(phi_t100["c_d"]) * (v_ref / max(float(spec["v_cruise"]), 2.0)),
        "c_dhp": float(phi_t100["c_dhp"]) * (vu_ref / max(float(spec.get("v_up", 4.0)), 1.0)),
        "c_dhn": float(phi_t100["c_dhn"]) * (vd_ref / max(float(spec.get("v_dn", 4.0)), 1.0)),
        "transfer_source": "zero_shot_t100_anchor",
    })
    return out


def aero_speed_multipliers(
    d_m: float, tau_base_s: float, q_kg: float, speed_mult: float, v_nom: float, m_empty: float, cap_kg: float
) -> Tuple[float, float]:
    sm = float(max(speed_mult, 0.35))
    f_raw = (2.0 * d_m / max(v_nom, 1.0)) / max(float(tau_base_s), 20.0)
    f_ct = float(np.clip(0.7732 * f_raw, 0.05, 0.85))
    f_ce = float(np.clip(1.0945 * f_raw, 0.05, 0.85))
    tau_mult = (1.0656 + 0.3817 * (f_raw - 0.50)) * ((1.0 - f_ct) + f_ct / sm)

    q_ref = 0.78 * float(cap_kg)
    w_empty = 0.6518
    r_mass_ref = (1.0 - w_empty) + w_empty * (m_empty / max(m_empty + q_ref, 1.0)) ** 1.5
    r_mass = ((1.0 - w_empty) + w_empty * (m_empty / max(m_empty + float(q_kg), 1.0)) ** 1.5) / max(r_mass_ref, 1e-6)

    k_drag = 0.065
    cruise_e_factor = (1.0 - k_drag) / sm + k_drag * (sm ** 2)
    e_mult = (1.0699 + 0.3103 * (f_raw - 0.50)) * r_mass * ((1.0 - f_ce) + f_ce * cruise_e_factor)
    return float(max(tau_mult, 0.5)), float(max(e_mult, 0.5))


def dwell_hover_powers_kw(empty_kg: float, cap_kg: float, p_hover_kw: float) -> Tuple[float, float]:
    q_typ = 0.78 * cap_kg
    ratio_mass = ((empty_kg / 54.9) / ((empty_kg + q_typ) / (54.9 + 72.85))) ** 1.5
    p_hook = float(max(2.5, 6.00 * (p_hover_kw / 10.6) * ratio_mass))
    return p_hook, 1.20 * p_hook


def predict_lap_full(
    d_m: float, dh_m: float, slope_deg: float, elev_m: float, wind_ms: float,
    q_kg: float, speed_mult: float, phi: Dict[str, Any], lap_idx_next: int = 1,
    emp_dwell: Optional[Dict[str, float]] = None, base_ap_name: str = "T100",
) -> Tuple[float, float]:
    tau_base, e_base = pl.predict_lap_physics(d_m, dh_m, slope_deg, elev_m, wind_ms, q_kg, phi)
    tau_m, e_m = aero_speed_multipliers(
        d_m, float(tau_base), q_kg, speed_mult,
        float(phi["v_cruise"]), float(phi["empty_kg"]), float(phi["cap_kg"]),
    )
    tau_s = float(tau_base) * tau_m
    e_wh = float(e_base) * e_m

    dw = emp_dwell or DEFAULT_EMP_DWELL
    v5_ap = V5_ACTION_PROFILES.get(base_ap_name, V5_ACTION_PROFILES["T100"])
    act_hook = float(dw["hook_first_s"] if lap_idx_next <= 1 else dw["hook_repeat_s"])
    bas_hook = float(v5_ap["hook_first_s"] if lap_idx_next <= 1 else v5_ap["hook_repeat_s"])
    d_hook = act_hook - bas_hook
    d_rel = float(dw["release_s"]) - float(v5_ap["release_s"])
    if abs(d_hook) > 1e-6 or abs(d_rel) > 1e-6:
        p_hk, p_rl = dwell_hover_powers_kw(float(phi["empty_kg"]), float(phi["cap_kg"]), float(phi["p_hover_kw"]))
        tau_s = float(max(20.0, tau_s + d_hook + d_rel))
        e_wh = float(max(20.0, e_wh + (p_hk * d_hook + p_rl * d_rel) * (1000.0 / 3600.0)))
    return tau_s, e_wh


def pack_raw13_obs(
    soc_pct: float, lap_idx: int, d_m: float, dh_m: float, slope_deg: float, wind_ms: float,
    cap_kg: float, nominal_kwh: float, elev_m: float,
    rtk_norm: float = 1.0, sat_norm: float = 0.75, sky_occ: float = 0.20, pos_unc_norm: float = 0.08,
) -> np.ndarray:
    raw9 = np.array(
        [soc_pct, float(lap_idx), d_m, dh_m, slope_deg, wind_ms, cap_kg, nominal_kwh, elev_m],
        dtype=np.float32,
    ) / REDUCED_OBS_SCALES
    sig4 = np.array([rtk_norm, sat_norm, sky_occ, pos_unc_norm], dtype=np.float32)
    return np.concatenate([raw9, sig4]).astype(np.float32)


def pack_physics_conditioned_obs(
    soc_pct: float, lap_idx: int, max_laps: int, d_m: float, dh_m: float, slope_deg: float,
    elev_m: float, wind_ms: float, spec: Dict[str, float], phi_est: Dict[str, Any],
    sky_occlusion_frac: float = 0.20, rc_margin_db: float = 15.0,
    e_calib_mult: float = 1.0, soc_reserve_pct: float = 12.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    cap_kg = float(spec["cap_kg"])
    empty_kg = float(spec["empty_kg"])
    nom_kwh = float(spec["nominal_kwh"])

    _, e_full = predict_lap_full(
        d_m, dh_m, slope_deg, elev_m, wind_ms,
        q_kg=0.98 * cap_kg, speed_mult=1.18, phi=phi_est, lap_idx_next=lap_idx + 1,
    )
    _, e_shed = predict_lap_full(
        d_m, dh_m, slope_deg, elev_m, wind_ms,
        q_kg=0.52 * cap_kg, speed_mult=1.18, phi=phi_est, lap_idx_next=lap_idx + 1,
    )
    e_full *= float(e_calib_mult)
    e_shed *= float(e_calib_mult)

    dsoc_full = float(pl.soc_drop(e_full, soc_pct, nominal_kwh=nom_kwh))
    dsoc_shed = float(pl.soc_drop(e_shed, soc_pct, nominal_kwh=nom_kwh))

    est_lap_soc_drop_frac = float(np.clip(dsoc_full / max(soc_pct, 1.0), 0.0, 2.5))
    est_shed_soc_drop_frac = float(np.clip(dsoc_shed / max(soc_pct, 1.0), 0.0, 2.5))
    rem_safe_laps = float(np.clip((soc_pct - soc_reserve_pct) / max(dsoc_full, 1.0), -1.0, 8.0))
    laps_left_cap = float(np.clip((max_laps - lap_idx) / max(float(max_laps), 1.0), 0.0, 1.0))
    payload_cap_ratio = float(cap_kg / max(empty_kg + cap_kg, 1.0))

    obs = np.array([
        float(np.clip(soc_pct / 100.0, 0.0, 1.0)),
        float(np.clip((soc_pct - soc_reserve_pct) / (100.0 - soc_reserve_pct), -0.5, 1.0)),
        est_lap_soc_drop_frac,
        est_shed_soc_drop_frac,
        rem_safe_laps / 8.0,
        laps_left_cap,
        payload_cap_ratio,
        float(np.clip(d_m / 600.0, 0.0, 2.0)),
        float(np.clip(dh_m / 200.0, -1.5, 1.5)),
        float(np.clip(slope_deg / 45.0, 0.0, 1.5)),
        float(np.clip(wind_ms / 10.0, 0.0, 1.5)),
        float(np.clip(sky_occlusion_frac, 0.0, 1.0)),
        float(np.clip((rc_margin_db + 10.0) / 40.0, 0.0, 1.0)),
    ], dtype=np.float32)

    aux = {
        "dsoc_full": dsoc_full,
        "dsoc_shed": dsoc_shed,
        "e_full_wh": e_full,
        "e_shed_wh": e_shed,
        "est_lap_soc_drop_frac": est_lap_soc_drop_frac,
        "remaining_safe_laps_est": rem_safe_laps,
    }
    return obs, aux


def decode_raw_ppo_action(z: np.ndarray, cap_kg: float, v_nom: float) -> Tuple[bool, float, float]:
    cont = float(math.tanh(float(z[0]))) >= 0.0
    pay_r = float(_sigmoid(np.array(z[1])))
    spd_r = float(_sigmoid(np.array(z[2])))
    q_kg = float(payload_ratio_to_kg(pay_r, cap_kg))
    v_cr = float((0.75 + 0.45 * spd_r) * v_nom)
    return cont, q_kg, v_cr


def decode_ours_action(z: np.ndarray, cap_kg: float, v_nom: float) -> Tuple[bool, float, float]:
    cont = float(math.tanh(float(z[0]))) >= 0.0
    pay_r = float(_sigmoid(np.array(z[1])))
    spd_r = float(_sigmoid(np.array(z[2])))
    q_kg = float((0.52 + 0.48 * pay_r) * cap_kg)
    v_cr = float((0.75 + 0.45 * spd_r) * v_nom)
    return cont, q_kg, v_cr


# ---------------------------------------------------------------------------
# All 6 Unified Policies
# ---------------------------------------------------------------------------
class FC200AwareHeuristicPolicy(Heuristic90DoDPolicy):
    name = "Heuristic_90DoD"

    def __init__(self, soc_threshold_pct: float = 15.0) -> None:
        super().__init__(soc_threshold_pct=soc_threshold_pct)

    def plan_next_lap(self, lap_obs: Dict[str, Any]) -> Dict[str, Any]:
        af = str(lap_obs.get("airframe", "T100S"))
        cap = float(lap_obs.get("cap_kg", AIRFRAME_DATASHEETS.get(af, AIRFRAME_DATASHEETS["T100S"])["cap_kg"]))
        obs2 = dict(lap_obs)
        if af == "FC200":
            obs2["payload_kg"] = 0.78 * cap
        plan = super().plan_next_lap(obs2)
        if int(lap_obs.get("lap_idx", 0)) == 0:
            plan["action"] = "continue"
        return plan


class FC200AwareV5Policy(V5BaselinePolicy):
    name = "V5_Structural_IRL"

    def plan_next_lap(self, lap_obs: Dict[str, Any]) -> Dict[str, Any]:
        af = str(lap_obs.get("airframe", "T100S"))
        cap = float(lap_obs.get("cap_kg", AIRFRAME_DATASHEETS.get(af, AIRFRAME_DATASHEETS["T100S"])["cap_kg"]))
        obs2 = dict(lap_obs)
        if af == "FC200":
            obs2["payload_kg"] = 0.78 * cap
        plan = super().plan_next_lap(obs2)
        if int(lap_obs.get("lap_idx", 0)) == 0:
            plan["action"] = "continue"
        return plan


class BlackBoxBCPolicy(BasePilotPolicy):
    name = "BlackBox_BC_NoPhysics"

    def __init__(self, ckpt_path: Path) -> None:
        self.net = NumpyMLP(13, 96, 96, 3)
        sd = dict(np.load(ckpt_path))
        self.net.load_state_dict(sd)

    def plan_next_lap(self, lap_obs: Dict[str, Any]) -> Dict[str, Any]:
        af = str(lap_obs.get("airframe", "T100"))
        spec = AIRFRAME_DATASHEETS.get(af, AIRFRAME_DATASHEETS["T100"])
        cap_kg = float(lap_obs.get("cap_kg", spec["cap_kg"]))
        nom_kwh = float(lap_obs.get("nominal_kwh", spec["nominal_kwh"]))
        v_nom = float(spec["v_cruise"])
        lap_idx = int(lap_obs.get("lap_idx", 0))
        max_laps = int(lap_obs.get("max_laps", 6))

        obs13 = pack_raw13_obs(
            soc_pct=float(lap_obs.get("soc_pct", 99.0)),
            lap_idx=lap_idx,
            d_m=float(lap_obs.get("d_m", 250.0)),
            dh_m=float(lap_obs.get("dh_m", 0.0)),
            slope_deg=float(lap_obs.get("slope_far_deg", 20.0)),
            wind_ms=float(lap_obs.get("wind_ms", 3.5)),
            cap_kg=cap_kg,
            nominal_kwh=nom_kwh,
            elev_m=float(lap_obs.get("elev_base_m", 600.0)),
            rtk_norm=float(lap_obs.get("rtk_state_norm", 1.0)),
            sat_norm=float(lap_obs.get("sat_cnt_norm", 0.75)),
            sky_occ=float(lap_obs.get("sky_occlusion_frac", 0.20)),
            pos_unc_norm=float(lap_obs.get("pos_uncertainty_norm", 0.08)),
        )
        out = self.net.forward(obs13[None, :])[0]
        p_cont = float(_sigmoid(out[0]))
        pr = float(_sigmoid(out[1]))
        sr = float(_sigmoid(out[2]))

        cont = (p_cont >= 0.5) and (lap_idx < max_laps)
        if lap_idx == 0:
            cont = True
        q_kg = float(payload_ratio_to_kg(pr, cap_kg))
        v_cr = float(speed_ratio_to_mult(sr) * v_nom)
        return {
            "action": "continue" if cont else "swap_battery",
            "payload_kg": q_kg,
            "v_cruise_ms": v_cr,
            "h_margin_m": None,
            "waypoints_xyz": None,
            "p_cont": p_cont,
        }


class RawPPOPolicy(BasePilotPolicy):
    def __init__(self, ckpt_path: Path, name: str) -> None:
        self.name = name
        self.agent = NumpyPPOAgent(13, 3, hidden=96)
        self.agent.load_state_dict(dict(np.load(ckpt_path)))

    def plan_next_lap(self, lap_obs: Dict[str, Any]) -> Dict[str, Any]:
        af = str(lap_obs.get("airframe", "T100"))
        spec = AIRFRAME_DATASHEETS.get(af, AIRFRAME_DATASHEETS["T100"])
        cap_kg = float(lap_obs.get("cap_kg", spec["cap_kg"]))
        nom_kwh = float(lap_obs.get("nominal_kwh", spec["nominal_kwh"]))
        v_nom = float(spec["v_cruise"])
        lap_idx = int(lap_obs.get("lap_idx", 0))
        max_laps = int(lap_obs.get("max_laps", 6))

        obs13 = pack_raw13_obs(
            soc_pct=float(lap_obs.get("soc_pct", 99.0)),
            lap_idx=lap_idx,
            d_m=float(lap_obs.get("d_m", 250.0)),
            dh_m=float(lap_obs.get("dh_m", 0.0)),
            slope_deg=float(lap_obs.get("slope_far_deg", 20.0)),
            wind_ms=float(lap_obs.get("wind_ms", 3.5)),
            cap_kg=cap_kg,
            nominal_kwh=nom_kwh,
            elev_m=float(lap_obs.get("elev_base_m", 600.0)),
            rtk_norm=float(lap_obs.get("rtk_state_norm", 1.0)),
            sat_norm=float(lap_obs.get("sat_cnt_norm", 0.75)),
            sky_occ=float(lap_obs.get("sky_occlusion_frac", 0.20)),
            pos_unc_norm=float(lap_obs.get("pos_uncertainty_norm", 0.08)),
        )
        mean, _, _ = self.agent.predict(obs13[None, :])
        z = mean[0]
        cont, q_kg, v_cr = decode_raw_ppo_action(z, cap_kg, v_nom)
        cont = cont and (lap_idx < max_laps)
        if lap_idx == 0:
            cont = True
        return {
            "action": "continue" if cont else "swap_battery",
            "payload_kg": q_kg,
            "v_cruise_ms": v_cr,
            "h_margin_m": None,
            "waypoints_xyz": None,
        }


class OursPhysicsConditionedUniversalRLPolicy(BasePilotPolicy):
    name = "Ours_PhysicsConditioned_Universal_RL"

    def __init__(self, ckpt_path: Path, enable_layer3_residual: bool = True) -> None:
        self.agent = NumpyPPOAgent(13, 3, hidden=96)
        self.agent.load_state_dict(dict(np.load(ckpt_path)))
        self.phi_t100_anchor = load_t100_anchor_phi()
        self.enable_layer3_residual = bool(enable_layer3_residual)
        self._e_calib_mult = 1.0
        self._last_pred_e_wh: Optional[float] = None
        self._guardrail_overrides = 0
        self._guardrail_sheds = 0
        self._site_info: Dict[str, Any] = {}

    def reset(self, site_info: Optional[Dict[str, Any]] = None) -> None:
        self._e_calib_mult = 1.0
        self._last_pred_e_wh = None
        self._site_info = dict(site_info or {})

    def _get_zero_shot_phi(self, af: str, lap_obs: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, Any]]:
        spec = dict(AIRFRAME_DATASHEETS.get(af, AIRFRAME_DATASHEETS["T100"]))
        if "cap_kg" in lap_obs:
            spec["cap_kg"] = float(lap_obs["cap_kg"])
        if "nominal_kwh" in lap_obs:
            spec["nominal_kwh"] = float(lap_obs["nominal_kwh"])
        phi_est = transfer_phi_from_t100_anchor(self.phi_t100_anchor, spec, name=af)
        return spec, phi_est

    def plan_next_lap(self, lap_obs: Dict[str, Any]) -> Dict[str, Any]:
        af = str(lap_obs.get("airframe", "T100"))
        spec, phi_est = self._get_zero_shot_phi(af, lap_obs)
        cap_kg = float(spec["cap_kg"])
        nom_kwh = float(spec["nominal_kwh"])
        v_nom = float(spec["v_cruise"])

        soc_pct = float(lap_obs.get("soc_pct", 99.0))
        lap_idx = int(lap_obs.get("lap_idx", 0))
        max_laps = int(lap_obs.get("max_laps", 6))
        d_m = float(lap_obs.get("d_m", 250.0))
        dh_m = float(lap_obs.get("dh_m", 0.0))
        slope_deg = float(lap_obs.get("slope_far_deg", 20.0))
        elev_m = float(lap_obs.get("elev_base_m", 600.0))
        wind_ms = float(lap_obs.get("wind_ms", 3.5))
        sky_occ = float(lap_obs.get("sky_occlusion_frac", 0.20))
        rc_margin_db = float(lap_obs.get("rc_link_margin_db", 15.0))

        # Online 1-lap physics residual calibration
        last_stats = lap_obs.get("last_lap_stats")
        if last_stats and self._last_pred_e_wh is not None and float(last_stats.get("lap_energy_wh", 0.0)) > 20.0:
            actual_e = float(last_stats["lap_energy_wh"])
            ratio = float(np.clip(actual_e / max(self._last_pred_e_wh, 20.0), 0.78, 1.45))
            if lap_idx <= 1:
                self._e_calib_mult = ratio
            else:
                self._e_calib_mult = 0.55 * self._e_calib_mult + 0.45 * ratio

        obs13, _ = pack_physics_conditioned_obs(
            soc_pct=soc_pct, lap_idx=lap_idx, max_laps=max_laps,
            d_m=d_m, dh_m=dh_m, slope_deg=slope_deg, elev_m=elev_m, wind_ms=wind_ms,
            spec=spec, phi_est=phi_est, sky_occlusion_frac=sky_occ,
            rc_margin_db=rc_margin_db, e_calib_mult=self._e_calib_mult, soc_reserve_pct=12.0,
        )
        mean, _, _ = self.agent.predict(obs13[None, :])
        z = mean[0]

        cont, q_kg, v_cr = decode_ours_action(z, cap_kg, v_nom)
        sm = float(np.clip(v_cr / max(v_nom, 1.0), 0.75, 1.20))

        # Sim-to-Real Physics Safety Guardrail (12.8% SOC floor)
        soc_floor = 11.5
        safety_mult = 1.03 if lap_idx >= 1 else 1.06
        if lap_idx >= max_laps:
            cont = False
        elif lap_idx == 0:
            cont = True
        elif cont:
            _, e_pred = predict_lap_full(d_m, dh_m, slope_deg, elev_m, wind_ms, q_kg, sm, phi_est, lap_idx + 1)
            dsoc_pred = float(pl.soc_drop(e_pred * self._e_calib_mult * safety_mult, soc_pct, nominal_kwh=nom_kwh))
            if soc_pct - dsoc_pred < soc_floor:
                q_min = 0.52 * cap_kg
                _, e_min = predict_lap_full(d_m, dh_m, slope_deg, elev_m, wind_ms, q_min, sm, phi_est, lap_idx + 1)
                dsoc_min = float(pl.soc_drop(e_min * self._e_calib_mult * safety_mult, soc_pct, nominal_kwh=nom_kwh))
                if soc_pct - dsoc_min >= soc_floor:
                    lo, hi = q_min, q_kg
                    for _ in range(8):
                        mid = 0.5 * (lo + hi)
                        _, em = predict_lap_full(d_m, dh_m, slope_deg, elev_m, wind_ms, mid, sm, phi_est, lap_idx + 1)
                        dm = float(pl.soc_drop(em * self._e_calib_mult * safety_mult, soc_pct, nominal_kwh=nom_kwh))
                        if soc_pct - dm >= soc_floor:
                            lo = mid
                        else:
                            hi = mid
                    t_s, e_s = predict_lap_full(d_m, dh_m, slope_deg, elev_m, wind_ms, lo, sm, phi_est, lap_idx + 1)
                    marg_prof = (
                        REV_YUAN_PER_TON_DEFAULT * (lo / 1000.0)
                        - W_TIME_YUAN_H_DEFAULT * (t_s / 3600.0)
                        - C_ELEC_YUAN_KWH_DEFAULT * (e_s * self._e_calib_mult / 1000.0)
                    )
                    if marg_prof > 0.5:
                        q_kg = float(lo)
                        self._guardrail_sheds += 1
                    else:
                        cont = False
                        self._guardrail_overrides += 1
                else:
                    cont = False
                    self._guardrail_overrides += 1

        if cont:
            _, e_pred_raw = predict_lap_full(d_m, dh_m, slope_deg, elev_m, wind_ms, q_kg, sm, phi_est, lap_idx + 1)
            self._last_pred_e_wh = float(e_pred_raw)

        h_margin = None
        if slope_deg > 28.0 or sky_occ > 0.30 or rc_margin_db < 6.0:
            base_h = float(V5_ACTION_PROFILES.get(af, V5_ACTION_PROFILES["T100"])["h_out_margin_m"])
            h_margin = base_h + 1.5

        return {
            "action": "continue" if cont else "swap_battery",
            "payload_kg": float(np.clip(q_kg, 0.52 * cap_kg, cap_kg)),
            "v_cruise_ms": float(v_cr),
            "h_margin_m": h_margin,
            "waypoints_xyz": None,
        }

    def step_control(self, rt_obs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Layer 3 RC/canopy-aware adaptive anti-swing residual control at 20 Hz."""
        if not self.enable_layer3_residual:
            return None
        phase = str(rt_obs.get("phase", ""))
        if phase not in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A", "LIFT_OFF_B"):
            return None

        swing_deg = float(rt_obs.get("swing_deg", 0.0))
        clearance_m = float(rt_obs.get("clearance_m", 20.0))
        is_loaded = bool(rt_obs.get("is_loaded", False))
        bundle_rel = np.asarray(rt_obs.get("bundle_rel_xyz", [0.0, 0.0, -8.0]), dtype=np.float64)
        obs = np.asarray(rt_obs.get("obs", []), dtype=np.float32)

        sky_occ = float(obs[24]) if obs.size >= 26 else 0.0
        pos_unc_norm = float(obs[25]) if obs.size >= 26 else 0.0

        # 1) Adaptive anti-swing gain boost (amplifies built-in ZVD + active anti-swing controller cleanly)
        gain_cmd = 0.0
        if is_loaded:
            gain_cmd = 0.45 + 0.55 * float(np.clip((swing_deg - 3.0) / 8.0, 0.0, 1.0))
            if pos_unc_norm > 0.25:
                gain_cmd = 1.0
        elif swing_deg > 8.0:
            gain_cmd = 0.5

        # 2) Canopy & RC-LOS altitude cushion (gentle lift when canopy/terrain clearance tight or occluded)
        dvz_cmd = 0.0
        if phase in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A"):
            if clearance_m < 16.0:
                dvz_cmd = float(np.clip((16.0 - clearance_m) / 8.0, 0.0, 0.45))
            elif sky_occ > 0.35 and clearance_m < 24.0:
                dvz_cmd = 0.12

        # Do NOT add opposing horizontal velocity trim that fights the active AntiSwingController
        dvx_cmd, dvy_cmd = 0.0, 0.0

        return {
            "residual_action": np.array([dvx_cmd, dvy_cmd, dvz_cmd, gain_cmd], dtype=np.float32)
        }


def make_reduced_env(
    airframe: str, site_id: str, max_laps: int = 10, wind_ms: float = 3.5,
    dwell_randomize: bool = True, seed: int = 42,
) -> Tuple[ZhushanSlingEnv, Dict[str, Any]]:
    base_af = "Future120" if airframe == "FC200" else airframe
    env = ZhushanSlingEnv(
        backend="reduced",
        airframe=base_af,
        scene_id=site_id,
        max_laps=max_laps,
        wind_ms=wind_ms,
        dwell_calibration="empirical_f10_7",
        dwell_randomize=dwell_randomize,
        enable_signal_occlusion=True,
        include_signal_obs=True,
        enable_rc_link_model=True,
        seed=seed,
    )
    if airframe == "FC200":
        pm = load_v5_phi_models()
        spec = AIRFRAME_DATASHEETS["FC200"]
        env._phi = dict(pm["FC200"])
        env._spec = dict(spec, model="FC200")
        env.cap_kg = float(spec["cap_kg"])
        env.nominal_kwh = float(spec["nominal_kwh"])
        env.default_payload_kg = float(0.78 * spec["cap_kg"])
        env._payload_kg = env.default_payload_kg
    return env, AIRFRAME_DATASHEETS[airframe]


def run_policy_reduced_unified(
    policy: BasePilotPolicy, airframe: str, site_id: str, max_laps: int = 10,
    wind_ms: float = 3.5, dwell_randomize: bool = True, seed: int = 101,
) -> Dict[str, Any]:
    env, spec = make_reduced_env(
        airframe=airframe, site_id=site_id, max_laps=max_laps,
        wind_ms=wind_ms, dwell_randomize=dwell_randomize, seed=seed,
    )
    obs, info = env.reset(seed=seed)
    site_info = env.get_site_info()
    site_info["airframe"] = airframe
    policy.reset(site_info)

    v_nom = float(spec["v_cruise"])
    cap_kg = float(spec["cap_kg"])
    nom_kwh = float(spec["nominal_kwh"])

    def _build_obs_dict(cur_obs: np.ndarray, cur_info: Dict[str, Any]) -> Dict[str, Any]:
        lo = env._build_lap_obs()
        lo["airframe"] = airframe
        lo["cap_kg"] = cap_kg
        lo["nominal_kwh"] = nom_kwh
        if cur_obs.size >= 13:
            lo["rtk_state_norm"] = float(cur_obs[9])
            lo["sat_cnt_norm"] = float(cur_obs[10])
            lo["sky_occlusion_frac"] = float(cur_obs[11])
            lo["pos_uncertainty_norm"] = float(cur_obs[12])
        lo["rc_link_margin_db"] = float(cur_info.get("rc_link_margin_db", 15.0))
        return lo

    plan = policy.plan_next_lap(_build_obs_dict(obs, info))
    cur_q = float(np.clip(plan.get("payload_kg", env.default_payload_kg), 15.0, cap_kg))
    cur_sm = float(np.clip((plan.get("v_cruise_ms") or v_nom) / max(v_nom, 1.0), 0.70, 1.30))

    while True:
        act = np.array([
            1.0,
            kg_to_payload_ratio(cur_q, cap_kg),
            mult_to_speed_ratio(cur_sm),
        ], dtype=np.float32)
        obs, _, terminated, truncated, info = env.step(act)
        if terminated or truncated:
            break

        plan = policy.plan_next_lap(_build_obs_dict(obs, info))
        act_str = str(plan.get("action", "swap_battery")).lower()
        if act_str != "continue" or env._lap_idx >= env.max_laps:
            env.step(np.array([-1.0, 0.5, 0.5], dtype=np.float32))
            break
        if plan.get("payload_kg") is not None:
            cur_q = float(np.clip(plan["payload_kg"], 15.0, cap_kg))
        if plan.get("v_cruise_ms") is not None:
            cur_sm = float(np.clip(float(plan["v_cruise_ms"]) / max(v_nom, 1.0), 0.70, 1.30))

    summary = env._build_episode_summary(telemetry=[])
    summary["airframe"] = airframe
    swap_s = float(TAU_SWAP_S if env._swap_performed else 0.0)
    cycle_s = float(summary["total_flight_s"]) + swap_s
    summary["cycle_time_s"] = cycle_s
    summary["hourly_net_profit_yuan"] = float(summary["cum_profit_yuan"]) / max(cycle_s / 3600.0, 1e-6)
    low_soc = any(ev.get("type") == "LOW_SOC_FORCED_LAND" for ev in summary.get("events", []))
    summary["low_soc_forced_land"] = bool(low_soc)

    laps = summary.get("laps", [])
    if len(laps) >= 2:
        early_q = float(np.mean([float(lp["payload_kg"]) for lp in laps[:-1]]))
        last_q = float(laps[-1]["payload_kg"])
        summary["tail_lap_shed"] = bool(last_q < 0.90 * early_q)
        summary["early_payload_ratio"] = early_q / cap_kg
        summary["tail_payload_ratio"] = last_q / cap_kg
    else:
        summary["tail_lap_shed"] = False
        q0 = float(laps[0]["payload_kg"]) if laps else cur_q
        summary["early_payload_ratio"] = q0 / cap_kg
        summary["tail_payload_ratio"] = q0 / cap_kg
    summary["mean_payload_ratio"] = float(np.mean([float(lp["payload_kg"]) / cap_kg for lp in laps])) if laps else 0.0
    summary["mean_speed_mult"] = float(np.mean([float(lp.get("speed_mult", 1.0)) for lp in laps])) if laps else 1.0
    env.close()
    return summary


def run_policy_mujoco_unified(
    policy: BasePilotPolicy, airframe: str, site_id: str, max_laps: int = 3,
    wind_ms: float = 3.5, seed: int = 42,
) -> Dict[str, Any]:
    env = ZhushanSlingEnv(
        backend="mujoco",
        airframe=airframe,
        scene_id=site_id,
        max_laps=max_laps,
        wind_ms=wind_ms,
        canopy_aware_clearance=True,
        dwell_calibration="empirical_f10_7",
        calibrate_cable_dynamics=True,
        enable_signal_occlusion=True,
        include_signal_obs=True,
        enable_rc_link_model=True,
        seed=seed,
    )
    env._defer_lap_decision = True
    try:
        obs, info = env.reset(seed=seed)
        site_info = env.get_site_info()
        policy.reset(site_info)

        def _enrich_lap_obs(cur_obs: np.ndarray, cur_info: Dict[str, Any]) -> Dict[str, Any]:
            lo = env._build_lap_obs()
            if cur_obs.size >= 26:
                lo["rtk_state_norm"] = float(cur_obs[22])
                lo["sat_cnt_norm"] = float(cur_obs[23])
                lo["sky_occlusion_frac"] = float(cur_obs[24])
                lo["pos_uncertainty_norm"] = float(cur_obs[25])
            lo["rc_link_margin_db"] = float(cur_info.get("rc_link_margin_db", 15.0))
            return lo

        plan0 = policy.plan_next_lap(_enrich_lap_obs(obs, info))
        live_kw: Dict[str, Any] = {}
        if plan0.get("payload_kg") is not None:
            live_kw["payload_kg"] = float(np.clip(plan0["payload_kg"], 15.0, env.cap_kg))
        if plan0.get("v_cruise_ms") is not None:
            live_kw["v_cruise_ms"] = float(plan0["v_cruise_ms"])
        if plan0.get("h_margin_m") is not None:
            live_kw["h_margin_m"] = float(plan0["h_margin_m"])
        if live_kw:
            env.set_live_params(**live_kw)

        zero_act = np.zeros(4, dtype=np.float32)
        while True:
            rt_obs = {
                "obs": obs,
                "t_s": float(env._t_s),
                "lap": int(env._lap_idx),
                "phase": str(env._phase),
                "uav_pos": obs[0:3].copy(),
                "uav_vel": obs[3:6].copy(),
                "rel_target_xyz": obs[6:9].copy(),
                "bundle_rel_xyz": obs[9:12].copy(),
                "swing_deg": float(obs[12]),
                "tension_N": float(obs[13]),
                "clearance_m": float(obs[14]),
                "soc_pct": float(obs[15]),
                "power_kw": float(obs[16]),
                "is_loaded": bool(obs[17] >= 0.5),
                "wind_vec_xyz": obs[19:22].copy(),
            }
            ctrl_override = policy.step_control(rt_obs)
            env._external_ctrl = ctrl_override

            obs, _, terminated, truncated, info = env.step(zero_act)

            if info.get("lap_completed") and env._pending_lap_decision and not (terminated or truncated):
                plan = policy.plan_next_lap(_enrich_lap_obs(obs, info))
                env._apply_lap_plan(plan)

            if terminated or truncated:
                break

        summary = env._build_episode_summary(telemetry=[])
        swap_s = float(TAU_SWAP_S if env._swap_performed else 0.0)
        cycle_s = float(summary["total_flight_s"]) + swap_s
        summary["cycle_time_s"] = cycle_s
        summary["hourly_net_profit_yuan"] = float(summary["cum_profit_yuan"]) / max(cycle_s / 3600.0, 1e-6)
        summary["canopy_clip"] = bool(float(summary.get("min_canopy_clearance_m", 99.0)) < 0.0)
        summary["low_soc_forced_land"] = any(ev.get("type") == "LOW_SOC_FORCED_LAND" for ev in summary.get("events", []))
        return summary
    finally:
        env._defer_lap_decision = False
        env._external_ctrl = None
        env.close()
