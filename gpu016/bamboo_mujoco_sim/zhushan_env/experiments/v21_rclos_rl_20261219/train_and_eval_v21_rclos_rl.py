"""Train & Evaluate v2.1+RC-LOS Hierarchical RL Policy (16 Train Sites -> 20-Site 500 Hz MuJoCo).

Stage 1: Train Layer-2 High-Level PPO in backend="reduced" with:
  - dwell_calibration="empirical_f10_7", dwell_randomize=True
  - enable_signal_occlusion=True, include_signal_obs=True (13D obs)
  - DomainRandomizationWrapper across 16 training sites (4 unseen sites held out: 2, 7, 12, 17!)
Stage 2: Combine learned Layer-2 PPO + RC-LOS & Canopy-Aware Layer-3 Residual Controller.
Stage 3: Run 16-core parallel 500 Hz MuJoCo evaluation across ALL 20 Zhushan sites comparing:
  (A) V5 Baseline (Legacy Bare-Earth + Direct RC)
  (B) V5 Baseline (v2.1 Canopy-Aware + Dwell-Calib + Cable-Calib + Direct RC)
  (C) v2.1+RC-LOS Trained RL Policy (Direct RC, Canopy-Aware + Dwell-Calib + Cable-Calib)
  (D) v2.1+RC-LOS Trained RL Policy + Ridge Relay Unlock (relay_node)
"""
from __future__ import annotations

import json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, "/data/bamboo_mujoco_sim")
import zhushan_env as ze
from zhushan_env.spaces import payload_ratio_to_kg, speed_ratio_to_mult

OUT_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/v21_rclos_rl_20261219")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VAL_INDICES = [2, 7, 12, 17]   # 4 unseen sites across all 4 slope bins (incl. A0009_S0026 & A0034_S0081!)
TRAIN_INDICES = [i for i in range(20) if i not in VAL_INDICES]


# -------------------------------------------------------------------------
# Compact Pure-NumPy PPO Actor-Critic (13D obs -> 3D continuous action)
# -------------------------------------------------------------------------
def _tanh(x): return np.tanh(x)
def _dtanh(y): return 1.0 - y * y

class NumpyPPO13D:
    def __init__(self, obs_dim: int = 13, act_dim: int = 3, hidden: int = 64, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.obs_dim, self.act_dim, self.hidden = obs_dim, act_dim, hidden
        # Actor
        self.aW1 = (rng.standard_normal((obs_dim, hidden)) * math.sqrt(2.0 / obs_dim)).astype(np.float64)
        self.ab1 = np.zeros(hidden)
        self.aW2 = (rng.standard_normal((hidden, hidden)) * math.sqrt(2.0 / hidden)).astype(np.float64)
        self.ab2 = np.zeros(hidden)
        self.aW3 = (rng.standard_normal((hidden, act_dim)) * 0.05).astype(np.float64)
        self.ab3 = np.array([0.8, 0.5, 0.0])  # start optimistic: continue, ~0.62 payload, ~1.0x speed
        self.log_std = np.array([-0.6, -0.8, -0.8])
        # Critic
        self.cW1 = (rng.standard_normal((obs_dim, hidden)) * math.sqrt(2.0 / obs_dim)).astype(np.float64)
        self.cb1 = np.zeros(hidden)
        self.cW2 = (rng.standard_normal((hidden, hidden)) * math.sqrt(2.0 / hidden)).astype(np.float64)
        self.cb2 = np.zeros(hidden)
        self.cW3 = (rng.standard_normal((hidden, 1)) * 0.05).astype(np.float64)
        self.cb3 = np.zeros(1)

        # Adam state
        self._m = {}; self._v = {}; self._t = 0

    def _actor_fwd(self, X):
        h1 = _tanh(X @ self.aW1 + self.ab1)
        h2 = _tanh(h1 @ self.aW2 + self.ab2)
        mu = h2 @ self.aW3 + self.ab3
        return mu, h1, h2

    def _critic_fwd(self, X):
        h1 = _tanh(X @ self.cW1 + self.cb1)
        h2 = _tanh(h1 @ self.cW2 + self.cb2)
        v = (h2 @ self.cW3 + self.cb3).squeeze(-1)
        return v, h1, h2

    def act(self, obs: np.ndarray, rng: np.random.Generator, deterministic: bool = False):
        X = np.asarray(obs, dtype=np.float64).reshape(1, -1)
        mu, _, _ = self._actor_fwd(X)
        mu = mu[0]
        std = np.exp(np.clip(self.log_std, -2.5, 0.3))
        if deterministic:
            raw = mu
        else:
            raw = mu + rng.standard_normal(self.act_dim) * std
        # Map raw -> valid action space: [continue_logit in [-1,1], payload_ratio in [0,1], speed_ratio in [0,1]]
        a0 = float(np.tanh(raw[0]))
        a1 = float(1.0 / (1.0 + math.exp(-np.clip(raw[1], -10.0, 10.0))))
        a2 = float(1.0 / (1.0 + math.exp(-np.clip(raw[2], -10.0, 10.0))))
        logp = float(-0.5 * np.sum(((raw - mu) / std) ** 2 + 2.0 * np.log(std) + math.log(2 * math.pi)))
        val = float(self._critic_fwd(X)[0][0])
        return np.array([a0, a1, a2], dtype=np.float32), raw, logp, val

    def _adam_step(self, name, param, grad, lr):
        if name not in self._m:
            self._m[name] = np.zeros_like(param)
            self._v[name] = np.zeros_like(param)
        self._m[name] = 0.9 * self._m[name] + 0.1 * grad
        self._v[name] = 0.999 * self._v[name] + 0.001 * (grad * grad)
        mh = self._m[name] / (1.0 - 0.9 ** self._t)
        vh = self._v[name] / (1.0 - 0.999 ** self._t)
        param -= lr * mh / (np.sqrt(vh) + 1e-8)

    def update(self, X, raw_A, old_logp, adv, ret, lr_a=1.5e-3, lr_c=3e-3, epochs=6, clip_eps=0.2):
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(X)
        for _ in range(epochs):
            self._t += 1
            # Actor PPO-clip analytic gradient
            mu, ah1, ah2 = self._actor_fwd(X)
            std = np.exp(np.clip(self.log_std, -2.5, 0.3))
            inv_var = 1.0 / (std * std)
            logp = -0.5 * np.sum(((raw_A - mu) ** 2) * inv_var + 2.0 * np.log(std) + math.log(2 * math.pi), axis=1)
            ratio = np.exp(np.clip(logp - old_logp, -8.0, 8.0))
            clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
            # Active mask where unclipped objective is min
            unclipped_active = ((adv >= 0) & (ratio <= 1.0 + clip_eps)) | ((adv < 0) & (ratio >= 1.0 - clip_eps))
            w = np.where(unclipped_active, -ratio * adv, 0.0) / n  # dL/dlogp
            d_mu = w[:, None] * (raw_A - mu) * inv_var
            d_ls = np.sum(w[:, None] * (((raw_A - mu) ** 2) * inv_var - 1.0), axis=0) - 0.005  # tiny entropy reg

            gaW3 = ah2.T @ d_mu; gab3 = d_mu.sum(axis=0)
            dh2 = (d_mu @ self.aW3.T) * _dtanh(ah2)
            gaW2 = ah1.T @ dh2; gab2 = dh2.sum(axis=0)
            dh1 = (dh2 @ self.aW2.T) * _dtanh(ah1)
            gaW1 = X.T @ dh1; gab1 = dh1.sum(axis=0)

            # Global grad clip
            grads_a = [gaW1, gab1, gaW2, gab2, gaW3, gab3, d_ls]
            gn = math.sqrt(sum(float(np.sum(g * g)) for g in grads_a))
            if gn > 1.0:
                grads_a = [g / gn for g in grads_a]
            for nm, p, g in zip(["aW1", "ab1", "aW2", "ab2", "aW3", "ab3", "ls"],
                                [self.aW1, self.ab1, self.aW2, self.ab2, self.aW3, self.ab3, self.log_std], grads_a):
                self._adam_step(nm, p, g, lr_a)
            self.log_std = np.clip(self.log_std, -2.2, 0.1)

            # Critic MSE analytic gradient
            v, ch1, ch2 = self._critic_fwd(X)
            dv = (2.0 * (v - ret) / n)[:, None]
            gcW3 = ch2.T @ dv; gcb3 = dv.sum(axis=0)
            cdh2 = (dv @ self.cW3.T) * _dtanh(ch2)
            gcW2 = ch1.T @ cdh2; gcb2 = cdh2.sum(axis=0)
            cdh1 = (cdh2 @ self.cW2.T) * _dtanh(ch1)
            gcW1 = X.T @ cdh1; gcb1 = cdh1.sum(axis=0)
            grads_c = [gcW1, gcb1, gcW2, gcb2, gcW3, gcb3]
            gnc = math.sqrt(sum(float(np.sum(g * g)) for g in grads_c))
            if gnc > 1.0:
                grads_c = [g / gnc for g in grads_c]
            for nm, p, g in zip(["cW1", "cb1", "cW2", "cb2", "cW3", "cb3"],
                                [self.cW1, self.cb1, self.cW2, self.cb2, self.cW3, self.cb3], grads_c):
                self._adam_step(nm, p, g, lr_c)

    def save(self, path: Path):
        np.savez(path, aW1=self.aW1, ab1=self.ab1, aW2=self.aW2, ab2=self.ab2, aW3=self.aW3, ab3=self.ab3, log_std=self.log_std)

    @classmethod
    def load(cls, path: Path) -> "NumpyPPO13D":
        d = np.load(path)
        obj = cls(obs_dim=d["aW1"].shape[0], act_dim=d["aW3"].shape[1], hidden=d["aW1"].shape[1])
        obj.aW1, obj.ab1, obj.aW2, obj.ab2, obj.aW3, obj.ab3, obj.log_std = (
            d["aW1"], d["ab1"], d["aW2"], d["ab2"], d["aW3"], d["ab3"], d["log_std"]
        )
        return obj


def train_layer2_ppo_v21(n_episodes: int = 1600, seed: int = 42) -> Tuple[NumpyPPO13D, Dict[str, Any]]:
    t0 = time.time()
    base = ze.ZhushanSlingEnv(
        backend="reduced", airframe="T100S", scene_id="A0058_S0019", max_laps=12,
        dwell_calibration="empirical_f10_7", dwell_randomize=True,
        enable_signal_occlusion=True, include_signal_obs=True, seed=seed,
    )
    env = ze.DomainRandomizationWrapper(
        base,
        site_indices=TRAIN_INDICES,
        start_soc_range=(75.0, 98.0),
        wind_ms_range=(0.5, 5.5),
        airframes=("T100S",),
        randomize_site=True,
        randomize_airframe=False,
        signal_occlusion_scale_range=(0.5, 2.5),
        dwell_randomize=True,
    )
    ppo = NumpyPPO13D(obs_dim=13, act_dim=3, hidden=64, seed=seed)
    rng = np.random.default_rng(seed)

    # Evaluate helper on 4 held-out sites
    def eval_heldout(model: NumpyPPO13D):
        manifest = ze.load_site_manifest()
        profs, pphs, passes = [], [], []
        for idx in VAL_INDICES:
            sid = manifest[idx]["site_id"]
            ev = ze.ZhushanSlingEnv(
                backend="reduced", airframe="T100S", scene_id=sid, max_laps=12, wind_ms=3.0,
                dwell_calibration="empirical_f10_7", enable_signal_occlusion=True, include_signal_obs=True,
            )
            o, _ = ev.reset(seed=100 + idx)
            tot_r = 0.0; done = False; last_i = {}
            while not done:
                a, _, _, _ = model.act(o, rng, deterministic=True)
                o, r, tm, tr, last_i = ev.step(a)
                tot_r += r; done = tm or tr
            profs.append(tot_r)
            passes.append(1.0 if last_i.get("safety_passed", False) else 0.0)
            tot_t = sum(l["lap_time_s"] for l in ev._laps_summary) + (90.0 if ev._swap_performed else 0.0)
            pphs.append(tot_r / max(tot_t / 3600.0, 1e-3))
            ev.close()
        return float(np.mean(profs)), float(np.mean(pphs)), float(np.mean(passes))

    init_prof, init_pph, init_pass = eval_heldout(ppo)
    best_score = -1e9
    best_path = OUT_DIR / "v21_rclos_ppo_13d_best.npz"
    ppo.save(best_path)

    batch_X, batch_A, batch_LP, batch_ADV, batch_RET = [], [], [], [], []
    batch_eps = 0
    for ep in range(1, n_episodes + 1):
        obs, _ = env.reset(seed=seed + ep * 17)
        ep_o, ep_a, ep_lp, ep_r, ep_v = [], [], [], [], []
        done = False
        while not done:
            act, raw, lp, v = ppo.act(obs, rng, deterministic=False)
            nobs, rew, tm, tr, info = env.step(act)
            ep_o.append(obs); ep_a.append(raw); ep_lp.append(lp); ep_r.append(rew / 50.0); ep_v.append(v)
            obs = nobs; done = tm or tr
        # GAE (gamma=0.99, lam=0.95)
        T = len(ep_r)
        adv = np.zeros(T); ret = np.zeros(T); gae = 0.0; nv = 0.0
        for t in reversed(range(T)):
            delta = ep_r[t] + 0.99 * nv - ep_v[t]
            gae = delta + 0.99 * 0.95 * gae
            adv[t] = gae; ret[t] = gae + ep_v[t]; nv = ep_v[t]
        batch_X.extend(ep_o); batch_A.extend(ep_a); batch_LP.extend(ep_lp)
        batch_ADV.extend(adv); batch_RET.extend(ret)
        batch_eps += 1
        if batch_eps >= 32:
            ppo.update(np.array(batch_X), np.array(batch_A), np.array(batch_LP), np.array(batch_ADV), np.array(batch_RET))
            batch_X, batch_A, batch_LP, batch_ADV, batch_RET = [], [], [], [], []
            batch_eps = 0
        if ep % 160 == 0:
            mp, mpph, mpass = eval_heldout(ppo)
            sc = mpph if mpass >= 0.99 else mpph - 500.0 * (1.0 - mpass)
            if sc > best_score:
                best_score = sc
                ppo.save(best_path)
    env.close()
    best_ppo = NumpyPPO13D.load(best_path)
    fin_prof, fin_pph, fin_pass = eval_heldout(best_ppo)
    train_log = {
        "n_episodes": n_episodes,
        "train_elapsed_s": round(time.time() - t0, 2),
        "heldout_before": {"profit_yuan": round(init_prof, 2), "profit_per_h": round(init_pph, 2), "safety_pass": round(init_pass, 3)},
        "heldout_after": {"profit_yuan": round(fin_prof, 2), "profit_per_h": round(fin_pph, 2), "safety_pass": round(fin_pass, 3)},
        "checkpoint": str(best_path),
    }
    print(f"[Layer-2 PPO v2.1] {round(time.time()-t0,1)}s | Held-out 4 sites: Before {init_pph:.1f} RMB/h (pass {100*init_pass:.0f}%) -> After {fin_pph:.1f} RMB/h (pass {100*fin_pass:.0f}%)")
    return best_ppo, train_log


# -------------------------------------------------------------------------
# Integrated v2.1 + RC-LOS Hierarchical Policy (Layer 2 PPO + Layer 3 RC-Aware)
# -------------------------------------------------------------------------
class V21RCLOSHierarchicalPolicy(ze.BasePilotPolicy):
    name = "V21_RCLOS_RL"

    def __init__(self, ppo_path: str, rc_aware_layer3: bool = True):
        self.ppo = NumpyPPO13D.load(Path(ppo_path))
        self.rc_aware_layer3 = bool(rc_aware_layer3)
        self._rng = np.random.default_rng(0)

    def plan_next_lap(self, lap_obs: Dict[str, Any]) -> Dict[str, Any]:
        obs9 = ze.pack_reduced_obs(
            soc_pct=float(lap_obs["soc_pct"]),
            lap_idx=int(lap_obs["lap_idx"]),
            d_m=float(lap_obs["d_m"]),
            dh_m=float(lap_obs["dh_m"]),
            slope_far_deg=float(lap_obs["slope_far_deg"]),
            wind_ms=float(lap_obs["wind_ms"]),
            payload_cap_kg=float(lap_obs["cap_kg"]),
            nominal_kwh=float(lap_obs["nominal_kwh"]),
            elev_base_m=float(lap_obs["elev_base_m"]),
        )
        sig4 = ze.pack_signal_obs(
            rtk_state=float(lap_obs.get("rtk_state", 2)),
            sat_cnt=float(lap_obs.get("sat_cnt", 20)),
            sky_occlusion_frac=float(lap_obs.get("sky_occlusion_frac", 0.2)),
            pos_uncertainty_m=float(lap_obs.get("pos_uncertainty_m", 0.05)),
        )
        obs13 = np.concatenate([obs9, sig4]).astype(np.float32)
        act, _, _, _ = self.ppo.act(obs13, self._rng, deterministic=True)
        cap = float(lap_obs["cap_kg"])
        soc = float(lap_obs["soc_pct"])
        # Hard Sim2Real safety guardrail: never launch below 21% SOC
        if act[0] < 0.0 or soc < 21.0:
            return {"action": "swap_battery", "payload_kg": payload_ratio_to_kg(float(act[1]), cap)}
        q_kg = float(np.clip(payload_ratio_to_kg(float(act[1]), cap), 0.35 * cap, 0.92 * cap))
        spd_mult = float(np.clip(speed_ratio_to_mult(float(act[2])), 0.85, 1.15))
        return {
            "action": "continue",
            "payload_kg": q_kg,
            "v_cruise_ms": 13.7 * spd_mult,
        }

    def step_control(self, rt_obs: Dict[str, Any]):
        if not self.rc_aware_layer3:
            return None
        phase = str(rt_obs.get("phase", ""))
        if phase not in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A", "LIFT_OFF_B"):
            return None
        margin_db = float(rt_obs.get("rc_link_margin_db", 30.0))
        rc_lost = bool(rt_obs.get("rc_link_lost", False))
        rtk_st = int(rt_obs.get("rtk_state", 2))
        swing = float(rt_obs.get("swing_deg", 0.0))
        canopy_clr = float(rt_obs.get("canopy_clearance_m", 10.0))

        dvz = 0.0
        gain_scale = 0.0
        # 1. When RC link margin is tight (< 10 dB) or foliage-blocked, gently climb (+dvz) to recover LOS & canopy margin!
        if (margin_db < 10.0 or rc_lost) and phase in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A"):
            dvz = 0.55 if canopy_clr < 12.0 else 0.30
            gain_scale = 0.70  # boost anti-swing damping against RC latency
        elif rtk_st < 2 and phase in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A"):
            dvz = 0.35 if canopy_clr < 10.0 else 0.15
            gain_scale = 0.50
        # 2. Additional active swing suppression when loaded swing > 13 deg
        if swing > 13.0:
            gain_scale = max(gain_scale, min(1.0, (swing - 11.0) / 8.0))
        if dvz == 0.0 and gain_scale == 0.0:
            return None
        return np.array([0.0, 0.0, dvz, gain_scale], dtype=np.float32)


def _eval_one_site(args):
    sid, cfg_name, ppo_path = args
    if cfg_name == "A_V5_Legacy_BareEarth":
        env = ze.ZhushanSlingEnv(
            backend="mujoco", airframe="T100S", scene_id=sid, max_laps=3, wind_ms=3.0, gust_amp_ms=1.0,
            canopy_aware_clearance=False, dwell_calibration="v5_default", calibrate_cable_dynamics=False,
            enable_signal_occlusion=True, enable_rc_link_model=True, rc_comm_mode="direct_rc",
        )
        pol = ze.V5BaselinePolicy()
    elif cfg_name == "B_V5_v21_DirectRC":
        env = ze.ZhushanSlingEnv(
            backend="mujoco", airframe="T100S", scene_id=sid, max_laps=3, wind_ms=3.0, gust_amp_ms=1.0,
            canopy_aware_clearance=True, dwell_calibration="empirical_f10_7", calibrate_cable_dynamics=True,
            enable_signal_occlusion=True, enable_rc_link_model=True, rc_comm_mode="direct_rc",
        )
        pol = ze.V5BaselinePolicy()
    elif cfg_name == "C_RL_v21_DirectRC":
        env = ze.ZhushanSlingEnv(
            backend="mujoco", airframe="T100S", scene_id=sid, max_laps=3, wind_ms=3.0, gust_amp_ms=1.0,
            canopy_aware_clearance=True, dwell_calibration="empirical_f10_7", calibrate_cable_dynamics=True,
            enable_signal_occlusion=True, include_signal_obs=True, enable_rc_link_model=True, rc_comm_mode="direct_rc",
        )
        pol = V21RCLOSHierarchicalPolicy(ppo_path, rc_aware_layer3=True)
    else:  # D_RL_v21_RelayUnlock
        env = ze.ZhushanSlingEnv(
            backend="mujoco", airframe="T100S", scene_id=sid, max_laps=3, wind_ms=3.0, gust_amp_ms=1.0,
            canopy_aware_clearance=True, dwell_calibration="empirical_f10_7", calibrate_cable_dynamics=True,
            enable_signal_occlusion=True, include_signal_obs=True, enable_rc_link_model=True, rc_comm_mode="relay_node",
        )
        pol = V21RCLOSHierarchicalPolicy(ppo_path, rc_aware_layer3=True)

    res = env.run_episode(pol, seed=42)
    env.close()
    rc = res.get("rc_summary", {})
    t_hr = max(float(res["total_flight_s"]) / 3600.0, 1e-4)
    return {
        "site_id": sid, "cfg": cfg_name,
        "laps": int(res["n_laps_completed"]),
        "flight_s": float(res["total_flight_s"]),
        "profit_yuan": float(res["cum_profit_yuan"]),
        "profit_yuan_h": float(res["cum_profit_yuan"]) / t_hr,
        "ton_per_h": float(res["ton_per_hour"]),
        "min_canopy_clr_m": float(res["min_canopy_clearance_m"]),
        "canopy_clip": bool(float(res["min_canopy_clearance_m"]) < 0.0),
        "loaded_max_swing_deg": float(res["loaded_max_swing_deg"]),
        "outage_max_swing_deg": float(res.get("outage_max_swing_deg", 0.0)),
        "rc_min_margin_db": float(rc.get("rc_min_margin_db", 30.0)),
        "rc_lost_frac": float(rc.get("rc_lost_frac", 0.0)),
        "rc_failsafe": bool(rc.get("rc_failsafe_triggered", False)),
        "end_soc_pct": float(res["end_soc_pct"]),
        "safety_passed": bool(res["safety_passed"]),
    }


def main():
    _, train_log = train_layer2_ppo_v21(n_episodes=1600, seed=42)
    ppo_path = train_log["checkpoint"]
    manifest = ze.load_site_manifest()
    site_ids = [s["site_id"] for s in manifest]
    cfgs = ["A_V5_Legacy_BareEarth", "B_V5_v21_DirectRC", "C_RL_v21_DirectRC", "D_RL_v21_RelayUnlock"]

    t1 = time.time()
    jobs = [(sid, cfg, ppo_path) for cfg in cfgs for sid in site_ids]
    with ProcessPoolExecutor(max_workers=16) as ex:
        all_rows = list(ex.map(_eval_one_site, jobs))
    print(f"\n=== 20-Site 500 Hz MuJoCo Multi-Config Benchmark ({time.time()-t1:.1f}s, 3-lap sorties, wind=3 m/s) ===")
    summary = {}
    for cfg in cfgs:
        rs = [r for r in all_rows if r["cfg"] == cfg]
        s = {
            "safety_pass_pct": round(100 * np.mean([r["safety_passed"] for r in rs]), 1),
            "canopy_clip_sites": int(sum(r["canopy_clip"] for r in rs)),
            "mean_min_canopy_clr_m": round(float(np.mean([r["min_canopy_clr_m"] for r in rs])), 2),
            "mean_loaded_swing_deg": round(float(np.mean([r["loaded_max_swing_deg"] for r in rs])), 2),
            "mean_outage_swing_deg": round(float(np.mean([r["outage_max_swing_deg"] for r in rs if r["outage_max_swing_deg"] > 0] or [0.0])), 2),
            "rc_failsafe_sites": int(sum(r["rc_failsafe"] for r in rs)),
            "mean_rc_lost_pct": round(100 * float(np.mean([r["rc_lost_frac"] for r in rs])), 1),
            "mean_rc_min_margin_db": round(float(np.mean([r["rc_min_margin_db"] for r in rs])), 1),
            "mean_profit_yuan_h": round(float(np.mean([r["profit_yuan_h"] for r in rs])), 1),
            "mean_ton_per_h": round(float(np.mean([r["ton_per_h"] for r in rs])), 2),
            "mean_laps": round(float(np.mean([r["laps"] for r in rs])), 2),
        }
        summary[cfg] = s
        print(f"  {cfg:24s} | Pass={s['safety_pass_pct']:5.1f}% | Clip={s['canopy_clip_sites']:2d}/20 | CanClr={s['mean_min_canopy_clr_m']:+5.2f}m | Swing={s['mean_loaded_swing_deg']:5.2f}° | RC_FS={s['rc_failsafe_sites']:2d}/20 (lost {s['mean_rc_lost_pct']:4.1f}%, min {s['mean_rc_min_margin_db']:+5.1f}dB) | Profit={s['mean_profit_yuan_h']:6.1f} RMB/h | t/h={s['mean_ton_per_h']:.2f}")

    out = {"train_log": train_log, "summary": summary, "per_site": all_rows}
    (OUT_DIR / "v21_rclos_20sites_500hz_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved:", OUT_DIR / "v21_rclos_20sites_500hz_results.json")

if __name__ == "__main__":
    main()
