"""Constrained Economic RL Strategy Discovery Experiment on 20 Real Zhushan Sites.

Compares:
  1. RealPilot_Replay     : Actual site empirical payload, nominal 1.0x speed, empirical laps
  2. HumanGreedy_FullLoad : Smart human rule (always 93.4kg full load, 1.0x speed, stop before <15% SoC)
  3. PPO_Continuous_RL    : Trained PPO policy over continuous (continue, payload, speed) from Lap 1
  4. RL_Field3Gear        : Field-executable 3x3 preset RL (loads [60, 75, 93.4]kg x speeds [0.75, 1.0, 1.25]x)
  5. ExactDP_Oracle       : Fine-grid DP upper bound on hourly net profit (RMB/h)

All optimizing agents enforce strict safety reserve: end_soc >= 15.0% (safer than 10% floor).
Top discovery sites are replayed head-to-head in real 500 Hz MuJoCo 3D physics.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, "/data/bamboo_mujoco_sim")
from zhushan_env import env_gym, site_library
from zhushan_env.spaces import payload_ratio_to_kg, speed_ratio_to_mult
from v5_irl import physics_layer as pl

OUT_DIR = pathlib.Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/rl_discovery_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAFETY_SOC_FLOOR = 15.0
START_SOC = 98.0
MAX_LAPS = 10
AIRFRAME = "T100S"

FIELD_LOADS = [60.0, 75.0, 93.4]
FIELD_SPEEDS = [0.75, 1.00, 1.25]


def get_econ_params() -> Dict[str, Any]:
    env = env_gym.ZhushanSlingEnv(backend="reduced", airframe=AIRFRAME, max_laps=MAX_LAPS)
    p = {
        "cap_kg": float(env.cap_kg),
        "nominal_kwh": float(env.nominal_kwh),
        "rev_yuan_per_ton": float(env.rev_yuan_per_ton),
        "w_time_yuan_h": float(env.w_time_yuan_h),
        "c_elec_yuan_kwh": float(env.c_elec_yuan_kwh),
        "c_swap_yuan": float(env.c_swap_yuan),
        "tau_swap_s": float(env.tau_swap_s),
        "v_nom": float(env._phi.get("v_cruise", env._spec["v_cruise"])),
        "phi": dict(env._phi),
    }
    env.close()
    return p


def sim_single_lap(site: Dict[str, Any], econ: Dict[str, Any], soc_before: float, q_kg: float, speed_mult: float) -> Dict[str, float]:
    route_extra = None
    if abs(speed_mult - 1.0) > 1e-6:
        route_extra = {
            "tau_mult": float(0.55 + 0.45 / speed_mult),
            "e_mult": float(0.85 + 0.15 * (speed_mult ** 2)),
        }
    tau_s, e_wh = pl.predict_lap_physics(
        float(site["d_m"]),
        float(site["dh_m"]),
        float(site["slope_far_deg"]),
        float(site["elev_base_m"]),
        0.0,
        float(q_kg),
        econ["phi"],
        route_extra=route_extra,
    )
    dsoc = float(pl.soc_drop(float(e_wh), float(soc_before), nominal_kwh=econ["nominal_kwh"]))
    soc_after = max(0.0, float(soc_before) - dsoc)
    rev = econ["rev_yuan_per_ton"] * (q_kg / 1000.0)
    cost_time = econ["w_time_yuan_h"] * (float(tau_s) / 3600.0)
    cost_elec = econ["c_elec_yuan_kwh"] * (float(e_wh) / 1000.0)
    return {
        "tau_s": float(tau_s),
        "e_wh": float(e_wh),
        "dsoc": dsoc,
        "soc_after": soc_after,
        "rev": float(rev),
        "cost_time": float(cost_time),
        "cost_elec": float(cost_elec),
        "lap_profit": float(rev - cost_time - cost_elec),
    }


def eval_schedule(site: Dict[str, Any], econ: Dict[str, Any], schedule: List[Tuple[float, float]]) -> Dict[str, Any]:
    soc = START_SOC
    t_flight = 0.0
    total_kg = 0.0
    total_e = 0.0
    total_rev = 0.0
    total_time_cost = 0.0
    total_elec_cost = 0.0
    laps_detail = []
    for idx, (q_kg, sm) in enumerate(schedule, 1):
        res = sim_single_lap(site, econ, soc, q_kg, sm)
        soc = res["soc_after"]
        t_flight += res["tau_s"]
        total_kg += q_kg
        total_e += res["e_wh"]
        total_rev += res["rev"]
        total_time_cost += res["cost_time"]
        total_elec_cost += res["cost_elec"]
        laps_detail.append({
            "lap": idx,
            "q_kg": round(q_kg, 2),
            "speed_mult": round(sm, 3),
            "tau_s": round(res["tau_s"], 1),
            "dsoc": round(res["dsoc"], 2),
            "soc_after": round(soc, 2),
            "lap_profit": round(res["lap_profit"], 2),
        })
    swap_time_cost = econ["w_time_yuan_h"] * (econ["tau_swap_s"] / 3600.0)
    swap_total_cost = econ["c_swap_yuan"] + swap_time_cost
    total_cost = total_time_cost + total_elec_cost + swap_total_cost
    net_profit = total_rev - total_cost
    total_time_s = t_flight + econ["tau_swap_s"]
    profit_per_hour = net_profit / (total_time_s / 3600.0) if total_time_s > 0 else 0.0
    tons = total_kg / 1000.0
    yuan_per_ton = total_cost / tons if tons > 1e-6 else 999.0
    ton_per_hour = tons / (total_time_s / 3600.0) if total_time_s > 0 else 0.0
    return {
        "n_laps": len(schedule),
        "total_kg": round(total_kg, 1),
        "flight_s": round(t_flight, 1),
        "total_time_s": round(total_time_s, 1),
        "end_soc_pct": round(soc, 2),
        "net_profit_yuan": round(net_profit, 2),
        "profit_per_hour": round(profit_per_hour, 2),
        "yuan_per_ton": round(yuan_per_ton, 2),
        "ton_per_hour": round(ton_per_hour, 3),
        "safe_15pct": bool(soc >= SAFETY_SOC_FLOOR - 1e-6),
        "laps": laps_detail,
    }


def solve_dp_site(
    site: Dict[str, Any],
    econ: Dict[str, Any],
    load_grid: List[float],
    speed_grid: List[float],
    objective: str = "profit_per_hour",
    soc_floor: float = SAFETY_SOC_FLOOR,
) -> Tuple[List[Tuple[float, float]], Dict[str, Any]]:
    """Exact DP with Dinkelbach fractional iteration for hourly profit or sortie profit."""
    n_bins = 201  # 0.0, 0.5, ..., 100.0
    def to_bin(s: float) -> int:
        return int(round(max(0.0, min(100.0, s)) * 2.0))

    actions = [(q, sm) for q in load_grid for sm in speed_grid]
    swap_cost = econ["c_swap_yuan"] + econ["w_time_yuan_h"] * (econ["tau_swap_s"] / 3600.0)
    swap_h = econ["tau_swap_s"] / 3600.0

    trans: Dict[int, List[Tuple[int, float, float, float, float]]] = {}
    start_b = to_bin(START_SOC)
    min_b = int(math.ceil(soc_floor * 2.0))
    for b in range(min_b, start_b + 1):
        s_val = b * 0.5
        lst = []
        for q, sm in actions:
            r = sim_single_lap(site, econ, s_val, q, sm)
            if r["soc_after"] >= soc_floor:
                nb = to_bin(r["soc_after"])
                if nb >= b:
                    nb = b - 1
                if nb >= min_b:
                    lst.append((nb, r["lap_profit"], r["tau_s"] / 3600.0, q, sm))
        trans[b] = lst

    def solve_parametric(lam: float) -> List[Tuple[float, float]]:
        V = np.full((MAX_LAPS + 1, n_bins), -1e9, dtype=np.float64)
        pol: Dict[Tuple[int, int], Tuple[int, float, float]] = {}
        term_val = -swap_cost - lam * swap_h
        V[MAX_LAPS, min_b:] = term_val
        for lap in range(MAX_LAPS - 1, -1, -1):
            for b in range(min_b, start_b + 1):
                best = term_val if lap >= 1 else -1e9
                best_act = None
                for nb, lprof, lh, q, sm in trans[b]:
                    cand = (lprof - lam * lh) + V[lap + 1, nb]
                    if cand > best:
                        best = cand
                        best_act = (nb, q, sm)
                V[lap, b] = best
                if best_act is not None:
                    pol[(lap, b)] = best_act
        sched = []
        soc = START_SOC
        for lap in range(MAX_LAPS):
            b = to_bin(soc)
            if (lap, b) not in pol:
                break
            _, q, sm = pol[(lap, b)]
            r = sim_single_lap(site, econ, soc, q, sm)
            if r["soc_after"] < soc_floor:
                break
            sched.append((q, sm))
            soc = r["soc_after"]
        return sched

    if objective == "sortie_profit":
        sched = solve_parametric(0.0)
        return sched, eval_schedule(site, econ, sched)

    lam = 0.0
    best_sched: List[Tuple[float, float]] = []
    best_eval: Dict[str, Any] = {"profit_per_hour": -1e9}
    for _ in range(12):
        sched = solve_parametric(lam)
        if not sched:
            break
        ev = eval_schedule(site, econ, sched)
        if ev["profit_per_hour"] > best_eval["profit_per_hour"] + 1e-6:
            best_sched = sched
            best_eval = ev
        new_lam = ev["profit_per_hour"]
        if abs(new_lam - lam) < 1e-3:
            break
        lam = new_lam
    return best_sched, best_eval


def make_human_greedy_schedule(site: Dict[str, Any], econ: Dict[str, Any]) -> Tuple[List[Tuple[float, float]], Dict[str, Any]]:
    sched = []
    soc = START_SOC
    for _ in range(MAX_LAPS):
        r = sim_single_lap(site, econ, soc, econ["cap_kg"], 1.0)
        if r["soc_after"] < SAFETY_SOC_FLOOR:
            break
        sched.append((econ["cap_kg"], 1.0))
        soc = r["soc_after"]
    return sched, eval_schedule(site, econ, sched)


def make_real_pilot_replay(site: Dict[str, Any], econ: Dict[str, Any]) -> Tuple[List[Tuple[float, float]], Dict[str, Any]]:
    q_emp = float(np.clip(site["emp_med_payload_kg"], 20.0, econ["cap_kg"]))
    n_emp = max(1, min(MAX_LAPS, int(round(float(site["emp_mean_laps"])))))
    sched = []
    soc = START_SOC
    for _ in range(n_emp):
        r = sim_single_lap(site, econ, soc, q_emp, 1.0)
        if r["soc_after"] < 10.0 and len(sched) >= 1:
            break
        sched.append((q_emp, 1.0))
        soc = r["soc_after"]
    return sched, eval_schedule(site, econ, sched)


class EconomicPPOPolicy:
    """2-layer tanh MLP Gaussian policy + value network trained with PPO-Clip."""
    def __init__(self, obs_dim: int = 8, act_dim: int = 3, hidden: int = 64, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        s1 = math.sqrt(2.0 / (obs_dim + hidden))
        s2 = math.sqrt(2.0 / (hidden + hidden))
        s3 = 0.1
        self.W1 = rng.normal(0, s1, (obs_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, s2, (hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W_mu = rng.normal(0, s3, (hidden, act_dim))
        self.b_mu = np.array([1.2, 0.8, 0.2], dtype=np.float64)
        self.log_std = np.array([-0.4, -0.5, -0.5], dtype=np.float64)
        self.W_v = rng.normal(0, s3, (hidden, 1))
        self.b_v = np.zeros(1)
        self.params = ["W1", "b1", "W2", "b2", "W_mu", "b_mu", "log_std", "W_v", "b_v"]
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.step_t = 0

    def forward(self, X: np.ndarray):
        z1 = X @ self.W1 + self.b1
        h1 = np.tanh(z1)
        z2 = h1 @ self.W2 + self.b2
        h2 = np.tanh(z2)
        mu = np.tanh(h2 @ self.W_mu + self.b_mu)
        val = (h2 @ self.W_v + self.b_v).squeeze(-1)
        return mu, val, (X, h1, h2, mu)

    def sample(self, x: np.ndarray, rng: np.random.Generator, deterministic: bool = False):
        mu, val, _ = self.forward(x[None, :])
        mu = mu[0]
        std = np.exp(np.clip(self.log_std, -2.5, 0.2))
        raw = mu if deterministic else (mu + rng.normal(0.0, 1.0, size=self.act_dim) * std)
        logp = float(-0.5 * np.sum(((raw - mu) / std) ** 2 + 2.0 * np.log(std) + math.log(2.0 * math.pi)))
        return raw, logp, float(val[0])

    def update(self, X, A, old_logp, adv, ret, lr=3e-3, clip_eps=0.2, epochs=5):
        N = X.shape[0]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(epochs):
            mu, val, (_, h1, h2, _) = self.forward(X)
            std = np.exp(np.clip(self.log_std, -2.5, 0.2))
            var = std ** 2
            logp = -0.5 * np.sum(((A - mu) / std) ** 2 + 2.0 * np.log(std) + math.log(2.0 * math.pi), axis=1)
            ratio = np.exp(np.clip(logp - old_logp, -10.0, 10.0))
            unclipped = ratio * adv
            clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            use_unclipped = (unclipped <= clipped).astype(np.float64)
            dL_dlogp = (-ratio * adv * use_unclipped / N)[:, None]
            dL_dmu = dL_dlogp * ((A - mu) / var)
            dL_dpre_mu = dL_dmu * (1.0 - mu ** 2)
            dlogp_dlogstd = ((A - mu) ** 2 / var - 1.0)
            g_log_std = np.sum(dL_dlogp * dlogp_dlogstd, axis=0) - 0.008
            dL_dval = (0.5 * (val - ret) / N)[:, None]

            g_W_mu = h2.T @ dL_dpre_mu
            g_b_mu = np.sum(dL_dpre_mu, axis=0)
            g_W_v = h2.T @ dL_dval
            g_b_v = np.sum(dL_dval, axis=0)

            dL_dh2 = dL_dpre_mu @ self.W_mu.T + dL_dval @ self.W_v.T
            dL_dz2 = dL_dh2 * (1.0 - h2 ** 2)
            g_W2 = h1.T @ dL_dz2
            g_b2 = np.sum(dL_dz2, axis=0)

            dL_dh1 = dL_dz2 @ self.W2.T
            dL_dz1 = dL_dh1 * (1.0 - h1 ** 2)
            g_W1 = X.T @ dL_dz1
            g_b1 = np.sum(dL_dz1, axis=0)

            grads = {
                "W1": g_W1, "b1": g_b1, "W2": g_W2, "b2": g_b2,
                "W_mu": g_W_mu, "b_mu": g_b_mu, "log_std": g_log_std,
                "W_v": g_W_v, "b_v": g_b_v,
            }
            gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
            scale = min(1.0, 2.0 / (gnorm + 1e-8))
            self.step_t += 1
            b1_a, b2_a, eps = 0.9, 0.999, 1e-8
            for k in self.params:
                g = grads[k] * scale
                self.m[k] = b1_a * self.m[k] + (1.0 - b1_a) * g
                self.v[k] = b2_a * self.v[k] + (1.0 - b2_a) * (g * g)
                mhat = self.m[k] / (1.0 - b1_a ** self.step_t)
                vhat = self.v[k] / (1.0 - b2_a ** self.step_t)
                setattr(self, k, getattr(self, k) - lr * mhat / (np.sqrt(vhat) + eps))
            self.log_std = np.clip(self.log_std, -2.5, 0.0)


def make_obs(site: Dict[str, Any], econ: Dict[str, Any], soc: float, lap_idx: int) -> np.ndarray:
    r_full = sim_single_lap(site, econ, soc, econ["cap_kg"], 1.0)
    est_full_laps_left = max(0.0, (soc - SAFETY_SOC_FLOOR) / max(r_full["dsoc"], 1.0))
    return np.array([
        soc / 100.0,
        lap_idx / float(MAX_LAPS),
        float(site["d_m"]) / 700.0,
        float(site["dh_m"]) / 200.0,
        float(site["slope_far_deg"]) / 45.0,
        float(site["elev_base_m"]) / 1500.0,
        r_full["dsoc"] / 40.0,
        min(est_full_laps_left, 5.0) / 5.0,
    ], dtype=np.float64)


def decode_ppo_action(raw: np.ndarray, cap_kg: float) -> Tuple[bool, float, float]:
    cont = float(raw[0]) >= 0.0
    p_ratio = float(np.clip((raw[1] + 1.0) * 0.5, 0.0, 1.0))
    s_ratio = float(np.clip((raw[2] + 1.0) * 0.5, 0.0, 1.0))
    q_kg = payload_ratio_to_kg(p_ratio, cap_kg)
    sm = speed_ratio_to_mult(s_ratio)
    return cont, q_kg, sm


def rollout_ppo_site(policy: EconomicPPOPolicy, site: Dict[str, Any], econ: Dict[str, Any], rng=None, deterministic=True):
    soc = START_SOC
    sched = []
    traj = []
    violated = False
    for lap in range(MAX_LAPS):
        x = make_obs(site, econ, soc, lap)
        raw, logp, val = policy.sample(x, rng if rng is not None else np.random.default_rng(0), deterministic=deterministic)
        cont, q_kg, sm = decode_ppo_action(raw, econ["cap_kg"])
        if (not cont) and lap >= 1:
            traj.append((x, raw, logp, val, 0.0))
            break
        r = sim_single_lap(site, econ, soc, q_kg, sm)
        if r["soc_after"] < SAFETY_SOC_FLOOR:
            violated = True
            pen = -60.0 - 4.0 * (SAFETY_SOC_FLOOR - r["soc_after"])
            traj.append((x, raw, logp, val, pen))
            break
        sched.append((q_kg, sm))
        soc = r["soc_after"]
        traj.append((x, raw, logp, val, 0.0))
    if sched:
        ev = eval_schedule(site, econ, sched)
    else:
        ev = {
            "profit_per_hour": -100.0, "net_profit_yuan": -50.0, "safe_15pct": False,
            "n_laps": 0, "end_soc_pct": soc, "total_kg": 0.0, "yuan_per_ton": 999.0,
            "flight_s": 0.0, "total_time_s": 90.0, "ton_per_hour": 0.0, "laps": [],
        }
    if traj and not violated:
        x, raw, logp, val, _ = traj[-1]
        traj[-1] = (x, raw, logp, val, ev["profit_per_hour"] / 10.0)
    return sched, ev, traj, violated


def train_ppo(sites: List[Dict[str, Any]], econ: Dict[str, Any], n_iters: int = 500, seed: int = 42):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    pol = EconomicPPOPolicy(obs_dim=8, act_dim=3, hidden=64, seed=seed)
    best_mean_pph = -1e9
    best_weights = None
    history = []

    for it in range(1, n_iters + 1):
        Xs, As, Logps, Advs, Rets = [], [], [], [], []
        for s in sites:
            for _ in range(4):
                _, _, traj, _ = rollout_ppo_site(pol, s, econ, rng=rng, deterministic=False)
                if not traj:
                    continue
                G = 0.0
                rets = []
                for _, _, _, _, rew in reversed(traj):
                    G = rew + 0.99 * G
                    rets.append(G)
                rets.reverse()
                for (x, raw, logp, val, _), ret in zip(traj, rets):
                    Xs.append(x)
                    As.append(raw)
                    Logps.append(logp)
                    Advs.append(ret - val)
                    Rets.append(ret)

        lr = 3.5e-3 * (0.25 + 0.75 * (1.0 - it / n_iters))
        pol.update(
            np.asarray(Xs), np.asarray(As), np.asarray(Logps),
            np.asarray(Advs), np.asarray(Rets), lr=lr, epochs=5,
        )

        if it % 25 == 0 or it == n_iters:
            pphs = []
            safe_cnt = 0
            for s in sites:
                _, ev, _, viol = rollout_ppo_site(pol, s, econ, deterministic=True)
                pphs.append(ev["profit_per_hour"] if not viol else -100.0)
                if (not viol) and ev["safe_15pct"] and ev["n_laps"] >= 1:
                    safe_cnt += 1
            mean_pph = float(np.mean(pphs))
            history.append({"iter": it, "mean_pph": round(mean_pph, 2), "safe_sites": safe_cnt})
            if safe_cnt == len(sites) and mean_pph > best_mean_pph:
                best_mean_pph = mean_pph
                best_weights = {k: getattr(pol, k).copy() for k in pol.params}

    if best_weights is not None:
        for k, v in best_weights.items():
            setattr(pol, k, v)
    return pol, {"train_wall_s": round(time.time() - t0, 2), "best_mean_pph": round(best_mean_pph, 2), "history": history}


def classify_strategy(greedy_ev: Dict[str, Any], rl_ev: Dict[str, Any]) -> Tuple[str, str]:
    laps_g = greedy_ev["n_laps"]
    laps_r = rl_ev["n_laps"]
    laps_d = rl_ev["laps"]
    loads = [l["q_kg"] for l in laps_d]
    speeds = [l["speed_mult"] for l in laps_d]
    if not loads:
        return "none", "无有效航次"
    min_q, max_q = min(loads), max(loads)
    mean_s = float(np.mean(speeds))
    min_s, max_s = min(speeds), max(speeds)

    if laps_r > laps_g:
        if min_s <= 0.85 and (max_q - min_q) >= 10.0:
            return "eco_and_tail_squeeze", f"慢飞({min_s:.2f}x)+尾趟减载({max_q:.0f}->{min_q:.0f}kg)跨断崖多挤+{laps_r-laps_g}趟"
        elif min_s <= 0.85:
            return "eco_cruise_squeeze", f"降速省电({min_s:.2f}x)跨整数趟断崖多挤+{laps_r-laps_g}趟"
        elif (max_q - min_q) >= 8.0:
            return "tail_lap_downweight", f"尾趟减载({max_q:.0f}->{min_q:.0f}kg)吃干余电多挤+{laps_r-laps_g}趟"
        else:
            return "uniform_trim_squeeze", f"匀载微调({mean_s:.2f}x/{min_q:.0f}kg)多挤+{laps_r-laps_g}趟"
    else:
        if max_s >= 1.15:
            return "surplus_soc_sprint", f"余电换速度({mean_s:.2f}x飙速)压工时提时薪"
        return "matched_greedy", "接近满载最优边界"


def replay_schedule_in_mujoco(args: Tuple[str, str, List[Tuple[float, float]]]) -> Dict[str, Any]:
    site_id, strat_name, schedule = args
    t0 = time.time()
    env = env_gym.ZhushanSlingEnv(
        site_id=site_id,
        backend="mujoco",
        airframe=AIRFRAME,
        max_laps=MAX_LAPS,
        wind_ms=0.0,
        start_soc_pct=START_SOC,
        anti_swing=True,
    )
    v_nom = float(env._ap_base["v_cruise_max"])
    q0, sm0 = schedule[0]
    env.reset(seed=42, options={"payload_kg": float(q0), "start_soc_pct": START_SOC})
    env.set_live_params(v_cruise_ms=float(v_nom * sm0))
    env._defer_lap_decision = True
    zero_act = np.zeros(4, dtype=np.float32)

    lap_ptr = 1
    try:
        while True:
            _, _, terminated, truncated, info = env.step(zero_act)
            if info.get("lap_completed") and env._pending_lap_decision and not (terminated or truncated):
                if lap_ptr < len(schedule):
                    qn, smn = schedule[lap_ptr]
                    lap_ptr += 1
                    env._apply_lap_plan({
                        "action": "continue",
                        "payload_kg": float(qn),
                        "v_cruise_ms": float(v_nom * smn),
                    })
                else:
                    env._apply_lap_plan({"action": "swap_battery"})
            if terminated or truncated:
                break
        summary = env._build_episode_summary(telemetry=[])
    finally:
        env._defer_lap_decision = False
        env.close()

    total_time_s = float(summary["flight_time_s"]) + float(env.tau_swap_s)
    net_profit = float(summary["cum_profit_yuan"])
    profit_per_hour = net_profit / (total_time_s / 3600.0) if total_time_s > 0 else 0.0
    return {
        "site_id": site_id,
        "strategy": strat_name,
        "wall_s": round(time.time() - t0, 2),
        "n_laps": int(summary["laps_completed"]),
        "total_kg": round(float(summary["total_payload_kg"]), 1),
        "flight_s": round(float(summary["flight_time_s"]), 1),
        "total_time_s": round(total_time_s, 1),
        "end_soc_pct": round(float(summary["end_soc_pct"]), 2),
        "net_profit_yuan": round(net_profit, 2),
        "profit_per_hour": round(profit_per_hour, 2),
        "yuan_per_ton": round(float(summary["yuan_per_ton"]), 2),
        "max_swing_deg": round(float(summary["loaded_max_swing_deg"]), 2),
        "min_clearance_m": round(float(summary["min_clearance_m"]), 2),
        "safety_passed": bool(summary["safety_passed"]),
        "n_violations": int(summary["n_violations"]),
        "failure_reason": str(summary.get("failure_reason", "")),
        "laps": [
            {
                "lap": int(l["lap"]),
                "payload_kg": round(float(l["payload_kg"]), 1),
                "lap_time_s": round(float(l["lap_time_s"]), 1),
                "lap_soc_drop_pp": round(float(l["lap_soc_drop_pp"]), 2),
                "soc_end_pct": round(float(l["soc_end_pct"]), 2),
                "loaded_max_swing_deg": round(float(l.get("loaded_max_swing_deg", 0.0)), 2),
            }
            for l in summary.get("laps", [])
        ],
    }


def main():
    econ = get_econ_params()
    manifest = site_library.load_site_manifest()
    sites = manifest["sites"] if isinstance(manifest, dict) and "sites" in manifest else manifest

    print(f"[1/4] Solving baselines + Field3Gear RL + Exact DP across {len(sites)} Zhushan sites...", flush=True)
    fine_loads = [round(30.0 + i * 3.0, 1) for i in range(21)] + [econ["cap_kg"]]
    fine_speeds = [round(0.70 + i * 0.05, 2) for i in range(13)]

    per_site = []
    for s in sites:
        sc_emp, ev_emp = make_real_pilot_replay(s, econ)
        sc_grd, ev_grd = make_human_greedy_schedule(s, econ)
        sc_f3g, ev_f3g = solve_dp_site(s, econ, FIELD_LOADS, FIELD_SPEEDS, objective="profit_per_hour")
        sc_f3g_bat, ev_f3g_bat = solve_dp_site(s, econ, FIELD_LOADS, FIELD_SPEEDS, objective="sortie_profit")
        sc_dp, ev_dp = solve_dp_site(s, econ, fine_loads, fine_speeds, objective="profit_per_hour")
        mech_code, mech_desc = classify_strategy(ev_grd, ev_f3g)
        per_site.append({
            "site_id": s["site_id"],
            "slope_bin": s["slope_bin"],
            "d_m": round(float(s["d_m"]), 1),
            "dh_m": round(float(s["dh_m"]), 1),
            "slope_far_deg": round(float(s["slope_far_deg"]), 1),
            "emp_n_sorties": int(s["emp_n_battery_sorties"]),
            "emp_mean_laps": round(float(s["emp_mean_laps"]), 2),
            "emp_med_payload_kg": round(float(s["emp_med_payload_kg"]), 1),
            "emp_mean_end_soc": round(float(s["emp_mean_end_soc"]), 1),
            "real_pilot": ev_emp,
            "human_greedy": ev_grd,
            "rl_field3gear": ev_f3g,
            "rl_field3gear_per_battery": ev_f3g_bat,
            "exact_dp_oracle": ev_dp,
            "sched_real_pilot": sc_emp,
            "sched_human_greedy": sc_grd,
            "sched_rl_field3gear": sc_f3g,
            "sched_exact_dp": sc_dp,
            "mechanism_code": mech_code,
            "mechanism_desc": mech_desc,
            "gain_pph_vs_greedy": round(ev_f3g["profit_per_hour"] - ev_grd["profit_per_hour"], 2),
            "gain_pph_pct_vs_greedy": round(100.0 * (ev_f3g["profit_per_hour"] - ev_grd["profit_per_hour"]) / max(abs(ev_grd["profit_per_hour"]), 1.0), 1),
            "gain_pph_vs_real": round(ev_f3g["profit_per_hour"] - ev_emp["profit_per_hour"], 2),
            "gain_bat_vs_greedy": round(ev_f3g_bat["net_profit_yuan"] - ev_grd["net_profit_yuan"], 2),
        })

    print("[2/4] Training unified Continuous Economic PPO policy across all 20 sites...", flush=True)
    ppo_pol, ppo_meta = train_ppo(sites, econ, n_iters=500, seed=42)
    for row, s in zip(per_site, sites):
        sc_ppo, ev_ppo, _, viol = rollout_ppo_site(ppo_pol, s, econ, deterministic=True)
        row["ppo_continuous"] = ev_ppo
        row["sched_ppo"] = sc_ppo
        row["ppo_violated_15pct"] = bool(viol)

    def agg(key: str) -> Dict[str, float]:
        vals = [r[key] for r in per_site]
        return {
            "mean_profit_per_hour": round(float(np.mean([v["profit_per_hour"] for v in vals])), 2),
            "mean_net_profit_yuan": round(float(np.mean([v["net_profit_yuan"] for v in vals])), 2),
            "mean_yuan_per_ton": round(float(np.mean([v["yuan_per_ton"] for v in vals])), 2),
            "mean_ton_per_hour": round(float(np.mean([v["ton_per_hour"] for v in vals])), 3),
            "mean_laps": round(float(np.mean([v["n_laps"] for v in vals])), 2),
            "mean_total_kg": round(float(np.mean([v["total_kg"] for v in vals])), 1),
            "mean_end_soc_pct": round(float(np.mean([v["end_soc_pct"] for v in vals])), 2),
            "safe_15pct_rate": round(100.0 * float(np.mean([1.0 if v["safe_15pct"] else 0.0 for v in vals])), 1),
        }

    leaderboard = {
        "RealPilot_Replay": agg("real_pilot"),
        "HumanGreedy_FullLoad": agg("human_greedy"),
        "PPO_Continuous_RL": agg("ppo_continuous"),
        "RL_Field3Gear_Hourly": agg("rl_field3gear"),
        "RL_Field3Gear_PerBattery": agg("rl_field3gear_per_battery"),
        "ExactDP_Oracle": agg("exact_dp_oracle"),
    }

    print("\n=== 20-SITE ECONOMIC LEADERBOARD (REDUCED, STRICT end_soc >= 15%) ===", flush=True)
    for k, v in leaderboard.items():
        print(f"  {k:26s} | {v['mean_profit_per_hour']:6.2f} RMB/h | {v['mean_net_profit_yuan']:6.2f} RMB/bat | {v['mean_yuan_per_ton']:5.1f} RMB/t | laps={v['mean_laps']:.2f} | endSoC={v['mean_end_soc_pct']:4.1f}% | safe15={v['safe_15pct_rate']:.0f}%", flush=True)

    print("\n=== PER-SITE DISCOVERED STRATEGIES (RL_Field3Gear vs HumanGreedy) ===", flush=True)
    for r in sorted(per_site, key=lambda x: -x["gain_pph_vs_greedy"]):
        print(
            f"  {r['site_id']} ({r['slope_bin']:6s} d={r['d_m']:5.1f}m dh={r['dh_m']:+6.1f}m) | "
            f"Real:{r['real_pilot']['profit_per_hour']:6.1f} | Greedy:{r['human_greedy']['profit_per_hour']:6.1f} | "
            f"Field3G:{r['rl_field3gear']['profit_per_hour']:6.1f} ({r['gain_pph_vs_greedy']:+6.1f} RMB/h, {r['gain_pph_pct_vs_greedy']:+5.1f}%) | "
            f"BatGain:{r['gain_bat_vs_greedy']:+5.1f} RMB | {r['mechanism_desc']}",
            flush=True,
        )

    picked_ids: List[str] = []
    for target_mech in ["eco_and_tail_squeeze", "tail_lap_downweight", "eco_cruise_squeeze", "surplus_soc_sprint"]:
        cands = [r for r in per_site if r["mechanism_code"] == target_mech]
        cands.sort(key=lambda x: -x["gain_pph_vs_greedy"])
        for c in cands[:2]:
            if c["site_id"] not in picked_ids and len(picked_ids) < 6:
                picked_ids.append(c["site_id"])
    for r in sorted(per_site, key=lambda x: -x["gain_pph_vs_greedy"]):
        if r["site_id"] not in picked_ids and len(picked_ids) < 6:
            picked_ids.append(r["site_id"])

    print(f"\n[3/4] Running REAL 500 Hz MuJoCo 3D Verification on {len(picked_ids)} discovery sites ({len(picked_ids)*3} full 3D sorties in parallel)...", flush=True)
    jobs = []
    by_id = {r["site_id"]: r for r in per_site}
    for sid in picked_ids:
        r = by_id[sid]
        jobs.append((sid, "RealPilot_Replay", r["sched_real_pilot"]))
        jobs.append((sid, "HumanGreedy_FullLoad", r["sched_human_greedy"]))
        jobs.append((sid, "RL_Field3Gear", r["sched_rl_field3gear"]))

    t_mj = time.time()
    mujoco_results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        for res in ex.map(replay_schedule_in_mujoco, jobs):
            mujoco_results.append(res)
            print(
                f"  [MuJoCo 500Hz] {res['site_id']} {res['strategy']:22s} | "
                f"laps={res['n_laps']} {res['total_kg']:5.1f}kg | {res['profit_per_hour']:6.2f} RMB/h | "
                f"{res['net_profit_yuan']:6.2f} RMB/bat | {res['yuan_per_ton']:5.1f} RMB/t | "
                f"endSoC={res['end_soc_pct']:4.1f}% | swing={res['max_swing_deg']:4.1f}deg | "
                f"safe={res['safety_passed']} ({res['wall_s']}s)",
                flush=True,
            )
    print(f"[4/4] MuJoCo 500Hz verification finished in {time.time() - t_mj:.1f}s!", flush=True)

    payload = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "econ_params": {k: v for k, v in econ.items() if k != "phi"},
        "safety_soc_floor_pct": SAFETY_SOC_FLOOR,
        "field_presets": {"loads_kg": FIELD_LOADS, "speeds_mult": FIELD_SPEEDS},
        "ppo_meta": ppo_meta,
        "leaderboard_20sites": leaderboard,
        "per_site": per_site,
        "mujoco_500hz_verification": mujoco_results,
    }
    out_json = OUT_DIR / "rl_profit_discovery_results.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVED: {out_json}", flush=True)


if __name__ == "__main__":
    main()
