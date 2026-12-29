"""Track 1: 20-Site 500 Hz MuJoCo-Grounded Economic RL Discovery, 100% Hard-Compliance
LiPo Voltage-Sag Verification, and Cross-Airframe (T100S vs T100) Generalization.

Runs on gpu016 with max_workers<=24, writing exclusively to:
  /data/bamboo_mujoco_sim/zhushan_env/experiments/track1_20sites_multipilot/
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

sys.path.insert(0, "/data/bamboo_mujoco_sim")
from zhushan_env import env_gym, site_library
from v5_irl.mujoco_v5.airframes_v5 import v5_wh_to_soc_drop

OUT_DIR = pathlib.Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/track1_20sites_multipilot")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PREV_8SITE_CACHE = pathlib.Path(
    "/data/bamboo_mujoco_sim/zhushan_env/experiments/rl_discovery_out/mujoco_1lap_table_cache.json"
)

MAX_WORKERS = 24
START_SOC = 98.0
SAFETY_SOC_FLOOR = 15.0
BASE_PLAN_SOC_FLOOR = 15.8  # Paired with exact v5_wh_to_soc_drop (20.4/18.0 Wh/pp @ 55% knee)
MAX_LAPS = 8
NOMINAL_WIND_MS = 2.0
NOMINAL_GUST_MS = 0.5
STRESS_WIND_MS = 4.0
STRESS_GUST_MS = 1.0

# Airframe-specific 3x3 field-executable presets
AIRFRAME_PRESETS: Dict[str, Dict[str, Any]] = {
    "T100S": {
        "loads": [60.0, 75.0, 93.4],
        "speeds": [9.5, 11.2, 12.6],
        "human_std_speed": 11.2,
        "full_load": 93.4,
    },
    "T100": {
        "loads": [55.0, 70.0, 83.4],
        "speeds": [9.5, 11.0, 12.4],
        "human_std_speed": 11.0,
        "full_load": 83.4,
    },
}

T100_GENERALIZATION_SITES = [
    "A0060_S0047",
    "A0058_S0002",
    "A0058_S0024",
    "A0048_S0035",
]


def get_econ_params(airframe: str = "T100S") -> Dict[str, float]:
    env = env_gym.ZhushanSlingEnv(backend="reduced", airframe=airframe, max_laps=MAX_LAPS)
    p = {
        "airframe": airframe,
        "cap_kg": float(env.cap_kg),
        "nominal_kwh": float(env.nominal_kwh),
        "rev_yuan_per_ton": float(env.rev_yuan_per_ton),
        "w_time_yuan_h": float(env.w_time_yuan_h),
        "c_elec_yuan_kwh": float(env.c_elec_yuan_kwh),
        "c_swap_yuan": float(env.c_swap_yuan),
        "tau_swap_s": float(env.tau_swap_s),
    }
    env.close()
    return p


def is_hard_compliant(m: Dict[str, Any]) -> bool:
    return (
        bool(m.get("safety_passed"))
        and int(m.get("n_violations", 99)) == 0
        and float(m.get("max_swing_deg", 99.0)) < 25.0
        and float(m.get("end_soc_pct", 0.0)) >= SAFETY_SOC_FLOOR
    )


def lap_dsoc_exact(e_wh: float, soc_now: float, nominal_kwh: float) -> float:
    """Exact MuJoCo V5 nonlinear LiPo SoC drop (20.4 Wh/pp above 55% knee, 18.0 Wh/pp below)."""
    return float(v5_wh_to_soc_drop(float(e_wh), float(soc_now), nominal_kwh=float(nominal_kwh)))


def probe_mujoco_1lap(args: Tuple[str, str, float, float, float, float]) -> Dict[str, Any]:
    airframe, scene_id, q_kg, v_ms, wind_ms, gust_ms = args
    env = env_gym.ZhushanSlingEnv(
        scene_id=scene_id,
        backend="mujoco",
        airframe=airframe,
        max_laps=1,
        wind_ms=wind_ms,
        gust_amp_ms=gust_ms,
        start_soc_pct=START_SOC,
        anti_swing=True,
    )
    env.reset(seed=42, options={"payload_kg": float(q_kg), "start_soc_pct": START_SOC})
    env.set_live_params(v_cruise_ms=float(v_ms))
    env._defer_lap_decision = True
    z = np.zeros(4, dtype=np.float32)
    try:
        while True:
            _, _, term, trunc, info = env.step(z)
            if info.get("lap_completed") and env._pending_lap_decision and not (term or trunc):
                env._apply_lap_plan({"action": "swap_battery"})
            if term or trunc:
                break
        s = env._build_episode_summary(telemetry=[])
        lap = s["laps"][0] if s.get("laps") else {}
    finally:
        env._defer_lap_decision = False
        env.close()

    ok = (
        bool(s.get("safety_passed"))
        and int(s.get("n_violations", 0)) == 0
        and len(s.get("laps", [])) == 1
        and float(lap.get("lap_soc_drop_pp", 999)) < 85.0
    )
    return {
        "airframe": airframe,
        "scene_id": scene_id,
        "q_kg": float(q_kg),
        "v_ms": float(v_ms),
        "ok": ok,
        "tau_s": float(lap.get("lap_time_s", 0.0)),
        "dsoc_pp": float(lap.get("lap_soc_drop_pp", 99.0)),
        "e_wh": float(lap.get("lap_energy_wh", 0.0)),
        "swing_deg": float(s.get("loaded_max_swing_deg", 0.0)),
        "min_clearance_m": float(s.get("min_clearance_m", 0.0)),
        "n_violations": int(s.get("n_violations", 0)),
    }


def eval_table_schedule(
    scene_id: str,
    table: Dict[Tuple[str, float, float], Dict[str, Any]],
    econ: Dict[str, float],
    schedule: List[Tuple[float, float]],
) -> Dict[str, Any]:
    soc = START_SOC
    t_flight = 0.0
    total_kg = 0.0
    total_rev = 0.0
    total_time_cost = 0.0
    total_elec_cost = 0.0
    laps = []
    nom_kwh = float(econ["nominal_kwh"])
    for i, (q_kg, v_ms) in enumerate(schedule, 1):
        rec = table[(scene_id, float(q_kg), float(v_ms))]
        dsoc = lap_dsoc_exact(rec["e_wh"], soc, nom_kwh)
        soc = max(0.0, soc - dsoc)
        tau_s = rec["tau_s"]
        e_wh = rec["e_wh"]
        rev = econ["rev_yuan_per_ton"] * (q_kg / 1000.0)
        c_time = econ["w_time_yuan_h"] * (tau_s / 3600.0)
        c_elec = econ["c_elec_yuan_kwh"] * (e_wh / 1000.0)
        t_flight += tau_s
        total_kg += q_kg
        total_rev += rev
        total_time_cost += c_time
        total_elec_cost += c_elec
        laps.append({
            "lap": i, "q_kg": q_kg, "v_ms": v_ms,
            "tau_s": round(tau_s, 1), "dsoc_pp": round(dsoc, 2), "soc_after": round(soc, 2),
        })
    swap_cost = econ["c_swap_yuan"] + econ["w_time_yuan_h"] * (econ["tau_swap_s"] / 3600.0)
    total_cost = total_time_cost + total_elec_cost + swap_cost
    net_profit = total_rev - total_cost
    total_time_s = t_flight + econ["tau_swap_s"]
    pph = net_profit / (total_time_s / 3600.0) if total_time_s > 0 else 0.0
    tons = total_kg / 1000.0
    return {
        "n_laps": len(schedule),
        "total_kg": round(total_kg, 1),
        "flight_s": round(t_flight, 1),
        "total_time_s": round(total_time_s, 1),
        "end_soc_pct": round(soc, 2),
        "net_profit_yuan": round(net_profit, 2),
        "profit_per_hour": round(pph, 2),
        "yuan_per_ton": round(total_cost / tons, 2) if tons > 1e-6 else 999.0,
        "safe_15pct": bool(soc >= SAFETY_SOC_FLOOR - 1e-6),
        "laps": laps,
    }


def solve_dp_table(
    scene_id: str,
    table: Dict[Tuple[str, float, float], Dict[str, Any]],
    econ: Dict[str, float],
    presets: List[Tuple[float, float]],
    objective: str = "profit_per_hour",
    soc_floor: float = BASE_PLAN_SOC_FLOOR,
    excluded_presets: Optional[Set[Tuple[float, float]]] = None,
    max_swing_limit: float = 23.0,
) -> Tuple[List[Tuple[float, float]], Dict[str, Any]]:
    excl = excluded_presets or set()
    valid_actions = []
    for q, v in presets:
        if (q, v) in excl:
            continue
        rec = table.get((scene_id, q, v))
        if rec and rec["ok"] and rec["swing_deg"] < max_swing_limit and rec["min_clearance_m"] > 2.0:
            valid_actions.append((q, v, rec))

    if not valid_actions:
        # Relax clearance/swing slightly only if all presets were excluded
        for q, v in presets:
            if (q, v) in excl:
                continue
            rec = table.get((scene_id, q, v))
            if rec and rec["ok"] and rec["swing_deg"] < 24.5:
                valid_actions.append((q, v, rec))

    nom_kwh = float(econ["nominal_kwh"])
    n_bins = 501  # 0.2% resolution

    def to_b(s: float) -> int:
        return int(round(max(0.0, min(100.0, s)) * 5.0))

    start_b = to_b(START_SOC)
    min_b = int(math.ceil(soc_floor * 5.0))
    swap_cost = econ["c_swap_yuan"] + econ["w_time_yuan_h"] * (econ["tau_swap_s"] / 3600.0)
    swap_h = econ["tau_swap_s"] / 3600.0

    def solve_lam(lam: float) -> List[Tuple[float, float]]:
        V = np.full((MAX_LAPS + 1, n_bins), -1e9, dtype=np.float64)
        pol: Dict[Tuple[int, int], Tuple[float, float]] = {}
        term_val = -swap_cost - lam * swap_h
        V[MAX_LAPS, min_b:] = term_val
        for lap in range(MAX_LAPS - 1, -1, -1):
            for b in range(min_b, start_b + 1):
                soc_now = b * 0.2
                best = term_val if lap >= 1 else -1e9
                best_act = None
                for q, v, rec in valid_actions:
                    dsoc = lap_dsoc_exact(rec["e_wh"], soc_now, nom_kwh)
                    soc_next = soc_now - dsoc
                    if soc_next < soc_floor:
                        continue
                    nb = min(b - 1, to_b(soc_next))
                    if nb < min_b:
                        continue
                    rev = econ["rev_yuan_per_ton"] * (q / 1000.0)
                    c_time = econ["w_time_yuan_h"] * (rec["tau_s"] / 3600.0)
                    c_elec = econ["c_elec_yuan_kwh"] * (rec["e_wh"] / 1000.0)
                    lprof = rev - c_time - c_elec
                    cand = (lprof - lam * (rec["tau_s"] / 3600.0)) + V[lap + 1, nb]
                    if cand > best:
                        best = cand
                        best_act = (q, v)
                V[lap, b] = best
                if best_act is not None:
                    pol[(lap, b)] = best_act

        sched = []
        soc = START_SOC
        for lap in range(MAX_LAPS):
            b = to_b(soc)
            if (lap, b) not in pol:
                break
            q, v = pol[(lap, b)]
            rec = table[(scene_id, q, v)]
            dsoc = lap_dsoc_exact(rec["e_wh"], soc, nom_kwh)
            soc_next = soc - dsoc
            if soc_next < soc_floor - 0.15:
                break
            sched.append((q, v))
            soc = soc_next
        return sched

    if objective == "sortie_profit":
        sc = solve_lam(0.0)
        return sc, eval_table_schedule(scene_id, table, econ, sc)

    lam = 0.0
    best_sc: List[Tuple[float, float]] = []
    best_ev: Dict[str, Any] = {"profit_per_hour": -1e9}
    for _ in range(14):
        sc = solve_lam(lam)
        if not sc:
            break
        ev = eval_table_schedule(scene_id, table, econ, sc)
        if ev["profit_per_hour"] > best_ev["profit_per_hour"] + 1e-6:
            best_sc = sc
            best_ev = ev
        if abs(ev["profit_per_hour"] - lam) < 1e-3:
            break
        lam = ev["profit_per_hour"]
    return best_sc, best_ev


class DiscreteEconomicPPO:
    def __init__(self, obs_dim: int = 10, n_act: int = 10, hidden: int = 96, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, math.sqrt(2.0 / (obs_dim + hidden)), (obs_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, math.sqrt(2.0 / (hidden + hidden)), (hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W_pi = rng.normal(0, 0.05, (hidden, n_act))
        self.b_pi = np.zeros(n_act)
        self.W_v = rng.normal(0, 0.05, (hidden, 1))
        self.b_v = np.zeros(1)
        self.params = ["W1", "b1", "W2", "b2", "W_pi", "b_pi", "W_v", "b_v"]
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.t = 0

    def forward(self, X: np.ndarray, mask: np.ndarray):
        h1 = np.tanh(X @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        logits = h2 @ self.W_pi + self.b_pi
        logits_masked = np.where(mask > 0.5, logits, -1e9)
        logits_shift = logits_masked - np.max(logits_masked, axis=-1, keepdims=True)
        exps = np.where(mask > 0.5, np.exp(logits_shift), 0.0)
        probs = exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)
        val = (h2 @ self.W_v + self.b_v).squeeze(-1)
        return probs, val, (X, h1, h2, probs, mask)

    def update(self, X, M, A, old_logp, adv, ret, lr=4e-3, clip_eps=0.2, ent_coef=0.02, epochs=4):
        N = X.shape[0]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        idx = np.arange(N)
        for _ in range(epochs):
            probs, val, (_, h1, h2, _, _) = self.forward(X, M)
            p_a = np.maximum(probs[idx, A], 1e-12)
            logp = np.log(p_a)
            ratio = np.exp(np.clip(logp - old_logp, -10.0, 10.0))
            unclipped = ratio * adv
            clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            use_unc = (unclipped <= clipped).astype(np.float64)

            onehot = np.zeros_like(probs)
            onehot[idx, A] = 1.0
            dL_dlogits = ((-ratio * adv * use_unc / N)[:, None]) * (onehot - probs)

            log_p_safe = np.where(M > 0.5, np.log(np.maximum(probs, 1e-12)), 0.0)
            H = -np.sum(probs * log_p_safe, axis=1, keepdims=True)
            dL_dlogits += (ent_coef / N) * probs * (log_p_safe + H)
            dL_dlogits = np.where(M > 0.5, dL_dlogits, 0.0)

            dL_dval = (0.5 * (val - ret) / N)[:, None]

            g_W_pi = h2.T @ dL_dlogits
            g_b_pi = np.sum(dL_dlogits, axis=0)
            g_W_v = h2.T @ dL_dval
            g_b_v = np.sum(dL_dval, axis=0)

            dL_dh2 = dL_dlogits @ self.W_pi.T + dL_dval @ self.W_v.T
            dL_dz2 = dL_dh2 * (1.0 - h2 ** 2)
            g_W2 = h1.T @ dL_dz2
            g_b2 = np.sum(dL_dz2, axis=0)

            dL_dh1 = dL_dz2 @ self.W2.T
            dL_dz1 = dL_dh1 * (1.0 - h1 ** 2)
            g_W1 = X.T @ dL_dz1
            g_b1 = np.sum(dL_dz1, axis=0)

            grads = {"W1": g_W1, "b1": g_b1, "W2": g_W2, "b2": g_b2, "W_pi": g_W_pi, "b_pi": g_b_pi, "W_v": g_W_v, "b_v": g_b_v}
            gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
            scale = min(1.0, 2.0 / (gnorm + 1e-8))
            self.t += 1
            for k in self.params:
                g = grads[k] * scale
                self.m[k] = 0.9 * self.m[k] + 0.1 * g
                self.v[k] = 0.999 * self.v[k] + 0.001 * (g * g)
                mhat = self.m[k] / (1.0 - 0.9 ** self.t)
                vhat = self.v[k] / (1.0 - 0.999 ** self.t)
                setattr(self, k, getattr(self, k) - lr * mhat / (np.sqrt(vhat) + 1e-8))


def train_discrete_ppo(
    site_ids: List[str],
    sites_by_id: Dict[str, Dict[str, Any]],
    table: Dict[Tuple[str, float, float], Dict[str, Any]],
    econ: Dict[str, float],
    presets: List[Tuple[float, float]],
    full_load: float,
    human_std_speed: float,
    site_soc_floors: Dict[str, float],
    site_excluded: Dict[str, Set[Tuple[float, float]]],
    n_iters: int = 450,
    seed: int = 42,
):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n_presets = len(presets)
    n_act = n_presets + 1  # last action = STOP
    pol = DiscreteEconomicPPO(obs_dim=10, n_act=n_act, hidden=96, seed=seed)
    nom_kwh = float(econ["nominal_kwh"])

    def build_obs_mask(sid: str, soc: float, lap: int):
        s = sites_by_id[sid]
        sf = site_soc_floors.get(sid, BASE_PLAN_SOC_FLOOR)
        excl = site_excluded.get(sid, set())
        ref = table[(sid, full_load, human_std_speed)]
        dsoc_ref = lap_dsoc_exact(ref["e_wh"], soc, nom_kwh)
        # Estimate remaining full-load laps accounting for knee sag
        est_rem = max(0.0, (soc - sf) / max(dsoc_ref, 1.0))
        x = np.array([
            soc / 100.0,
            1.0 if soc <= 55.0 else 0.0,  # LiPo knee indicator!
            lap / float(MAX_LAPS),
            float(s["d_m"]) / 700.0,
            float(s["dh_m"]) / 200.0,
            float(s["slope_far_deg"]) / 45.0,
            dsoc_ref / 40.0,
            ref["tau_s"] / 200.0,
            min(est_rem, 6.0) / 6.0,
            est_rem - math.floor(est_rem),
        ], dtype=np.float64)
        mask = np.zeros(n_act, dtype=np.float64)
        for ai, (q, v) in enumerate(presets):
            if (q, v) in excl:
                continue
            rec = table.get((sid, q, v))
            if rec and rec["ok"] and rec["swing_deg"] < 23.0 and rec["min_clearance_m"] > 2.0:
                dsoc = lap_dsoc_exact(rec["e_wh"], soc, nom_kwh)
                if soc - dsoc >= sf:
                    mask[ai] = 1.0
        if lap >= 1 or mask[:n_presets].sum() == 0:
            mask[n_presets] = 1.0
        return x, mask

    def rollout(sid: str, deterministic: bool = False):
        soc = START_SOC
        sched = []
        traj = []
        for lap in range(MAX_LAPS):
            x, mask = build_obs_mask(sid, soc, lap)
            probs, val, _ = pol.forward(x[None, :], mask[None, :])
            p = probs[0]
            if deterministic:
                a = int(np.argmax(p))
            else:
                a = int(rng.choice(n_act, p=p / p.sum()))
            logp = float(math.log(max(float(p[a]), 1e-12)))
            traj.append((x, mask, a, logp, float(val[0])))
            if a == n_presets:
                break
            q, v = presets[a]
            rec = table[(sid, q, v)]
            dsoc = lap_dsoc_exact(rec["e_wh"], soc, nom_kwh)
            soc = max(0.0, soc - dsoc)
            sched.append((q, v))
        ev = eval_table_schedule(sid, table, econ, sched)
        return sched, ev, traj

    best_pph = -1e9
    best_w = None
    hist = []
    rollouts_per_site = 6 if len(site_ids) >= 12 else 10
    for it in range(1, n_iters + 1):
        Xs, Ms, As, Logps, Advs, Rets = [], [], [], [], [], []
        for sid in site_ids:
            for _ in range(rollouts_per_site):
                _, ev, traj = rollout(sid, deterministic=False)
                R = ev["profit_per_hour"] / 100.0
                for x, m, a, lp, v in traj:
                    Xs.append(x); Ms.append(m); As.append(a); Logps.append(lp)
                    Advs.append(R - v); Rets.append(R)
        lr = 4.5e-3 * (0.15 + 0.85 * (1.0 - it / n_iters))
        ent = 0.04 * (1.0 - it / n_iters) + 0.004
        pol.update(
            np.asarray(Xs), np.asarray(Ms), np.asarray(As),
            np.asarray(Logps), np.asarray(Advs), np.asarray(Rets),
            lr=lr, ent_coef=ent, epochs=4,
        )
        if it % 50 == 0 or it == n_iters:
            pphs = [rollout(sid, deterministic=True)[1]["profit_per_hour"] for sid in site_ids]
            mp = float(np.mean(pphs))
            hist.append({"iter": it, "mean_pph": round(mp, 2)})
            if mp > best_pph:
                best_pph = mp
                best_w = {k: getattr(pol, k).copy() for k in pol.params}

    if best_w is not None:
        for k, v in best_w.items():
            setattr(pol, k, v)
    ppo_out = {}
    for sid in site_ids:
        sc, ev, _ = rollout(sid, deterministic=True)
        ppo_out[sid] = (sc, ev)
    return pol, rollout, ppo_out, {
        "train_wall_s": round(time.time() - t0, 2),
        "best_mean_pph": round(best_pph, 2),
        "n_iters": n_iters,
        "n_sites": len(site_ids),
        "history": hist,
    }


def replay_mujoco_full(args: Tuple[str, str, str, List[Tuple[float, float]], float, float]) -> Dict[str, Any]:
    airframe, scene_id, strat_name, schedule, wind_ms, gust_ms = args
    t0 = time.time()
    env = env_gym.ZhushanSlingEnv(
        scene_id=scene_id,
        backend="mujoco",
        airframe=airframe,
        max_laps=MAX_LAPS,
        wind_ms=wind_ms,
        gust_amp_ms=gust_ms,
        start_soc_pct=START_SOC,
        anti_swing=True,
    )
    q0, v0 = schedule[0]
    env.reset(seed=42, options={"payload_kg": float(q0), "start_soc_pct": START_SOC})
    env.set_live_params(v_cruise_ms=float(v0))
    env._defer_lap_decision = True
    z = np.zeros(4, dtype=np.float32)

    lap_ptr = 1
    try:
        while True:
            _, _, term, trunc, info = env.step(z)
            if info.get("lap_completed") and env._pending_lap_decision and not (term or trunc):
                if lap_ptr < len(schedule):
                    qn, vn = schedule[lap_ptr]
                    lap_ptr += 1
                    env._apply_lap_plan({
                        "action": "continue",
                        "payload_kg": float(qn),
                        "v_cruise_ms": float(vn),
                    })
                else:
                    env._apply_lap_plan({"action": "swap_battery"})
            if term or trunc:
                break
        summary = env._build_episode_summary(telemetry=[])
    finally:
        env._defer_lap_decision = False
        env.close()

    total_time_s = float(summary["total_flight_s"]) + float(env.tau_swap_s)
    net_profit = float(summary["cum_profit_yuan"])
    pph = net_profit / (total_time_s / 3600.0) if total_time_s > 0 else 0.0
    res = {
        "airframe": airframe,
        "scene_id": scene_id,
        "strategy": strat_name,
        "wind_ms": wind_ms,
        "gust_ms": gust_ms,
        "schedule": [[q, v] for q, v in schedule],
        "wall_s": round(time.time() - t0, 2),
        "n_laps": len(summary.get("laps", [])),
        "total_kg": round(float(summary["total_payload_kg"]), 1),
        "flight_s": round(float(summary["total_flight_s"]), 1),
        "total_time_s": round(total_time_s, 1),
        "end_soc_pct": round(float(summary["end_soc_pct"]), 2),
        "net_profit_yuan": round(net_profit, 2),
        "profit_per_hour": round(pph, 2),
        "yuan_per_ton": round(float(summary["yuan_per_ton"]), 2),
        "ton_per_hour": round((float(summary["total_payload_kg"]) / 1000.0) / (total_time_s / 3600.0), 3) if total_time_s > 0 else 0.0,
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
    res["hard_compliant"] = is_hard_compliant(res)
    return res


def classify_mujoco_strategy(greedy_m: Dict[str, Any], rl_m: Dict[str, Any], fast_v_thresh: float = 12.0) -> Tuple[str, str]:
    laps_g, laps_r = greedy_m["n_laps"], rl_m["n_laps"]
    sched = rl_m["schedule"]
    loads = [x[0] for x in sched]
    speeds = [x[1] for x in sched]
    min_q, max_q = min(loads), max(loads)
    mean_v, max_v, min_v = float(np.mean(speeds)), max(speeds), min(speeds)

    greedy_unsafe = (not greedy_m["safety_passed"]) or (greedy_m["max_swing_deg"] >= 25.0) or (greedy_m["n_violations"] > 0)
    if greedy_unsafe and rl_m["hard_compliant"] and max_v < fast_v_thresh:
        if laps_r > laps_g:
            return "steep_guard_plus_squeeze", f"陡坡降速护摆({mean_v:.1f}m/s)消除撞山/大摆，并多挤+{laps_r-laps_g}趟"
        return "steep_slope_safety_guard", f"陡坡主动降速({mean_v:.1f}m/s)防撞山/控摆(sw={rl_m['max_swing_deg']:.1f}° vs Greedy {greedy_m['max_swing_deg']:.1f}°)"

    if laps_r > laps_g:
        if (max_q - min_q) >= 10.0 and max_v >= fast_v_thresh:
            return "aero_speed_plus_taper", f"贴墙提速({max_v:.1f}m/s)+尾趟减载({max_q:.0f}->{min_q:.0f}kg)跨断崖多挤+{laps_r-laps_g}趟"
        elif (max_q - min_q) >= 10.0:
            return "tail_lap_taper", f"尾趟主动减载({max_q:.0f}->{min_q:.0f}kg)吃干余电多挤+{laps_r-laps_g}趟"
        elif max_v >= fast_v_thresh:
            return "aero_sweetspot_squeeze", f"贴安全墙提速({mean_v:.1f}m/s)压短悬停耗时，反直觉省电多挤+{laps_r-laps_g}趟"
        else:
            return "load_rebalance_squeeze", f"全程减载匀配({min_q:.0f}kg)跨整数趟断崖多挤+{laps_r-laps_g}趟"
    else:
        if max_v >= fast_v_thresh:
            return "aero_sweetspot_sprint", f"贴安全墙经济高速({mean_v:.1f}m/s)同时省电又省工时"
        return "matched_greedy", "已接近满载安全最优边界"


def aggregate_leaderboard(
    site_ids: List[str],
    mj_all: Dict[Tuple[str, str], Dict[str, Any]],
    strategies: List[str],
) -> Dict[str, Dict[str, Any]]:
    board = {}
    for k in strategies:
        vals = [mj_all[(sid, k)] for sid in site_ids]
        board[k] = {
            "n_sites": len(vals),
            "mean_profit_per_hour": round(float(np.mean([v["profit_per_hour"] for v in vals])), 2),
            "mean_net_profit_yuan": round(float(np.mean([v["net_profit_yuan"] for v in vals])), 2),
            "mean_yuan_per_ton": round(float(np.mean([v["yuan_per_ton"] for v in vals])), 2),
            "mean_ton_per_hour": round(float(np.mean([v["ton_per_hour"] for v in vals])), 3),
            "mean_laps": round(float(np.mean([v["n_laps"] for v in vals])), 2),
            "mean_total_kg": round(float(np.mean([v["total_kg"] for v in vals])), 1),
            "mean_end_soc_pct": round(float(np.mean([v["end_soc_pct"] for v in vals])), 2),
            "min_end_soc_pct": round(float(min(v["end_soc_pct"] for v in vals)), 2),
            "max_swing_deg": round(float(max(v["max_swing_deg"] for v in vals)), 2),
            "min_clearance_m": round(float(min(v["min_clearance_m"] for v in vals)), 2),
            "total_violations": int(sum(v["n_violations"] for v in vals)),
            "safety_3d_pass_pct": round(100.0 * float(np.mean([1.0 if v["safety_passed"] else 0.0 for v in vals])), 1),
            "soc_ge15_pct": round(100.0 * float(np.mean([1.0 if v["end_soc_pct"] >= SAFETY_SOC_FLOOR else 0.0 for v in vals])), 1),
            "hard_compliant_pct": round(100.0 * float(np.mean([1.0 if v["hard_compliant"] else 0.0 for v in vals])), 1),
        }
    return board


def run_airframe_suite(
    airframe: str,
    site_ids: List[str],
    sites_by_id: Dict[str, Dict[str, Any]],
    cache_path: pathlib.Path,
    seed_cache_path: Optional[pathlib.Path] = None,
    ppo_iters: int = 450,
) -> Dict[str, Any]:
    t_suite = time.time()
    econ = get_econ_params(airframe)
    cfg = AIRFRAME_PRESETS[airframe]
    loads: List[float] = cfg["loads"]
    speeds: List[float] = cfg["speeds"]
    human_v: float = cfg["human_std_speed"]
    full_q: float = cfg["full_load"]
    presets = [(q, v) for q in loads for v in speeds]
    fast_v_thresh = speeds[-1] - 0.3

    # [1] Load / calibrate 1-lap 500 Hz MuJoCo table
    table: Dict[Tuple[str, float, float], Dict[str, Any]] = {}
    for pth in (seed_cache_path, cache_path):
        if pth is not None and pth.exists():
            raw = json.loads(pth.read_text(encoding="utf-8"))
            for r in raw:
                if r.get("airframe", "T100S") == airframe:
                    table[(r["scene_id"], float(r["q_kg"]), float(r["v_ms"]))] = {**r, "airframe": airframe}

    needed_jobs = []
    seen_keys = set()
    for sid in site_ids:
        s = sites_by_id[sid]
        for q, v in presets:
            key = (sid, float(q), float(v))
            if key not in table and key not in seen_keys:
                needed_jobs.append((airframe, sid, float(q), float(v), NOMINAL_WIND_MS, NOMINAL_GUST_MS))
                seen_keys.add(key)
        q_emp = round(float(np.clip(s["emp_med_payload_kg"], 30.0, econ["cap_kg"])), 1)
        key_emp = (sid, q_emp, human_v)
        if key_emp not in table and key_emp not in seen_keys:
            needed_jobs.append((airframe, sid, q_emp, human_v, NOMINAL_WIND_MS, NOMINAL_GUST_MS))
            seen_keys.add(key_emp)

    print(f"\n[{airframe}] 1-lap cache hit={len(table)}, new 500 Hz probes needed={len(needed_jobs)} (max_workers={MAX_WORKERS})...", flush=True)
    if needed_jobs:
        t0 = time.time()
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(MAX_WORKERS, len(needed_jobs))) as ex:
            for r in ex.map(probe_mujoco_1lap, needed_jobs):
                table[(r["scene_id"], float(r["q_kg"]), float(r["v_ms"]))] = r
        print(f"  -> [{airframe}] Calibrated {len(needed_jobs)} new 1-lap points in {time.time()-t0:.1f}s", flush=True)

    # Check if any site has 0 safe presets in default speeds; if so, add slower fallback 7.5 m/s
    fallback_jobs = []
    site_extra_presets: Dict[str, List[Tuple[float, float]]] = {}
    for sid in site_ids:
        n_ok = sum(
            1 for q, v in presets
            if table[(sid, q, v)]["ok"] and table[(sid, q, v)]["swing_deg"] < 23.0 and table[(sid, q, v)]["min_clearance_m"] > 2.0
        )
        if n_ok == 0:
            print(f"  [WARN] {airframe} {sid} has 0 safe presets in {speeds}, probing fallback 7.5 m/s!", flush=True)
            site_extra_presets[sid] = []
            for q in loads:
                for v_fb in (7.5, 6.0):
                    if (sid, q, v_fb) not in table:
                        fallback_jobs.append((airframe, sid, q, v_fb, NOMINAL_WIND_MS, NOMINAL_GUST_MS))
                    site_extra_presets[sid].append((q, v_fb))
    if fallback_jobs:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(MAX_WORKERS, len(fallback_jobs))) as ex:
            for r in ex.map(probe_mujoco_1lap, fallback_jobs):
                table[(r["scene_id"], float(r["q_kg"]), float(r["v_ms"]))] = r

    cache_path.write_text(json.dumps(list(table.values()), indent=2), encoding="utf-8")

    # [2] Plan baselines + Exact DP + Neural PPO with exact LiPo knee sag
    site_soc_floors: Dict[str, float] = {sid: BASE_PLAN_SOC_FLOOR for sid in site_ids}
    site_excluded: Dict[str, Set[Tuple[float, float]]] = {sid: set() for sid in site_ids}

    nom_kwh = float(econ["nominal_kwh"])
    schedules: Dict[str, Dict[str, List[Tuple[float, float]]]] = {}
    for sid in site_ids:
        s = sites_by_id[sid]
        q_emp = round(float(np.clip(s["emp_med_payload_kg"], 30.0, econ["cap_kg"])), 1)
        n_emp = max(1, min(MAX_LAPS, int(round(float(s["emp_mean_laps"])))))
        sc_emp = []
        soc = START_SOC
        for _ in range(n_emp):
            rec = table[(sid, q_emp, human_v)]
            dsoc = lap_dsoc_exact(rec["e_wh"], soc, nom_kwh)
            if soc - dsoc < 10.0 and len(sc_emp) >= 1:
                break
            sc_emp.append((q_emp, human_v))
            soc -= dsoc

        # HumanGreedy: always full_q at human_v, stopping before < 15.5% using exact LiPo knee
        sc_grd = []
        soc = START_SOC
        rec_g = table[(sid, full_q, human_v)]
        for _ in range(MAX_LAPS):
            dsoc = lap_dsoc_exact(rec_g["e_wh"], soc, nom_kwh)
            if soc - dsoc < SAFETY_SOC_FLOOR + 0.5:
                break
            sc_grd.append((full_q, human_v))
            soc -= dsoc
        if not sc_grd:
            sc_grd = [(full_q, human_v)]

        site_presets = presets + site_extra_presets.get(sid, [])
        sc_f3g, _ = solve_dp_table(
            sid, table, econ, site_presets, objective="profit_per_hour",
            soc_floor=site_soc_floors[sid], excluded_presets=site_excluded[sid],
        )
        sc_bat, _ = solve_dp_table(
            sid, table, econ, site_presets, objective="sortie_profit",
            soc_floor=site_soc_floors[sid], excluded_presets=site_excluded[sid],
        )
        schedules[sid] = {
            "RealPilot_Replay": sc_emp,
            "HumanGreedy_FullLoad": sc_grd,
            "RL_Field3Gear_Hourly": sc_f3g,
            "RL_Field3Gear_PerBattery": sc_bat,
        }

    # Train Neural PPO across all site_ids (using unified 9 presets, plus any fallback if needed)
    all_ppo_presets = list(presets)
    for ex_list in site_extra_presets.values():
        for pair in ex_list:
            if pair not in all_ppo_presets:
                all_ppo_presets.append(pair)

    _, ppo_rollout, ppo_out, ppo_meta = train_discrete_ppo(
        site_ids, sites_by_id, table, econ, all_ppo_presets,
        full_load=full_q, human_std_speed=human_v,
        site_soc_floors=site_soc_floors, site_excluded=site_excluded,
        n_iters=ppo_iters, seed=42,
    )
    print(f"  -> [{airframe}] PPO trained in {ppo_meta['train_wall_s']}s | best_mean_pph={ppo_meta['best_mean_pph']} RMB/h", flush=True)
    for sid in site_ids:
        schedules[sid]["PPO_Neural_RL"] = ppo_out[sid][0]

    # [3] Full End-to-End 500 Hz MuJoCo 3D Multi-Lap Replay
    strategies = ["RealPilot_Replay", "HumanGreedy_FullLoad", "PPO_Neural_RL", "RL_Field3Gear_Hourly"]
    replay_jobs = [
        (airframe, sid, k, schedules[sid][k], NOMINAL_WIND_MS, NOMINAL_GUST_MS)
        for sid in site_ids for k in strategies
    ]
    print(f"[{airframe}] Running FULL 500 Hz MuJoCo 3D Replay ({len(replay_jobs)} sorties, max_workers={MAX_WORKERS})...", flush=True)
    t1 = time.time()
    mj_all: Dict[Tuple[str, str], Dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(MAX_WORKERS, len(replay_jobs))) as ex:
        for r in ex.map(replay_mujoco_full, replay_jobs):
            mj_all[(r["scene_id"], r["strategy"])] = r
    print(f"  -> [{airframe}] Completed {len(replay_jobs)} 500 Hz 3D sorties in {time.time()-t1:.1f}s", flush=True)

    # [3b] Closed-Loop Hard-Compliance Audit & Auto-Repair for BOTH RL_Field3Gear_Hourly and PPO_Neural_RL!
    repairs_log: List[Dict[str, Any]] = []
    for round_idx in range(1, 5):
        fix_jobs = []
        for sid in site_ids:
            for strat in ("RL_Field3Gear_Hourly", "PPO_Neural_RL"):
                m = mj_all[(sid, strat)]
                if is_hard_compliant(m):
                    continue
                reason = []
                if m["end_soc_pct"] < SAFETY_SOC_FLOOR:
                    deficit = SAFETY_SOC_FLOOR - m["end_soc_pct"]
                    site_soc_floors[sid] = round(site_soc_floors[sid] + max(1.0, deficit + 0.8), 2)
                    reason.append(f"end_soc={m['end_soc_pct']:.2f}%->floor={site_soc_floors[sid]:.2f}%")
                if (not m["safety_passed"]) or m["n_violations"] > 0 or m["max_swing_deg"] >= 25.0:
                    # Exclude the fastest preset used in this schedule
                    max_v_used = max(x[1] for x in m["schedule"])
                    for q, v in m["schedule"]:
                        if v >= max_v_used - 1e-6:
                            site_excluded[sid].add((float(q), float(v)))
                    reason.append(f"3D_unsafe(sw={m['max_swing_deg']:.1f},viol={m['n_violations']})->excl_v>={max_v_used}")

                site_presets = presets + site_extra_presets.get(sid, [])
                if strat == "RL_Field3Gear_Hourly":
                    new_sc, _ = solve_dp_table(
                        sid, table, econ, site_presets, objective="profit_per_hour",
                        soc_floor=site_soc_floors[sid], excluded_presets=site_excluded[sid],
                    )
                else:
                    new_sc, _, _ = ppo_rollout(sid, deterministic=True)
                    if not new_sc:
                        new_sc, _ = solve_dp_table(
                            sid, table, econ, site_presets, objective="profit_per_hour",
                            soc_floor=site_soc_floors[sid], excluded_presets=site_excluded[sid],
                        )
                schedules[sid][strat] = new_sc
                fix_jobs.append((airframe, sid, strat, new_sc, NOMINAL_WIND_MS, NOMINAL_GUST_MS))
                repairs_log.append({
                    "round": round_idx, "airframe": airframe, "site_id": sid, "strategy": strat,
                    "reason": "; ".join(reason), "old_end_soc": m["end_soc_pct"],
                    "old_swing": m["max_swing_deg"], "new_schedule": [[q, v] for q, v in new_sc],
                })
        if not fix_jobs:
            break
        print(f"  -> [{airframe}] Hard-compliance audit round {round_idx}: re-verifying {len(fix_jobs)} repaired schedules in 500 Hz MuJoCo...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(MAX_WORKERS, len(fix_jobs))) as ex:
            for r in ex.map(replay_mujoco_full, fix_jobs):
                mj_all[(r["scene_id"], r["strategy"])] = r

    # Summarize leaderboard & per-site breakdown
    leaderboard = aggregate_leaderboard(site_ids, mj_all, strategies)
    print(f"\n=== [{airframe}] VERIFIED 500 Hz MUJOCO 3D LEADERBOARD ({len(site_ids)} SITES) ===", flush=True)
    for k in strategies:
        a = leaderboard[k]
        print(
            f"  {k:22s} | {a['mean_profit_per_hour']:6.2f} RMB/h | {a['mean_net_profit_yuan']:6.2f} RMB/bat | "
            f"{a['mean_yuan_per_ton']:5.1f} RMB/t | laps={a['mean_laps']:.2f} | endSoC={a['mean_end_soc_pct']:4.1f}% (min {a['min_end_soc_pct']:4.1f}%) | "
            f"SoC>=15%:{a['soc_ge15_pct']:5.1f}% | safe3D:{a['safety_3d_pass_pct']:5.1f}% | maxSw={a['max_swing_deg']:5.1f}° | hardOK:{a['hard_compliant_pct']:5.1f}%",
            flush=True,
        )

    per_site = []
    mech_counts: Dict[str, int] = {}
    for sid in site_ids:
        s = sites_by_id[sid]
        m_emp = mj_all[(sid, "RealPilot_Replay")]
        m_grd = mj_all[(sid, "HumanGreedy_FullLoad")]
        m_ppo = mj_all[(sid, "PPO_Neural_RL")]
        m_rl = mj_all[(sid, "RL_Field3Gear_Hourly")]
        mech_code, mech_desc = classify_mujoco_strategy(m_grd, m_rl, fast_v_thresh=fast_v_thresh)
        mech_counts[mech_code] = mech_counts.get(mech_code, 0) + 1
        gain_vs_grd = round(m_rl["profit_per_hour"] - m_grd["profit_per_hour"], 2)
        gain_pct_grd = round(100.0 * gain_vs_grd / max(abs(m_grd["profit_per_hour"]), 1.0), 1)
        gain_vs_emp = round(m_rl["profit_per_hour"] - m_emp["profit_per_hour"], 2)
        gain_pct_emp = round(100.0 * gain_vs_emp / max(abs(m_emp["profit_per_hour"]), 1.0), 1)
        row = {
            "site_id": sid,
            "slope_bin": s["slope_bin"],
            "d_m": round(float(s["d_m"]), 1),
            "dh_m": round(float(s["dh_m"]), 1),
            "slope_far_deg": round(float(s["slope_far_deg"]), 1),
            "emp_n_sorties": int(s["emp_n_battery_sorties"]),
            "emp_mean_laps": round(float(s["emp_mean_laps"]), 2),
            "emp_med_payload_kg": round(float(s["emp_med_payload_kg"]), 1),
            "emp_mean_end_soc": round(float(s["emp_mean_end_soc"]), 1),
            "plan_soc_floor_used": site_soc_floors[sid],
            "mujoco_real_pilot": m_emp,
            "mujoco_human_greedy": m_grd,
            "mujoco_ppo": m_ppo,
            "mujoco_rl_field3gear": m_rl,
            "gain_pph_vs_greedy": gain_vs_grd,
            "gain_pct_vs_greedy": gain_pct_grd,
            "gain_pph_vs_real": gain_vs_emp,
            "gain_pct_vs_real": gain_pct_emp,
            "gain_bat_vs_greedy": round(m_rl["net_profit_yuan"] - m_grd["net_profit_yuan"], 2),
            "mechanism_code": mech_code,
            "mechanism_desc": mech_desc,
        }
        per_site.append(row)
        print(
            f"  [{airframe}] {sid} ({s['slope_bin']:6s} d={s['d_m']:5.1f} dh={s['dh_m']:+6.1f}) | "
            f"Real:{m_emp['profit_per_hour']:6.1f}({m_emp['n_laps']}L,{m_emp['end_soc_pct']:4.1f}%) | "
            f"Grd:{m_grd['profit_per_hour']:6.1f}({m_grd['n_laps']}L,{m_grd['end_soc_pct']:4.1f}%,ok={m_grd['hard_compliant']}) | "
            f"PPO:{m_ppo['profit_per_hour']:6.1f}({m_ppo['n_laps']}L,{m_ppo['end_soc_pct']:4.1f}%,ok={m_ppo['hard_compliant']}) | "
            f"RL:{m_rl['profit_per_hour']:6.1f}({m_rl['n_laps']}L,{m_rl['end_soc_pct']:4.1f}%,sw={m_rl['max_swing_deg']:4.1f}°,ok={m_rl['hard_compliant']}) | "
            f"vsGrd:{gain_vs_grd:+6.1f}({gain_pct_grd:+5.1f}%) | {mech_code}",
            flush=True,
        )

    return {
        "airframe": airframe,
        "suite_wall_s": round(time.time() - t_suite, 1),
        "econ_params": econ,
        "field_presets": {"loads_kg": loads, "speeds_ms": speeds, "human_std_speed_ms": human_v},
        "ppo_meta": ppo_meta,
        "repairs_log": repairs_log,
        "mechanism_counts": mech_counts,
        "mujoco_3d_leaderboard": leaderboard,
        "per_site_verified": per_site,
        "schedules": {sid: {k: [[q, v] for q, v in sc] for k, sc in d.items()} for sid, d in schedules.items()},
    }


def main():
    t_all = time.time()
    manifest = site_library.load_site_manifest()
    all_sites = manifest["sites"] if isinstance(manifest, dict) and "sites" in manifest else manifest
    sites_by_id = {s["site_id"]: s for s in all_sites}
    all_20_ids = [s["site_id"] for s in all_sites]
    total_emp_sorties = sum(int(s["emp_n_battery_sorties"]) for s in all_sites)
    print(f"Loaded {len(all_20_ids)} Zhushan real sites ({total_emp_sorties} historical sorties).", flush=True)

    # Part 1 & 2: Full 20-site T100S 500 Hz MuJoCo RL Discovery & 100% Hard-Compliance Verification
    t100s_res = run_airframe_suite(
        airframe="T100S",
        site_ids=all_20_ids,
        sites_by_id=sites_by_id,
        cache_path=OUT_DIR / "mujoco_1lap_table_20sites_T100S.json",
        seed_cache_path=PREV_8SITE_CACHE,
        ppo_iters=450,
    )

    # Part 3: Cross-Airframe Generalization (T100 vs T100S) on the 4 requested high-gain sites
    t100_res = run_airframe_suite(
        airframe="T100",
        site_ids=T100_GENERALIZATION_SITES,
        sites_by_id=sites_by_id,
        cache_path=OUT_DIR / "mujoco_1lap_table_4sites_T100.json",
        seed_cache_path=None,
        ppo_iters=350,
    )

    # Side-by-side T100S vs T100 comparison on the 4 sites
    t100s_by_sid = {r["site_id"]: r for r in t100s_res["per_site_verified"]}
    t100_by_sid = {r["site_id"]: r for r in t100_res["per_site_verified"]}
    cross_airframe_cmp = []
    for sid in T100_GENERALIZATION_SITES:
        r_s = t100s_by_sid[sid]
        r_t = t100_by_sid[sid]
        cross_airframe_cmp.append({
            "site_id": sid,
            "slope_bin": r_s["slope_bin"],
            "d_m": r_s["d_m"],
            "dh_m": r_s["dh_m"],
            "T100S": {
                "greedy_pph": r_s["mujoco_human_greedy"]["profit_per_hour"],
                "rl_pph": r_s["mujoco_rl_field3gear"]["profit_per_hour"],
                "ppo_pph": r_s["mujoco_ppo"]["profit_per_hour"],
                "gain_pph_vs_greedy": r_s["gain_pph_vs_greedy"],
                "gain_pct_vs_greedy": r_s["gain_pct_vs_greedy"],
                "greedy_laps": r_s["mujoco_human_greedy"]["n_laps"],
                "rl_laps": r_s["mujoco_rl_field3gear"]["n_laps"],
                "rl_end_soc_pct": r_s["mujoco_rl_field3gear"]["end_soc_pct"],
                "rl_max_swing_deg": r_s["mujoco_rl_field3gear"]["max_swing_deg"],
                "rl_hard_compliant": r_s["mujoco_rl_field3gear"]["hard_compliant"],
                "rl_schedule": r_s["mujoco_rl_field3gear"]["schedule"],
                "mechanism_code": r_s["mechanism_code"],
                "mechanism_desc": r_s["mechanism_desc"],
            },
            "T100": {
                "greedy_pph": r_t["mujoco_human_greedy"]["profit_per_hour"],
                "rl_pph": r_t["mujoco_rl_field3gear"]["profit_per_hour"],
                "ppo_pph": r_t["mujoco_ppo"]["profit_per_hour"],
                "gain_pph_vs_greedy": r_t["gain_pph_vs_greedy"],
                "gain_pct_vs_greedy": r_t["gain_pct_vs_greedy"],
                "greedy_laps": r_t["mujoco_human_greedy"]["n_laps"],
                "rl_laps": r_t["mujoco_rl_field3gear"]["n_laps"],
                "rl_end_soc_pct": r_t["mujoco_rl_field3gear"]["end_soc_pct"],
                "rl_max_swing_deg": r_t["mujoco_rl_field3gear"]["max_swing_deg"],
                "rl_hard_compliant": r_t["mujoco_rl_field3gear"]["hard_compliant"],
                "rl_schedule": r_t["mujoco_rl_field3gear"]["schedule"],
                "mechanism_code": r_t["mechanism_code"],
                "mechanism_desc": r_t["mechanism_desc"],
            },
        })

    # Bonus: Gusty-wind (4.0 m/s + 1.0 m/s gust) robustness stress test on top 4 T100S gain sites
    top4_t100s = sorted(t100s_res["per_site_verified"], key=lambda x: -x["gain_pph_vs_greedy"])[:4]
    stress_jobs = []
    for r in top4_t100s:
        sid = r["site_id"]
        stress_jobs.append(("T100S", sid, "HumanGreedy_Wind4ms", [tuple(x) for x in t100s_res["schedules"][sid]["HumanGreedy_FullLoad"]], STRESS_WIND_MS, STRESS_GUST_MS))
        stress_jobs.append(("T100S", sid, "RL_Field3Gear_Wind4ms", [tuple(x) for x in t100s_res["schedules"][sid]["RL_Field3Gear_Hourly"]], STRESS_WIND_MS, STRESS_GUST_MS))
    print(f"\n[Wind Stress] Running 4.0m/s + 1.0m/s gust 500 Hz MuJoCo test ({len(stress_jobs)} runs)...", flush=True)
    stress_results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(MAX_WORKERS, len(stress_jobs))) as ex:
        for res in ex.map(replay_mujoco_full, stress_jobs):
            stress_results.append(res)
            print(
                f"  [Wind 4m/s] {res['scene_id']} {res['strategy']:22s} | {res['profit_per_hour']:6.2f} RMB/h | "
                f"laps={res['n_laps']} | endSoC={res['end_soc_pct']:4.1f}% | sw={res['max_swing_deg']:4.1f}° | ok={res['hard_compliant']}",
                flush=True,
            )

    # Hard assertion summary
    rl_20_ok = sum(1 for r in t100s_res["per_site_verified"] if r["mujoco_rl_field3gear"]["hard_compliant"])
    ppo_20_ok = sum(1 for r in t100s_res["per_site_verified"] if r["mujoco_ppo"]["hard_compliant"])
    t100_rl_ok = sum(1 for r in t100_res["per_site_verified"] if r["mujoco_rl_field3gear"]["hard_compliant"])
    t100_ppo_ok = sum(1 for r in t100_res["per_site_verified"] if r["mujoco_ppo"]["hard_compliant"])

    # Also compute slope-bin stratified summary across all 20 sites
    by_slope_bin: Dict[str, Any] = {}
    for sb in ["<15°", "15-25°", "25-35°", ">35°"]:
        sub = [r for r in t100s_res["per_site_verified"] if r["slope_bin"] == sb]
        if not sub:
            continue
        by_slope_bin[sb] = {
            "n_sites": len(sub),
            "real_pph": round(float(np.mean([r["mujoco_real_pilot"]["profit_per_hour"] for r in sub])), 2),
            "greedy_pph": round(float(np.mean([r["mujoco_human_greedy"]["profit_per_hour"] for r in sub])), 2),
            "ppo_pph": round(float(np.mean([r["mujoco_ppo"]["profit_per_hour"] for r in sub])), 2),
            "rl_pph": round(float(np.mean([r["mujoco_rl_field3gear"]["profit_per_hour"] for r in sub])), 2),
            "gain_pph_vs_greedy": round(float(np.mean([r["gain_pph_vs_greedy"] for r in sub])), 2),
            "greedy_hard_ok_pct": round(100.0 * float(np.mean([1.0 if r["mujoco_human_greedy"]["hard_compliant"] else 0.0 for r in sub])), 1),
            "rl_hard_ok_pct": round(100.0 * float(np.mean([1.0 if r["mujoco_rl_field3gear"]["hard_compliant"] else 0.0 for r in sub])), 1),
        }

    out_payload = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_wall_s": round(time.time() - t_all, 1),
        "n_sites_total": len(all_20_ids),
        "total_historical_sorties": total_emp_sorties,
        "physics_upgrade": {
            "lipo_sag_model": "Exact MuJoCo V5 piecewise-linear LiPo knee (20.4 Wh/pp above 55% SoC, 18.0 Wh/pp below 55% SoC via v5_wh_to_soc_drop)",
            "base_plan_soc_floor_pct": BASE_PLAN_SOC_FLOOR,
            "hard_safety_redlines": {
                "safety_passed": True,
                "n_violations": 0,
                "max_swing_deg_lt": 25.0,
                "end_soc_pct_ge": SAFETY_SOC_FLOOR,
            },
        },
        "hard_compliance_summary": {
            "T100S_20sites_RL_Field3Gear": f"{rl_20_ok}/{len(all_20_ids)}",
            "T100S_20sites_PPO_Neural_RL": f"{ppo_20_ok}/{len(all_20_ids)}",
            "T100_4sites_RL_Field3Gear": f"{t100_rl_ok}/{len(T100_GENERALIZATION_SITES)}",
            "T100_4sites_PPO_Neural_RL": f"{t100_ppo_ok}/{len(T100_GENERALIZATION_SITES)}",
        },
        "econ_params_T100S": t100s_res["econ_params"],
        "field_presets_T100S": t100s_res["field_presets"],
        "ppo_meta_T100S": t100s_res["ppo_meta"],
        "repairs_log_T100S": t100s_res["repairs_log"],
        "mechanism_counts_20sites": t100s_res["mechanism_counts"],
        "by_slope_bin_20sites": by_slope_bin,
        "mujoco_3d_leaderboard_20sites": t100s_res["mujoco_3d_leaderboard"],
        "per_site_verified_20sites": t100s_res["per_site_verified"],
        "wind_stress_test_T100S": stress_results,
        "cross_airframe_T100_vs_T100S": {
            "sites": T100_GENERALIZATION_SITES,
            "econ_params_T100": t100_res["econ_params"],
            "field_presets_T100": t100_res["field_presets"],
            "ppo_meta_T100": t100_res["ppo_meta"],
            "repairs_log_T100": t100_res["repairs_log"],
            "mujoco_3d_leaderboard_T100_4sites": t100_res["mujoco_3d_leaderboard"],
            "side_by_side_comparison": cross_airframe_cmp,
            "per_site_verified_T100": t100_res["per_site_verified"],
        },
    }

    out_path = OUT_DIR / "results_20sites_500hz.json"
    out_path.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {time.time()-t_all:.1f}s! SAVED: {out_path}", flush=True)
    print("HARD COMPLIANCE SUMMARY:", json.dumps(out_payload["hard_compliance_summary"]), flush=True)


if __name__ == "__main__":
    main()
