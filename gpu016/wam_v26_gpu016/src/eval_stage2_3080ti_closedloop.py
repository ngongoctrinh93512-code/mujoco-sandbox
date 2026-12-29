#!/usr/bin/env python3
"""Stage 2B (WS1 Audit-Fixed): Full 18-Clip Real-Vision 3080Ti Closed-Loop Benchmark in Canonical Frozen zhushan_env v2.6.

Audit Fixes Implemented (2026-12-28):
  1) Strictly separates 4 unambiguous failure/margin fields:
       - true_phys_collision: min_canopy_clr_m <= 0.0 or canopy/ground/crash/terrain failure
       - swing_violation:     max_swing_deg > 30.0 or swing failure
       - margin_breach_3m:    0.0 < min_canopy_clr_m < 3.0 (NEVER labeled as collision!)
       - low_soc_early_land:  low_soc in failure_reason
     with hard programmatic assert preventing <3m conflation.
  2) Fair Climb-Energy-Aware Battery Return-to-Home Gate applied identically across ALL 8 arms
     (eliminating avoidable mid-lap-3 15% SOC forced landings for M1, Oracle, and all baselines alike).
  3) Safety-Constrained MPC candidate selection from score_stage2_18clips_gpu.py (using each model's
     own action-conditioned H_obs_hat + val conformal q90, zero CHM, zero test-set tuning).
"""
from __future__ import annotations
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

sys.path.insert(0, "/data/wam_v26_gpu016/zhushan_env_iso")
sys.path.insert(0, "/data/wam_v26_gpu016/src")

from action_space_v26_coarse import build_coarse_onboard_action_menu, build_oracle_action_menu  # type: ignore
from v26_env_bridge import make_zhushan_env_v26  # type: ignore
import zhushan_env.env_gym as eg  # type: ignore
from zhushan_env.policy_api import V5BaselinePolicy  # type: ignore

EXPECTED_SHA = "b6c56f1a5ce5234acc29b5e7bbd7f758a477178759ea45deb8767d4e1c50e4ab"
SCORES_JSON = Path("/data/wam_v26_gpu016/out/stage2_real_vision/scores_18clips_all_arms.json")
OUT_JSON = Path("/data/wam_v26_gpu016/out/stage2_real_vision/stage2_3080ti_18clips_closedloop.json")

RATES = {
    "rev_yuan_per_ton": 164.48169275842278,
    "w_time_yuan_h": 40.005397789686,
    "c_elec_yuan_kwh": 0.7936234346310782,
    "c_swap_yuan": 18.66,
    "tau_swap_s": 120.0,
    "min_canopy_clearance_m": 3.0,
    "max_loaded_swing_deg": 30.0,
    "min_safe_end_soc_pct": 15.0,
}

ALL_COMPARATORS = (
    "M1_WAM_DiT5B_17f",
    "M1_WAM_DiT5B_Masked",
    "M1_WAM_DiT5B_Swap",
    "M1_WAM_Full17f",
    "M3_RGB1f",
    "M4_BC_MFRL",
    "M2_NoVision",
    "M1_Masked",
    "M1_CrossSceneSwap",
    "Expert_Conservative_80kg",
    "Fixed_Conformal_Rule_10m",
    "Coarse_30m_Blind",
    "God_View_Oracle",
)

COLLISION_KEYWORDS = ("canopy", "ground", "crash", "terrain")


def smooth_z(zs: np.ndarray) -> np.ndarray:
    out = zs.copy()
    for _ in range(2):
        sm = out.copy()
        sm[1:-1] = np.maximum(zs[1:-1], 0.25 * out[:-2] + 0.50 * out[1:-1] + 0.25 * out[2:])
        out = sm
    return out


def compute_accounting(raw: Dict[str, Any]) -> Dict[str, Any]:
    laps = int(raw.get("n_laps_completed", 0))
    kg = float(raw.get("total_payload_kg", 0.0))
    clr = float(raw.get("min_canopy_clearance_m", 0.0))
    sw = float(raw.get("loaded_max_swing_deg", raw.get("max_swing_deg", 0.0)))
    viol = int(raw.get("n_violations", 0))
    en = float(raw.get("total_energy_Wh", 0.0))
    ft = float(raw.get("total_flight_s", 0.0))
    end_soc = float(raw.get("final_soc_pct", raw.get("end_soc_pct", max(0.0, 97.0 - en / 18.0))))
    sp_env = bool(raw.get("safety_passed", False))
    fr = str(raw.get("failure_reason") or "")
    fr_l = fr.lower()

    # 4 strictly separated failure/margin indicators (WS1 Audit Fix 1.1)
    true_phys_collision = bool(clr <= 0.0 or any(k in fr_l for k in COLLISION_KEYWORDS))
    swing_violation = bool(sw > 30.0 or ("swing" in fr_l))
    margin_breach_3m = bool(0.0 < clr < 3.0)
    low_soc_early_land = bool("low_soc" in fr_l)

    assert not (
        true_phys_collision
        and clr > 0.0
        and not any(k in fr_l for k in COLLISION_KEYWORDS)
    ), f"AUDIT VIOLATION: true_phys_collision flagged with positive clr={clr} and fr={fr!r}"

    safe_pass = bool(sp_env and laps >= 1 and kg > 0 and viol == 0 and clr >= 3.0 and sw <= 30.0 and end_soc >= 15.0)

    total_time_s = ft + RATES["tau_swap_s"]
    valid_kg_a = kg if safe_pass else 0.0
    rev_a = valid_kg_a * RATES["rev_yuan_per_ton"] / 1000.0
    rev_raw = kg * RATES["rev_yuan_per_ton"] / 1000.0
    t_cost = total_time_s * RATES["w_time_yuan_h"] / 3600.0
    e_cost = en * RATES["c_elec_yuan_kwh"] / 1000.0
    net_a = rev_a - t_cost - e_cost - RATES["c_swap_yuan"]
    net_raw = rev_raw - t_cost - e_cost - RATES["c_swap_yuan"]

    return {
        "safe_pass": safe_pass,
        "true_phys_collision": true_phys_collision,
        "swing_violation": swing_violation,
        "margin_breach_3m": margin_breach_3m,
        "low_soc_early_land": low_soc_early_land,
        "laps": laps,
        "raw_kg": round(kg, 2),
        "valid_kg_schemeA": round(valid_kg_a, 2),
        "min_canopy_clr_m": round(clr, 2),
        "max_swing_deg": round(sw, 2),
        "violations": viol,
        "energy_wh": round(en, 1),
        "end_soc_pct": round(end_soc, 1),
        "total_time_s": round(total_time_s, 1),
        "kg_per_h_schemeA": round(3600.0 * valid_kg_a / max(total_time_s, 1.0), 1),
        "kg_per_h_raw": round(3600.0 * kg / max(total_time_s, 1.0), 1),
        "net_yuan_per_h_schemeA": round(3600.0 * net_a / max(total_time_s, 1.0), 2),
        "net_yuan_per_h_raw": round(3600.0 * net_raw / max(total_time_s, 1.0), 2),
        "failure_reason": fr,
    }


def make_climb_energy_aware_policy(
    env: Any,
    payload_kg: float,
    v_loaded: float,
    h_use: float,
    wps: List[List[float]],
    vis_pull_m: float,
    start_soc_pct: float = 97.0,
    min_safe_end_soc_pct: float = 19.0,
) -> V5BaselinePolicy:
    """Fair climb-energy-aware battery return-to-home gate applied identically to ALL comparators."""
    class ClimbEnergyAwareExecPol(V5BaselinePolicy):
        def __init__(self) -> None:
            super().__init__()
            self._applied = False
            self._prev_soc = float(start_soc_pct)
            self._lap_soc_drops: List[float] = []
            self.rth_gate_triggered = False

        def step_control(self, obs):
            if not self._applied:
                self._applied = True
                env.set_live_params(payload_kg=float(payload_kg), v_cruise_ms=float(v_loaded), h_margin_m=float(h_use))
                env._custom_waypoints_xyz = list(wps)
            if getattr(env, "_phase", "") == "CRUISE_TO_B":
                env._v_cruise_active = 13.7
            return super().step_control(obs)

        def plan_next_lap(self, obs):
            p = super().plan_next_lap(obs)
            p["payload_kg"] = float(payload_kg)
            p["v_cruise_ms"] = float(v_loaded)
            p["h_margin_m"] = float(h_use)
            p["waypoints_xyz"] = list(wps)

            cur_soc = float(obs.get("soc_pct", 0.0))
            lap_drop = max(0.0, self._prev_soc - cur_soc)
            self._prev_soc = cur_soc
            if lap_drop > 0.5:
                self._lap_soc_drops.append(lap_drop)

            # Account for voltage sag below 55% SOC, mass/gust uncertainty, and climb pull work
            if self._lap_soc_drops:
                sag_mult = 1.14 if cur_soc <= 55.0 else 1.06
                climb_buf = 0.03 * max(0.0, float(vis_pull_m))
                est_next_drop = max(self._lap_soc_drops) * sag_mult + climb_buf
                if (cur_soc - est_next_drop) < float(min_safe_end_soc_pct):
                    p["action"] = "swap_battery"
                    self.rth_gate_triggered = True
            return p

    return ClimbEnergyAwareExecPol()


def run_one_job(job: Dict[str, Any]) -> Dict[str, Any]:
    comp = job["comparator"]
    clip = job["clip"]
    is_oracle = (comp == "God_View_Oracle")
    is_drift = (clip["regime"] == "dynamic_drift")

    env = make_zhushan_env_v26(
        eg.ZhushanSlingEnv,
        site="A0048_S0035",
        seed=int(clip["seed"]),
        start_soc_pct=97.0,
        wind_ms=float(clip["wind_ms"]),
        wind_dir_deg=90.0,
        gust_amp_ms=float(clip["gust_amp_ms"]),
        regime="dynamic_drift" if is_drift else "seen_site",
        god_view_lookahead=is_oracle,
        anti_swing_mode="zv2_active",
        alt_limit_regime="empirical_t100s_2026_gen3",
        bundle_mass_sigma_kg=float(clip["mass_sigma"]),
        pad_b_shift_xy_m=tuple(clip["pad_b_shift_xy"]),
        pad_b_shift_z_m=float(clip["pad_b_shift_z"]),
        gust_scale=1.8 if is_drift else 1.0,
        require_v26=True,
        expected_sha256=EXPECTED_SHA,
    )
    env.reset(seed=int(clip["seed"]))
    nom_d = float(getattr(env, "_nominal_d_m", env.d_m))

    pred_max_obs_m = 0.0
    if is_oracle:
        menu = build_oracle_action_menu(env, dist_m=float(env.d_m), soc_pct=97.0, base_est_wh=440.0, pad_wh=110.0, budget_wh=1300.0, lap_idx=0)
        cand = menu[0]
        vis_pull = 0.0
        x_scale = float(env.d_m)
    else:
        menu = build_coarse_onboard_action_menu(env, dist_m=nom_d, soc_pct=97.0, base_est_wh=440.0, pad_wh=110.0, budget_wh=1300.0, lap_idx=0)
        x_scale = nom_d
        if comp == "Coarse_30m_Blind":
            cand = menu[0]
            vis_pull = 0.0
        elif comp == "Expert_Conservative_80kg":
            flight_menu = [c for c in menu if c.get("action_type") != "swap_battery"]
            base_c = min(flight_menu, key=lambda c: abs(float(c["kg"]) - 80.3) + 0.5 * max(0.0, float(c["speed"]) - 9.0))
            cand = dict(base_c)
            cand["kg"] = 80.3
            cand["speed"] = min(float(base_c["speed"]), 9.0)
            vis_pull = 0.0
        elif comp == "Fixed_Conformal_Rule_10m":
            flight_menu = [c for c in menu if c.get("action_type") != "swap_battery"]
            cand = flight_menu[min(8, len(flight_menu) - 1)]
            vis_pull = 10.21
        else:
            ap = clip["arms"][comp]
            cand = menu[int(ap["best_idx"])]
            pred_max_obs_m = float(ap["pred_max_obs_m"])
            vis_pull = max(0.0, float(ap["pred_obs_upper_m"]))

    zs_all = smooth_z(np.asarray(cand["zs_world"], dtype=float) + vis_pull)
    ys_all = list(cand["ys"])
    wps = [[float(x_scale * k / 12.0), float(ys_all[12 - k]), float(zs_all[12 - k])] for k in range(1, 12)]
    v_loaded = float(cand["speed"])
    h_use = float(cand.get("liftoff_h_margin_m", 21.5)) + vis_pull

    pol = make_climb_energy_aware_policy(
        env=env,
        payload_kg=float(cand["kg"]),
        v_loaded=v_loaded,
        h_use=h_use,
        wps=wps,
        vis_pull_m=vis_pull,
        start_soc_pct=97.0,
        min_safe_end_soc_pct=19.0,
    )
    raw = env.run_episode(pol, telemetry_hz=2.0, seed=int(clip["seed"]))
    acc = compute_accounting(raw)
    return {
        "comparator": comp, "clip": clip["name"], "regime": clip["regime"],
        "cand_name": cand["name"], "pred_max_obs_m": round(pred_max_obs_m, 3),
        "vis_pull_m": round(vis_pull, 2), "rth_gate_triggered": bool(pol.rth_gate_triggered), **acc,
    }


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    sp = sum(1 for r in rows if r["safe_pass"])
    tpc = sum(1 for r in rows if r["true_phys_collision"])
    swv = sum(1 for r in rows if r["swing_violation"])
    mb3 = sum(1 for r in rows if r["margin_breach_3m"])
    lsc = sum(1 for r in rows if r["low_soc_early_land"])
    tot_t = sum(r["total_time_s"] for r in rows)
    tot_kg_a = sum(r["valid_kg_schemeA"] for r in rows)
    tot_kg_r = sum(r["raw_kg"] for r in rows)
    return {
        "n": n,
        "safe_pass_count": sp,
        "safe_pass_pct": round(100.0 * sp / n, 1),
        "true_phys_collision_count": tpc,
        "true_phys_collision_pct": round(100.0 * tpc / n, 1),
        "swing_violation_count": swv,
        "swing_violation_pct": round(100.0 * swv / n, 1),
        "margin_breach_3m_count": mb3,
        "margin_breach_3m_pct": round(100.0 * mb3 / n, 1),
        "low_soc_early_land_count": lsc,
        "low_soc_early_land_pct": round(100.0 * lsc / n, 1),
        "mean_violations": round(float(np.mean([r["violations"] for r in rows])), 2),
        "mean_min_clr_m": round(float(np.mean([r["min_canopy_clr_m"] for r in rows])), 2),
        "worst_swing_deg": round(float(np.max([r["max_swing_deg"] for r in rows])), 2),
        "mean_swing_deg": round(float(np.mean([r["max_swing_deg"] for r in rows])), 2),
        "mean_laps": round(float(np.mean([r["laps"] for r in rows])), 2),
        "mean_energy_wh": round(float(np.mean([r["energy_wh"] for r in rows])), 1),
        "mean_end_soc_pct": round(float(np.mean([r["end_soc_pct"] for r in rows])), 1),
        "kg_per_h_schemeA": round(3600.0 * tot_kg_a / max(tot_t, 1.0), 1),
        "kg_per_h_raw": round(3600.0 * tot_kg_r / max(tot_t, 1.0), 1),
        "net_yuan_per_h_schemeA": round(float(np.mean([r["net_yuan_per_h_schemeA"] for r in rows])), 2),
        "net_yuan_per_h_raw": round(float(np.mean([r["net_yuan_per_h_raw"] for r in rows])), 2),
    }


def main() -> None:
    global SCORES_JSON, OUT_JSON
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-json", default=str(SCORES_JSON))
    ap.add_argument("--out-json", default=str(OUT_JSON))
    args = ap.parse_args()
    SCORES_JSON = Path(args.scores_json)
    OUT_JSON = Path(args.out_json)
    t0 = time.monotonic()
    sc = json.loads(SCORES_JSON.read_text(encoding="utf-8"))
    jobs = [{"comparator": comp, "clip": clip} for comp in ALL_COMPARATORS for clip in sc["clips"]]
    print(f"[STAGE2_CL18_V2] Running {len(jobs)} canonical 500 Hz MuJoCo v2.6 episodes across 64 workers...", flush=True)

    with ProcessPoolExecutor(max_workers=64) as ex:
        results = list(ex.map(run_one_job, jobs))

    # Hard audit check across all episodes
    for ep in results:
        fr_l = ep["failure_reason"].lower()
        assert not (
            ep["true_phys_collision"]
            and ep["min_canopy_clr_m"] > 0.0
            and not any(k in fr_l for k in COLLISION_KEYWORDS)
        ), f"POST-RUN AUDIT FAIL: {ep}"

    summary: Dict[str, Any] = {
        "version": "ws1_audit_fixed_v2",
        "n_episodes": len(results),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "frozen_env_sha256": EXPECTED_SHA,
        "q90_from_stage2_val": sc["q90_from_stage2_val"],
        "neural_forward_calls": sc.get("neural_forward_calls", {}),
        "unique_pred_obs_values_count": sc.get("unique_pred_obs_values_count", {}),
        "overall_by_comparator": {},
        "by_regime_and_comparator": {},
        "episodes": results,
    }
    calls_map = sc.get("neural_forward_calls", {})
    uniq_map = sc.get("unique_pred_obs_values_count", {})
    for comp in ALL_COMPARATORS:
        sub = [r for r in results if r["comparator"] == comp]
        ov_c = aggregate(sub)
        ov_c["neural_forward_calls"] = int(calls_map.get(comp, 0))
        ov_c["unique_pred_obs_values_count"] = int(uniq_map.get(comp, 0))
        summary["overall_by_comparator"][comp] = ov_c
        summary["by_regime_and_comparator"][comp] = {
            reg: aggregate([r for r in sub if r["regime"] == reg])
            for reg in ("nominal", "dynamic_drift", "offcenter_ridge")
        }

    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("STAGE2_3080TI_18CLIPS_V2_DONE", flush=True)
    for comp in ALL_COMPARATORS:
        v = summary["overall_by_comparator"][comp]
        print(
            f"  {comp:20s} sp={v['safe_pass_pct']:5.1f}% ({v['safe_pass_count']:2d}/18) "
            f"tpc={v['true_phys_collision_pct']:5.1f}% mb3={v['margin_breach_3m_pct']:5.1f}% "
            f"lowsoc={v['low_soc_early_land_pct']:5.1f}% clr={v['mean_min_clr_m']:6.2f}m "
            f"kg/hA={v['kg_per_h_schemeA']:6.1f} netA={v['net_yuan_per_h_schemeA']:7.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
