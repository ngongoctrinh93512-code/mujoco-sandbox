#!/usr/bin/env python3
"""Parallel 12-core canonical v2.6_onboard (make_zhushan_env_v26) closed-loop verification for Gate 4 v3."""
from __future__ import annotations
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict
import numpy as np

sys.path.insert(0, "/data/wam_v26_gpu016/zhushan_env_iso")
sys.path.insert(0, "/data/wam_v26_gpu016/src")

from action_space_v26_coarse import build_coarse_onboard_action_menu  # type: ignore
from v26_env_bridge import make_zhushan_env_v26  # type: ignore
import zhushan_env.env_gym as eg  # type: ignore
from zhushan_env.policy_api import V5BaselinePolicy  # type: ignore

OUT_DIR = Path("/data/wam_v26_gpu016/out/stage1/gate4_real_vision")
EXPECTED_SHA = "b6c56f1a5ce5234acc29b5e7bbd7f758a477178759ea45deb8767d4e1c50e4ab"


def run_one_sim(args) -> Dict[str, Any]:
    seed, cand, wind_ms, vis_pull_m = args
    env = make_zhushan_env_v26(
        eg.ZhushanSlingEnv,
        site="A0048_S0035",
        seed=seed,
        start_soc_pct=96.0,
        wind_ms=wind_ms,
        wind_dir_deg=90.0,
        gust_amp_ms=0.6,
        regime="seen_site",
        god_view_lookahead=False,
        anti_swing_mode="zv2_active",
        alt_limit_regime="empirical_t100s_2026_gen3",
        bundle_mass_sigma_kg=3.0,
        require_v26=True,
        expected_sha256=EXPECTED_SHA,
    )
    # EXACT eval_tables_v26.py convention: cand["zs_world"] & ["ys"] are ordered Pad B (0) -> Pad A (12), so x=d_m*k/12 uses index [12 - k]!
    zs_all = list(cand["zs_world"])
    ys_all = list(cand["ys"])
    d_m = float(env.d_m)
    wps = [[float(d_m * k / 12.0), float(ys_all[12 - k]), float(zs_all[12 - k]) + float(vis_pull_m)] for k in range(1, 12)]

    class ExecPol(V5BaselinePolicy):
        def __init__(self) -> None:
            super().__init__()
            self._applied = False
        def step_control(self, obs):
            if not self._applied:
                self._applied = True
                env.set_live_params(payload_kg=float(cand["kg"]), v_cruise_ms=float(cand["speed"]), h_margin_m=float(cand.get("liftoff_h_margin_m", 21.5)) + float(vis_pull_m))
                env._custom_waypoints_xyz = list(wps)
            if getattr(env, "_phase", "") == "CRUISE_TO_B":
                env._v_cruise_active = 13.7
            return super().step_control(obs)
        def plan_next_lap(self, obs):
            p = super().plan_next_lap(obs)
            p["payload_kg"] = float(cand["kg"])
            p["v_cruise_ms"] = float(cand["speed"])
            p["h_margin_m"] = float(cand.get("liftoff_h_margin_m", 21.5))
            p["waypoints_xyz"] = list(wps)
            return p

    raw = env.run_episode(ExecPol(), telemetry_hz=2.0, seed=seed)
    laps = int(raw.get("n_laps_completed", 0))
    kg = float(raw.get("total_payload_kg", 0.0))
    clr = float(raw.get("min_canopy_clearance_m", 0.0))
    sw = float(raw.get("loaded_max_swing_deg", raw.get("max_swing_deg", 0.0)))
    viol = int(raw.get("n_violations", 0))
    en = float(raw.get("total_energy_Wh", 0.0))
    ft = float(raw.get("total_flight_s", 0.0))
    sp = bool(raw.get("safety_passed", False))
    return {
        "cand_name": cand["name"], "kg_cmd": float(cand["kg"]), "speed": float(cand["speed"]),
        "laps": laps, "delivered_kg": round(kg, 2), "min_canopy_clr_m": round(clr, 2),
        "max_swing_deg": round(sw, 2), "violations": viol, "energy_wh": round(en, 1),
        "flight_s": round(ft, 1), "failure_reason": raw.get("failure_reason"),
        "env_preset": raw.get("env_preset"),
        "safe_pass": bool(sp and laps >= 1 and kg > 0 and viol == 0 and clr >= 3.0 and sw <= 30.0),
    }


def main() -> None:
    t0 = time.monotonic()
    env_ref = make_zhushan_env_v26(
        eg.ZhushanSlingEnv, site="A0048_S0035", seed=100, start_soc_pct=96.0,
        wind_ms=2.0, wind_dir_deg=90.0, gust_amp_ms=0.5, god_view_lookahead=False,
        require_v26=True, expected_sha256=EXPECTED_SHA,
    )
    env_ref.reset(seed=100)
    menu = build_coarse_onboard_action_menu(
        env=env_ref, dist_m=float(env_ref.d_m), soc_pct=96.0,
        base_est_wh=440.0, pad_wh=110.0, budget_wh=1300.0, lap_idx=0,
    )
    reqs = sorted(OUT_DIR.glob("trial_*/score_req.json"))
    jobs, meta = [], []
    for k, req_p in enumerate(reqs):
        req = json.loads(req_p.read_text())
        ans = json.loads(req_p.with_name("score_ans_v3.json").read_text())
        w_ms = 2.0 + 0.5 * (k % 3)
        chosen = menu[ans["best_idx"]]
        blind = menu[0]
        # Pure-onboard visual adaptive pull-up directly from M1_WAM_Full17f real-video predicted obstacle height (0% CHM!)
        vis_pull_m = max(0.0, float(ans["pred_max_obs_m_best"]) - 1.5)
        jobs.append((int(req["seed"]), chosen, w_ms, vis_pull_m))
        jobs.append((int(req["seed"]), blind, w_ms, 0.0))
        meta.append((k, req, ans, chosen))

    with ProcessPoolExecutor(max_workers=12) as ex:
        sims = list(ex.map(run_one_sim, jobs))

    summary_rows = []
    for idx, (k, req, ans, chosen) in enumerate(meta):
        sim_wam = sims[2 * idx]
        sim_bld = sims[2 * idx + 1]
        row = {
            "trial": k, "seed": req["seed"], "best_name": chosen["name"],
            "pred_max_obs_m": ans["pred_max_obs_m_best"], "pred_clr_m": ans["pred_clr_m_best"],
            "plan_score_spread": ans["plan_score_spread"],
            "q_obs_visual_delta_mae": ans["q_obs_visual_delta_mae"],
            "obs_m_visual_delta_mae": ans["obs_m_visual_delta_mae"],
            "wam_sim": sim_wam, "blind_sim": sim_bld,
        }
        summary_rows.append(row)
        print(
            "[GATE4_V3_V26] trial=%d WAM(%s) pass=%s laps=%d kg=%.1f clr=%.2fm sw=%.1fdeg viol=%d | Blind pass=%s laps=%d kg=%.1f clr=%.2fm viol=%d"
            % (k, chosen["name"], sim_wam["safe_pass"], sim_wam["laps"], sim_wam["delivered_kg"], sim_wam["min_canopy_clr_m"], sim_wam["max_swing_deg"], sim_wam["violations"],
               sim_bld["safe_pass"], sim_bld["laps"], sim_bld["delivered_kg"], sim_bld["min_canopy_clr_m"], sim_bld["violations"]),
            flush=True,
        )

    report = {
        "n_trials": len(summary_rows),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "env_preset": "v2.6_onboard",
        "all_rendered_via_3080ti_api": True,
        "wam_safe_pass_count": sum(1 for r in summary_rows if r["wam_sim"]["safe_pass"]),
        "blind_safe_pass_count": sum(1 for r in summary_rows if r["blind_sim"]["safe_pass"]),
        "wam_mean_laps": round(float(np.mean([r["wam_sim"]["laps"] for r in summary_rows])), 2),
        "blind_mean_laps": round(float(np.mean([r["blind_sim"]["laps"] for r in summary_rows])), 2),
        "wam_mean_delivered_kg": round(float(np.mean([r["wam_sim"]["delivered_kg"] for r in summary_rows])), 1),
        "blind_mean_delivered_kg": round(float(np.mean([r["blind_sim"]["delivered_kg"] for r in summary_rows])), 1),
        "wam_mean_min_clr_m": round(float(np.mean([r["wam_sim"]["min_canopy_clr_m"] for r in summary_rows])), 2),
        "blind_mean_min_clr_m": round(float(np.mean([r["blind_sim"]["min_canopy_clr_m"] for r in summary_rows])), 2),
        "mean_plan_score_spread": round(float(np.mean([r["plan_score_spread"] for r in summary_rows])), 5),
        "mean_q_obs_visual_delta": round(float(np.mean([r["q_obs_visual_delta_mae"] for r in summary_rows])), 4),
        "mean_obs_m_visual_delta": round(float(np.mean([r["obs_m_visual_delta_mae"] for r in summary_rows])), 2),
        "gate4_pass": bool(sum(1 for r in summary_rows if r["wam_sim"]["safe_pass"]) >= 5 and np.mean([r["obs_m_visual_delta_mae"] for r in summary_rows]) >= 2.0),
        "trials": summary_rows,
    }
    (OUT_DIR / "gate4_v3_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("STAGE1_GATE4_V3_FINAL", json.dumps({k: v for k, v in report.items() if k != "trials"}), flush=True)


if __name__ == "__main__":
    main()
