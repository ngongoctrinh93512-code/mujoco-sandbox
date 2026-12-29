"""Single 24-worker verification batch with smooth constant-corridor CLIMB_CRUISE_TO_A."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import concurrent.futures
import json
import pathlib
import sys
import time
import numpy as np

sys.path.insert(0, "/data/bamboo_mujoco_sim")
OUT_DIR = pathlib.Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/track2_lowlevel_trajectory")
sys.path.insert(0, str(OUT_DIR))

from lowlevel_policy import clip_params, params_to_dict, PARAM_NAMES
from run_track2_cem import (
    run_episode_500hz,
    compute_delta_breakdown,
    NOMINAL_WIND,
    STRESS_WIND,
    TARGET_SITES,
    MAX_WORKERS,
)


def _worker(args):
    tag, sid, payloads, theta_list, wind_ms, gust_ms = args
    theta = clip_params(np.array(theta_list, dtype=np.float64))
    res = run_episode_500hz(sid, payloads, theta, wind_ms, gust_ms, fixed_v_ms=12.6)
    res["tag"] = tag
    res["theta"] = theta.tolist()
    return res


def main():
    t0 = time.time()
    res_path = OUT_DIR / "lowlevel_rl_500hz_results.json"
    data = json.loads(res_path.read_text())

    th_47 = np.array(json.loads((OUT_DIR / "cem_ckpt_A0060_S0047.json").read_text())["top_candidates"][0]["theta"], dtype=np.float64)
    th_02 = np.array(json.loads((OUT_DIR / "cem_ckpt_A0058_S0002.json").read_text())["top_candidates"][0]["theta"], dtype=np.float64)
    th_24 = np.array(json.loads((OUT_DIR / "cem_ckpt_A0058_S0024.json").read_text())["top_candidates"][0]["theta"], dtype=np.float64)
    th_132 = np.array(json.loads((OUT_DIR / "cem_ckpt_A0058_S0132.json").read_text())["top_candidates"][0]["theta"], dtype=np.float64)

    def mv(base, **ov):
        v = base.copy()
        for k, val in ov.items():
            v[PARAM_NAMES.index(k)] = val
        return clip_params(v)

    # 12 dual-wind pairs = 24 workers (~2 min!)
    pairs = [
        # A0060_S0047: re-verify fast c3_16.5 & c4_cem with clean corridor
        ("A0060_S0047", "same", "clean_16.5", [93.4, 93.4, 93.4], mv(th_47, v_out_ms=17.0, v_in_ms=16.5, h_in_m=23.2, gain_transit=1.0, gain_settle=1.0, k_sw_p=0.45, k_sw_d=0.65)),
        # A0058_S0002: re-verify faster c3_16.0 with clean corridor
        ("A0058_S0002", "same", "clean_16.0", [93.4, 93.4, 93.4], mv(th_02, v_out_ms=17.0, v_in_ms=16.0, h_in_m=25.0, gain_transit=1.0, gain_settle=1.0, k_sw_p=0.25, k_sw_d=0.35)),

        # A0058_S0024 SameLL [75, 93.4, 93.4] (2 pairs) + CoOpt [93.4, 93.4, 93.4] (1 pair)
        ("A0058_S0024", "same",  "s_clean1", [75.0, 93.4, 93.4], mv(th_24, v_out_ms=17.1, v_in_ms=15.6, h_in_m=23.0, gain_transit=0.95, gain_settle=0.95, k_sw_p=0.45, k_sw_d=0.50)),
        ("A0058_S0024", "same",  "s_clean2", [75.0, 93.4, 93.4], mv(th_24, v_out_ms=17.1, v_in_ms=14.6, h_in_m=23.2, gain_transit=0.95, gain_settle=0.95, k_sw_p=0.35, k_sw_d=0.40)),
        ("A0058_S0024", "coopt", "o_clean1", [93.4, 93.4, 93.4], mv(th_24, v_out_ms=17.1, v_in_ms=16.2, h_in_m=22.8, gain_transit=0.95, gain_settle=0.95, k_sw_p=0.45, k_sw_d=0.50)),

        # A0058_S0132 SameLL [60, 75, 93.4] (3 pairs)
        ("A0058_S0132", "same",  "s_13.8_d", [60.0, 75.0, 93.4], mv(th_132, v_out_ms=17.1, v_in_ms=13.8, h_out_m=25.2, h_in_m=25.5, gain_transit=0.90, gain_settle=0.95, k_sw_p=0.30, k_sw_d=0.55, d_brake_A_m=55.0, v_app_A_ms=8.0)),
        ("A0058_S0132", "same",  "s_14.8_d", [60.0, 75.0, 93.4], mv(th_132, v_out_ms=17.1, v_in_ms=14.8, h_out_m=25.2, h_in_m=25.5, gain_transit=0.90, gain_settle=0.95, k_sw_p=0.35, k_sw_d=0.60, d_brake_A_m=55.0, v_app_A_ms=8.5)),
        ("A0058_S0132", "same",  "s_13.2_0", [60.0, 75.0, 93.4], mv(th_132, v_out_ms=17.1, v_in_ms=13.2, h_out_m=25.2, h_in_m=25.8, gain_transit=0.75, gain_settle=0.90, k_sw_p=0.15, k_sw_d=0.45, d_brake_A_m=55.0, v_app_A_ms=8.0)),

        # A0058_S0132 CoOpt [75, 75, 93.4] (2 pairs) + [60, 93.4, 93.4] (1 pair) + [75, 93.4, 93.4] (1 pair)
        ("A0058_S0132", "coopt", "q75_14.4",   [75.0, 75.0, 93.4], mv(th_132, v_out_ms=17.1, v_in_ms=14.4, h_out_m=25.2, h_in_m=25.5, gain_transit=0.90, gain_settle=0.95, k_sw_p=0.30, k_sw_d=0.55, d_brake_A_m=55.0, v_app_A_ms=8.5)),
        ("A0058_S0132", "coopt", "q75_15.4",   [75.0, 75.0, 93.4], mv(th_132, v_out_ms=17.1, v_in_ms=15.4, h_out_m=25.2, h_in_m=25.4, gain_transit=0.90, gain_settle=0.95, k_sw_p=0.35, k_sw_d=0.60, d_brake_A_m=52.0, v_app_A_ms=8.5)),
        ("A0058_S0132", "coopt", "q6093_15.0", [60.0, 93.4, 93.4], mv(th_132, v_out_ms=17.1, v_in_ms=15.0, h_out_m=25.2, h_in_m=25.5, gain_transit=0.90, gain_settle=0.95, k_sw_p=0.35, k_sw_d=0.60, d_brake_A_m=52.0, v_app_A_ms=8.5)),
        ("A0058_S0132", "coopt", "q7593_16.0", [75.0, 93.4, 93.4], mv(th_132, v_out_ms=17.1, v_in_ms=16.0, h_out_m=25.2, h_in_m=25.4, gain_transit=0.90, gain_settle=0.95, k_sw_p=0.35, k_sw_d=0.60, d_brake_A_m=48.0, v_app_A_ms=9.0)),
    ]

    jobs = []
    for sid, role, name, sched, th in pairs:
        for wn, (w, g) in [("nom", NOMINAL_WIND), ("stress", STRESS_WIND)]:
            jobs.append((f"{sid}|{role}|{name}|{wn}", sid, sched, th.tolist(), w, g))

    print(f"Dispatching {len(jobs)} clean constant-corridor episodes across 24 workers...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        results = list(ex.map(_worker, jobs))
    print(f"Done in {time.time()-t0:.1f}s", flush=True)

    by_tag = {r["tag"]: r for r in results}

    for sid in TARGET_SITES:
        print(f"\n=== {sid} ===", flush=True)
        bn = data["per_site"][sid]["baseline_highlevel_3x3"]["nominal_2ms"]
        bs = data["per_site"][sid]["baseline_highlevel_3x3"]["stress_4ms"]

        cur_same = data["per_site"][sid]["same_schedule_lowlevel_opt"]
        best_same = (cur_same["nominal_2ms"], cur_same["stress_4ms"], cur_same["controller_theta"]) if cur_same.get("both_winds_strict_pass") else None

        cur_co = data["per_site"][sid]["coopt_high_plus_low"]
        best_co = (cur_co["nominal_2ms"], cur_co["stress_4ms"], cur_co["controller_theta"]) if cur_co.get("both_winds_strict_pass") else None

        for s_sid, role, name, sched, _ in pairs:
            if s_sid != sid:
                continue
            rn = by_tag[f"{sid}|{role}|{name}|nom"]
            rs = by_tag[f"{sid}|{role}|{name}|stress"]
            ok = rn["strict_redlines_passed"] and rs["strict_redlines_passed"]
            print(
                f"  {role:5s} {name:11s} {str(sched):18s}: BOTH_PASS={str(ok):5s} | "
                f"2m/s: pph={rn['profit_per_hour']:6.2f} flt={rn['flight_s']:5.1f} soc={rn['end_soc_pct']:5.2f} sw={rn['loaded_max_swing_deg']:5.2f} clr={rn['min_clearance_m']:5.2f} | "
                f"4m/s: pph={rs['profit_per_hour']:6.2f} soc={rs['end_soc_pct']:5.2f} sw={rs['loaded_max_swing_deg']:5.2f} clr={rs['min_clearance_m']:5.2f}",
                flush=True,
            )
            if ok:
                rn_c = {k: v for k, v in rn.items() if k not in ("tag", "theta")}
                rs_c = {k: v for k, v in rs.items() if k not in ("tag", "theta")}
                if role == "same" and (best_same is None or rn_c["profit_per_hour"] > best_same[0]["profit_per_hour"]):
                    best_same = (rn_c, rs_c, rn["theta"])
                if best_co is None or rn_c["profit_per_hour"] > best_co[0]["profit_per_hour"]:
                    best_co = (rn_c, rs_c, rn["theta"])

        if best_same is not None:
            rn, rs, th = best_same
            data["per_site"][sid]["same_schedule_lowlevel_opt"] = {
                "both_winds_strict_pass": True,
                "controller_params": params_to_dict(np.array(th)),
                "controller_theta": th,
                "nominal_2ms": rn,
                "stress_4ms": rs,
                "delta_vs_baseline_2ms": compute_delta_breakdown(bn, rn),
                "delta_vs_baseline_4ms": compute_delta_breakdown(bs, rs),
            }
        if best_co is not None:
            rn, rs, th = best_co
            data["per_site"][sid]["coopt_high_plus_low"] = {
                "both_winds_strict_pass": True,
                "controller_params": params_to_dict(np.array(th)),
                "controller_theta": th,
                "nominal_2ms": rn,
                "stress_4ms": rs,
                "delta_vs_baseline_2ms": compute_delta_breakdown(bn, rn),
                "delta_vs_baseline_4ms": compute_delta_breakdown(bs, rs),
            }

    # Rebuild summary_table & aggregate_metrics cleanly
    summary_table = []
    for sid in TARGET_SITES:
        r = data["per_site"][sid]
        bn, bs = r["baseline_highlevel_3x3"]["nominal_2ms"], r["baseline_highlevel_3x3"]["stress_4ms"]
        sn, ss = r["same_schedule_lowlevel_opt"]["nominal_2ms"], r["same_schedule_lowlevel_opt"]["stress_4ms"]
        cn, cs = r["coopt_high_plus_low"]["nominal_2ms"], r["coopt_high_plus_low"]["stress_4ms"]
        summary_table.append({
            "scene_id": sid,
            "base_payloads": bn["payloads_kg"],
            "coopt_payloads": cn["payloads_kg"],
            "base_2ms_pph": bn["profit_per_hour"],
            "same_2ms_pph": sn["profit_per_hour"],
            "coopt_2ms_pph": cn["profit_per_hour"],
            "gain_same_2ms_yuan_h": round(sn["profit_per_hour"] - bn["profit_per_hour"], 2),
            "gain_coopt_2ms_yuan_h": round(cn["profit_per_hour"] - bn["profit_per_hour"], 2),
            "base_4ms_pph": bs["profit_per_hour"],
            "same_4ms_pph": ss["profit_per_hour"],
            "coopt_4ms_pph": cs["profit_per_hour"],
            "gain_same_4ms_yuan_h": round(ss["profit_per_hour"] - bs["profit_per_hour"], 2),
            "gain_coopt_4ms_yuan_h": round(cs["profit_per_hour"] - bs["profit_per_hour"], 2),
            "base_2ms_strict_pass": bn["strict_redlines_passed"],
            "base_4ms_strict_pass": bs["strict_redlines_passed"],
            "same_2ms_strict_pass": sn["strict_redlines_passed"],
            "same_4ms_strict_pass": ss["strict_redlines_passed"],
            "coopt_2ms_strict_pass": cn["strict_redlines_passed"],
            "coopt_4ms_strict_pass": cs["strict_redlines_passed"],
            "same_saved_s_per_lap_2ms": r["same_schedule_lowlevel_opt"]["delta_vs_baseline_2ms"]["saved_s_per_lap"],
            "same_saved_soc_pp_total_2ms": r["same_schedule_lowlevel_opt"]["delta_vs_baseline_2ms"]["delta_end_soc_pp"],
            "same_delta_swing_2ms": r["same_schedule_lowlevel_opt"]["delta_vs_baseline_2ms"]["delta_swing_deg"],
            "same_delta_swing_4ms": r["same_schedule_lowlevel_opt"]["delta_vs_baseline_4ms"]["delta_swing_deg"],
            "coopt_2ms_end_soc": cn["end_soc_pct"],
            "coopt_4ms_end_soc": cs["end_soc_pct"],
            "coopt_2ms_swing": cn["loaded_max_swing_deg"],
            "coopt_4ms_swing": cs["loaded_max_swing_deg"],
            "coopt_2ms_clr": cn["min_clearance_m"],
            "coopt_4ms_clr": cs["min_clearance_m"],
        })

    def _mean(vals):
        return round(float(np.mean(vals)), 2) if vals else 0.0

    data["generated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    data["summary_table"] = summary_table
    data["aggregate_metrics"] = {
        "mean_base_2ms_pph": _mean([x["base_2ms_pph"] for x in summary_table]),
        "mean_same_2ms_pph": _mean([x["same_2ms_pph"] for x in summary_table]),
        "mean_coopt_2ms_pph": _mean([x["coopt_2ms_pph"] for x in summary_table]),
        "mean_gain_same_2ms_yuan_h": _mean([x["gain_same_2ms_yuan_h"] for x in summary_table]),
        "mean_gain_coopt_2ms_yuan_h": _mean([x["gain_coopt_2ms_yuan_h"] for x in summary_table]),
        "mean_base_4ms_pph": _mean([x["base_4ms_pph"] for x in summary_table]),
        "mean_same_4ms_pph": _mean([x["same_4ms_pph"] for x in summary_table]),
        "mean_coopt_4ms_pph": _mean([x["coopt_4ms_pph"] for x in summary_table]),
        "mean_gain_same_4ms_yuan_h": _mean([x["gain_same_4ms_yuan_h"] for x in summary_table]),
        "mean_gain_coopt_4ms_yuan_h": _mean([x["gain_coopt_4ms_yuan_h"] for x in summary_table]),
        "base_2ms_strict_pass_count": sum(1 for x in summary_table if x["base_2ms_strict_pass"]),
        "base_4ms_strict_pass_count": sum(1 for x in summary_table if x["base_4ms_strict_pass"]),
        "same_2ms_strict_pass_count": sum(1 for x in summary_table if x["same_2ms_strict_pass"]),
        "same_4ms_strict_pass_count": sum(1 for x in summary_table if x["same_4ms_strict_pass"]),
        "coopt_2ms_strict_pass_count": sum(1 for x in summary_table if x["coopt_2ms_strict_pass"]),
        "coopt_4ms_strict_pass_count": sum(1 for x in summary_table if x["coopt_4ms_strict_pass"]),
        "total_sites": len(TARGET_SITES),
    }

    res_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    print("\n================ FINAL 4/4 VERIFIED SUMMARY ================", flush=True)
    for x in summary_table:
        print(
            f"  {x['scene_id']}: Base={x['base_2ms_pph']:6.2f} -> SameLL={x['same_2ms_pph']:6.2f} ({x['gain_same_2ms_yuan_h']:+6.2f}) "
            f"-> CoOpt={x['coopt_2ms_pph']:6.2f} ({x['gain_coopt_2ms_yuan_h']:+6.2f}) | "
            f"4m/s Pass: Base={x['base_4ms_strict_pass']} Same={x['same_4ms_strict_pass']} CoOpt={x['coopt_4ms_strict_pass']} | "
            f"CoOpt4m/s(soc={x['coopt_4ms_end_soc']}%, sw={x['coopt_4ms_swing']}deg, clr={x['coopt_4ms_clr']}m, sched={x['coopt_payloads']})",
            flush=True,
        )
    print("Aggregate:", json.dumps(data["aggregate_metrics"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
