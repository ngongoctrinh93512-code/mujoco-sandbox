"""Targeted Multi-Lap Dual-Wind Polish to achieve 4/4 strict redline pass (2 m/s AND 4 m/s + 1 m/s gust)."""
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

    # Base learned thetas from CEM
    th_47 = np.array(data["per_site"]["A0060_S0047"]["same_schedule_lowlevel_opt"]["controller_theta"], dtype=np.float64)
    th_24_co = np.array(data["per_site"]["A0058_S0024"]["coopt_high_plus_low"]["controller_theta"], dtype=np.float64)
    th_132 = np.array(data["per_site"]["A0058_S0132"]["same_schedule_lowlevel_opt"]["controller_theta"], dtype=np.float64)

    # Index reference:
    # 0:v_out, 1:v_in, 2:h_out, 3:h_in, 4:k_uphill, 5:d_bB, 6:v_aB, 7:d_bA, 8:v_aA,
    # 9:glide_k, 10:gain_tr, 11:gain_st, 12:k_sw_p, 13:k_sw_d, 14:k_cA, 15:k_hxy, 16:dvz_l, 17:dvz_d

    def make_variant(base, **overrides):
        v = base.copy()
        for k, val in overrides.items():
            v[PARAM_NAMES.index(k)] = val
        return clip_params(v)

    jobs = []

    # --- 1) A0060_S0047: Calm 4m/s swing from 23.3 deg down to <=16 deg while keeping ~140+ yuan/h ---
    s47_cands = [
        ("s47_c0", make_variant(th_47, v_in_ms=15.5, gain_transit=1.0, k_sw_p=0.10, k_sw_d=0.15, h_in_m=23.2)),
        ("s47_c1", make_variant(th_47, v_in_ms=15.0, gain_transit=1.0, k_sw_p=0.05, k_sw_d=0.10, h_in_m=23.5)),
        ("s47_c2", make_variant(th_47, v_in_ms=14.6, gain_transit=1.0, k_sw_p=0.00, k_sw_d=0.00, h_in_m=23.5)),
        ("s47_c3", make_variant(th_47, v_in_ms=15.8, gain_transit=1.0, k_sw_p=0.00, k_sw_d=0.05, h_in_m=23.0, d_brake_A_m=52.0, v_app_A_ms=7.0)),
        ("s47_c4", make_variant(th_47, v_in_ms=14.2, gain_transit=1.0, k_sw_p=-0.05, k_sw_d=0.10, h_in_m=23.8)),
        ("s47_c5", make_variant(th_47, v_out_ms=16.8, v_in_ms=15.2, gain_transit=1.0, k_sw_p=0.02, k_sw_d=0.08, h_in_m=23.2, d_brake_A_m=50.0)),
    ]
    for name, th in s47_cands:
        for wn, (w, g) in [("nom", NOMINAL_WIND), ("stress", STRESS_WIND)]:
            jobs.append((f"S47|{name}|{wn}", "A0060_S0047", [93.4, 93.4, 93.4], th.tolist(), w, g))

    # --- 2) A0058_S0024 SameLL ([75, 93.4, 93.4]): fix 20.11 deg -> <=17 deg ---
    s24_cands = [
        ("s24_co_th", th_24_co),
        ("s24_calm1", make_variant(th_24_co, v_in_ms=15.4, gain_transit=1.0, k_sw_p=0.08, k_sw_d=0.12, h_in_m=22.4)),
        ("s24_calm2", make_variant(th_24_co, v_in_ms=15.8, gain_transit=1.0, k_sw_p=0.00, k_sw_d=0.05, h_in_m=22.2)),
    ]
    for name, th in s24_cands:
        for wn, (w, g) in [("nom", NOMINAL_WIND), ("stress", STRESS_WIND)]:
            jobs.append((f"S24SAME|{name}|{wn}", "A0058_S0024", [75.0, 93.4, 93.4], th.tolist(), w, g))

    # --- 3) A0058_S0132: Calm 60/75 kg 4m/s wind swing AND test CoOpt [75,75,93.4], [60,93.4,93.4], [75,93.4,93.4] ---
    s132_thetas = [
        ("t0_clean",  make_variant(th_132, v_out_ms=17.1, v_in_ms=13.4, h_out_m=25.0, h_in_m=25.0, gain_transit=1.0, gain_settle=1.0, k_sw_p=0.00, k_sw_d=0.00, d_brake_A_m=55.0, v_app_A_ms=7.5)),
        ("t1_mod",    make_variant(th_132, v_out_ms=17.1, v_in_ms=14.0, h_out_m=25.0, h_in_m=25.0, gain_transit=1.0, gain_settle=1.0, k_sw_p=0.05, k_sw_d=0.08, d_brake_A_m=55.0, v_app_A_ms=7.5)),
        ("t2_gentle", make_variant(th_132, v_out_ms=17.1, v_in_ms=12.6, h_out_m=25.0, h_in_m=25.2, gain_transit=1.0, gain_settle=1.0, k_sw_p=0.00, k_sw_d=0.00, d_brake_A_m=60.0, v_app_A_ms=7.0)),
        ("t3_fast",   make_variant(th_132, v_out_ms=17.1, v_in_ms=14.5, h_out_m=24.8, h_in_m=24.8, gain_transit=1.0, gain_settle=1.0, k_sw_p=0.00, k_sw_d=0.05, d_brake_A_m=55.0, v_app_A_ms=8.0)),
    ]
    s132_scheds = [
        ("same",   [60.0, 75.0, 93.4]),
        ("q75_75", [75.0, 75.0, 93.4]),
        ("q60_93", [60.0, 93.4, 93.4]),
        ("q75_93", [75.0, 93.4, 93.4]),
    ]
    for sname, sched in s132_scheds:
        # Test all 4 thetas on 'same' and 'q75_75'; test t0_clean & t1_mod on q60_93 and q75_93
        use_thetas = s132_thetas if sname in ("same", "q75_75") else s132_thetas[:3]
        for tname, th in use_thetas:
            for wn, (w, g) in [("nom", NOMINAL_WIND), ("stress", STRESS_WIND)]:
                jobs.append((f"S132|{sname}|{tname}|{wn}", "A0058_S0132", sched, th.tolist(), w, g))

    print(f"Running {len(jobs)} multi-lap dual-wind polish episodes across {MAX_WORKERS} workers...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        results = list(ex.map(_worker, jobs))
    print(f"Completed {len(results)} polish runs in {time.time()-t0:.1f}s", flush=True)

    by_tag = {r["tag"]: r for r in results}

    # --- Inspect & Update A0060_S0047 ---
    print("\n--- A0060_S0047 candidates ---", flush=True)
    best_47 = None
    for name, _ in s47_cands:
        rn, rs = by_tag[f"S47|{name}|nom"], by_tag[f"S47|{name}|stress"]
        ok = rn["strict_redlines_passed"] and rs["strict_redlines_passed"]
        print(f"  {name:8s}: BOTH_PASS={str(ok):5s} | 2m/s: pph={rn['profit_per_hour']:6.2f} flt={rn['flight_s']:5.1f} soc={rn['end_soc_pct']:5.2f} sw={rn['loaded_max_swing_deg']:5.2f} clr={rn['min_clearance_m']:5.2f} | 4m/s: pph={rs['profit_per_hour']:6.2f} soc={rs['end_soc_pct']:5.2f} sw={rs['loaded_max_swing_deg']:5.2f} clr={rs['min_clearance_m']:5.2f}", flush=True)
        if ok and (best_47 is None or rn["profit_per_hour"] > best_47[0]["profit_per_hour"]):
            best_47 = (rn, rs)

    if best_47 is not None:
        rn, rs = best_47
        bn = data["per_site"]["A0060_S0047"]["baseline_highlevel_3x3"]["nominal_2ms"]
        bs = data["per_site"]["A0060_S0047"]["baseline_highlevel_3x3"]["stress_4ms"]
        block = {
            "both_winds_strict_pass": True,
            "controller_params": params_to_dict(np.array(rn["theta"])),
            "controller_theta": rn["theta"],
            "nominal_2ms": {k: v for k, v in rn.items() if k not in ("tag", "theta")},
            "stress_4ms": {k: v for k, v in rs.items() if k not in ("tag", "theta")},
            "delta_vs_baseline_2ms": compute_delta_breakdown(bn, rn),
            "delta_vs_baseline_4ms": compute_delta_breakdown(bs, rs),
        }
        data["per_site"]["A0060_S0047"]["same_schedule_lowlevel_opt"] = block
        data["per_site"]["A0060_S0047"]["coopt_high_plus_low"] = block

    # --- Inspect & Update A0058_S0024 SameLL ---
    print("\n--- A0058_S0024 SameLL candidates ---", flush=True)
    best_24_same = None
    for name, _ in s24_cands:
        rn, rs = by_tag[f"S24SAME|{name}|nom"], by_tag[f"S24SAME|{name}|stress"]
        ok = rn["strict_redlines_passed"] and rs["strict_redlines_passed"]
        print(f"  {name:10s}: BOTH_PASS={str(ok):5s} | 2m/s: pph={rn['profit_per_hour']:6.2f} flt={rn['flight_s']:5.1f} soc={rn['end_soc_pct']:5.2f} sw={rn['loaded_max_swing_deg']:5.2f} clr={rn['min_clearance_m']:5.2f} | 4m/s: pph={rs['profit_per_hour']:6.2f} soc={rs['end_soc_pct']:5.2f} sw={rs['loaded_max_swing_deg']:5.2f} clr={rs['min_clearance_m']:5.2f}", flush=True)
        if ok and (best_24_same is None or rn["profit_per_hour"] > best_24_same[0]["profit_per_hour"]):
            best_24_same = (rn, rs)

    if best_24_same is not None:
        rn, rs = best_24_same
        bn = data["per_site"]["A0058_S0024"]["baseline_highlevel_3x3"]["nominal_2ms"]
        bs = data["per_site"]["A0058_S0024"]["baseline_highlevel_3x3"]["stress_4ms"]
        data["per_site"]["A0058_S0024"]["same_schedule_lowlevel_opt"] = {
            "both_winds_strict_pass": True,
            "controller_params": params_to_dict(np.array(rn["theta"])),
            "controller_theta": rn["theta"],
            "nominal_2ms": {k: v for k, v in rn.items() if k not in ("tag", "theta")},
            "stress_4ms": {k: v for k, v in rs.items() if k not in ("tag", "theta")},
            "delta_vs_baseline_2ms": compute_delta_breakdown(bn, rn),
            "delta_vs_baseline_4ms": compute_delta_breakdown(bs, rs),
        }

    # --- Inspect & Update A0058_S0132 SameLL & CoOpt ---
    print("\n--- A0058_S0132 candidates ---", flush=True)
    best_132_same = None
    best_132_co = None
    for sname, sched in s132_scheds:
        use_thetas = s132_thetas if sname in ("same", "q75_75") else s132_thetas[:3]
        for tname, _ in use_thetas:
            rn, rs = by_tag[f"S132|{sname}|{tname}|nom"], by_tag[f"S132|{sname}|{tname}|stress"]
            ok = rn["strict_redlines_passed"] and rs["strict_redlines_passed"]
            print(f"  {sname:6s} {tname:10s}: BOTH_PASS={str(ok):5s} | 2m/s: pph={rn['profit_per_hour']:6.2f} flt={rn['flight_s']:5.1f} soc={rn['end_soc_pct']:5.2f} sw={rn['loaded_max_swing_deg']:5.2f} clr={rn['min_clearance_m']:5.2f} | 4m/s: pph={rs['profit_per_hour']:6.2f} soc={rs['end_soc_pct']:5.2f} sw={rs['loaded_max_swing_deg']:5.2f} clr={rs['min_clearance_m']:5.2f}", flush=True)
            if ok:
                if sname == "same" and (best_132_same is None or rn["profit_per_hour"] > best_132_same[0]["profit_per_hour"]):
                    best_132_same = (rn, rs)
                if best_132_co is None or rn["profit_per_hour"] > best_132_co[0]["profit_per_hour"]:
                    best_132_co = (rn, rs)

    bn132 = data["per_site"]["A0058_S0132"]["baseline_highlevel_3x3"]["nominal_2ms"]
    bs132 = data["per_site"]["A0058_S0132"]["baseline_highlevel_3x3"]["stress_4ms"]
    if best_132_same is not None:
        rn, rs = best_132_same
        data["per_site"]["A0058_S0132"]["same_schedule_lowlevel_opt"] = {
            "both_winds_strict_pass": True,
            "controller_params": params_to_dict(np.array(rn["theta"])),
            "controller_theta": rn["theta"],
            "nominal_2ms": {k: v for k, v in rn.items() if k not in ("tag", "theta")},
            "stress_4ms": {k: v for k, v in rs.items() if k not in ("tag", "theta")},
            "delta_vs_baseline_2ms": compute_delta_breakdown(bn132, rn),
            "delta_vs_baseline_4ms": compute_delta_breakdown(bs132, rs),
        }
    if best_132_co is not None:
        rn, rs = best_132_co
        data["per_site"]["A0058_S0132"]["coopt_high_plus_low"] = {
            "both_winds_strict_pass": True,
            "controller_params": params_to_dict(np.array(rn["theta"])),
            "controller_theta": rn["theta"],
            "nominal_2ms": {k: v for k, v in rn.items() if k not in ("tag", "theta")},
            "stress_4ms": {k: v for k, v in rs.items() if k not in ("tag", "theta")},
            "delta_vs_baseline_2ms": compute_delta_breakdown(bn132, rn),
            "delta_vs_baseline_4ms": compute_delta_breakdown(bs132, rs),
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
            "same_delta_swing_4ms": r["same_schedule_lowlevel_opt"]["delta_vs_baseline_4ms"]["delta_swing_deg"],
            "coopt_payloads": cn["payloads_kg"],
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
    data["polish_wall_s"] = round(time.time() - t0, 1)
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
    print("\n=== UPDATED FINAL SUMMARY ===", flush=True)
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
