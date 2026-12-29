#!/usr/bin/env python3
"""Automated Unit & CLI Smoke Test Suite for flight_advisor.py."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from flight_advisor import (
    AIRFRAME_REGISTRY,
    FlightAdvisor,
    OnlineCalibrator,
    format_flight_card,
    resolve_airframe_spec,
)

PY_BIN = sys.executable
ADVISOR_CLI = str(SCRIPT_DIR / "flight_advisor.py")


def run_cli(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [PY_BIN, ADVISOR_CLI] + args,
        capture_output=True,
        text=True,
        check=True,
    )


def test_latency_and_sdk() -> dict:
    adv = FlightAdvisor()
    for _ in range(20):
        adv.advise(airframe="T100S", d_m=260, dh_m=45, soc_pct=88)

    latencies = []
    for i in range(1000):
        t0 = time.perf_counter()
        card = adv.advise(
            airframe=("T100S", "T70", "FC200", "Future120")[i % 4],
            d_m=150.0 + (i % 400),
            dh_m=-40.0 + (i % 120),
            slope_deg=15.0 + (i % 25),
            wind_ms=1.5 + (i % 5),
            soc_pct=30.0 + (i % 65),
            lap_idx=i % 4,
            trial_mode="field_trial" if i % 2 == 0 else "production",
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)
        assert card["decision"] in ("GO", "CAUTION", "NO-FLY")

    med_ms = float(np.median(latencies))
    p99_ms = float(np.percentile(latencies, 99))
    mean_ms = float(np.mean(latencies))
    assert med_ms < 1.0, f"Median latency {med_ms:.3f} ms >= 1.0 ms!"
    assert p99_ms < 1.0, f"P99 latency {p99_ms:.3f} ms >= 1.0 ms!"
    return {"mean_ms": round(mean_ms, 4), "median_ms": round(med_ms, 4), "p99_ms": round(p99_ms, 4)}


def test_cli_scenarios() -> dict:
    results = {}

    # 1. T100S nominal field_trial + human-readable card check
    r_card = run_cli([
        "--airframe", "T100S", "--d-m", "240", "--dh-m", "35", "--slope-deg", "18",
        "--wind-ms", "2.5", "--canopy-h-m", "15", "--soc-pct", "96", "--trial-mode", "field_trial",
    ])
    assert "AEROLIFT FIELD FLIGHT CARD" in r_card.stdout
    assert "GO / 准许起飞" in r_card.stdout
    print("\n--- SAMPLE BILINGUAL FLIGHT CARD (T100S Field Trial) ---")
    print(r_card.stdout)

    # 2. T100S JSON + WPML export
    r_t100s = run_cli([
        "--airframe", "T100S", "--d-m", "240", "--dh-m", "35", "--wind-ms", "2.5",
        "--canopy-h-m", "15", "--soc-pct", "96", "--trial-mode", "field_trial", "--export-json",
    ])
    d_t100s = json.loads(r_t100s.stdout)
    assert d_t100s["decision"] == "GO"
    assert d_t100s["recommendations"]["canopy_clearance_m"] >= 7.0
    assert d_t100s["battery_forecast"]["rth_soc_floor_pct"] == 22.0
    assert d_t100s["wpml_params"]["rth_soc_pct"] == 22.0
    results["T100S_nominal"] = {
        "decision": d_t100s["decision"],
        "payload_kg": d_t100s["recommendations"]["payload_kg"],
        "v_cruise_ms": d_t100s["recommendations"]["v_cruise_ms"],
        "end_soc_exp": d_t100s["battery_forecast"]["expected_end_soc_pct"],
        "end_soc_cvar99": d_t100s["battery_forecast"]["cvar99_end_soc_pct"],
    }

    # 3. T70 nominal
    r_t70 = run_cli([
        "--airframe", "T70", "--d-m", "200", "--dh-m", "-25", "--wind-ms", "2.0",
        "--soc-pct", "92", "--trial-mode", "field_trial", "--export-json",
    ])
    d_t70 = json.loads(r_t70.stdout)
    assert d_t70["decision"] == "GO"
    assert d_t70["airframe"]["nominal_kwh"] == 1.54
    assert d_t70["recommendations"]["payload_kg"] <= 65.0
    results["T70_nominal"] = {
        "decision": d_t70["decision"],
        "payload_kg": d_t70["recommendations"]["payload_kg"],
        "end_soc_cvar99": d_t70["battery_forecast"]["cvar99_end_soc_pct"],
    }

    # 4. FC200 dual-bat 4.804 kWh
    r_fc = run_cli([
        "--airframe", "FC200", "--d-m", "380", "--dh-m", "65", "--wind-ms", "3.0",
        "--canopy-h-m", "18", "--soc-pct", "98", "--trial-mode", "production", "--export-json",
    ])
    d_fc = json.loads(r_fc.stdout)
    assert d_fc["decision"] == "GO"
    assert abs(d_fc["airframe"]["nominal_kwh"] - 4.804) < 1e-4
    assert d_fc["airframe"]["cap_kg"] == 200.0
    assert d_fc["battery_forecast"]["rth_soc_floor_pct"] == 15.0
    results["FC200_dualbat"] = {
        "decision": d_fc["decision"],
        "nominal_kwh": d_fc["airframe"]["nominal_kwh"],
        "payload_kg": d_fc["recommendations"]["payload_kg"],
        "end_soc_exp": d_fc["battery_forecast"]["expected_end_soc_pct"],
        "end_soc_cvar99": d_fc["battery_forecast"]["cvar99_end_soc_pct"],
    }

    # 5. High wind 9 m/s (NO-FLY in field_trial, CAUTION in production) & 12 m/s (NO-FLY in both)
    d_w9_ft = json.loads(run_cli([
        "--airframe", "T100S", "--wind-ms", "9.0", "--soc-pct", "95", "--trial-mode", "field_trial", "--export-json",
    ]).stdout)
    d_w9_pr = json.loads(run_cli([
        "--airframe", "T100S", "--wind-ms", "9.0", "--soc-pct", "95", "--trial-mode", "production", "--export-json",
    ]).stdout)
    d_w12_pr = json.loads(run_cli([
        "--airframe", "T100S", "--wind-ms", "12.0", "--soc-pct", "95", "--trial-mode", "production", "--export-json",
    ]).stdout)
    assert d_w9_ft["decision"] == "NO-FLY" and d_w9_ft["action_code"] == "ABORT_WEATHER"
    assert d_w9_pr["decision"] == "CAUTION"
    assert d_w12_pr["decision"] == "NO-FLY" and d_w12_pr["action_code"] == "ABORT_WEATHER"
    results["wind_9ms_field_trial"] = d_w9_ft["decision"]
    results["wind_9ms_production"] = d_w9_pr["decision"]
    results["wind_12ms_production"] = d_w12_pr["decision"]

    # 6. Ridge-blocked RC: direct_rc -> NO-FLY, dual_rc_ab -> GO, 4g_dongle -> GO with verify advisory
    d_rc_blk = json.loads(run_cli([
        "--airframe", "T100S", "--d-m", "450", "--dh-m", "90", "--canopy-h-m", "18",
        "--rc-mode", "direct_rc", "--rc-blocked-m", "28.0", "--soc-pct", "95", "--export-json",
    ]).stdout)
    d_rc_dual = json.loads(run_cli([
        "--airframe", "T100S", "--d-m", "450", "--dh-m", "90", "--canopy-h-m", "18",
        "--rc-mode", "dual_rc_ab", "--rc-blocked-m", "28.0", "--soc-pct", "95", "--export-json",
    ]).stdout)
    d_rc_4g = json.loads(run_cli([
        "--airframe", "T100S", "--d-m", "450", "--dh-m", "90", "--canopy-h-m", "18",
        "--rc-mode", "4g_dongle", "--rc-blocked-m", "28.0", "--soc-pct", "95", "--export-json",
    ]).stdout)
    assert d_rc_blk["decision"] == "NO-FLY" and d_rc_blk["rc_link"]["link_lost"] is True
    assert d_rc_dual["decision"] == "GO" and d_rc_dual["rc_link"]["link_margin_db"] >= 11.5
    assert d_rc_4g["decision"] == "GO" and d_rc_4g["rc_link"]["nlos_type"] == "4G_FALLBACK"
    results["rc_ridge28m"] = {
        "direct_rc": [d_rc_blk["decision"], d_rc_blk["rc_link"]["link_margin_db"]],
        "dual_rc_ab": [d_rc_dual["decision"], d_rc_dual["rc_link"]["link_margin_db"]],
        "4g_dongle": [d_rc_4g["decision"], d_rc_4g["rc_link"]["link_margin_db"]],
    }

    # 7a. RAPTOR Lap-1 Degraded-Battery Calibration CLI (normal time, excessive SOC drain -> high alpha_power)
    d_deg = json.loads(run_cli([
        "--airframe", "T100S", "--d-m", "260", "--dh-m", "45", "--wind-ms", "2.5",
        "--soc-pct", "62", "--lap-idx", "1", "--trial-mode", "field_trial",
        "--lap1-actual-dsoc", "34.0", "--lap1-actual-time-s", "108.0", "--lap1-payload-kg", "80.0",
        "--export-json",
    ]).stdout)
    assert d_deg["online_calibration"]["calibrated"] is True
    assert d_deg["online_calibration"]["alpha_power"] > 1.30
    assert any("BATTERY_DEGRADATION_ALERT" in s for s in d_deg["active_shield_overrides"])
    # 7b. Slow ground crew calibration (high lap time -> delta_dwell_s > 20s without false battery alarm)
    d_crew = json.loads(run_cli([
        "--airframe", "T100S", "--d-m", "260", "--dh-m", "45", "--wind-ms", "2.5",
        "--soc-pct", "74", "--lap-idx", "1", "--trial-mode", "field_trial",
        "--lap1-actual-dsoc", "24.0", "--lap1-actual-time-s", "165.0", "--lap1-payload-kg", "80.0",
        "--export-json",
    ]).stdout)
    assert d_crew["online_calibration"]["delta_dwell_s"] > 20.0
    assert d_deg["decision"] in ("CAUTION", "NO-FLY")
    results["lap1_degraded_battery"] = {
        "decision": d_deg["decision"],
        "action_code": d_deg["action_code"],
        "alpha_power": d_deg["online_calibration"]["alpha_power"],
        "delta_dwell_s": d_deg["online_calibration"]["delta_dwell_s"],
        "end_soc_exp": d_deg["battery_forecast"]["expected_end_soc_pct"],
        "end_soc_cvar99": d_deg["battery_forecast"]["cvar99_end_soc_pct"],
    }

    # 8. Custom-spec JSON & WPML export
    custom = json.dumps({
        "name": "PrototypeHeavy150",
        "empty_kg": 92.0,
        "cap_kg": 150.0,
        "nominal_kwh": 3.60,
        "v_cruise": 12.0,
        "v_vert": 4.2,
    })
    d_wpml = json.loads(run_cli([
        "--airframe", "PrototypeHeavy150", "--custom-spec", custom,
        "--d-m", "300", "--dh-m", "50", "--soc-pct", "95", "--export-wpml-params",
    ]).stdout)
    assert d_wpml["airframe"] == "PrototypeHeavy150"
    for key in ("v_cruise_ms", "rth_soc_pct", "cruise_alt_above_pad_m", "payload_kg", "comm_mode"):
        assert key in d_wpml
    results["custom_wpml"] = d_wpml

    # 9. Verify auto-detection of v2.2 ensemble + NeuroBEM conformal npz in isolated temp dir
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        rng = np.random.default_rng(7)
        np.savez(
            tdp / "aerolift_v22_final_ensemble.npz",
            a_W1=rng.normal(0, 0.05, (5, 13, 64)),
            a_b1=np.zeros((5, 64)),
            a_W2=rng.normal(0, 0.05, (5, 64, 64)),
            a_b2=np.zeros((5, 64)),
            a_W3=rng.normal(0, 0.05, (5, 64, 3)),
            a_b3=np.zeros((5, 3)),
        )
        np.savez(
            tdp / "neurobem_conformal_cvar_params.npz",
            q99_std_exante=np.array(3.50),
            cvar99_std_exante=np.array(4.80),
            q99_std_adapted=np.array(2.40),
            cvar99_std_adapted=np.array(3.75),
        )
        adv_v22 = FlightAdvisor(model_dir=tdp)
        c_v22 = adv_v22.advise(airframe="T100S", soc_pct=90)
        assert c_v22["model_provenance"]["is_v22_ensemble"] is True
        assert c_v22["model_provenance"]["is_neurobem_conformal"] is True
        assert "K=5" in c_v22["model_provenance"]["model_version"]
        results["v22_autoload_verified"] = c_v22["model_provenance"]["model_version"]

    return results


def main() -> int:
    lat = test_latency_and_sdk()
    res = test_cli_scenarios()
    print("\n=== ALL FLIGHT_ADVISOR UNIT & CLI SMOKE TESTS PASSED ===")
    print("Latency (1000 calls):", json.dumps(lat))
    print("Scenario summary:", json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
