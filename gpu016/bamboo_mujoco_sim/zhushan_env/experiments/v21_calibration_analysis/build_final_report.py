from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

OUT_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/v21_calibration_analysis")
EMP_PATH = Path("/data/zh_dji_pool/parquet_10hz/empirical_calibration_signal_dwell.json")


def main() -> None:
    emp_official = json.loads(EMP_PATH.read_text(encoding="utf-8"))
    real_deep = json.loads((OUT_DIR / "real_lift_empirical.json").read_text(encoding="utf-8"))
    mj_base = json.loads((OUT_DIR / "mujoco_baseline_5scenes.json").read_text(encoding="utf-8"))
    mj_sweep = json.loads((OUT_DIR / "mujoco_tension_sweep.json").read_text(encoding="utf-8"))
    mj_zsmooth = json.loads((OUT_DIR / "mujoco_zsmooth_alignment.json").read_text(encoding="utf-8"))

    scenes = mj_base["scenes"]
    hook1_vxy = [s["mj_vxy1_hook_dwells_s"][0] for s in scenes]
    hook2_vxy = [s["mj_vxy1_hook_dwells_s"][1] for s in scenes]
    drop1_vxy = [s["mj_vxy1_drop_dwells_s"][0] for s in scenes]
    drop2_vxy = [s["mj_vxy1_drop_dwells_s"][1] for s in scenes]
    base_hp21 = [s["tension_climb_cruise_summary"]["hp21_10hz_std_kg"] for s in scenes]
    base_raw = [s["tension_climb_cruise_summary"]["raw_std_kg"] for s in scenes]
    base_pf = [s["tension_climb_cruise_summary"]["peak_freq_hz"] for s in scenes]

    hook_align_kw = [s["substage_mean_kw"]["HOOK:ALIGN_DWELL"] for s in scenes]
    hook_phase_kw = [s["phase_mean_kw"]["DESCEND_HOOK_B"] for s in scenes]
    rel_dwell_kw = [s["substage_mean_kw"]["REL:DWELL_RELEASE"] for s in scenes]
    rel_phase_kw = [s["phase_mean_kw"]["SETTLE_RELEASE_A"] for s in scenes]
    rel_wait_s = [s["substage_time_total_s"]["REL:WAIT_SETTLE"] / 2.0 for s in scenes]
    rel_desc_s = [s["substage_time_total_s"]["REL:DESCEND_RELEASE"] / 2.0 for s in scenes]
    hook_app_s = [s["substage_time_total_s"]["HOOK:APPROACH_HOVER"] / 2.0 for s in scenes]

    zsmooth_summary: Dict[str, Any] = {}
    for cfg_label in sorted({r["label"] for r in mj_zsmooth["results"]}):
        rows = [r for r in mj_zsmooth["results"] if r["label"] == cfg_label]
        hp21s = [r["tension"]["hp21_10hz_std_kg"] for r in rows]
        raws = [r["tension"]["raw_std_kg"] for r in rows]
        clrs = [r["min_clearance_m"] for r in rows]
        sws = [r["loaded_max_swing_deg"] for r in rows]
        azs = [r["uav_az_std_ms2"] for r in rows]
        pfs = [r["tension"]["peak_freq_hz"] for r in rows if r["tension"].get("peak_freq_hz") is not None]
        zsmooth_summary[cfg_label] = {
            "n_scenes": len(rows),
            "hp21_10hz_std_kg_mean": round(float(np.mean(hp21s)), 3),
            "hp21_10hz_std_kg_median": round(float(np.median(hp21s)), 3),
            "hp21_10hz_std_kg_range": [round(float(min(hp21s)), 3), round(float(max(hp21s)), 3)],
            "raw_std_kg_mean": round(float(np.mean(raws)), 3),
            "raw_std_kg_median": round(float(np.median(raws)), 3),
            "raw_std_kg_range": [round(float(min(raws)), 3), round(float(max(raws)), 3)],
            "min_clearance_m_min": round(float(min(clrs)), 2),
            "loaded_max_swing_deg_max": round(float(max(sws)), 2),
            "uav_az_std_ms2_mean": round(float(np.mean(azs)), 3),
            "peak_freq_hz_median": round(float(np.median(pfs)), 3) if pfs else None,
            "per_scene": {
                r["site_id"]: {
                    "hp21_10hz_std_kg": r["tension"]["hp21_10hz_std_kg"],
                    "raw_std_kg": r["tension"]["raw_std_kg"],
                    "min_clearance_m": r["min_clearance_m"],
                    "loaded_max_swing_deg": r["loaded_max_swing_deg"],
                    "lap_time_s": r["lap_time_s"],
                    "lap_energy_wh": r["lap_energy_wh"],
                }
                for r in rows
            },
        }

    sweep_summary: Dict[str, Any] = {}
    for cfg_label in sorted({r["label"] for r in mj_sweep["results"]}):
        rows = [r for r in mj_sweep["results"] if r["label"] == cfg_label]
        sweep_summary[cfg_label] = {
            "hp21_10hz_mean_kg": round(float(np.mean([r["tension_raw_cfrc"]["hp21_10hz_std_kg"] for r in rows])), 3),
            "raw_std_mean_kg": round(float(np.mean([r["tension_raw_cfrc"]["raw_std_kg"] for r in rows])), 3),
            "rigid_az_hp21_mean_kg": round(float(np.mean([r["rigid_uav_az_equiv"]["hp21_10hz_std_kg"] for r in rows])), 3),
            "A0058_S0132_max_swing_deg": next((r["loaded_max_swing_deg"] for r in rows if r["site_id"] == "A0058_S0132"), None),
        }

    real_hook_first_med = real_deep["distributions"]["hook_dwell_first"]["median"]
    real_hook_rep_med = real_deep["distributions"]["hook_dwell_repeat"]["median"]
    real_hook_flt_med = emp_official["lift_f10_7_dwell_calibration"]["hook_dwell_s"]["median"]
    real_drop_flt_med = emp_official["lift_f10_7_dwell_calibration"]["drop_dwell_s"]["median"]

    mj_hook1_overhead_s = round(float(np.median(hook1_vxy)) - 19.5, 2)
    mj_hook2_overhead_s = round(float(np.median(hook2_vxy)) - 16.5, 2)
    mj_drop1_overhead_s = round(float(np.median(drop1_vxy)) - 8.8, 2)
    mj_drop2_overhead_s = round(float(np.median(drop2_vxy)) - 8.8, 2)

    report: Dict[str, Any] = {
        "metadata": {
            "report_version": "zhushan_env_v2.1_task3_calibration",
            "sources": {
                "official_empirical_json": str(EMP_PATH),
                "deep_lift_parquet_analysis": str(OUT_DIR / "real_lift_empirical.json"),
                "mujoco_baseline_5scenes": str(OUT_DIR / "mujoco_baseline_5scenes.json"),
                "mujoco_tension_sweep": str(OUT_DIR / "mujoco_tension_sweep.json"),
                "mujoco_zsmooth_alignment": str(OUT_DIR / "mujoco_zsmooth_alignment.json"),
            },
        },
        "code_audit": {
            "env_gym_py": {
                "path": "/data/bamboo_mujoco_sim/zhushan_env/env_gym.py",
                "init_signature_and_profiles": "L182-246: ZhushanSlingEnv.__init__; loads _phi_models (L240-243), _spec (L244), _ap_base = dict(V5_ACTION_PROFILES[self.airframe]) (L245).",
                "mujoco_simconfig_dwells": "L547-559: _ensure_mujoco_model passes hook_dwell_s=self._ap_base['hook_first_s'] (L556) and release_dwell_s=self._ap_base['release_s'] (L557) into SimConfig (note: SimConfig values are informational; runtime stepping reads _ap_base directly in _step_mujoco).",
                "reset_path": "L710-775: reset() handles route_params/wind_ms/start_soc_pct/payload_kg (L719-732), sets active speeds/clearances from _ap_base (L758-762), branches to reduced (L764-780) or mujoco (L782-895).",
                "reduced_aero_multipliers": "L957-1001: _compute_aero_speed_multipliers(tau_base_s, q_kg, speed_mult) computes f_raw = (2*d_m/v_nom)/tau_base_s (L976), f_ct = clip(0.7732*f_raw, 0.05, 0.85) (L978), f_ce = clip(1.0945*f_raw, 0.05, 0.85) (L979), tau_mult (L982), r_mass (L988-991), e_mult (L996-1000).",
                "reduced_step_physics": "L1031-1052: _step_reduced calls pl.predict_lap_physics(d_m, dh_m, slope_far_deg, elev_base_m, wind_ms, q_kg, self._phi) (L1031-1039), then multiplies tau_s = tau_base_s * tau_mult (L1043) and e_wh = e_base_wh * e_mult (L1044), then pl.soc_drop(e_wh, self._soc_pct, nominal_kwh) (L1045).",
                "mujoco_dwell_reads": "L1197-1199: _step_mujoco reads hook_first_s = float(self._ap_base['hook_first_s']), hook_repeat_s = float(self._ap_base['hook_repeat_s']), release_s = float(self._ap_base['release_s']) on every 20 Hz step.",
                "descend_hook_b_phase": "L1386-1451: DESCEND_HOOK_B has 2 substages: APPROACH_HOVER (L1400-1416, exits at h_err<0.85 & swing<6 & |v|<0.7 & t>1.2s, or timeout t>3.5s) and ALIGN_DWELL (L1417-1450). dwell_req = hook_first_s if self._lap_idx == 1 else hook_repeat_s (L1399). Timer increments at dt when tip_horiz<1.50 & tip_dz<1.20 & |v|<1.2 (or uav_horiz_b<2.1 & t>8.0) (L1433-1436), decays -0.25*dt if tip_horiz>2.8 (L1437-1438), attaches hook_weld at _hook_dwell_timer >= dwell_req (L1440-1450).",
                "climb_cruise_to_a_phase": "L1478-1521: CLIMB_CRUISE_TO_A computes z_target = _corridor_altitude(...) (L1493-1500) and calls _advance_pos_vel(..., az_max=4.0, dt) (L1510-1512). Root cause of 15x baseline tension noise is bang-bang vz_stop = sign(dz)*sqrt(2*az_max*|dz|) at L166 with az_max=4.0.",
                "settle_release_a_phase": "L1522-1605: SETTLE_RELEASE_A has 3 substages: WAIT_SETTLE (L1528-1554, calm_timer>=0.55s or t>=7.0s), DESCEND_RELEASE (L1556-1570, bundle_agl<0.38m or t>=11.0s), DWELL_RELEASE (L1571-1605). In DWELL_RELEASE, _m_eff ramps down over 0.6s (L1572-1573) and _release_dwell_timer += dt until >= release_s (L1580-1581), then releases hook_weld and tallies lap_time_s & lap_wh (L1582-1605).",
                "tension_computation": "L668-675: _compute_tension_N calls mj_rnePostConstraint and returns ||cfrc_int[seg0_body_id, 3:6]|| (called at 20 Hz at L1826).",
            },
            "physics_layer_py": {
                "path": "/data/bamboo_mujoco_sim/v5_irl/physics_layer.py",
                "t100_dwell_delta_precedent": "L366-374: physics_transfer_from_t100s already implements fixed-dwell delta coupling for T100: delta_tau_0 = -9.375 -> out['tau_0'] = max(25.0, t100s_phi['tau_0'] + delta_tau_0), and e_scale_mult *= tau_tgt_nom / tau_ref_nom (Energy = Power * Duration coupling).",
                "predict_lap_physics": "L433-511: tau_s = tau_0 + c_d*(d3d/300) + c_dhp*(ex_dhp/100) + c_dhn*(ex_dhn/100) + c_wind*(w/2) + c_q*((q-70)/30) + c_slope*(sl/30) + c_elev*((el-600)/500) (L465-475); e_wh = e_scale_mult * power_ratio * e_route (L494-504), where power_ratio uses ((m_empty+q)/m_ref_tot)^1.5 for T100S/empirical_fit (L486-487) and blended (p_hover/p_hover_ref)*((m_empty+q)/(m_empty+q_typ))^1.5 for transferred airframes (L488-490); route_extra supports tau_mult and e_mult (L506-509).",
                "frozen_v5_t100s_phi": {
                    "tau_0_s": 71.687,
                    "e_0_wh": 224.997,
                    "p_hover_kw": 10.6,
                    "empty_kg": 54.9,
                    "q_typ_kg": 72.852,
                },
            },
            "airframes_v5_py": {
                "path": "/data/bamboo_mujoco_sim/v5_irl/mujoco_v5/airframes_v5.py",
                "v5_action_profiles_lines": "L82-135: T100S/Future120 (hook_first=19.5, hook_repeat=16.5, release=8.8), T100 (15.0, 13.0, 7.8), T70 (17.5, 14.5, 8.2).",
                "propulsion_power_lines": "L190-315: V5PropulsionBattery integrates power_kW * 1000 * (dt / 3600) into energy_Wh (L295-296) and converts to SOC via v5_wh_to_soc_drop (L299).",
            },
            "wrappers_py": {
                "path": "/data/bamboo_mujoco_sim/zhushan_env/wrappers.py",
                "critical_airframe_clobber_pitfall": "L160-185: _apply_airframe_to_env resets base_env._phi = dict(base_env._phi_models[airframe]) (L168) and base_env._ap_base = dict(V5_ACTION_PROFILES[airframe]) (L170). Phase 2 MUST call a base_env._apply_dwell_calibration() helper inside _apply_airframe_to_env AND inside ZhushanSlingEnv.reset() so airframe switching never clobbers dwell_calibration.",
                "dr_init_lines": "L203-241: DomainRandomizationWrapper.__init__ validates range tuples via _validate_range (L221-226). Add signal_occlusion_scale_range: Tuple[float, float] = (1.0, 1.0) and dwell_randomize: bool = False (plus optional dwell_scale_range) right after wind_dir_deg_range (L210) and validate at L226.",
                "dr_reset_lines": "L256-342: DomainRandomizationWrapper.reset samples site (L291-294), airframe (L297-299), SOC & wind (L302-306), applies overrides (L309-316), merges into merged_opts (L322-326), calls self.env.reset(seed=None, options=merged_opts) (L328), and records self.last_randomization (L330-341). Insert signal_occlusion_scale and dwell sampling at L307-327 (passing via merged_opts['signal_occlusion_scale'] and merged_opts['dwell_override_s']) and log them into self.last_randomization & info['domain_rand'] (both enabled=False at L265-274 and enabled=True at L330-339).",
            },
            "unified_dwell_calibration_design": {
                "mode_name": "empirical_f10_7",
                "two_consistent_modes_explained": {
                    "option_A_direct_f10_7_timer_shift_from_v5": {
                        "description": "Replace V5 281-log action-profile medians (19.5 / 16.5 / 8.8s) with 48.4k-flight empirical medians (20.3 / 19.3 / 12.85s for T100S, scaled proportionally for T100/T70/Future120). Preserves exact V5 structural semantics.",
                        "t100s_timers_s": {"hook_first_s": 20.3, "hook_repeat_s": 19.3, "release_s": 12.85},
                        "t100s_delta_vs_v5_s": {"delta_hook_first_s": 0.80, "delta_hook_repeat_s": 2.80, "delta_release_s": 4.05, "lap1_total_delta_s": 4.85, "repeat_lap_total_delta_s": 6.85},
                        "warning": "Because MuJoCo adds +8.2s/+6.1s (hook) and +11.0s/+7.1s (drop) of non-timer vxy<=1.0 overhead, setting timers to 20.3/19.3/12.85s makes MuJoCo observable vxy<=1.0 dwells ~28.5/25.4/22.0s (+8-9s longer than real 10 Hz logs).",
                    },
                    "option_B_overhead_compensated_observable_match_RECOMMENDED": {
                        "description": "Subtract MuJoCo measured non-timer vxy<=1.0 overhead (hook: 8.2s lap1 / 6.1s repeat; drop: 9.0s avg) so MuJoCo observable vxy<=1.0 hover dwell matches real 48.4k-flight empirical medians (20.3s first hook, 19.3s repeat hook, 12.85s drop).",
                        "t100s_timers_s": {"hook_first_s": 12.1, "hook_repeat_s": 13.2, "release_s": 3.85},
                        "t100s_delta_vs_v5_s": {"delta_hook_first_s": -7.4, "delta_hook_repeat_s": -3.3, "delta_release_s": -4.95, "lap1_total_delta_s": -12.35, "repeat_lap_total_delta_s": -8.25},
                        "benefit": "Directly aligns MuJoCo observable vxy<=1.0 hook/drop windows to real DJI 10 Hz trajectories AND pulls MuJoCo lap cycle time closer to real median 94.5s (vs V5 baseline 100-170s).",
                    },
                },
                "reduced_backend_coupling_formula": {
                    "duration": "In _step_reduced (after L1043 tau_s = tau_base_s * tau_mult): compute lap_delta_hook_s = active_hook_s(lap_idx) - v5_hook_s(lap_idx) and lap_delta_release_s = active_release_s - v5_release_s; tau_s = max(20.0, tau_s + lap_delta_hook_s + lap_delta_release_s). Do NOT multiply dwell delta by cruise speed_mult.",
                    "energy": "delta_e_dwell_wh = (P_hook_hover_kw * lap_delta_hook_s + P_release_dwell_kw * lap_delta_release_s) * (1000.0 / 3600.0); e_wh = max(20.0, e_wh + delta_e_dwell_wh).",
                    "measured_mujoco_hover_power_t100s": {
                        "P_hook_hover_kw": 6.00,
                        "P_hook_wh_per_s": 1.667,
                        "P_release_dwell_kw_flat_downhill": 7.20,
                        "P_release_wh_per_s": 2.000,
                        "airframe_scaling": "P_hook_hover_kw(af) = 6.00 * (af.p_hover_kw / 10.6) * ((af.empty_kg / 54.9) / ((af.empty_kg + af.q_typ_kg) / 127.75))**1.5; P_release_dwell_kw(af) = 1.20 * P_hook_hover_kw(af).",
                    },
                },
                "dwell_randomize_spec": {
                    "hook_scale": "clip(LogNormal(0.0, 0.45), 0.40, 2.00) -> matches real P10/med=0.40, P25/med=0.70, P75/med=1.37, P90/med=1.84",
                    "release_scale": "clip(LogNormal(0.0, 0.48), 0.50, 2.15) -> matches real P10/med=0.52, P25/med=0.69, P75/med=1.52, P90/med=2.13",
                    "plumbing": "Pass sampled dict {'hook_first_s', 'hook_repeat_s', 'release_s'} via options['dwell_override_s'] into env.reset() so both backends apply identical per-episode dwells.",
                },
            },
        },
        "real_lift_empirical_51355_flights": {
            "corpus_summary": {
                "total_flights_all_ops": emp_official["total_flights_parquet"],
                "total_10hz_frames_all_ops": emp_official["total_10hz_frames"],
                "lift_flights_total": real_deep["totals"]["n_flights"],
                "lift_10hz_frames": real_deep["totals"]["n_rows"],
                "lift_flights_with_laps": real_deep["totals"]["flights_with_laps"],
                "lift_flights_with_f10_7": real_deep["totals"]["flights_with_f10_7"],
                "f10_7_matched_pickups": real_deep["totals"]["f10_7_matched_up"],
                "f10_7_matched_drops": real_deep["totals"]["f10_7_matched_dn"],
                "f10_7_telemetry_note": (
                    "f10_event (protobuf field f10.7) is populated on 47.67M / 243.44M frames (~2 Hz) with signed int16 values "
                    "(-2..12+, sentinel 32767.0 = 1.70M rows), not a sparse binary hook/drop trigger. Consequently 99.99% of load_kg "
                    "hysteresis transitions (>20 kg for 2s / <10 kg for 2s) match an f10.7 frame within ~0.25s; dwell anchors are therefore "
                    "robustly determined by load_kg hysteresis + vxy<=1.0 m/s contiguous hover windows."
                ),
            },
            "official_empirical_calibration_signal_dwell_json": emp_official["lift_f10_7_dwell_calibration"],
            "dwell_distributions_s": {
                "hook_dwell_flight_median": real_deep["distributions"]["hook_dwell_flight_med"],
                "hook_dwell_all_events": real_deep["distributions"]["hook_dwell_all"],
                "hook_dwell_first_lap": real_deep["distributions"]["hook_dwell_first"],
                "hook_dwell_repeat_laps": real_deep["distributions"]["hook_dwell_repeat"],
                "drop_dwell_flight_median": real_deep["distributions"]["drop_dwell_flight_med"],
                "drop_dwell_all_events": real_deep["distributions"]["drop_dwell_all"],
            },
            "cycle_time_and_geometry": {
                "lap_cycle_up2up_s": real_deep["distributions"]["lap_cycle_up2up"],
                "lap_cycle_dn2dn_s": real_deep["distributions"]["lap_cycle_dn2dn"],
                "lap_cycle_flight_median_s": real_deep["distributions"]["lap_cycle_flight_med"],
                "loaded_leg_s": real_deep["distributions"]["loaded_leg_s"],
                "unloaded_leg_s": real_deep["distributions"]["unloaded_leg_s"],
                "n_load_laps_per_flight": real_deep["distributions"]["n_load_laps_list"],
                "lap_horiz_dist_m": real_deep["distributions"]["lap_d_m"],
                "lap_dh_m": real_deep["distributions"]["lap_dh_m"],
                "cruise_vxy_med_ms": real_deep["distributions"]["cruise_vxy_med"],
                "real_cruise_vz_az_5shards": mj_zsmooth["real_cruise_vz_az"],
            },
            "dynamic_tension_std_kg": {
                "all_loaded_concat_hp21_official": real_deep["distributions"]["dyn_tension_std_all_loaded_hp21"],
                "pure_loaded_cruise_hp21_10hz": real_deep["distributions"]["dyn_tension_std_cruise_hp21"],
                "pure_loaded_cruise_hp11_10hz": real_deep["distributions"]["dyn_tension_std_cruise_hp11"],
                "pure_loaded_cruise_raw_std": real_deep["distributions"]["dyn_tension_std_cruise_raw"],
                "pure_loaded_cruise_rel_hp21_std": real_deep["distributions"]["dyn_tension_rel_std_cruise_hp21"],
                "pure_loaded_cruise_rel_raw_std": real_deep["distributions"]["dyn_tension_rel_std_cruise_raw"],
                "pure_loaded_cruise_peak_freq_hz": real_deep["distributions"]["dyn_tension_peak_freq_hz"],
                "pure_cruise_hp21_by_load_bin": real_deep["dyn_hp21_by_load_bin"],
                "metric_artifact_warning": (
                    "Official dynamic_tension_std_kg (median 2.531 kg) concatenates all load_kg>20 samples across laps before applying "
                    "the 2.1s moving average, splicing pickup/drop ramps across lap boundaries. On clean contiguous loaded cruise "
                    "segments (load_kg>20 & vxy>=2.0 m/s, 1s edge trim, n=46,137 flights), the true high-pass residual std is median 0.567 kg "
                    "(mean 0.647 kg, P10=0.314, P90=0.973 kg; 0.8% of payload) and total cruise std is median 2.352 kg (mean 2.571 kg, "
                    "P10=1.009, P90=4.272 kg; 3.2% of payload), with dominant oscillation frequency median 0.151 Hz (matching 10.5-12 m pendulum f0=0.144-0.154 Hz)."
                ),
            },
        },
        "mujoco_5scene_baseline_and_dwell_overhead": {
            "airframe": "T100S",
            "wind_ms": 4.0,
            "gust_amp_ms": 1.0,
            "v5_configured_timers_s": {"hook_first_s": 19.5, "hook_repeat_s": 16.5, "release_s": 8.8},
            "measured_vxy1_dwells_5scenes": {
                "hook_lap1_s": hook1_vxy,
                "hook_lap1_median_s": round(float(np.median(hook1_vxy)), 2),
                "hook_lap1_overhead_above_timer_s": mj_hook1_overhead_s,
                "hook_lap2_s": hook2_vxy,
                "hook_lap2_median_s": round(float(np.median(hook2_vxy)), 2),
                "hook_lap2_overhead_above_timer_s": mj_hook2_overhead_s,
                "drop_lap1_s": drop1_vxy,
                "drop_lap1_median_s": round(float(np.median(drop1_vxy)), 2),
                "drop_lap1_overhead_above_timer_s": mj_drop1_overhead_s,
                "drop_lap2_s": drop2_vxy,
                "drop_lap2_median_s": round(float(np.median(drop2_vxy)), 2),
                "drop_lap2_overhead_above_timer_s": mj_drop2_overhead_s,
            },
            "measured_substage_overheads_per_lap_s": {
                "HOOK_APPROACH_HOVER_median_s": round(float(np.median(hook_app_s)), 2),
                "REL_WAIT_SETTLE_median_s": round(float(np.median(rel_wait_s)), 2),
                "REL_DESCEND_RELEASE_median_s": round(float(np.median(rel_desc_s)), 2),
            },
            "measured_hover_power_kw_5scenes": {
                "HOOK_ALIGN_DWELL_mean_kw": round(float(np.mean(hook_align_kw)), 3),
                "DESCEND_HOOK_B_mean_kw": round(float(np.mean(hook_phase_kw)), 3),
                "REL_DWELL_RELEASE_median_kw": round(float(np.median(rel_dwell_kw)), 3),
                "REL_DWELL_RELEASE_per_scene_kw": [round(x, 3) for x in rel_dwell_kw],
                "SETTLE_RELEASE_A_mean_kw": round(float(np.mean(rel_phase_kw)), 3),
                "steep_pad_descend_timeout_bug_note": (
                    "On A0058_S0132, REL:DESCEND_RELEASE hit its 11.0s timeout (22.0s across 2 laps) before bundle_agl<0.38m, "
                    "causing REL:DWELL_RELEASE to hover loaded at 18.31 kW instead of slack-line 7.15 kW."
                ),
            },
            "baseline_tension_5scenes": {
                "hp21_10hz_std_kg_mean": round(float(np.mean(base_hp21)), 3),
                "hp21_10hz_std_kg_median": round(float(np.median(base_hp21)), 3),
                "hp21_10hz_std_kg_range": [round(float(min(base_hp21)), 3), round(float(max(base_hp21)), 3)],
                "raw_std_kg_mean": round(float(np.mean(base_raw)), 3),
                "raw_std_kg_median": round(float(np.median(base_raw)), 3),
                "raw_std_kg_range": [round(float(min(base_raw)), 3), round(float(max(base_raw)), 3)],
                "peak_freq_hz_median": round(float(np.median(base_pf)), 3),
            },
            "per_scene_summary": [
                {
                    "site_id": s["site_id"],
                    "d_m": s["d_m"],
                    "dh_m": s["dh_m"],
                    "slope_far_deg": s["slope_far_deg"],
                    "mj_lap1_time_s": round(s["laps_summary"][0]["lap_time_s"], 2),
                    "mj_lap2_time_s": round(s["laps_summary"][1]["lap_time_s"], 2),
                    "reduced_tau_aligned_s": s["reduced_pred"]["tau_aligned_s"],
                    "mj_lap1_wh": round(s["laps_summary"][0]["lap_energy_wh"], 2),
                    "mj_lap2_wh": round(s["laps_summary"][1]["lap_energy_wh"], 2),
                    "reduced_e_aligned_wh": s["reduced_pred"]["e_aligned_wh"],
                    "mj_vxy1_hook_dwells_s": s["mj_vxy1_hook_dwells_s"],
                    "mj_vxy1_drop_dwells_s": s["mj_vxy1_drop_dwells_s"],
                    "tension_hp21_10hz_std_kg": s["tension_climb_cruise_summary"]["hp21_10hz_std_kg"],
                    "tension_raw_std_kg": s["tension_climb_cruise_summary"]["raw_std_kg"],
                    "tension_peak_freq_hz": s["tension_climb_cruise_summary"]["peak_freq_hz"],
                    "loaded_max_swing_deg": round(max(l["loaded_max_swing_deg"] for l in s["laps_summary"]), 2),
                }
                for s in scenes
            ],
        },
        "sim2real_tension_calibration": {
            "baseline_vs_real_gap": {
                "real_pure_cruise_hp21_median_kg": real_deep["distributions"]["dyn_tension_std_cruise_hp21"]["median"],
                "real_pure_cruise_raw_median_kg": real_deep["distributions"]["dyn_tension_std_cruise_raw"]["median"],
                "mujoco_baseline_hp21_median_kg": round(float(np.median(base_hp21)), 3),
                "mujoco_baseline_raw_median_kg": round(float(np.median(base_raw)), 3),
                "hp21_ratio_mujoco_over_real": round(float(np.median(base_hp21)) / real_deep["distributions"]["dyn_tension_std_cruise_hp21"]["median"], 2),
                "raw_ratio_mujoco_over_real": round(float(np.median(base_raw)) / real_deep["distributions"]["dyn_tension_std_cruise_raw"]["median"], 2),
            },
            "root_cause_decomposition": {
                "primary_cause_90pct": (
                    "Bang-bang vertical reference tracking in env_gym.py:_advance_pos_vel (L166: vz_stop = sign(dz)*sqrt(2*az_max*|dz|)) "
                    "called during CLIMB_CRUISE_TO_A with az_max=4.0 m/s^2 (L1511) over discrete DEM lookahead heights (_corridor_altitude L648-666). "
                    "Even at ZERO WIND (wind_ms=0, gust_amp_ms=0), rigid-body UAV vertical acceleration m_payload*(1 + uav_az/g) produces "
                    "hp21 = 5.17 / 14.30 / 8.51 kg across A0058_S0019 / A0048_S0035 / A0058_S0132, accounting for ~90% of cable tension std."
                ),
                "secondary_cause_10pct": (
                    "Low sling ball-joint damping (0.4 N*m*s/rad) and stiff hook_weld connect constraint (solref='0.03 1.0') in "
                    "src/physics/uav_builder.py (L681, 734, 775, 898), causing 2865 N axial impulse spikes and 28.2 deg loaded swing on steep sites (A0058_S0132)."
                ),
                "aerodynamic_drag_sensitivity": (
                    "Scaling _BUNDLE_CDA_BODY from 0.5x to 1.5x shifts hp21 tension std by <3% (13.58 -> 13.17 kg on A0048_S0035). "
                    "Keep _BUNDLE_CDA_BODY=[0.18, 1.65, 1.65] unchanged to preserve V5 momentum energy alignment."
                ),
            },
            "sweep_3scene_ablation_summary": sweep_summary,
            "zsmooth_plus_cable_5scene_verification": zsmooth_summary,
            "recommended_phase2_tuning_parameters": {
                "env_gym_climb_cruise_z_tracking": {
                    "target_location": "zhushan_env/env_gym.py L165-173 & L1510-1512",
                    "replace": "vz_stop = sign(dz)*sqrt(2*4.0*|dz|) with az_max=4.0 m/s^2",
                    "with_balanced_safe": {
                        "z_kp": 0.6,
                        "az_max_ms2": 0.6,
                        "note": "Or asymmetric az_up_max=0.8 / az_dn_max=0.5 m/s^2 for climb safety margin. Cuts 5-scene mean hp21 from 8.83 -> 1.32 kg (6.7x) and raw std from 11.92 -> 4.23 kg (2.8x), maintaining min_clearance >= 11.28 m on all 5 scenes.",
                    },
                    "with_tight_alignment": {
                        "z_kp": 0.5,
                        "az_max_ms2": 0.4,
                        "note": "Cuts 5-scene mean hp21 to 0.93 kg (inside real P75-P95 [0.75, 1.17] kg) and raw std to 3.68 kg (inside real P75-P95 [3.36, 4.86] kg); use asymmetric az_up=0.7 / az_dn=0.4 to keep A0009_S0026 clearance >= 12 m.",
                    },
                },
                "uav_builder_cable_and_weld": {
                    "target_location": "src/physics/uav_builder.py L681, L734, L775, L898 (or patched in env_gym.py:_ensure_mujoco_model after MJCF load)",
                    "sling_ball_damping": {"from": 0.4, "to": 1.8, "range": [1.8, 2.5]},
                    "sling_ball_stiffness": {"from": 0.05, "to": 0.10},
                    "hook_weld_solref": {"from": "0.03 1.0", "to": "0.08 1.5"},
                },
                "aerodynamic_drag": {
                    "target_location": "src/physics/aerodynamics_wind.py L140-141",
                    "_BUNDLE_CDA_BODY": "Keep [0.18, 1.65, 1.65] (no change needed)",
                    "_BUNDLE_KROT_BODY": {"from": [0.08, 1.80, 1.80], "to": [0.12, 2.70, 2.70], "note": "Optional 1.5x rotational damping for smoother bundle attitude"},
                },
                "optional_load_cell_telemetry_lpf": {
                    "target_location": "zhushan_env/env_gym.py L1826 (obs/info readout only, keeping raw physical forces intact)",
                    "first_order_lpf_tau_s": 0.30,
                    "effect": "Models DJI onboard ~0.5 Hz load-cell filter, bringing 10 Hz reported hp21 from ~1.0-1.3 kg directly onto real median 0.57 kg.",
                },
            },
        },
    }

    out_path = OUT_DIR / "dwell_and_tension_calibration_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[REPORT] WROTE {out_path} ({out_path.stat().st_size} bytes)")
    print(json.dumps({
        "real_hook_flt_med": real_hook_flt_med,
        "real_hook_first_med": real_hook_first_med,
        "real_hook_rep_med": real_hook_rep_med,
        "real_drop_flt_med": real_drop_flt_med,
        "mj_hook1_med": round(float(np.median(hook1_vxy)), 2),
        "mj_hook2_med": round(float(np.median(hook2_vxy)), 2),
        "mj_drop1_med": round(float(np.median(drop1_vxy)), 2),
        "mj_drop2_med": round(float(np.median(drop2_vxy)), 2),
        "base_hp21_med": round(float(np.median(base_hp21)), 3),
        "zsmooth_summary": {k: {kk: vv for kk, vv in v.items() if kk != "per_scene"} for k, v in zsmooth_summary.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
