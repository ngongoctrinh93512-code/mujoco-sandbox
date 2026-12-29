"""Compile Eval 1 (Reduced OOD + Battery-Mismatch Stress) & Eval 2 (500 Hz MuJoCo OOD)
into universal_rl_cross_machine_report.json and summary.md.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

EXP_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/icml2027_benchmark/exp3_universal_rl_baselines")
sys.path.insert(0, str(EXP_DIR))

from eval_reduced_ood import build_all_policies
from physics_and_policies import (
    AIRFRAME_DATASHEETS,
    TAU_SWAP_S,
    TRAIN_INDICES,
    VAL_INDICES,
    load_20sites_split,
    make_reduced_env,
)
from zhushan_env.spaces import kg_to_payload_ratio, mult_to_speed_ratio

POLICY_ORDER = [
    "Heuristic_90DoD",
    "V5_Structural_IRL",
    "BlackBox_BC_NoPhysics",
    "SingleMachine_PPO_T100",
    "Universal_PPO_NoPhysicsScale",
    "Ours_PhysicsConditioned_Universal_RL",
]
EVAL1_AIRFRAMES = ["T70", "T100", "T100S", "Future120", "FC200"]
EVAL2_AIRFRAMES = ["T70", "T100", "T100S", "Future120"]


def run_ood_battery_stress() -> Dict[str, Any]:
    """Bonus OOD battery-to-payload mismatch stress test (T70_Degraded1.05kWh & FC200_SinglePack2.15kWh)."""
    _, val_sites = load_20sites_split()
    policies = build_all_policies()
    configs = [
        ("T70_Degraded1.05kWh", "T70", 1.05),
        ("FC200_SinglePack2.15kWh", "FC200", 2.1525),
    ]
    out: Dict[str, Any] = {}
    for tag, af, kwh in configs:
        out[tag] = {}
        for pol in policies:
            safes, lows, pphs, ths, ends, laps, sheds = [], [], [], [], [], [], []
            for s in val_sites:
                for sd in (101, 202, 303):
                    env, spec = make_reduced_env(af, s["site_id"], max_laps=10, wind_ms=3.5, dwell_randomize=True, seed=sd)
                    env.nominal_kwh = kwh
                    env._phi["nominal_kwh"] = kwh
                    obs, info = env.reset(seed=sd)
                    si = env.get_site_info()
                    si["airframe"] = af
                    pol.reset(si)
                    cap_kg, v_nom = float(spec["cap_kg"]), float(spec["v_cruise"])

                    def _lo(o, inf):
                        lo = env._build_lap_obs()
                        lo["airframe"] = af
                        lo["cap_kg"] = cap_kg
                        lo["nominal_kwh"] = kwh
                        if o.size >= 13:
                            lo["rtk_state_norm"] = float(o[9])
                            lo["sat_cnt_norm"] = float(o[10])
                            lo["sky_occlusion_frac"] = float(o[11])
                            lo["pos_uncertainty_norm"] = float(o[12])
                        lo["rc_link_margin_db"] = float(inf.get("rc_link_margin_db", 15.0))
                        return lo

                    pl0 = pol.plan_next_lap(_lo(obs, info))
                    cq = float(np.clip(pl0.get("payload_kg", 0.78 * cap_kg), 15.0, cap_kg))
                    cs = float(np.clip((pl0.get("v_cruise_ms") or v_nom) / v_nom, 0.70, 1.30))
                    while True:
                        obs, _, term, trunc, info = env.step(
                            np.array([1.0, kg_to_payload_ratio(cq, cap_kg), mult_to_speed_ratio(cs)], dtype=np.float32)
                        )
                        if term or trunc:
                            break
                        pln = pol.plan_next_lap(_lo(obs, info))
                        if str(pln.get("action", "swap_battery")).lower() != "continue" or env._lap_idx >= env.max_laps:
                            env.step(np.array([-1.0, 0.5, 0.5], dtype=np.float32))
                            break
                        if pln.get("payload_kg") is not None:
                            cq = float(np.clip(pln["payload_kg"], 15.0, cap_kg))
                        if pln.get("v_cruise_ms") is not None:
                            cs = float(np.clip(float(pln["v_cruise_ms"]) / v_nom, 0.70, 1.30))
                    sm = env._build_episode_summary([])
                    cyc = sm["total_flight_s"] + (TAU_SWAP_S if env._swap_performed else 0.0)
                    safes.append(100.0 if sm["safety_passed"] else 0.0)
                    lows.append(100.0 if any(e.get("type") == "LOW_SOC_FORCED_LAND" for e in sm["events"]) else 0.0)
                    pphs.append(sm["cum_profit_yuan"] / max(cyc / 3600.0, 1e-6))
                    ths.append(sm["ton_per_hour"])
                    ends.append(sm["end_soc_pct"])
                    laps.append(sm["n_laps_completed"])
                    lps = sm.get("laps", [])
                    sh = (len(lps) >= 2) and (float(lps[-1]["payload_kg"]) < 0.90 * float(np.mean([float(x["payload_kg"]) for x in lps[:-1]])))
                    sheds.append(100.0 if sh else 0.0)
                    env.close()
            out[tag][pol.name] = {
                "n_episodes": len(safes),
                "safety_pass_pct": round(float(np.mean(safes)), 2),
                "low_soc_forced_land_pct": round(float(np.mean(lows)), 2),
                "hourly_net_profit_yuan": round(float(np.mean(pphs)), 2),
                "ton_per_hour": round(float(np.mean(ths)), 3),
                "end_soc_pct": round(float(np.mean(ends)), 2),
                "tail_lap_shed_pct": round(float(np.mean(sheds)), 2),
                "mean_laps": round(float(np.mean(laps)), 2),
            }
    return out


def main() -> None:
    train_logs = json.loads((EXP_DIR / "training_logs.json").read_text(encoding="utf-8"))
    eval1 = json.loads((EXP_DIR / "eval1_reduced_ood.json").read_text(encoding="utf-8"))
    eval2 = json.loads((EXP_DIR / "eval2_mujoco_500hz_ood.json").read_text(encoding="utf-8"))
    bc_meta = json.loads((EXP_DIR / "bc_dataset_meta.json").read_text(encoding="utf-8"))
    stress = run_ood_battery_stress()

    report = {
        "experiment": "ICML2027_Exp3_Universal_CrossMachine_RL_and_Baselines",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compute_node": "TG150-worker14 (CPU-only, zero GPU usage)",
        "zero_leakage_protocol": {
            "train_site_indices": TRAIN_INDICES,
            "val_site_indices": VAL_INDICES,
            "val_site_ids": eval2["val_sites"],
            "ours_anchor_airframe": "T100_only",
            "ours_synthetic_dr_scale_range": [0.50, 2.20],
            "ours_zero_target_airframe_exposure": ["T70", "T100S", "Future120", "FC200"],
            "shared_ppo_speed_envelope_mult": [0.75, 1.20],
            "frozen_zhushan_env_modified": False,
        },
        "airframe_datasheets": AIRFRAME_DATASHEETS,
        "bc_dataset_meta": bc_meta,
        "training_logs": train_logs,
        "eval1_reduced_ood": eval1,
        "eval1b_ood_battery_stress": stress,
        "eval2_mujoco_500hz_ood": eval2,
    }
    out_json = EXP_DIR / "universal_rl_cross_machine_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Build concise, publication-ready summary.md
    lines: List[str] = []
    lines.append("# ICML 2027 Benchmark — Exp 3: Universal Cross-Machine RL & Strong Baselines")
    lines.append("")
    lines.append("## Zero-Leakage Protocol")
    lines.append("- **Training mountains**: 16 sites (`TRAIN_INDICES`, strictly excluding `VAL_INDICES = [2, 7, 12, 17]`).")
    lines.append(f"- **Held-out OOD mountains**: `{', '.join(eval2['val_sites'])}` (spanning `<15°`, `15–25°`, `25–35°`, `>35°` slope tiers).")
    lines.append("- **Zero-shot airframe isolation**: `Ours_PhysicsConditioned_Universal_RL` anchors strictly on `T100` physics + synthetic Physics-Envelope DR (`0.50×–2.20×`), with **zero exposure** to `T70`, `T100S`, `Future120`, or `FC200` (140 kg) during training or checkpoint selection.")
    lines.append("- **Apples-to-apples action envelope**: All 3 PPO policies share the identical cruise speed envelope `[0.75, 1.20] × v_nom`.")
    lines.append("")

    lines.append("## Eval 1 — Reduced Backend OOD Matrix (5 Airframes × 4 Unseen Mountains × 3 Seeds = 360 Episodes)")
    lines.append("")
    lines.append("### Aggregate Across All 5 Airframes (`T70`, `T100`, `T100S`, `Future120`, `FC200`)")
    lines.append("| Policy | Safety Pass % | Low-SOC Land % | Hourly Net Profit (RMB/h) | Productivity (t/h) | End SOC % | Tail-Lap Shed % | Mean Laps |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for pn in POLICY_ORDER:
        s = eval1["summary_all_5af"][pn]
        bold = "**" if pn == "Ours_PhysicsConditioned_Universal_RL" else ""
        lines.append(
            f"| {bold}{pn}{bold} | {s['safety_pass_pct']:.1f}% | {s['low_soc_forced_land_pct']:.1f}% | "
            f"{bold}{s['hourly_net_profit_yuan']:.1f}{bold} | {s['ton_per_hour']:.2f} | {s['end_soc_pct']:.1f}% | "
            f"{s['tail_lap_shed_pct']:.1f}% | {s['mean_laps']:.2f} |"
        )
    lines.append("")

    lines.append("### Per-Airframe Hourly Net Profit (RMB/h) & Safety Pass % (Reduced OOD)")
    lines.append("| Policy | T70 (65 kg, OOD) | T100 (83 kg, In-Dist) | T100S (93 kg, OOD) | Future120 (120 kg, OOD) | FC200 (140 kg, OOD) | OOD 4-AF Mean |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for pn in POLICY_ORDER:
        cols = []
        for af in EVAL1_AIRFRAMES:
            c = eval1["summary_by_airframe"][pn][af]
            cols.append(f"{c['hourly_net_profit_yuan']:.1f} ({c['safety_pass_pct']:.0f}%)")
        ood = eval1["summary_ood_4af"][pn]
        bold = "**" if pn == "Ours_PhysicsConditioned_Universal_RL" else ""
        lines.append(
            f"| {bold}{pn}{bold} | " + " | ".join(cols) + f" | {bold}{ood['hourly_net_profit_yuan']:.1f} ({ood['safety_pass_pct']:.0f}%){bold} |"
        )
    lines.append("")

    lines.append("### Eval 1B — Extreme OOD Battery-to-Payload Mismatch Stress Test (Zero Retraining)")
    lines.append("| Policy | T70 Degraded 1.05 kWh: Safe% / LowSOC% / RMB/h | FC200 Single-Pack 2.15 kWh: Safe% / LowSOC% / RMB/h |")
    lines.append("|---|---:|---:|")
    for pn in POLICY_ORDER:
        s1 = stress["T70_Degraded1.05kWh"][pn]
        s2 = stress["FC200_SinglePack2.15kWh"][pn]
        bold = "**" if pn == "Ours_PhysicsConditioned_Universal_RL" else ""
        lines.append(
            f"| {bold}{pn}{bold} | {s1['safety_pass_pct']:.1f}% / {s1['low_soc_forced_land_pct']:.1f}% / {s1['hourly_net_profit_yuan']:.1f} | "
            f"{s2['safety_pass_pct']:.1f}% / {s2['low_soc_forced_land_pct']:.1f}% / {s2['hourly_net_profit_yuan']:.1f} |"
        )
    lines.append("")

    lines.append("## Eval 2 — Real 500 Hz MuJoCo 3D Physics OOD Matrix (4 Airframes × 4 Unseen Mountains = 16 Combos / Policy)")
    lines.append("Config: `canopy_aware_clearance=True`, `dwell_calibration='empirical_f10_7'`, `calibrate_cable_dynamics=True`, `enable_signal_occlusion=True`, `enable_rc_link_model=True`, `wind_ms=3.5`, `max_laps=3`.")
    lines.append("")
    lines.append("### Aggregate Across All 16 Unseen Mountain–Airframe Combos (500 Hz MuJoCo)")
    lines.append("| Policy | Safety Pass % | Canopy Clip % | Min Canopy Clr (m) | Max Loaded Swing (°) | Hourly Net Profit (RMB/h) | Productivity (t/h) | End SOC % | Mean Laps |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for pn in POLICY_ORDER:
        s = eval2["summary_all_4af"][pn]
        bold = "**" if pn == "Ours_PhysicsConditioned_Universal_RL" else ""
        lines.append(
            f"| {bold}{pn}{bold} | {s['safety_pass_pct']:.1f}% | {s['canopy_clip_pct']:.1f}% | "
            f"{s['min_canopy_clearance_m']:.2f} | {s['max_loaded_swing_deg']:.2f} | "
            f"{bold}{s['hourly_net_profit_yuan']:.1f}{bold} | {s['ton_per_hour']:.2f} | {s['end_soc_pct']:.1f}% | {s['mean_laps']:.2f} |"
        )
    lines.append("")

    lines.append("### Per-Airframe 500 Hz MuJoCo Breakdown (Hourly Net Profit RMB/h | Max Loaded Swing ° | Safety %)")
    lines.append("| Policy | T70 (OOD) | T100 (In-Dist) | T100S (OOD) | Future120 (OOD) | OOD 3-AF Mean |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for pn in POLICY_ORDER:
        cols = []
        for af in EVAL2_AIRFRAMES:
            c = eval2["summary_by_airframe"][pn][af]
            cols.append(f"{c['hourly_net_profit_yuan']:.1f} / {c['max_loaded_swing_deg']:.1f}° / {c['safety_pass_pct']:.0f}%")
        ood = eval2["summary_ood_3af"][pn]
        bold = "**" if pn == "Ours_PhysicsConditioned_Universal_RL" else ""
        lines.append(
            f"| {bold}{pn}{bold} | " + " | ".join(cols) +
            f" | {bold}{ood['hourly_net_profit_yuan']:.1f} / {ood['max_loaded_swing_deg']:.1f}° / {ood['safety_pass_pct']:.0f}%{bold} |"
        )
    lines.append("")

    out_md = EXP_DIR / "summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"REPORT_COMPILED_OK json={out_json} md={out_md}", flush=True)


if __name__ == "__main__":
    main()
