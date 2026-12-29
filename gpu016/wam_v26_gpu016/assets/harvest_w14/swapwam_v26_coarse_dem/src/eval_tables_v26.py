#!/usr/bin/env python3
"""Unified 2-Table Closed-Loop Evaluation Harness for Swap-WAM v2.6 Coarse-30m-DEM Campaign.

Tier 1 Core Realistic First-Flight Benchmark:
  - Public 30 m bare-earth DEM ONLY (`sample_coarse_30m_bare_dem`, 0% 1 m canopy CHM)
  - `god_view_lookahead=False` strictly enforced for all onboard policies
  - Under `dynamic_drift`, `zs_world_coarse` strictly uses nominal unshifted `(x_nom, y_nom)`
  - Fresh-battery eval `[98, 96, 95, 97]%` and Scheme A symmetric accounting (`failure_zero_cargo_credit=False`)
  - Separate `God-View Oracle` (Tier 2 upper bound) strictly gated by `god_view_lookahead=True`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from action_space_v26_coarse import (
    MAX_LEGAL_EMPTY_SPEED,
    MAX_LEGAL_LOADED_SPEED,
    build_coarse_onboard_action_menu,
    build_coarse_outbound_waypoints,
    build_oracle_action_menu,
)
from data_pipeline_v26 import DATA_DIR, build_episode_specs, load_campaign_configs
from v26_env_bridge import extract_onboard_state_20d, make_zhushan_env_v26

_CAM_CACHE: Dict[str, Any] = {}


def atomic_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_npz(path: Path, arrays: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def compute_unified_episode_accounting(
    *,
    raw_cargo_kg: float,
    raw_laps: int,
    total_flight_s: float,
    total_energy_wh: float,
    start_soc_pct: float,
    end_soc_pct: float,
    n_violations: int,
    min_canopy_clr_m: float,
    max_loaded_swing_deg: float,
    overload_putdown_count: int,
    bundle_tip_touch_count: int,
    deep_discharge_penalty_yuan: float,
    tension_overload_penalty_yuan: float,
    stop_reason: str,
    rates: Dict[str, Any],
) -> Dict[str, Any]:
    """Unified 4-Metric Accounting Function (Scheme A symmetric accounting; ALL failures in denominator)."""
    fail_reasons: List[str] = []
    if int(n_violations) > 0:
        fail_reasons.append(f"violations={n_violations}")
    if float(min_canopy_clr_m) < float(rates["min_canopy_clearance_m"]):
        fail_reasons.append(f"canopy_clr={min_canopy_clr_m:.2f}m<3.0m")
    if float(max_loaded_swing_deg) > float(rates["max_loaded_swing_deg"]):
        fail_reasons.append(f"swing={max_loaded_swing_deg:.1f}deg>{float(rates['max_loaded_swing_deg']):.0f}deg")
    if float(end_soc_pct) < float(rates["min_safe_end_soc_pct"]):
        fail_reasons.append(f"low_soc={end_soc_pct:.1f}%<15%")
    if int(bundle_tip_touch_count) > 0:
        fail_reasons.append(f"bundle_tip_touch={bundle_tip_touch_count}")
    if stop_reason in ("safety", "failure", "crash"):
        fail_reasons.append(f"stop={stop_reason}")

    safe_pass = len(fail_reasons) == 0
    zero_credit = bool(rates.get("failure_zero_cargo_credit", False))
    valid_cargo_kg = float(raw_cargo_kg) if (safe_pass or not zero_credit) else 0.0
    valid_laps = int(raw_laps) if (safe_pass or not zero_credit) else 0

    total_time_s = float(total_flight_s) + float(rates["tau_swap_s"])
    soc_drop_pct = max(0.0, float(start_soc_pct) - float(end_soc_pct))

    rev_yuan = valid_cargo_kg * float(rates["rev_yuan_per_ton"]) / 1000.0
    time_cost = total_time_s * float(rates["w_time_yuan_h"]) / 3600.0
    elec_cost = float(total_energy_wh) * float(rates["c_elec_yuan_kwh"]) / 1000.0
    swap_cost = float(rates["c_swap_yuan"])
    net_yuan = (
        rev_yuan
        - time_cost
        - elec_cost
        - swap_cost
        - float(deep_discharge_penalty_yuan)
        - float(tension_overload_penalty_yuan)
    )
    net_yuan_per_h = 3600.0 * net_yuan / max(total_time_s, 1.0)
    wh_per_ton = (1000.0 * float(total_energy_wh) / valid_cargo_kg) if valid_cargo_kg > 1.0 else None

    return {
        "safe_pass": safe_pass,
        "failure_reasons": fail_reasons,
        "raw_cargo_kg": round(float(raw_cargo_kg), 2),
        "raw_laps": int(raw_laps),
        "valid_cargo_kg": round(valid_cargo_kg, 2),
        "valid_laps": valid_laps,
        "deep_discharge_penalty_yuan": round(float(deep_discharge_penalty_yuan), 3),
        "tension_overload_penalty_yuan": round(float(tension_overload_penalty_yuan), 3),
        "total_time_s": round(total_time_s, 2),
        "total_flight_s": round(float(total_flight_s), 2),
        "total_energy_wh": round(float(total_energy_wh), 2),
        "start_soc_pct": round(float(start_soc_pct), 2),
        "end_soc_pct": round(float(end_soc_pct), 2),
        "soc_drop_pct": round(soc_drop_pct, 2),
        "wh_per_ton": round(wh_per_ton, 1) if wh_per_ton is not None else None,
        "net_yuan": round(net_yuan, 3),
        "net_yuan_per_h": round(net_yuan_per_h, 2),
        "n_violations": int(n_violations),
        "min_canopy_clr_m": round(float(min_canopy_clr_m), 3),
        "max_loaded_swing_deg": round(float(max_loaded_swing_deg), 2),
        "swing_over_20_warn": bool(float(max_loaded_swing_deg) > 20.0),
        "overload_putdown_count": int(overload_putdown_count),
        "bundle_tip_touch_count": int(bundle_tip_touch_count),
    }


def aggregate_records_strict(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate episodes with ALL failures strictly in the denominator."""
    n = len(records)
    if n == 0:
        return {"n": 0}
    n_ok = sum(1 for r in records if r["safe_pass"])
    tot_valid_kg = sum(float(r["valid_cargo_kg"]) for r in records)
    tot_laps = sum(int(r["valid_laps"]) for r in records)
    tot_time_s = sum(float(r["total_time_s"]) for r in records)
    tot_wh = sum(float(r["total_energy_wh"]) for r in records)
    tot_net = sum(float(r["net_yuan"]) for r in records)
    mean_soc_drop = sum(float(r["soc_drop_pct"]) for r in records) / n
    q_stds = [float(r.get("mean_q_std_kg", 0.0)) for r in records if float(r.get("mean_q_std_kg", 0.0)) > 0]
    putdowns = sum(int(r.get("overload_putdown_count", 0)) for r in records)
    return {
        "n": n,
        "safe_ok": n_ok,
        "safety_pass_rate_pct": round(100.0 * n_ok / n, 1),
        "mean_valid_cargo_kg": round(tot_valid_kg / n, 1),
        "mean_valid_laps": round(tot_laps / n, 2),
        "mean_total_time_s": round(tot_time_s / n, 1),
        "mean_total_energy_wh": round(tot_wh / n, 1),
        "mean_soc_drop_pct": round(mean_soc_drop, 1),
        "wh_per_ton": round(1000.0 * tot_wh / tot_valid_kg, 1) if tot_valid_kg > 1.0 else None,
        "net_yuan_per_h_all_denom": round(3600.0 * tot_net / max(tot_time_s, 1.0), 2),
        "mean_q_std_kg": round(sum(q_stds) / len(q_stds), 3) if q_stds else 0.0,
        "total_overload_putdowns": putdowns,
    }


def export_real_pilot_reference(splits: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Class (1): Extract empirical Real Pilot reference stats per regime from scenes_20 manifest."""
    manifest_path = Path(splits["real_pilot_reference_source"])
    if not manifest_path.is_file():
        return {}
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_site = {s["site_id"]: s for s in m.get("sites", [])}
    regime_sites = {
        "seen_site": splits["val_seen_sites"],
        "unseen_mountain": splits["unseen_mountain_test_sites"],
        "dynamic_drift": splits["dynamic_drift_test_sites"],
    }
    summary: Dict[str, Any] = {}
    for regime, sites in regime_sites.items():
        rows = [by_site[s] for s in sites if s in by_site]
        if not rows:
            continue
        mean_kg = float(np.mean([r.get("emp_med_total_payload_kg", 0.0) for r in rows]))
        mean_laps = float(np.mean([r.get("emp_mean_laps", 0.0) for r in rows]))
        _cfg_d = Path("/v26cfg") if Path("/v26cfg").is_dir() else Path(__file__).resolve().parent.parent / "config"
        rates_rp = json.loads((_cfg_d / "campaign_v26.json").read_text(encoding="utf-8"))["unified_accounting"]
        mean_total_time_s = float(np.mean([r.get("emp_mean_flight_s", 0.0) for r in rows])) + float(rates_rp["tau_swap_s"])
        mean_soc_drop = float(np.mean([r.get("emp_mean_start_soc", 97.0) - r.get("emp_mean_end_soc", 22.0) for r in rows]))
        est_wh = mean_soc_drop * 21.525
        wh_per_ton = (1000.0 * est_wh / mean_kg) if mean_kg > 1.0 else None
        net_yuan = (
            mean_kg * float(rates_rp["rev_yuan_per_ton"]) / 1000.0
            - (mean_total_time_s / 3600.0) * float(rates_rp["w_time_yuan_h"])
            - (est_wh / 1000.0) * float(rates_rp["c_elec_yuan_kwh"])
            - float(rates_rp["c_swap_yuan"])
        )
        net_yuan_per_h = 3600.0 * net_yuan / max(mean_total_time_s, 1.0)
        if regime == "dynamic_drift":
            summary[regime] = {
                "source": "empirical_dji_agras_sorties (not_observed_under_synthetic_drift)",
                "n_sites": len(rows),
                "n_empirical_sorties": int(sum(r.get("emp_n_sorties", 0) for r in rows)),
                "mean_valid_cargo_kg": None,
                "mean_valid_laps": None,
                "mean_total_time_s": None,
                "mean_total_energy_wh": None,
                "mean_soc_drop_pct": None,
                "wh_per_ton": None,
                "net_yuan_per_h_all_denom": None,
                "safety_pass_rate_pct": None,
                "unshifted_ref_cargo_kg": round(mean_kg, 1),
                "unshifted_ref_net_yuan_per_h": round(net_yuan_per_h, 2),
                "note": "N/A: synthetic +25m/+20m unannounced drift not present in field logs",
            }
        else:
            summary[regime] = {
                "source": "empirical_dji_agras_sorties (completed-sortie field ref; national T100S >=110kg sustained overload=13.6%)",
                "n_sites": len(rows),
                "n_empirical_sorties": int(sum(r.get("emp_n_sorties", 0) for r in rows)),
                "mean_valid_cargo_kg": round(mean_kg, 1),
                "mean_valid_laps": round(mean_laps, 2),
                "mean_total_time_s": round(mean_total_time_s, 1),
                "mean_total_energy_wh": round(est_wh, 1),
                "mean_soc_drop_pct": round(mean_soc_drop, 1),
                "wh_per_ton": round(wh_per_ton, 1) if wh_per_ton else None,
                "net_yuan_per_h_all_denom": round(net_yuan_per_h, 2),
                "safety_pass_rate_pct": None,
                "national_t100s_overload_110kg_pct": 13.6,
                "note": "Empirical completed-sortie field ref (DB2160 21.525 Wh/pp)",
            }
    atomic_json(out_dir / "real_pilot_reference.json", summary)
    return summary


def _camera(site: str) -> Any:
    from render50 import Camera, e40  # type: ignore

    if site not in _CAM_CACHE:
        _CAM_CACHE[site] = Camera(e40(site))
    return _CAM_CACHE[site]


def run_one_closed_loop(task: Tuple[Dict[str, Any], str, str, Dict[str, Any], bool, str]) -> Dict[str, Any]:
    """Execute one 500 Hz MuJoCo v2.6 Coarse-30m-DEM (or God-View Oracle) episode."""
    spec, policy, work_dir_str, cfg, require_v26, alt_limit_regime = task
    work_dir = Path(work_dir_str)
    dst = work_dir / "results" / f"{spec['ep_id']}__{policy}.json"
    if dst.is_file():
        return json.loads(dst.read_text(encoding="utf-8"))

    sys.path.insert(0, "/data/bamboo_mujoco_sim")
    sys.path.insert(0, "/e54/bench_src")
    from zhushan_env.env_gym import ZhushanSlingEnv  # type: ignore
    from battery import Play, pack_snaps, pick_snaps  # type: ignore

    is_oracle = policy == "god_view_oracle"
    env = make_zhushan_env_v26(
        ZhushanSlingEnv,
        site=spec["site"],
        seed=spec["seed"],
        start_soc_pct=spec["start_soc_pct"],
        wind_ms=spec["wind_ms"],
        wind_dir_deg=spec["wind_dir_deg"],
        gust_amp_ms=spec["gust_amp_ms"],
        regime=spec["regime"],
        god_view_lookahead=is_oracle,
        anti_swing_mode="zv2_active",
        alt_limit_regime=alt_limit_regime,
        bundle_mass_sigma_kg=spec["bundle_mass_sigma_kg"],
        pad_b_shift_xy_m=tuple(spec["pad_b_shift_xy_m"]),
        pad_b_shift_z_m=float(spec["pad_b_shift_z_m"]),
        gust_scale=float(spec["gust_scale"]),
        require_v26=require_v26,
        expected_sha256=cfg.get("expected_v26_sha256"),
    )

    t0 = time.monotonic()
    try:
        class ControllerV26Coarse(Play):
            def __init__(self) -> None:
                dummy_j = {
                    "key": spec["ep_id"],
                    "id": spec["ep_id"],
                    "part": "sim",
                    "site": spec["site"],
                    "split": "test",
                    "rep": 0,
                    "group": "external",
                    "soc": spec["start_soc_pct"],
                    "wind": spec["wind_ms"],
                    "wind_dir": spec["wind_dir_deg"],
                    "gust": spec["gust_amp_ms"],
                    "seed": spec["seed"],
                    "action_seed": spec["seed"],
                    "weights": [82.0] * 6,
                    "offers": [[78.0, 86.0, 1.0]] * 6,
                    "lateral": [[0.0] * 11] * 6,
                    "arc": 0.0,
                    "side": 0.0,
                    "mode": "open",
                    "caps": [40, 60],
                }
                super().__init__(env, dummy_j, False)
                self.policy_name = policy
                self.completed_laps: List[Dict[str, Any]] = []
                self.events: List[Dict[str, Any]] = []
                self._last_ob: Dict[str, Any] = {}
                self._max_swing_deg: float = 0.0
                self._active_v_empty: float = MAX_LEGAL_EMPTY_SPEED
                self._req_dir = work_dir / "req"
                self._ans_dir = work_dir / "ans"
                self._hist_wps_cache: Optional[List[List[float]]] = None
                self._coarse_outbound_wps: Optional[List[List[float]]] = None
                self._lap1_init_done: bool = False

            def _ensure_lap1_outbound_init(self) -> None:
                if self._lap1_init_done:
                    return
                self._lap1_init_done = True
                nom_d0 = float(getattr(env, "_nominal_d_m", env.d_m))
                if self.policy_name in ("hist_replay_prev1", "hist_replay_last5") and spec["regime"] in ("seen_site", "dynamic_drift"):
                    shift_z = float(spec.get("pad_b_shift_z_m", 0.0)) if spec["regime"] == "dynamic_drift" else 0.0
                    wps_h = []
                    seg_half = 0.5 * (nom_d0 / 12.0)
                    for k in range(1, 12):
                        xk = float(nom_d0 * k / 12.0)
                        max_surf = max(
                            float(env._ground_z(xs, 0.0)) + float(env._effective_canopy_h(xs, 0.0))
                            for xs in np.linspace(max(0.0, xk - seg_half), min(nom_d0, xk + seg_half), 7)
                        )
                        stale_offset = -shift_z * (k / 12.0)
                        wps_h.append([xk, 0.0, max_surf + 25.5 + stale_offset])
                    self._hist_wps_cache = wps_h
                    env.set_live_params(
                        payload_kg=86.0 if self.policy_name == "hist_replay_prev1" else 82.0,
                        v_cruise_ms=10.5 if self.policy_name == "hist_replay_last5" else 11.0,
                        h_margin_m=23.5,
                    )
                    env._custom_waypoints_xyz = list(self._hist_wps_cache)
                elif not is_oracle:
                    # Tier 1 Coarse-30m-DEM outbound plan (0% 1 m canopy CHM, nominal unshifted coords!)
                    self._coarse_outbound_wps = build_coarse_outbound_waypoints(
                        env, dist_m=nom_d0, h_margin_m=21.5
                    )
                    env.set_live_params(payload_kg=82.0, v_cruise_ms=10.5, h_margin_m=21.5)
                    env._custom_waypoints_xyz = list(self._coarse_outbound_wps)

            def _score_via_gpu(self, ctx: Dict[str, Any], snap: Dict[str, Any]) -> Tuple[int, str]:
                hist, _ = pick_snaps(self.samples, snap["t"] + 0.25 * np.arange(-16, 1))
                z = pack_snaps(hist)
                txt = json.dumps(ctx, sort_keys=True, allow_nan=False, default=lambda x: x.tolist())
                tok = hashlib.sha256(txt.encode() + z["state_vec"].tobytes()).hexdigest()
                req_f = self._req_dir / f"{tok}.npz"
                ans_f = self._ans_dir / f"{tok}.json"
                if not ans_f.is_file() and not req_f.is_file():
                    cam = _camera(spec["site"])
                    frames = np.stack([cam.snapshot(z, b) for b in range(17)])
                    atomic_npz(req_f, {"ctx": txt, "history": frames, "id": tok})
                w0 = time.monotonic()
                while not ans_f.is_file():
                    if (work_dir / "gpu_failed").is_file():
                        raise RuntimeError("GPU inference server failed")
                    if time.monotonic() - w0 > 1800:
                        raise TimeoutError(f"Inference timeout {ans_f}")
                    time.sleep(0.10)
                ans = json.loads(ans_f.read_text(encoding="utf-8"))
                scores = ans[self.policy_name]
                return int(np.argmax(scores)), tok

            def choose(self, snap: Dict[str, Any], i: int) -> None:
                budget_wh = max(0.0, (float(snap["soc"]) - 22.0) * 18.0)
                if self.completed_laps:
                    last_wh = float(self.completed_laps[-1].get("lap_energy_wh", 440.0))
                    est_wh = max(420.0, last_wh * 1.22)
                else:
                    est_wh = 440.0
                nom_d = float(getattr(env, "_nominal_d_m", env.d_m))
                if is_oracle:
                    self.opts = build_oracle_action_menu(
                        env, dist_m=float(env.d_m), soc_pct=float(snap["soc"]),
                        base_est_wh=est_wh, pad_wh=110.0, budget_wh=budget_wh, lap_idx=i,
                    )
                else:
                    self.opts = build_coarse_onboard_action_menu(
                        env, dist_m=nom_d, soc_pct=float(snap["soc"]),
                        base_est_wh=est_wh, pad_wh=110.0, budget_wh=budget_wh,
                        lap_idx=i, completed_laps=self.completed_laps,
                    )
                if not self.opts:
                    self.done = "energy"
                    return

                ob = self._last_ob
                st20 = extract_onboard_state_20d(
                    soc_pct=float(snap["soc"]),
                    imu_tilt_rad=float(ob.get("imu_tilt_rad", 0.05)),
                    uav_vel_xyz=snap["uav_vel"],
                    radar_obs_m=float(ob.get("radar_obs_m", 20.0)),
                    radar_locked=bool(ob.get("radar_locked", True)),
                    q_std_2s_kg=float(ob.get("tension_q_std_2s_kg", 0.0)),
                    prev_lap_q_std_kg=float(ob.get("prev_lap_q_std_kg", 0.0)),
                    lap_idx=i,
                    energy_budget_ratio=min(2.0, budget_wh / 360.0),
                    completed_laps=self.completed_laps,
                    pad_a_to_b_nominal_m=nom_d,
                    est_wh_per_lap=360.0,
                    est_time_per_lap_s=95.0,
                )

                req_tok = None
                if self.policy_name in ("blind_onboard_rule", "god_view_oracle", "hist_replay_prev1", "hist_replay_last5"):
                    aidx = 0
                else:
                    sha = hashlib.sha256(snap["state_vec"].tobytes()).hexdigest()
                    ctx = {
                        "ep_id": spec["ep_id"], "site": spec["site"], "lap": i + 1, "sha": sha,
                        "state20": st20.tolist(), "candidates": self.opts,
                        "mask": [1] * len(self.opts) + [0] * (16 - len(self.opts)),
                        "d": nom_d, "soc": float(snap["soc"]), "t": float(snap["t"]),
                        "wh": float(snap["energy_Wh"]), "wind": [0.0, 0.0, 0.0],
                        "vel": snap["uav_vel"].tolist(), "pos": snap["uav_pos"].tolist(),
                        "clear": float(ob.get("radar_obs_m", 20.0)), "swing": float(snap["swing"]),
                        "kgdelivered": float(env._total_payload_kg), "last": self.completed_laps[-1] if self.completed_laps else None,
                        "gate": {"budget": budget_wh, "wind_rms": 0.0, "estimate": [360.0]},
                    }
                    aidx, req_tok = self._score_via_gpu(ctx, snap) if len(self.opts) > 1 else (0, None)

                a = self.opts[aidx]
                self.a = a
                self.events.append({"lap": i + 1, "choice": aidx, "name": a["name"], "kg": a["kg"], "req": req_tok})
                if a.get("action_type") == "swap_battery":
                    self.done = "voluntary_swap"
                    return

                if self.policy_name in ("hist_replay_prev1", "hist_replay_last5"):
                    kg_rep = 86.0 if self.policy_name == "hist_replay_prev1" else 82.0
                    v_ld = 11.0 if self.policy_name == "hist_replay_prev1" else 10.5
                    v_em = 12.0
                    self._active_v_empty = min(float(v_em), MAX_LEGAL_EMPTY_SPEED)
                    if self._hist_wps_cache is not None:
                        env.set_live_params(payload_kg=kg_rep, v_cruise_ms=v_ld, h_margin_m=23.5)
                        env._custom_waypoints_xyz = list(self._hist_wps_cache)
                    else:
                        # Unseen mountain: no prior GPS track -> fallback to public Coarse-30m-DEM nominal plan
                        env.set_live_params(payload_kg=kg_rep, v_cruise_ms=v_ld, h_margin_m=21.5)
                        env._custom_waypoints_xyz = (
                            [[float(nom_d * k / 12.0), float(a["ys"][12 - k]), float(a["zs_world"][12 - k])] for k in range(1, 12)]
                            if a.get("zs_world") is not None
                            else None
                        )
                else:
                    v_ld = a["speed"]
                    v_em = a["v_empty"]
                    self._active_v_empty = min(float(v_em), MAX_LEGAL_EMPTY_SPEED)
                    x_scale = float(env.d_m) if is_oracle else nom_d
                    if a.get("zs_world") is not None:
                        hm = max(18.5, float(a["h_min"])) if not is_oracle else max(21.5, float(a["h_min"]) - 1.0)
                        env.set_live_params(payload_kg=a["kg"], v_cruise_ms=min(v_ld, MAX_LEGAL_LOADED_SPEED), h_margin_m=hm)
                        env._custom_waypoints_xyz = [
                            [float(x_scale * k / 12.0), float(a["ys"][12 - k]), float(a["zs_world"][12 - k])]
                            for k in range(1, 12)
                        ]
                    else:
                        env.set_live_params(payload_kg=a["kg"], v_cruise_ms=min(v_ld, MAX_LEGAL_LOADED_SPEED), h_margin_m=a["height"])
                        env._custom_waypoints_xyz = (
                            [[float(x_scale * k / 12.0), float(a["ys"][12 - k])] for k in range(1, 12)]
                            if abs(float(a["offset"])) > 1e-3
                            else None
                        )

            def step_control(self, o: Dict[str, Any]) -> Any:
                self._ensure_lap1_outbound_init()
                roll = float(o.get("uav_roll_rad", 0.0))
                pitch = float(o.get("uav_pitch_rad", 0.0))
                self._last_ob = {
                    "imu_tilt_rad": math.hypot(roll, pitch),
                    "radar_obs_m": float(o.get("radar_obs_m", o.get("clearance_m", 20.0))),
                    "radar_locked": bool(o.get("radar_locked", True)),
                    "tension_q_std_2s_kg": float(o.get("tension_q_std_2s_kg", 0.0)),
                    "prev_lap_q_std_kg": float(o.get("prev_lap_q_std_kg", 0.0)),
                }
                if env._phase == "CRUISE_TO_B":
                    env._v_cruise_active = min(self._active_v_empty, MAX_LEGAL_EMPTY_SPEED)
                return super().step_control(o)

            def plan_next_lap(self, o: Dict[str, Any]) -> Dict[str, Any]:
                i = int(o["lap_idx"])
                s = o["last_lap_stats"]
                sw = float(s.get("loaded_max_swing_deg", 0.0))
                self._max_swing_deg = max(self._max_swing_deg, sw)
                self.completed_laps.append({
                    "payload_kg": float(s.get("payload_kg", 0.0)),
                    "lap_energy_wh": float(s.get("lap_energy_wh", 0.0)),
                    "lap_time_s": float(s.get("lap_time_s", 0.0)),
                    "loaded_max_swing_deg": sw,
                    "loaded_q_std_kg": float(s.get("loaded_q_std_kg", o.get("prev_lap_q_std_kg", 0.0))),
                })
                if env._n_violations or env._global_min_canopy_clr < 3.0:
                    self.done = "safety"
                elif i >= 6:
                    self.done = "cap"
                elif float(o["soc_pct"]) < 26.0:
                    self.done = "energy"
                self.samples.clear()
                # Preserve Coarse-30m-DEM / hist outbound waypoints for next lap's CRUISE_TO_B!
                next_wps = None
                if self._hist_wps_cache is not None:
                    next_wps = list(self._hist_wps_cache)
                elif self._coarse_outbound_wps is not None:
                    next_wps = list(self._coarse_outbound_wps)
                return {
                    "action": "swap_battery" if self.done else "continue",
                    "payload_kg": 82.0,
                    "waypoints_xyz": next_wps,
                }

        ctrl = ControllerV26Coarse()
        res = env.run_episode(ctrl, frame_cb=ctrl.cb, frame_cb_hz=4.0, telemetry_hz=1.0, seed=spec["seed"])
        q_stds = [float(x["loaded_q_std_kg"]) for x in ctrl.completed_laps if float(x["loaded_q_std_kg"]) > 0]
        acct = compute_unified_episode_accounting(
            raw_cargo_kg=float(res.get("total_payload_kg", 0.0)),
            raw_laps=len(ctrl.completed_laps),
            total_flight_s=float(res.get("total_flight_s", 0.0)),
            total_energy_wh=float(res.get("total_energy_Wh", 0.0)),
            start_soc_pct=float(spec["start_soc_pct"]),
            end_soc_pct=float(res.get("end_soc_pct", 0.0)),
            n_violations=int(res.get("n_violations", 0)),
            min_canopy_clr_m=float(getattr(env, "_global_min_canopy_clr", res.get("min_canopy_clearance_m", 99.0))),
            max_loaded_swing_deg=float(max(ctrl._max_swing_deg, float(res.get("max_loaded_swing_deg", 0.0)))),
            overload_putdown_count=int(res.get("overload_putdown_count", 0)),
            bundle_tip_touch_count=int(res.get("bundle_tip_touch_count", 0)),
            deep_discharge_penalty_yuan=float(res.get("deep_discharge_penalty_yuan", 0.0)),
            tension_overload_penalty_yuan=float(res.get("tension_overload_penalty_cum_yuan", 0.0)),
            stop_reason=str(ctrl.done or "completed"),
            rates=cfg["unified_accounting"],
        )
        out = {
            "ep_id": spec["ep_id"],
            "regime": spec["regime"],
            "site": spec["site"],
            "seed": spec["seed"],
            "policy": policy,
            "action_space_mode": "god_view_oracle" if is_oracle else "coarse_30m_bare_dem",
            "god_view_lookahead": is_oracle,
            "alt_limit_regime": alt_limit_regime,
            "mean_q_std_kg": round(float(np.mean(q_stds)), 3) if q_stds else 0.0,
            "events": ctrl.events,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "v26_meta": getattr(env, "_v26_meta", {}),
            **acct,
        }
        atomic_json(dst, out)
        print(
            f"[V26_COARSE_LOOP] {spec['regime']:15s} {policy:18s} {spec['ep_id']} pass={out['safe_pass']} "
            f"kg={out['valid_cargo_kg']:.1f} t={out['total_time_s']:.0f}s wh={out['total_energy_wh']:.0f} "
            f"dSOC={out['soc_drop_pct']:.1f}% net={out['net_yuan_per_h']:.1f}元/h",
            flush=True,
        )
        return out
    finally:
        if hasattr(env, "close"):
            env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Swap-WAM v2.6 Coarse-30m-DEM Unified 2-Table Evaluation Harness")
    ap.add_argument("--mode", choices=("baselines", "model", "dry_run"), default="dry_run")
    ap.add_argument("--arm", default="baselines")
    ap.add_argument("--policies", default="blind_onboard_rule,god_view_oracle,hist_replay_prev1,hist_replay_last5")
    ap.add_argument("--regimes", default="seen_site,unseen_mountain,dynamic_drift")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--work-dir", default="/out/closed_loop/baselines")
    ap.add_argument("--alt-limit-regime", default="t100s_120m_soft60")
    ap.add_argument("--require-v26", action="store_true", default=False)
    args = ap.parse_args()

    cfg, splits = load_campaign_configs()
    specs_file = DATA_DIR / "episode_specs_v26.json"
    if specs_file.is_file():
        specs = json.loads(specs_file.read_text(encoding="utf-8"))
    else:
        specs = build_episode_specs(cfg, splits)
    work_dir = Path(args.work_dir)

    if args.mode == "dry_run":
        sample_ok = compute_unified_episode_accounting(
            raw_cargo_kg=320.0, raw_laps=4, total_flight_s=430.0, total_energy_wh=1350.0,
            start_soc_pct=98.0, end_soc_pct=24.0, n_violations=0, min_canopy_clr_m=5.2,
            max_loaded_swing_deg=14.1, overload_putdown_count=0, bundle_tip_touch_count=0,
            deep_discharge_penalty_yuan=0.0, tension_overload_penalty_yuan=0.0,
            stop_reason="energy", rates=cfg["unified_accounting"],
        )
        sample_fail = compute_unified_episode_accounting(
            raw_cargo_kg=160.0, raw_laps=2, total_flight_s=280.0, total_energy_wh=900.0,
            start_soc_pct=98.0, end_soc_pct=48.0, n_violations=1, min_canopy_clr_m=1.1,
            max_loaded_swing_deg=23.5, overload_putdown_count=1, bundle_tip_touch_count=1,
            deep_discharge_penalty_yuan=0.0, tension_overload_penalty_yuan=20.0,
            stop_reason="safety", rates=cfg["unified_accounting"],
        )
        agg = aggregate_records_strict([sample_ok, sample_fail])
        print(json.dumps({"dry_run": "PASS", "sample_ok": sample_ok, "sample_fail": sample_fail, "agg": agg}, indent=2, ensure_ascii=False))
        return

    if args.mode == "baselines":
        export_real_pilot_reference(splits, work_dir)

    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    tasks = []
    for reg in regimes:
        for sp in specs[reg]:
            for pol in policies:
                tasks.append((sp, pol, str(work_dir), cfg, args.require_v26, args.alt_limit_regime))

    print(
        f"[EVAL_TABLES_V26_COARSE] mode={args.mode} arm={args.arm} policies={policies} regimes={regimes} n_tasks={len(tasks)}",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        for _ in pool.map(run_one_closed_loop, tasks):
            pass
    print(f"[EVAL_TABLES_V26_COARSE] DONE arm={args.arm}", flush=True)


if __name__ == "__main__":
    main()
