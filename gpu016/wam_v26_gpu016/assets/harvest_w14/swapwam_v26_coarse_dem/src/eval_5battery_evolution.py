#!/usr/bin/env python3
"""Consecutive 5-Battery Evolution Harness for Swap-WAM v2.6 (M_geo + M_ep Online Memory).

Evaluates 5 consecutive battery sorties per held-out unseen mountain (`unseen_mountain_test_sites`,
6 unseen mountains x 5 sorties = 30 battery cycles per policy):
  - Sortie #1 (unseen_first_flight):      Zero prior memory, fresh battery 97% SOC, nominal Pad B
  - Sortie #2 (memory_guided_evolution):  Retains M_geo + M_ep from #1, fresh battery 97% SOC
  - Sortie #3 (mature_local_adaptation):  Retains M_geo + M_ep from #1-2, fresh battery 97% SOC
  - Sortie #4 (unannounced_anchor_drift): +25 m XY / +20 m Z unannounced Pad B drift + 1.8x gusts + sigma=7 kg
  - Sortie #5 (post_drift_self_healing):  Same drifted Pad B, retains post-drift M_geo + M_ep

5 Comparator Curves:
  1) `coarse_blind_rule`      (Tier 1 Coarse-30m-DEM Blind Onboard Rule; no memory)
  2) `hist_replay_last5`      (Pure-RTK rolling last-5 historical GPS replay; no WAM, no drift forgetting)
  3) `swapwam_zero_memory`    (Stage 4 GPU `serve_v26.py`, resets memory each sortie)
  4) `swapwam_online_memory`  (Stage 4 GPU `serve_v26.py`, persists M_geo + M_ep with drift forgetting)
  5) `god_view_oracle`        (Tier 2 Full-Map 1 m CHM + exact shifted Pad B upper bound)

+ Embedded 701 Pilot-Day (25,327 real flights) Human Learning Curve Reference!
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
from data_pipeline_v26 import load_campaign_configs
from eval_tables_v26 import atomic_json, atomic_npz, compute_unified_episode_accounting
from online_memory_v26 import OnlineMemoryBank
from v26_env_bridge import extract_onboard_state_20d, make_zhushan_env_v26

ALL_EVOLUTION_POLICIES = (
    "coarse_blind_rule",
    "hist_replay_last5",
    "swapwam_zero_memory",
    "swapwam_online_memory",
    "god_view_oracle",
)

# 701 Pilot-Day (25,327 real forestry sling flights) Human Learning Curve Reference
HUMAN_LEARNING_CURVE_REF: Dict[str, Any] = {
    "source": "701 Pilot-Days (25,327 real DJI Agras forestry sling flights)",
    "sorties": {
        "1": {"label": "Sortie #1 (Unseen First-Flight)", "sec_per_lap": 141.1, "kg_per_hour": 1442.0, "gain_pct": 0.0},
        "2": {"label": "Sortie #2 (Second Battery)", "sec_per_lap": 122.1, "delta_sec_per_lap": -19.0, "kg_per_hour": 1707.0, "gain_pct": 18.4},
        "5": {"label": "Sortie #5 (Mature Pilot)", "sec_per_lap": None, "kg_per_hour": 1813.0, "gain_pct": 25.7},
    },
}

SORTIE_STAGES = (
    {
        "sortie_idx": 1,
        "stage": "unseen_first_flight",
        "label": "S1 Unseen First-Flight",
        "start_soc_pct": 97.0,
        "pad_b_shift_xy_m": (0.0, 0.0),
        "pad_b_shift_z_m": 0.0,
        "gust_scale": 1.0,
        "bundle_mass_sigma_kg": 3.5,
    },
    {
        "sortie_idx": 2,
        "stage": "memory_guided_evolution",
        "label": "S2 Memory-Guided",
        "start_soc_pct": 97.0,
        "pad_b_shift_xy_m": (0.0, 0.0),
        "pad_b_shift_z_m": 0.0,
        "gust_scale": 1.0,
        "bundle_mass_sigma_kg": 3.5,
    },
    {
        "sortie_idx": 3,
        "stage": "mature_local_adaptation",
        "label": "S3 Mature Adaptation",
        "start_soc_pct": 97.0,
        "pad_b_shift_xy_m": (0.0, 0.0),
        "pad_b_shift_z_m": 0.0,
        "gust_scale": 1.0,
        "bundle_mass_sigma_kg": 3.5,
    },
    {
        "sortie_idx": 4,
        "stage": "unannounced_anchor_drift",
        "label": "S4 Anchor Drift (+25m/+20m)",
        "start_soc_pct": 97.0,
        "pad_b_shift_xy_m": (18.0, 17.5),
        "pad_b_shift_z_m": 20.0,
        "gust_scale": 1.8,
        "bundle_mass_sigma_kg": 7.0,
    },
    {
        "sortie_idx": 5,
        "stage": "post_drift_self_healing",
        "label": "S5 Post-Drift Healing",
        "start_soc_pct": 97.0,
        "pad_b_shift_xy_m": (18.0, 17.5),
        "pad_b_shift_z_m": 20.0,
        "gust_scale": 1.8,
        "bundle_mass_sigma_kg": 7.0,
    },
)

_CAM_CACHE: Dict[str, Any] = {}


def _camera(site: str) -> Any:
    from render50 import Camera, e40  # type: ignore

    if site not in _CAM_CACHE:
        _CAM_CACHE[site] = Camera(e40(site))
    return _CAM_CACHE[site]


def _build_sortie_spec(site: str, site_idx: int, stage_cfg: Dict[str, Any]) -> Dict[str, Any]:
    s_idx = int(stage_cfg["sortie_idx"])
    seed = 26500 + site_idx * 100 + s_idx * 17
    wind_dirs = (45.0, 135.0, 225.0, 315.0, 90.0)
    wind_dir = float(wind_dirs[(site_idx + s_idx - 1) % len(wind_dirs)])
    is_drift = stage_cfg["stage"] in ("unannounced_anchor_drift", "post_drift_self_healing")
    return {
        "ep_id": f"evo5_{site}_S{s_idx}",
        "site": site,
        "site_idx": site_idx,
        "sortie_idx": s_idx,
        "stage": stage_cfg["stage"],
        "stage_label": stage_cfg["label"],
        "regime": "dynamic_drift" if is_drift else "unseen_mountain",
        "seed": seed,
        "start_soc_pct": float(stage_cfg["start_soc_pct"]),
        "wind_ms": 2.6,
        "wind_dir_deg": wind_dir,
        "gust_amp_ms": 0.7,
        "gust_scale": float(stage_cfg["gust_scale"]),
        "bundle_mass_sigma_kg": float(stage_cfg["bundle_mass_sigma_kg"]),
        "pad_b_shift_xy_m": list(stage_cfg["pad_b_shift_xy_m"]),
        "pad_b_shift_z_m": float(stage_cfg["pad_b_shift_z_m"]),
    }


def _average_hist_waypoints(hist_buffer: List[List[List[float]]]) -> Optional[List[List[float]]]:
    if not hist_buffer:
        return None
    recent = hist_buffer[-5:]
    arr = np.mean(np.asarray(recent, dtype=np.float64), axis=0)  # [11, 3]
    return [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 2)] for p in arr]


def run_one_5battery_chain(
    task: Tuple[str, int, str, str, Optional[str], str, Dict[str, Any], bool, str]
) -> List[Dict[str, Any]]:
    """Run one sequential 5-battery chain (Sorties #1 -> #5) on a single unseen mountain for one policy."""
    site, site_idx, policy, work_dir_str, ipc_dir_str, wam_score_key, cfg, require_v26, alt_limit_regime = task
    work_dir = Path(work_dir_str)
    ipc_dir = Path(ipc_dir_str) if ipc_dir_str else work_dir
    chain_done_path = work_dir / "chains" / f"{site}__{policy}.json"
    if chain_done_path.is_file():
        return json.loads(chain_done_path.read_text(encoding="utf-8"))["sorties"]

    sys.path.insert(0, "/data/bamboo_mujoco_sim")
    sys.path.insert(0, "/e54/bench_src")
    from zhushan_env.env_gym import ZhushanSlingEnv  # type: ignore
    from battery import Play, pack_snaps, pick_snaps  # type: ignore

    is_oracle = policy == "god_view_oracle"
    use_online_mem = policy == "swapwam_online_memory"
    use_wam_gpu = policy in ("swapwam_zero_memory", "swapwam_online_memory")
    use_hist_replay = policy == "hist_replay_last5"

    memory_bank: Optional[OnlineMemoryBank] = OnlineMemoryBank() if use_online_mem else None
    hist_track_buffer: List[List[List[float]]] = []
    chain_records: List[Dict[str, Any]] = []

    for stage_cfg in SORTIE_STAGES:
        spec = _build_sortie_spec(site, site_idx, stage_cfg)
        s_idx = int(spec["sortie_idx"])
        ep_id = spec["ep_id"]
        dst = work_dir / "results" / f"{ep_id}__{policy}.json"

        if memory_bank is not None:
            memory_bank.begin_sortie(s_idx)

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
        active_hist_wps = _average_hist_waypoints(hist_track_buffer) if use_hist_replay else None

        try:
            class EvolutionController(Play):
                def __init__(self) -> None:
                    dummy_j = {
                        "key": ep_id,
                        "id": ep_id,
                        "part": "sim",
                        "site": spec["site"],
                        "split": "test",
                        "rep": s_idx - 1,
                        "group": "evolution_5bat",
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
                    self.completed_laps: List[Dict[str, Any]] = []
                    self.events: List[Dict[str, Any]] = []
                    self._last_ob: Dict[str, Any] = {}
                    self._max_swing_deg: float = 0.0
                    self._active_v_empty: float = MAX_LEGAL_EMPTY_SPEED
                    self._req_dir = ipc_dir / "req"
                    self._ans_dir = ipc_dir / "ans"
                    self._lap1_init_done: bool = False
                    self._coarse_outbound_wps: Optional[List[List[float]]] = None
                    self._lap_min_radar_clr_m: float = 99.0
                    self._prev_overload_cnt: int = 0
                    self._prev_violations_cnt: int = 0
                    self._cur_candidate: Optional[Dict[str, Any]] = None
                    # Strictly RTK flown track recorder for `hist_replay_last5` (0% CHM!)
                    self._rtk_bins_z: List[List[float]] = [[] for _ in range(11)]
                    self._rtk_bins_y: List[List[float]] = [[] for _ in range(11)]

                def _build_outbound_wps(self) -> List[List[float]]:
                    nom_d0 = float(getattr(env, "_nominal_d_m", env.d_m))
                    return build_coarse_outbound_waypoints(
                        env, dist_m=nom_d0, h_margin_m=21.5, memory_bank=memory_bank
                    )

                def _ensure_lap1_outbound_init(self) -> None:
                    if self._lap1_init_done:
                        return
                    self._lap1_init_done = True
                    if use_hist_replay and active_hist_wps is not None:
                        env.set_live_params(payload_kg=82.0, v_cruise_ms=10.5, h_margin_m=21.5)
                        env._custom_waypoints_xyz = list(active_hist_wps)
                    elif not is_oracle:
                        self._coarse_outbound_wps = self._build_outbound_wps()
                        env.set_live_params(payload_kg=82.0, v_cruise_ms=10.5, h_margin_m=21.5)
                        env._custom_waypoints_xyz = list(self._coarse_outbound_wps)

                def _score_via_gpu(self, ctx: Dict[str, Any], snap: Dict[str, Any]) -> Tuple[List[float], str]:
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
                        if (ipc_dir / "gpu_failed").is_file():
                            raise RuntimeError("Stage 4 GPU inference server failed")
                        if time.monotonic() - w0 > 1800:
                            raise TimeoutError(f"Inference timeout {ans_f}")
                        time.sleep(0.10)
                    ans = json.loads(ans_f.read_text(encoding="utf-8"))
                    return [float(v) for v in ans[wam_score_key]], tok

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
                            env,
                            dist_m=float(env.d_m),
                            soc_pct=float(snap["soc"]),
                            base_est_wh=est_wh,
                            pad_wh=110.0,
                            budget_wh=budget_wh,
                            lap_idx=i,
                        )
                    else:
                        self.opts = build_coarse_onboard_action_menu(
                            env,
                            dist_m=nom_d,
                            soc_pct=float(snap["soc"]),
                            base_est_wh=est_wh,
                            pad_wh=110.0,
                            budget_wh=budget_wh,
                            lap_idx=i,
                            completed_laps=self.completed_laps,
                            memory_bank=memory_bank,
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
                    mem_delta_used = 0.0
                    if use_wam_gpu:
                        if len(self.opts) > 1:
                            sha = hashlib.sha256(snap["state_vec"].tobytes()).hexdigest()
                            ctx = {
                                "ep_id": ep_id,
                                "site": spec["site"],
                                "lap": i + 1,
                                "sha": sha,
                                "state20": st20.tolist(),
                                "candidates": self.opts,
                                "mask": [1] * len(self.opts) + [0] * (16 - len(self.opts)),
                                "d": nom_d,
                                "soc": float(snap["soc"]),
                                "t": float(snap["t"]),
                                "wh": float(snap["energy_Wh"]),
                                "wind": [0.0, 0.0, 0.0],
                                "vel": snap["uav_vel"].tolist(),
                                "pos": snap["uav_pos"].tolist(),
                                "clear": float(ob.get("radar_obs_m", 20.0)),
                                "swing": float(snap["swing"]),
                                "kgdelivered": float(env._total_payload_kg),
                                "last": self.completed_laps[-1] if self.completed_laps else None,
                                "gate": {"budget": budget_wh, "wind_rms": 0.0, "estimate": [360.0]},
                            }
                            wam_scores, req_tok = self._score_via_gpu(ctx, snap)
                            if memory_bank is not None:
                                total_scores = [
                                    float(wam_scores[j]) + float(self.opts[j].get("mem_ep_delta_score", 0.0))
                                    for j in range(len(self.opts))
                                ]
                                aidx = int(np.argmax(total_scores))
                                mem_delta_used = float(self.opts[aidx].get("mem_ep_delta_score", 0.0))
                            else:
                                aidx = int(np.argmax(wam_scores))
                        else:
                            aidx = 0
                    else:
                        aidx = 0

                    a = self.opts[aidx]
                    self.a = a
                    self._cur_candidate = a
                    self._lap_min_radar_clr_m = 99.0
                    self._prev_overload_cnt = int(getattr(env, "_overload_putdown_count", 0))
                    self._prev_violations_cnt = int(getattr(env, "_n_violations", 0))

                    self.events.append(
                        {
                            "lap": i + 1,
                            "choice": aidx,
                            "name": a["name"],
                            "kg": a["kg"],
                            "liftoff_pull_m": a.get("liftoff_pull_m"),
                            "offset": a.get("offset"),
                            "mem_geo_hit_frac": a.get("mem_geo_hit_frac", 0.0),
                            "mem_ep_delta_score": round(mem_delta_used, 5),
                            "req": req_tok,
                        }
                    )
                    if a.get("action_type") == "swap_battery":
                        self.done = "voluntary_swap"
                        return

                    if use_hist_replay:
                        self._active_v_empty = min(12.0, MAX_LEGAL_EMPTY_SPEED)
                        if active_hist_wps is not None:
                            env.set_live_params(payload_kg=82.0, v_cruise_ms=10.5, h_margin_m=21.5)
                            env._custom_waypoints_xyz = list(active_hist_wps)
                        else:
                            env.set_live_params(payload_kg=82.0, v_cruise_ms=10.5, h_margin_m=21.5)
                            env._custom_waypoints_xyz = [
                                [float(nom_d * k / 12.0), float(a["ys"][12 - k]), float(a["zs_world"][12 - k])]
                                for k in range(1, 12)
                            ]
                    else:
                        v_ld = float(a["speed"])
                        v_em = float(a["v_empty"])
                        self._active_v_empty = min(v_em, MAX_LEGAL_EMPTY_SPEED)
                        x_scale = float(env.d_m) if is_oracle else nom_d
                        hm = (
                            max(18.5, float(a.get("liftoff_h_margin_m", a["h_min"])))
                            if not is_oracle
                            else max(21.5, float(a["h_min"]) - 1.0)
                        )
                        env.set_live_params(
                            payload_kg=a["kg"],
                            v_cruise_ms=min(v_ld, MAX_LEGAL_LOADED_SPEED),
                            h_margin_m=hm,
                        )
                        env._custom_waypoints_xyz = [
                            [float(x_scale * k / 12.0), float(a["ys"][12 - k]), float(a["zs_world"][12 - k])]
                            for k in range(1, 12)
                        ]

                def step_control(self, o: Dict[str, Any]) -> Any:
                    self._ensure_lap1_outbound_init()
                    roll = float(o.get("uav_roll_rad", 0.0))
                    pitch = float(o.get("uav_pitch_rad", 0.0))
                    radar_m = float(o.get("radar_obs_m", o.get("clearance_m", 20.0)))
                    radar_ok = bool(o.get("radar_locked", True))
                    q_std_2s = float(o.get("tension_q_std_2s_kg", 0.0))
                    phase = str(o.get("phase", ""))
                    uav_pos = o.get("uav_pos")

                    self._last_ob = {
                        "imu_tilt_rad": math.hypot(roll, pitch),
                        "radar_obs_m": radar_m,
                        "radar_locked": radar_ok,
                        "tension_q_std_2s_kg": q_std_2s,
                        "prev_lap_q_std_kg": float(o.get("prev_lap_q_std_kg", 0.0)),
                    }

                    if memory_bank is not None and uav_pos is not None:
                        memory_bank.ingest_radar_tick(
                            t_s=float(o.get("t_s", 0.0)),
                            uav_pos=uav_pos,
                            radar_obs_m=radar_m,
                            radar_locked=radar_ok,
                            phase=phase,
                            q_std_2s_kg=q_std_2s,
                            sortie_idx=s_idx,
                        )

                    if phase == "CLIMB_CRUISE_TO_A" and radar_ok and radar_m > 0.3:
                        self._lap_min_radar_clr_m = min(self._lap_min_radar_clr_m, max(0.0, radar_m - 16.3))

                    # Record purely RTK flown track for `hist_replay_last5` (0% CHM!)
                    if use_hist_replay and uav_pos is not None and phase in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A"):
                        nom_d = float(getattr(env, "_nominal_d_m", env.d_m))
                        ux, uy, uz = float(uav_pos[0]), float(uav_pos[1]), float(uav_pos[2])
                        if 0.0 < ux < nom_d:
                            b_idx = int(round((ux / max(nom_d, 1.0)) * 12.0)) - 1
                            if 0 <= b_idx < 11:
                                self._rtk_bins_z[b_idx].append(uz)
                                self._rtk_bins_y[b_idx].append(uy)

                    if env._phase == "CRUISE_TO_B":
                        env._v_cruise_active = min(self._active_v_empty, MAX_LEGAL_EMPTY_SPEED)
                    return super().step_control(o)

                def plan_next_lap(self, o: Dict[str, Any]) -> Dict[str, Any]:
                    i = int(o["lap_idx"])
                    s = o["last_lap_stats"]
                    sw = float(s.get("loaded_max_swing_deg", 0.0))
                    self._max_swing_deg = max(self._max_swing_deg, sw)
                    lap_kg = float(s.get("payload_kg", 0.0))
                    lap_wh = float(s.get("lap_energy_wh", 0.0))
                    lap_t = float(s.get("lap_time_s", 0.0))
                    lap_q_std = float(s.get("loaded_q_std_kg", o.get("prev_lap_q_std_kg", 0.0)))

                    self.completed_laps.append(
                        {
                            "payload_kg": lap_kg,
                            "lap_energy_wh": lap_wh,
                            "lap_time_s": lap_t,
                            "loaded_max_swing_deg": sw,
                            "loaded_q_std_kg": lap_q_std,
                        }
                    )

                    if memory_bank is not None and self._cur_candidate is not None:
                        ov_now = int(getattr(env, "_overload_putdown_count", 0))
                        vi_now = int(getattr(env, "_n_violations", 0))
                        ov_this_lap = ov_now > self._prev_overload_cnt
                        vi_this_lap = vi_now > self._prev_violations_cnt
                        rad_clr = self._lap_min_radar_clr_m if self._lap_min_radar_clr_m < 90.0 else 8.0
                        safe_lap = (not vi_this_lap) and (not ov_this_lap) and (sw <= 30.0) and (rad_clr >= 3.0)
                        memory_bank.record_lap_outcome(
                            self._cur_candidate,
                            min_radar_clr_m=rad_clr,
                            loaded_q_std_kg=lap_q_std,
                            overload_putdown=ov_this_lap,
                            lap_energy_wh=lap_wh,
                            payload_kg=lap_kg,
                            safe_lap=safe_lap,
                            sortie_idx=s_idx,
                        )

                    if env._n_violations or env._global_min_canopy_clr < 3.0:
                        self.done = "safety"
                    elif i >= 6:
                        self.done = "cap"
                    elif float(o["soc_pct"]) < 26.0:
                        self.done = "energy"
                    self.samples.clear()

                    next_wps = None
                    if use_hist_replay and active_hist_wps is not None:
                        next_wps = list(active_hist_wps)
                    elif not is_oracle:
                        self._coarse_outbound_wps = self._build_outbound_wps()
                        next_wps = list(self._coarse_outbound_wps)
                    return {
                        "action": "swap_battery" if self.done else "continue",
                        "payload_kg": 82.0,
                        "waypoints_xyz": next_wps,
                    }

            ctrl = EvolutionController()
            res = env.run_episode(ctrl, frame_cb=ctrl.cb, frame_cb_hz=4.0, telemetry_hz=1.0, seed=spec["seed"])

            # Update hist_replay_last5 rolling buffer strictly from RTK flown trajectory (0% CHM!)
            if use_hist_replay:
                nom_d = float(getattr(env, "_nominal_d_m", env.d_m))
                base_wps = ctrl._coarse_outbound_wps or build_coarse_outbound_waypoints(env, dist_m=nom_d, h_margin_m=21.5)
                recorded_wps: List[List[float]] = []
                n_obs_bins = 0
                for b_idx in range(11):
                    xk = float(nom_d * (b_idx + 1) / 12.0)
                    if ctrl._rtk_bins_z[b_idx]:
                        zk = float(np.percentile(ctrl._rtk_bins_z[b_idx], 85))
                        yk = float(np.mean(ctrl._rtk_bins_y[b_idx]))
                        n_obs_bins += 1
                    else:
                        yk = float(base_wps[b_idx][1])
                        zk = float(base_wps[b_idx][2])
                    recorded_wps.append([round(xk, 3), round(yk, 3), round(zk, 2)])
                if n_obs_bins >= 6:
                    hist_track_buffer.append(recorded_wps)
                    if len(hist_track_buffer) > 5:
                        hist_track_buffer = hist_track_buffer[-5:]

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
            kg_per_hour = 3600.0 * float(acct["valid_cargo_kg"]) / max(float(acct["total_time_s"]), 1.0)
            sec_per_lap = (
                float(acct["total_flight_s"]) / float(acct["valid_laps"])
                if int(acct["valid_laps"]) > 0
                else None
            )

            out: Dict[str, Any] = {
                "ep_id": ep_id,
                "site": spec["site"],
                "sortie_idx": s_idx,
                "stage": spec["stage"],
                "stage_label": spec["stage_label"],
                "regime": spec["regime"],
                "seed": spec["seed"],
                "policy": policy,
                "action_space_mode": "god_view_oracle" if is_oracle else "coarse_30m_bare_dem_pilot_aligned",
                "god_view_lookahead": is_oracle,
                "kg_per_hour": round(kg_per_hour, 1),
                "sec_per_lap": round(sec_per_lap, 2) if sec_per_lap is not None else None,
                "mean_q_std_kg": round(float(np.mean(q_stds)), 3) if q_stds else 0.0,
                "memory_summary": memory_bank.summary() if memory_bank is not None else None,
                "hist_buffer_len": len(hist_track_buffer) if use_hist_replay else 0,
                "events": ctrl.events,
                "elapsed_s": round(time.monotonic() - t0, 2),
                **acct,
            }
            atomic_json(dst, out)
            chain_records.append(out)
            stage_s = spec["stage"]
            pass_s = str(out["safe_pass"])
            sl_s = str(out["sec_per_lap"])
            print(
                f"[EVO5] {policy:21s} {site} S{s_idx} ({stage_s:24s}) pass={pass_s:5s} "
                f"kg={out['valid_cargo_kg']:5.1f} kg/h={out['kg_per_hour']:6.1f} "
                f"s/lap={sl_s:>6s} net={out['net_yuan_per_h']:6.1f}元/h",
                flush=True,
            )
        finally:
            if hasattr(env, "close"):
                env.close()

    atomic_json(chain_done_path, {"site": site, "policy": policy, "sorties": chain_records})
    return chain_records


def aggregate_evolution_by_policy_and_sortie(
    all_records: List[Dict[str, Any]],
    policies: List[str],
) -> Dict[str, Any]:
    """Aggregate 5-battery evolution metrics per policy & per Sortie #1..#5 (Scheme A all-denom)."""
    summary: Dict[str, Any] = {
        "human_learning_curve_ref": HUMAN_LEARNING_CURVE_REF,
        "policies": {},
    }
    for pol in policies:
        pol_recs = [r for r in all_records if r["policy"] == pol]
        by_sortie: Dict[str, Any] = {}
        for s_idx in range(1, 6):
            recs = [r for r in pol_recs if int(r["sortie_idx"]) == s_idx]
            n = len(recs)
            if n == 0:
                continue
            n_ok = sum(1 for r in recs if r["safe_pass"])
            tot_kg = sum(float(r["valid_cargo_kg"]) for r in recs)
            tot_laps = sum(int(r["valid_laps"]) for r in recs)
            tot_time_s = sum(float(r["total_time_s"]) for r in recs)
            tot_flight_s = sum(float(r["total_flight_s"]) for r in recs)
            tot_wh = sum(float(r["total_energy_wh"]) for r in recs)
            tot_net = sum(float(r["net_yuan"]) for r in recs)
            m_cells = [
                int(r["memory_summary"]["m_geo_active_cells"])
                for r in recs
                if isinstance(r.get("memory_summary"), dict)
            ]
            drift_ev = sum(
                int(r["memory_summary"]["drift_events_count"])
                for r in recs
                if isinstance(r.get("memory_summary"), dict)
            )
            by_sortie[str(s_idx)] = {
                "sortie_idx": s_idx,
                "stage": SORTIE_STAGES[s_idx - 1]["stage"],
                "stage_label": SORTIE_STAGES[s_idx - 1]["label"],
                "n": n,
                "safe_ok": n_ok,
                "safety_pass_rate_pct": round(100.0 * n_ok / n, 1),
                "kg_per_hour": round(3600.0 * tot_kg / max(tot_time_s, 1.0), 1),
                "mean_valid_cargo_kg": round(tot_kg / n, 1),
                "mean_valid_laps": round(tot_laps / n, 2),
                "sec_per_lap": round(tot_flight_s / tot_laps, 1) if tot_laps > 0 else None,
                "wh_per_ton": round(1000.0 * tot_wh / tot_kg, 1) if tot_kg > 1.0 else None,
                "net_yuan_per_h_all_denom": round(3600.0 * tot_net / max(tot_time_s, 1.0), 2),
                "mean_m_geo_cells": round(sum(m_cells) / len(m_cells), 1) if m_cells else 0.0,
                "total_drift_events": int(drift_ev),
            }

        n_all = len(pol_recs)
        if n_all > 0:
            n_ok = sum(1 for r in pol_recs if r["safe_pass"])
            tot_kg = sum(float(r["valid_cargo_kg"]) for r in pol_recs)
            tot_laps = sum(int(r["valid_laps"]) for r in pol_recs)
            tot_time_s = sum(float(r["total_time_s"]) for r in pol_recs)
            tot_flight_s = sum(float(r["total_flight_s"]) for r in pol_recs)
            tot_wh = sum(float(r["total_energy_wh"]) for r in pol_recs)
            tot_net = sum(float(r["net_yuan"]) for r in pol_recs)
            overall = {
                "n": n_all,
                "safe_ok": n_ok,
                "safety_pass_rate_pct": round(100.0 * n_ok / n_all, 1),
                "kg_per_hour": round(3600.0 * tot_kg / max(tot_time_s, 1.0), 1),
                "mean_valid_cargo_kg": round(tot_kg / n_all, 1),
                "sec_per_lap": round(tot_flight_s / tot_laps, 1) if tot_laps > 0 else None,
                "wh_per_ton": round(1000.0 * tot_wh / tot_kg, 1) if tot_kg > 1.0 else None,
                "net_yuan_per_h_all_denom": round(3600.0 * tot_net / max(tot_time_s, 1.0), 2),
            }
        else:
            overall = {"n": 0}

        summary["policies"][pol] = {"by_sortie": by_sortie, "overall": overall}
    return summary


def render_evolution_markdown(summary: Dict[str, Any], sites: List[str]) -> str:
    sites_str = ", ".join(sites)
    lines: List[str] = []
    lines.append("# Swap-WAM v2.6 Consecutive 5-Battery Evolution Report (Held-Out Unseen Mountains)")
    lines.append("")
    lines.append(f"- **Held-Out Unseen Mountains ({len(sites)})**: `{sites_str}`")
    lines.append("- **Protocol**: 5 consecutive fresh-battery (`97% SOC`) sorties per mountain (`S1 Unseen` -> `S2 Memory-Guided` -> `S3 Mature` -> `S4 Unannounced Drift +25m XY / +20m Z + 1.8x Gusts + sigma=7kg` -> `S5 Post-Drift Self-Healing`).")
    lines.append("- **Accounting**: Single-battery independent Scheme A (`all failures in denominator`, `tau_swap = 120 s`, `c_swap = 18.66 yuan`).")
    lines.append("")
    lines.append("## 1. Empirical Human Learning Curve Reference (701 Pilot-Days / 25,327 Real Flights)")
    lines.append("")
    lines.append("| Reference Stage | sec / lap | Delta sec/lap | Throughput (kg/h) | Throughput Gain |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append("| Sortie #1 (Unseen First-Flight) | 141.1 s | — | 1,442 kg/h | baseline (0.0%) |")
    lines.append("| Sortie #2 (Second Battery) | 122.1 s | -19.0 s | 1,707 kg/h | +18.4% |")
    lines.append("| Sortie #5 (Mature Pilot) | — | — | 1,813 kg/h | +25.7% |")
    lines.append("")
    lines.append("## 2. Simulated 5-Battery Evolution Curves (Scheme A All-Denominator)")
    lines.append("")
    lines.append("| Policy | Sortie | Stage | Safe Pass | kg/h | Valid Cargo (kg) | sec/lap | Wh/ton | Net (yuan/h) |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for pol, pdata in summary["policies"].items():
        for s_idx in range(1, 6):
            row = pdata["by_sortie"].get(str(s_idx))
            if not row:
                continue
            sp = f"{row['safety_pass_rate_pct']:.1f}% ({row['safe_ok']}/{row['n']})"
            sl = f"{row['sec_per_lap']:.1f}" if row["sec_per_lap"] is not None else "N/A"
            wt = f"{row['wh_per_ton']:.1f}" if row["wh_per_ton"] is not None else "N/A"
            lines.append(
                f"| `{pol}` | S{s_idx} | {row['stage_label']} | {sp} | {row['kg_per_hour']:.1f} | "
                f"{row['mean_valid_cargo_kg']:.1f} | {sl} | {wt} | {row['net_yuan_per_h_all_denom']:+.2f} |"
            )
        ov = pdata.get("overall", {})
        if ov.get("n", 0) > 0:
            sp_o = f"{ov['safety_pass_rate_pct']:.1f}% ({ov['safe_ok']}/{ov['n']})"
            sl_o = f"{ov['sec_per_lap']:.1f}" if ov["sec_per_lap"] is not None else "N/A"
            wt_o = f"{ov['wh_per_ton']:.1f}" if ov["wh_per_ton"] is not None else "N/A"
            lines.append(
                f"| **`{pol}`** | **ALL** | **5-Sortie Mean (n={ov['n']})** | **{sp_o}** | **{ov['kg_per_hour']:.1f}** | "
                f"**{ov['mean_valid_cargo_kg']:.1f}** | **{sl_o}** | **{wt_o}** | **{ov['net_yuan_per_h_all_denom']:+.2f}** |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Swap-WAM v2.6 Consecutive 5-Battery Evolution Harness")
    ap.add_argument(
        "--policies",
        default="coarse_blind_rule,hist_replay_last5,god_view_oracle",
        help="Comma-separated subset of: coarse_blind_rule,hist_replay_last5,swapwam_zero_memory,swapwam_online_memory,god_view_oracle",
    )
    ap.add_argument("--sites", default="", help="Optional comma-separated unseen sites (defaults to all unseen_mountain_test_sites)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--work-dir", default="/out/evolution_5bat/baselines")
    ap.add_argument("--ipc-dir", default="", help="Optional Stage 4 GPU serve_v26.py IPC directory (defaults to --work-dir)")
    ap.add_argument("--wam-score-key", default="direct", help="Answer key from serve_v26.py (e.g. direct, no_vision, single_frame_rgb, bc_mfrl)")
    ap.add_argument("--alt-limit-regime", default="t100s_120m_soft60")
    ap.add_argument("--require-v26", action="store_true", default=True)
    args = ap.parse_args()

    cfg, splits = load_campaign_configs()
    sites = (
        [s.strip() for s in args.sites.split(",") if s.strip()]
        if args.sites.strip()
        else list(splits["unseen_mountain_test_sites"])
    )
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    for p in policies:
        if p not in ALL_EVOLUTION_POLICIES:
            raise ValueError(f"Unknown policy {p}; expected one of {ALL_EVOLUTION_POLICIES}")

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    ipc_dir_str = args.ipc_dir.strip() or None

    tasks = []
    for pol in policies:
        for site_idx, site in enumerate(sites):
            tasks.append(
                (site, site_idx, pol, str(work_dir), ipc_dir_str, args.wam_score_key, cfg, args.require_v26, args.alt_limit_regime)
            )

    print(
        f"[EVO5_HARNESS] sites={len(sites)} ({sites}) policies={policies} chains={len(tasks)} "
        f"total_sorties={len(tasks)*5} workers={args.workers} work_dir={work_dir}",
        flush=True,
    )
    t_start = time.monotonic()
    all_records: List[Dict[str, Any]] = []
    if args.workers <= 1:
        for t in tasks:
            all_records.extend(run_one_5battery_chain(t))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
            for recs in pool.map(run_one_5battery_chain, tasks):
                all_records.extend(recs)

    summary = aggregate_evolution_by_policy_and_sortie(all_records, policies)
    summary["sites"] = sites
    summary["elapsed_wall_s"] = round(time.monotonic() - t_start, 2)
    atomic_json(work_dir / "evolution_5bat_summary.json", summary)
    md = render_evolution_markdown(summary, sites)
    (work_dir / "evolution_5bat_summary.md").write_text(md + "\n", encoding="utf-8")
    (work_dir / "done").write_text("ok\n", encoding="utf-8")

    print("\n" + md, flush=True)
    print(f"[EVO5_HARNESS] ALL DONE in {summary['elapsed_wall_s']:.1f}s -> {work_dir / 'evolution_5bat_summary.md'}", flush=True)


if __name__ == "__main__":
    main()
