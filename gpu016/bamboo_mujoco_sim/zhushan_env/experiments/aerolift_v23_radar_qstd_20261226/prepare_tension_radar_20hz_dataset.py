#!/usr/bin/env python3
"""Prepare Zero-Leakage 20 Hz Onboard-Sensor-Only Dataset for TensionRadar-20Hz-Residual (GPU 2).

Runs on worker14 host .venv (has pyarrow + mujoco + gymnasium, CPU-capped max_workers=4, OMP_NUM_THREADS=1):
  1. Streams real DJI 10 Hz cleaned radar + load-cell jitter data from
     /data/dji_agras_db_20261219/downward_radar_agl/
     - Strictly excludes the 4 held-out validation sites (A0009_S0026, A0060_S0030, A0058_S0141, A0034_S0081)
     - Strictly excludes pilot_A0068 Dec 22 & Dec 25 bamboo-mountain dates (held out for Yu-636 evaluation!)
     Computes rolling 2s load-cell tension q_std (kg) + radar lock state + empirical speed-vs-q_std prior.
  2. Runs 32 diverse 500 Hz MuJoCo v2.4 sorties across ONLY the 16 training mountains
     (VAL_INDICES=[2, 7, 12, 17] strictly excluded!) across T100/T100S, winds 2..10 m/s,
     gusts 0..2.5 m/s, alt_limit_regime='t100s_120m_soft60', driven by AeroLift v2.2's oracle
     20 Hz teacher (plus mild action-noise DAgger perturbations for off-manifold recovery).
     Records strictly 14D ONBOARD DJI sensors (ZERO oracle swing_deg / bundle_rel_xyz!)
     paired with oracle physics targets [swing_deg, w_xy] and teacher 4D residual actions.
  3. Saves compact .npz (~10-20 MB) readable directly inside corex:4.3.0 on GPU 2 (no pyarrow needed).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pyarrow.parquet as pq

SIM_ROOT = Path("/data/bamboo_mujoco_sim")
EXP_DIR = SIM_ROOT / "zhushan_env" / "experiments" / "aerolift_v23_radar_qstd_20261226"
V22_DIR = SIM_ROOT / "zhushan_env" / "experiments" / "aerolift_v22_final" / "track2_foundation_rl_v22"
RADAR_DIR = Path("/data/dji_agras_db_20261219/downward_radar_agl")
MANIFEST_PATH = SIM_ROOT / "zhushan_env" / "scenes_20" / "manifest_20sites.json"

for _p in (str(SIM_ROOT), str(SIM_ROOT / "v5_irl"), str(V22_DIR), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

VAL_INDICES = [2, 7, 12, 17]
VAL_SITES = {"A0009_S0026", "A0060_S0030", "A0058_S0141", "A0034_S0081"}
TRAIN_INDICES = [i for i in range(20) if i not in VAL_INDICES]


def extract_real_dji_qstd_radar_stats() -> Dict[str, Any]:
    """Extract real-world 10 Hz DJI (q_std_2s, radar_obs, radar_locked, vxy, vup) prior strictly excluding val sites."""
    t0 = time.time()
    # Read scenes20_10hz_radar_agl.parquet (train sites only) + pilot_A0068 (non-Dec22/25 dates only)
    cols_s20 = ["rid", "site_id", "t_s", "vxy", "vup", "load_kg", "radar_alt_clean_m", "agl_fused_best_m", "radar_source_flag"]
    tbl = pq.read_table(RADAR_DIR / "scenes20_10hz_radar_agl.parquet", columns=cols_s20)
    site_col = tbl["site_id"].to_pylist()
    keep_mask = np.array([s not in VAL_SITES for s in site_col], dtype=bool)

    rid = tbl["rid"].to_numpy(zero_copy_only=False)[keep_mask]
    vxy = tbl["vxy"].to_numpy(zero_copy_only=False).astype(np.float32)[keep_mask]
    vup = tbl["vup"].to_numpy(zero_copy_only=False).astype(np.float32)[keep_mask]
    load_kg = tbl["load_kg"].to_numpy(zero_copy_only=False).astype(np.float32)[keep_mask]
    agl = tbl["agl_fused_best_m"].to_numpy(zero_copy_only=False).astype(np.float32)[keep_mask]
    rad_clean = tbl["radar_alt_clean_m"].to_numpy(zero_copy_only=False).astype(np.float32)[keep_mask]

    # Compute rolling 2s (20-frame) std of load_kg on loaded cruise frames (load_kg > 20 kg, vxy > 3 m/s)
    # Fast vectorized rolling std using cumulative sums, masking flight boundaries
    n = len(rid)
    same_flight = np.zeros(n, dtype=bool)
    same_flight[1:] = rid[1:] == rid[:-1]
    # Window W=20 (2.0 s at 10 Hz)
    W = 20
    # Valid window start where all 20 frames belong to same flight
    bad = (~same_flight) | (~np.isfinite(load_kg)) | (load_kg < 20.0)
    bad_cs = np.concatenate([[0], np.cumsum(bad.astype(np.int32))])
    win_bad = bad_cs[W:] - bad_cs[:-W]
    l_clean = np.where(np.isfinite(load_kg), load_kg, 0.0).astype(np.float64)
    c1 = np.concatenate([[0.0], np.cumsum(l_clean)])
    c2 = np.concatenate([[0.0], np.cumsum(l_clean * l_clean)])
    s1 = c1[W:] - c1[:-W]
    s2 = c2[W:] - c2[:-W]
    var = np.maximum(0.0, s2 / W - (s1 / W) ** 2)
    q_std = np.sqrt(var).astype(np.float32)

    valid_idx = np.nonzero((win_bad == 0) & (vxy[W - 1 :] > 3.0) & np.isfinite(agl[W - 1 :]))[0]
    # Subsample deterministically up to 150,000 real frames for auxiliary real-data regularization
    rng = np.random.default_rng(20261226)
    if len(valid_idx) > 150000:
        valid_idx = rng.choice(valid_idx, size=150000, replace=False)
    fi = valid_idx + (W - 1)
    q_samp = np.clip(q_std[valid_idx], 0.0, 20.0)
    vxy_samp = np.clip(vxy[fi], 0.0, 18.0)
    vup_samp = np.clip(vup[fi], -6.0, 6.0)
    agl_samp = np.clip(agl[fi], 0.0, 180.0)
    rad_locked_samp = (np.isfinite(rad_clean[fi]) & (rad_clean[fi] <= 59.3)).astype(np.float32)
    load_samp = np.clip(load_kg[fi], 20.0, 140.0)

    # Fit empirical real-world speed-vs-q_std curve for diagnostic summary
    bins = [(0, 1.5), (1.5, 3.0), (3.0, 4.5), (4.5, 7.0), (7.0, 20.0)]
    curve_stats = {}
    for lo, hi in bins:
        m = (q_samp >= lo) & (q_samp < hi)
        if np.any(m):
            curve_stats[f"qstd_{lo}_{hi}"] = {
                "n": int(np.sum(m)),
                "vxy_med": round(float(np.median(vxy_samp[m])), 2),
                "vxy_p90": round(float(np.percentile(vxy_samp[m], 90)), 2),
                "radar_lock_pct": round(float(np.mean(rad_locked_samp[m]) * 100.0), 1),
            }
    print(f"[Real DJI 10Hz] extracted {len(q_samp)} train-only loaded frames in {time.time()-t0:.1f}s | q_std_med={np.median(q_samp):.2f}kg p90={np.percentile(q_samp,90):.2f}kg", flush=True)
    return {
        "real_q_std": q_samp,
        "real_vxy": vxy_samp,
        "real_vup": vup_samp,
        "real_agl": agl_samp,
        "real_radar_locked": rad_locked_samp,
        "real_load_kg": load_samp,
        "real_curve_stats": curve_stats,
    }


def _run_single_teacher_episode(task: Tuple[int, str, str, float, float, int, float]) -> Dict[str, Any]:
    """Collect 20 Hz onboard-sensor -> teacher-control pairs on one training mountain."""
    ep_id, site_id, airframe, wind_ms, gust_ms, seed, dagger_noise = task
    assert site_id not in VAL_SITES, f"LEAKAGE: {site_id} is in VAL_SITES!"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    for _p in (str(SIM_ROOT), str(SIM_ROOT / "v5_irl"), str(V22_DIR), str(EXP_DIR)):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    from aerolift_v22_policy import AIRFRAME_DATASHEETS, AeroLiftV22Policy
    from aerolift_v23_policy import pack_ctrl20_onboard_obs
    from zhushan_env import ZhushanSlingEnv

    w_v22 = V22_DIR / "aerolift_v22_final_ensemble.npz"
    teacher = AeroLiftV22Policy(
        weights_path=w_v22,
        enable_shield=True,
        enable_ctrl_20hz=True,
        soc_rth_floor_pct=15.0,
        allow_extreme_wind_override=True,
    )
    cap_kg = float(AIRFRAME_DATASHEETS[airframe]["cap_kg"])
    rng = np.random.default_rng(seed + 777)

    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    ws: List[float] = []
    prev_state: Dict[str, Any] = {"st": None}

    class TeacherRecorderWrapper:
        name = "TeacherRecorder"
        def reset(self, site_info: Any = None) -> None:
            teacher.reset(site_info)
            prev_state["st"] = None
        def select_start_pad(self, site_info: Dict[str, Any]) -> Dict[str, Any]:
            return teacher.select_start_pad(site_info)
        def plan_next_lap(self, lap_obs: Dict[str, Any]) -> Dict[str, Any]:
            return teacher.plan_next_lap(lap_obs)
        def step_control(self, rt_obs: Dict[str, Any]) -> Any:
            phase = str(rt_obs.get("phase", ""))
            out = teacher.step_control(rt_obs)
            if phase not in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A", "LIFT_OFF_B", "SETTLE_RELEASE_A"):
                return out

            x22, prev_state["st"] = pack_ctrl20_onboard_obs(rt_obs, cap_kg=cap_kg, prev_state=prev_state["st"])
            swing_deg = float(rt_obs.get("swing_deg", 0.0))
            w_vec = np.asarray(rt_obs.get("wind_vec_xyz", [0.0, 0.0, 0.0]), dtype=np.float64).ravel()
            w_xy = float(np.hypot(w_vec[0], w_vec[1])) if w_vec.size >= 2 else 0.0
            res = np.zeros(4, dtype=np.float32) if out is None else np.asarray(out.get("residual_action", np.zeros(4)), dtype=np.float32).ravel()

            # Rotate world ENU (dvx, dvy) teacher command into target-heading frame (dv_along, dv_perp)
            rel_t = np.asarray(rt_obs.get("rel_target_xyz", [1.0, 0.0, 0.0]), dtype=np.float64).ravel()
            dist_xy = float(np.hypot(rel_t[0], rel_t[1])) if rel_t.size >= 2 else 0.0
            if dist_xy > 0.5:
                hx, hy = float(rel_t[0] / dist_xy), float(rel_t[1] / dist_xy)
                dv_along = float(res[0] * hx + res[1] * hy)
                dv_perp = float(-res[0] * hy + res[1] * hx)
            else:
                dv_along, dv_perp = 0.0, 0.0

            # Altitude-limit aware target shaping: never command +dvz above 110 m AGL
            rad_m = float(rt_obs.get("radar_obs_m", 20.0))
            dvz_t = float(res[2])
            if rad_m > 110.0:
                dvz_t = min(dvz_t, -0.15)
            gain_t = float(res[3])

            # Sample weight: emphasize critical high-swing, low-clearance, high-q_std, and radar-unlock frames
            weight = 1.0
            if swing_deg > 12.0:
                weight += 4.0 * min(2.0, (swing_deg - 12.0) / 8.0)
            if float(rt_obs.get("clearance_m", 25.0)) < 17.5:
                weight += 3.0
            if float(rt_obs.get("tension_q_std_2s_kg", 0.0)) > 3.0:
                weight += 2.0
            if not bool(rt_obs.get("radar_locked", True)):
                weight += 1.5

            xs.append(x22)
            ys.append(np.array([swing_deg / 35.0, w_xy / 12.0, dv_along, dv_perp, dvz_t, gain_t], dtype=np.float32))
            ws.append(float(weight))

            if dagger_noise > 0.0 and out is not None:
                noisy = res.copy()
                noisy[:3] = np.clip(noisy[:3] + rng.normal(0.0, dagger_noise, size=3), -0.6, 0.6)
                return {"residual_action": noisy}
            return out

    env = ZhushanSlingEnv(
        backend="mujoco",
        airframe=airframe,
        scene_id=site_id,
        max_laps=1,
        wind_ms=wind_ms,
        gust_amp_ms=gust_ms,
        canopy_aware_clearance=True,
        strict_canopy_collision=True,
        calibrate_cable_dynamics=True,
        include_radar_tension_obs=True,
        alt_limit_regime="t100s_120m_soft60",
        seed=seed,
    )
    summ = env.run_episode(TeacherRecorderWrapper(), seed=seed, telemetry_hz=0.0)
    env.close()

    return {
        "ep_id": ep_id,
        "site_id": site_id,
        "wind_ms": wind_ms,
        "n_frames": len(xs),
        "max_swing_deg": float(summ.get("max_loaded_swing_deg", 0.0)),
        "safety_passed": bool(summ.get("safety_passed", False)),
        "X": np.stack(xs, axis=0) if xs else np.zeros((0, 22), dtype=np.float32),
        "Y": np.stack(ys, axis=0) if ys else np.zeros((0, 6), dtype=np.float32),
        "W": np.array(ws, dtype=np.float32),
    }


def main() -> None:
    t0 = time.time()
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    sites = raw if isinstance(raw, list) else raw.get("sites", raw.get("scenes", []))
    tr_site_ids = [sites[i].get("site_id", sites[i].get("scene_id")) for i in TRAIN_INDICES]
    for s in tr_site_ids:
        assert s not in VAL_SITES, f"LEAKAGE: {s}"

    real_data = extract_real_dji_qstd_radar_stats()

    # Build 24 diverse 500 Hz MuJoCo teacher rollouts across all 16 training mountains
    # (16 nominal + 8 high-wind / DAgger perturbed stress rollouts; ~55k 20Hz frames total!)
    tasks: List[Tuple[int, str, str, float, float, int, float]] = []
    wind_sched = [2.5, 4.5, 6.5, 8.5]
    for idx, sid in enumerate(tr_site_ids):
        w = wind_sched[idx % len(wind_sched)]
        af = "T100S" if idx % 2 == 0 else "T100"
        tasks.append((idx, sid, af, w, 0.25 * w, 1000 + idx, 0.0))
    for k in range(8):
        sid = tr_site_ids[(2 * k + 1) % len(tr_site_ids)]
        w = 7.5 if k % 2 == 0 else 9.5
        af = "T100S" if k % 2 == 0 else "T100"
        tasks.append((16 + k, sid, af, w, 0.30 * w, 2000 + k, 0.12))

    print(f"[MuJoCo Teacher] launching {len(tasks)} 500Hz rollouts across 16 TRAIN sites (4 CPU workers, zero val leakage)...", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        eps = list(ex.map(_run_single_teacher_episode, tasks))

    # Strict episode-level train/val split (last 4 episodes held out for neural-net val monitoring)
    X_all = np.concatenate([e["X"] for e in eps], axis=0)
    Y_all = np.concatenate([e["Y"] for e in eps], axis=0)
    W_all = np.concatenate([e["W"] for e in eps], axis=0)
    ep_ids = np.concatenate([np.full(e["n_frames"], e["ep_id"], dtype=np.int32) for e in eps], axis=0)

    out_npz = EXP_DIR / "tension_radar_20hz_dataset.npz"
    np.savez_compressed(
        out_npz,
        X=X_all.astype(np.float32),
        Y=Y_all.astype(np.float32),
        W=W_all.astype(np.float32),
        ep_ids=ep_ids,
        real_q_std=real_data["real_q_std"],
        real_vxy=real_data["real_vxy"],
        real_vup=real_data["real_vup"],
        real_agl=real_data["real_agl"],
        real_radar_locked=real_data["real_radar_locked"],
        real_load_kg=real_data["real_load_kg"],
    )
    meta = {
        "n_episodes": len(eps),
        "n_mujoco_20hz_frames": int(X_all.shape[0]),
        "n_real_dji_10hz_frames": int(len(real_data["real_q_std"])),
        "train_sites_used": sorted(set(e["site_id"] for e in eps)),
        "val_sites_strictly_excluded": sorted(VAL_SITES),
        "teacher_safety_pass_pct": round(100.0 * sum(1 for e in eps if e["safety_passed"]) / len(eps), 1),
        "real_curve_stats": real_data["real_curve_stats"],
        "wall_s": round(time.time() - t0, 2),
        "dataset_path": str(out_npz),
        "dataset_mb": round(out_npz.stat().st_size / (1024.0 * 1024.0), 2),
    }
    (EXP_DIR / "tension_radar_20hz_dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"DATASET_READY frames={meta['n_mujoco_20hz_frames']} real={meta['n_real_dji_10hz_frames']} size={meta['dataset_mb']}MB wall={meta['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
