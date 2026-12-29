from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from zhushan_env.env_gym import ZhushanSlingEnv
from zhushan_env.site_library import load_site_manifest
from v5_irl import physics_layer as pl

OUT_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/v21_calibration_analysis")

TARGET_SITES = [
    "A0058_S0019",
    "A0009_S0026",
    "A0048_S0035",
    "A0023_S0006",
    "A0058_S0132",
]


def _measure_hover_dwell(t_s: np.ndarray, vxy: np.ndarray, center_idx: int, v_thresh: float = 1.0, max_win_s: float = 90.0) -> float:
    n = len(t_s)
    if n == 0 or center_idx < 0 or center_idx >= n:
        return float("nan")
    t_c = float(t_s[center_idx])
    best = center_idx
    if vxy[best] > v_thresh:
        lo = max(0, center_idx - 50)
        hi = min(n - 1, center_idx + 50)
        cands = [k for k in range(lo, hi + 1) if vxy[k] <= v_thresh]
        if not cands:
            return 0.0
        best = min(cands, key=lambda k: abs(k - center_idx))
    l_idx = best
    while l_idx > 0 and (t_c - float(t_s[l_idx - 1])) <= max_win_s and vxy[l_idx - 1] <= v_thresh:
        l_idx -= 1
    r_idx = best
    while r_idx + 1 < n and (float(t_s[r_idx + 1]) - t_c) <= max_win_s and vxy[r_idx + 1] <= v_thresh:
        r_idx += 1
    return float(max(0.0, float(t_s[r_idx]) - float(t_s[l_idx])))


def _compute_segment_metrics(seg20: np.ndarray, payload_kg: float) -> Dict[str, Any]:
    if len(seg20) < 60:
        return {"n_20hz": int(len(seg20))}
    trim20 = seg20[20:-20] if len(seg20) > 100 else seg20
    seg10 = trim20[::2]
    k21 = np.ones(21, dtype=np.float64) / 21.0
    k11 = np.ones(11, dtype=np.float64) / 11.0
    k41 = np.ones(41, dtype=np.float64) / 41.0

    hp21_10hz = float(np.std(seg10[10:-10] - np.convolve(seg10, k21, mode="valid"))) if len(seg10) >= 30 else float("nan")
    hp11_10hz = float(np.std(seg10[5:-5] - np.convolve(seg10, k11, mode="valid"))) if len(seg10) >= 20 else float("nan")
    hp21_20hz = float(np.std(trim20[20:-20] - np.convolve(trim20, k41, mode="valid"))) if len(trim20) >= 60 else float("nan")
    raw_std = float(np.std(seg10))
    med_kg = float(np.median(seg10))
    mean_kg = float(np.mean(seg10))
    p05, p95 = np.quantile(seg10, [0.05, 0.95])

    peak_freq = float("nan")
    if len(seg10) >= 40:
        sig = seg10 - np.mean(seg10)
        freqs = np.fft.rfftfreq(len(sig), d=0.1)
        psd = np.abs(np.fft.rfft(sig)) ** 2
        band = (freqs >= 0.10) & (freqs <= 3.5)
        if np.any(band):
            peak_freq = float(freqs[band][int(np.argmax(psd[band]))])

    return {
        "n_20hz": int(len(trim20)),
        "n_10hz": int(len(seg10)),
        "mean_kg": round(mean_kg, 3),
        "median_kg": round(med_kg, 3),
        "raw_std_kg": round(raw_std, 3),
        "hp21_10hz_std_kg": round(hp21_10hz, 3),
        "hp11_10hz_std_kg": round(hp11_10hz, 3),
        "hp21_20hz_std_kg": round(hp21_20hz, 3),
        "rel_hp21_std": round(hp21_10hz / max(payload_kg, 1.0), 4),
        "rel_raw_std": round(raw_std / max(payload_kg, 1.0), 4),
        "p05_kg": round(float(p05), 3),
        "p95_kg": round(float(p95), 3),
        "max_kg": round(float(np.max(seg10)), 3),
        "peak_freq_hz": round(peak_freq, 3) if math.isfinite(peak_freq) else None,
    }


def run_scene(site_spec: Dict[str, Any], max_laps: int = 2, wind_ms: float = 4.0, gust_amp_ms: float = 1.0) -> Dict[str, Any]:
    t0 = time.time()
    env = ZhushanSlingEnv(
        backend="mujoco",
        airframe="T100S",
        site_spec=site_spec,
        max_laps=max_laps,
        start_soc_pct=99.0,
        wind_ms=wind_ms,
        wind_dir_deg=90.0,
        gust_amp_ms=gust_amp_ms,
        control_hz=20.0,
        anti_swing=True,
        include_arming=False,
        seed=42,
    )
    obs, info = env.reset(seed=42)
    zero_act = np.zeros(4, dtype=np.float32)

    phase_time: Dict[str, float] = {}
    phase_wh: Dict[str, float] = {}
    substage_time: Dict[str, float] = {}
    substage_wh: Dict[str, float] = {}

    lap_cruise_tens: Dict[int, List[float]] = {}
    lap_cruise_swing: Dict[int, List[float]] = {}

    traj_t: List[float] = []
    traj_vxy: List[float] = []
    pickup_idxs: List[int] = []
    drop_idxs: List[int] = []
    prev_loaded = False

    prev_wh = 0.0
    prev_t = 0.0

    for step_i in range(12000):
        ph_before = str(env._phase)
        sub_before = (
            f"HOOK:{env._hook_substage}" if ph_before == "DESCEND_HOOK_B"
            else (f"REL:{env._settle_substage}" if ph_before == "SETTLE_RELEASE_A" else ph_before)
        )
        obs, reward, terminated, truncated, info = env.step(zero_act)
        cur_t = float(env._t_s)
        cur_wh = float(env._total_energy_wh)
        d_t = cur_t - prev_t
        d_wh = cur_wh - prev_wh
        prev_t = cur_t
        prev_wh = cur_wh

        phase_time[ph_before] = phase_time.get(ph_before, 0.0) + d_t
        phase_wh[ph_before] = phase_wh.get(ph_before, 0.0) + d_wh
        substage_time[sub_before] = substage_time.get(sub_before, 0.0) + d_t
        substage_wh[sub_before] = substage_wh.get(sub_before, 0.0) + d_wh

        uav_pos, uav_quat, uav_vel, uav_angvel = env._get_uav_state()
        vxy = float(math.hypot(uav_vel[0], uav_vel[1]))
        is_loaded = bool(env._is_loaded)
        traj_t.append(cur_t)
        traj_vxy.append(vxy)
        if is_loaded and not prev_loaded:
            pickup_idxs.append(step_i)
        elif (not is_loaded) and prev_loaded:
            drop_idxs.append(step_i)
        prev_loaded = is_loaded

        if is_loaded and env._phase == "CLIMB_CRUISE_TO_A" and env._last_clearance_m > 1.0 and vxy >= 2.0:
            lap_k = int(env._lap_idx)
            lap_cruise_tens.setdefault(lap_k, []).append(float(env._last_tension_N) / 9.81)
            lap_cruise_swing.setdefault(lap_k, []).append(float(env._last_swing_deg))

        if terminated or truncated or len(env._laps_summary) >= max_laps:
            break

    t10 = np.asarray(traj_t[::2], dtype=np.float64)
    vxy10 = np.asarray(traj_vxy[::2], dtype=np.float64)
    mj_hook_dwell_vxy1 = [round(_measure_hover_dwell(t10, vxy10, idx // 2, 1.0), 2) for idx in pickup_idxs]
    mj_drop_dwell_vxy1 = [round(_measure_hover_dwell(t10, vxy10, idx // 2, 1.0), 2) for idx in drop_idxs]

    q_kg = float(env._m_payload_kg)
    tau_base_s, e_base_wh = pl.predict_lap_physics(
        env.d_m, env.dh_m, env.slope_far_deg, env.elev_base_m, wind_ms, q_kg, env._phi
    )
    tau_mult, e_mult = env._compute_aero_speed_multipliers(float(tau_base_s), q_kg, 1.0)
    red_tau_s = float(tau_base_s) * tau_mult
    red_e_wh = float(e_base_wh) * e_mult

    phase_kw = {k: round((phase_wh[k] * 3.6) / max(phase_time[k], 1e-6), 3) for k in phase_time}
    substage_kw = {k: round((substage_wh[k] * 3.6) / max(substage_time[k], 1e-6), 3) for k in substage_time}

    per_lap_tension = {
        f"lap_{k}": _compute_segment_metrics(np.asarray(vals, dtype=np.float64), q_kg)
        for k, vals in sorted(lap_cruise_tens.items())
    }
    hp21_list = [m["hp21_10hz_std_kg"] for m in per_lap_tension.values() if "hp21_10hz_std_kg" in m and math.isfinite(m["hp21_10hz_std_kg"])]
    raw_list = [m["raw_std_kg"] for m in per_lap_tension.values() if "raw_std_kg" in m and math.isfinite(m["raw_std_kg"])]
    pf_list = [m["peak_freq_hz"] for m in per_lap_tension.values() if m.get("peak_freq_hz") is not None]
    all_sw = [x for vals in lap_cruise_swing.values() for x in vals]

    res = {
        "site_id": site_spec["site_id"],
        "d_m": round(float(site_spec["d_m"]), 1),
        "dh_m": round(float(site_spec["dh_m"]), 1),
        "slope_far_deg": round(float(site_spec["slope_far_deg"]), 1),
        "payload_kg": round(q_kg, 2),
        "elapsed_wall_s": round(time.time() - t0, 2),
        "laps_summary": env._laps_summary,
        "reduced_pred": {
            "tau_base_s": round(float(tau_base_s), 2),
            "e_base_wh": round(float(e_base_wh), 2),
            "tau_aligned_s": round(red_tau_s, 2),
            "e_aligned_wh": round(red_e_wh, 2),
        },
        "mj_vxy1_hook_dwells_s": mj_hook_dwell_vxy1,
        "mj_vxy1_drop_dwells_s": mj_drop_dwell_vxy1,
        "ap_base_dwells_s": {
            "hook_first_s": float(env._ap_base["hook_first_s"]),
            "hook_repeat_s": float(env._ap_base["hook_repeat_s"]),
            "release_s": float(env._ap_base["release_s"]),
        },
        "phase_time_total_s": {k: round(v, 2) for k, v in phase_time.items()},
        "phase_wh_total": {k: round(v, 2) for k, v in phase_wh.items()},
        "phase_mean_kw": phase_kw,
        "substage_time_total_s": {k: round(v, 2) for k, v in substage_time.items()},
        "substage_mean_kw": substage_kw,
        "tension_climb_cruise_per_lap": per_lap_tension,
        "tension_climb_cruise_summary": {
            "hp21_10hz_std_kg": round(float(np.mean(hp21_list)), 3) if hp21_list else None,
            "raw_std_kg": round(float(np.mean(raw_list)), 3) if raw_list else None,
            "peak_freq_hz": round(float(np.mean(pf_list)), 3) if pf_list else None,
        },
        "cruise_swing_deg_mean": round(float(np.mean(all_sw)), 3) if all_sw else None,
        "cruise_swing_deg_max": round(float(np.max(all_sw)), 3) if all_sw else None,
    }
    env.close()
    return res


def main() -> None:
    manifest = load_site_manifest()
    by_id = {str(s["site_id"]): s for s in manifest}
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(run_scene, by_id[sid], 2, 4.0, 1.0): sid for sid in TARGET_SITES}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            tc = r["tension_climb_cruise_summary"]
            print(
                f"  -> {r['site_id']}: wall={r['elapsed_wall_s']}s, laps={len(r['laps_summary'])}, "
                f"hp21_10hz={tc['hp21_10hz_std_kg']} kg, raw_std={tc['raw_std_kg']} kg, "
                f"peak_f={tc['peak_freq_hz']} Hz, vxy1_hook={r['mj_vxy1_hook_dwells_s']}, "
                f"vxy1_drop={r['mj_vxy1_drop_dwells_s']}",
                flush=True,
            )
    results.sort(key=lambda x: TARGET_SITES.index(x["site_id"]))
    out_path = OUT_DIR / "mujoco_baseline_5scenes.json"
    out_path.write_text(json.dumps({"wall_total_s": round(time.time() - t0, 2), "scenes": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[MUJOCO_BASE] ALL 5 DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
