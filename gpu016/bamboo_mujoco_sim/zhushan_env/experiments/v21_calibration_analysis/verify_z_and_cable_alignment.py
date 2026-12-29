from __future__ import annotations

import glob
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import mujoco
import numpy as np
import pyarrow.parquet as pq

import zhushan_env.env_gym as env_mod
from zhushan_env.env_gym import ZhushanSlingEnv
from zhushan_env.site_library import load_site_manifest

OUT_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/v21_calibration_analysis")
TARGET_SITES = ["A0058_S0019", "A0009_S0026", "A0048_S0035", "A0023_S0006", "A0058_S0132"]


def measure_real_cruise_vz_az(n_shards: int = 5) -> Dict[str, Any]:
    shards = sorted(glob.glob("/data/zh_dji_pool/parquet_10hz/trajectories_lift/part_*.parquet"))[:n_shards]
    vz_stds, az_stds, az_p95s = [], [], []
    for sp in shards:
        tbl = pq.read_table(sp, columns=["rid", "t_s", "vxy", "vz", "load_kg"])
        rid = tbl["rid"].to_numpy(zero_copy_only=False)
        t_s = tbl["t_s"].to_numpy(zero_copy_only=False).astype(np.float64)
        vxy = tbl["vxy"].to_numpy(zero_copy_only=False).astype(np.float64)
        vz = tbl["vz"].to_numpy(zero_copy_only=False).astype(np.float64)
        lk = tbl["load_kg"].to_numpy(zero_copy_only=False).astype(np.float64)
        ch = np.flatnonzero(rid[1:] != rid[:-1]) + 1
        starts = np.concatenate(([0], ch))
        ends = np.concatenate((ch, [len(rid)]))
        for s, e in zip(starts, ends):
            mask = np.isfinite(lk[s:e]) & (lk[s:e] > 20.0) & np.isfinite(vxy[s:e]) & (vxy[s:e] >= 2.0) & np.isfinite(vz[s:e])
            if np.sum(mask) < 60:
                continue
            ci = mask.astype(np.int8)
            dc = np.diff(np.concatenate(([0], ci, [0])))
            for cs, ce in zip(np.flatnonzero(dc == 1), np.flatnonzero(dc == -1)):
                if ce - cs < 50:
                    continue
                vseg = vz[s + cs + 10 : s + ce - 10]
                tseg = t_s[s + cs + 10 : s + ce - 10]
                dt = np.diff(tseg)
                ok = (dt >= 0.05) & (dt <= 0.2)
                if np.sum(ok) < 20:
                    continue
                az = np.diff(vseg)[ok] / dt[ok]
                vz_stds.append(float(np.std(vseg)))
                az_stds.append(float(np.std(az)))
                az_p95s.append(float(np.quantile(np.abs(az), 0.95)))
    def _q(a):
        arr = np.asarray(a, dtype=np.float64)
        p10, p25, p50, p75, p90 = np.quantile(arr, [0.1, 0.25, 0.5, 0.75, 0.9])
        return {"n": len(arr), "mean": round(float(np.mean(arr)), 3), "p10": round(float(p10), 3), "p25": round(float(p25), 3), "median": round(float(p50), 3), "p75": round(float(p75), 3), "p90": round(float(p90), 3)}
    return {"real_cruise_vz_std_ms": _q(vz_stds), "real_cruise_az_std_ms2": _q(az_stds), "real_cruise_abs_az_p95_ms2": _q(az_p95s)}


def _hp21_and_raw(seg20: np.ndarray, payload_kg: float) -> Dict[str, Any]:
    if len(seg20) < 60:
        return {"n": int(len(seg20))}
    trim20 = seg20[20:-20] if len(seg20) > 100 else seg20
    seg10 = trim20[::2]
    k21 = np.ones(21, dtype=np.float64) / 21.0
    hp21 = float(np.std(seg10[10:-10] - np.convolve(seg10, k21, mode="valid"))) if len(seg10) >= 30 else float("nan")
    raw = float(np.std(seg10))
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
        "n_10hz": int(len(seg10)),
        "hp21_10hz_std_kg": round(hp21, 3),
        "raw_std_kg": round(raw, 3),
        "rel_hp21_std": round(hp21 / max(payload_kg, 1.0), 4),
        "rel_raw_std": round(raw / max(payload_kg, 1.0), 4),
        "p05_kg": round(float(p05), 2),
        "p95_kg": round(float(p95), 2),
        "max_kg": round(float(np.max(seg10)), 2),
        "peak_freq_hz": round(peak_freq, 3) if math.isfinite(peak_freq) else None,
    }


def run_smooth_test(cfg: Dict[str, Any], site_spec: Dict[str, Any]) -> Dict[str, Any]:
    orig_advance = env_mod._advance_pos_vel
    az_cap = float(cfg["cruise_az_max"])
    z_kp = float(cfg["z_kp"])
    sling_damp = float(cfg["sling_damping"])
    sling_stiff = float(cfg["sling_stiffness"])
    weld_tc = float(cfg["weld_timeconst"])
    weld_dr = float(cfg["weld_dampratio"])

    def patched_advance(pos, vel, target_pos, max_speed_xy, max_accel_xy, max_decel_xy, vz_min, vz_max, az_max, dt, rem_path_m=None):
        # Only soften loaded/cruise vertical tracking (when az_max == 4.0)
        if abs(az_max - 4.0) < 1e-6:
            new_pos = pos.copy()
            new_vel = vel.copy()
            acc = np.zeros(3, dtype=np.float64)
            d_xy = target_pos[:2] - pos[:2]
            dist_xy = float(np.hypot(d_xy[0], d_xy[1]))
            stop_dist = dist_xy if rem_path_m is None else max(float(rem_path_m), 0.0)
            if dist_xy > 1e-4:
                u_xy = d_xy / dist_xy
                v_stop = math.sqrt(2.0 * max_decel_xy * stop_dist)
                v_des_mag = min(max_speed_xy, v_stop)
                if stop_dist < 0.3 and dist_xy < 0.3:
                    v_des_mag = min(v_des_mag, 2.0 * dist_xy)
                v_des_xy = v_des_mag * u_xy
            else:
                v_des_xy = np.zeros(2, dtype=np.float64)
            dv_xy = v_des_xy - vel[:2]
            dv_norm = float(np.hypot(dv_xy[0], dv_xy[1]))
            max_dv = max_accel_xy * dt
            if dv_norm > max_dv and dv_norm > 1e-9:
                dv_xy *= max_dv / dv_norm
            new_vel[:2] = vel[:2] + dv_xy
            acc[:2] = dv_xy / max(dt, 1e-6)
            new_pos[:2] = pos[:2] + 0.5 * (vel[:2] + new_vel[:2]) * dt
            if dist_xy < 0.03 and float(np.hypot(new_vel[0], new_vel[1])) < 0.05:
                new_pos[:2] = target_pos[:2]
                new_vel[:2] = 0.0
                acc[:2] = 0.0
            # Smooth critically-damped P-vel vertical tracking instead of bang-bang sqrt(2*4*|dz|)
            dz = float(target_pos[2] - pos[2])
            vz_des = float(np.clip(z_kp * dz, vz_min, vz_max))
            dv_z = float(np.clip(vz_des - vel[2], -az_cap * dt, az_cap * dt))
            new_vel[2] = vel[2] + dv_z
            acc[2] = dv_z / max(dt, 1e-6)
            new_pos[2] = pos[2] + 0.5 * (vel[2] + new_vel[2]) * dt
            return new_pos, new_vel, acc
        return orig_advance(pos, vel, target_pos, max_speed_xy, max_accel_xy, max_decel_xy, vz_min, vz_max, az_max, dt, rem_path_m=rem_path_m)

    env_mod._advance_pos_vel = patched_advance
    try:
        env = ZhushanSlingEnv(
            backend="mujoco",
            airframe="T100S",
            site_spec=site_spec,
            max_laps=1,
            start_soc_pct=99.0,
            wind_ms=4.0,
            wind_dir_deg=90.0,
            gust_amp_ms=1.0,
            control_hz=20.0,
            anti_swing=True,
            include_arming=False,
            seed=42,
        )
        obs, info = env.reset(seed=42)
        m = env._model
        assert m is not None
        for j in range(m.njnt):
            jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            if jname.startswith("sling_ball_"):
                dof_adr = int(m.jnt_dofadr[j])
                m.dof_damping[dof_adr : dof_adr + 3] = sling_damp
                m.jnt_stiffness[j] = sling_stiff
        if env._hook_weld_id >= 0:
            m.eq_solref[env._hook_weld_id, 0] = weld_tc
            m.eq_solref[env._hook_weld_id, 1] = weld_dr
        mujoco.mj_forward(m, env._data)

        zero_act = np.zeros(4, dtype=np.float32)
        tens_kg, az_list = [], []
        prev_vz = 0.0
        for _ in range(7000):
            obs, reward, terminated, truncated, info = env.step(zero_act)
            uav_pos, _, uav_vel, _ = env._get_uav_state()
            vxy = float(math.hypot(uav_vel[0], uav_vel[1]))
            az = (float(uav_vel[2]) - prev_vz) / 0.05
            prev_vz = float(uav_vel[2])
            if env._is_loaded and env._phase == "CLIMB_CRUISE_TO_A" and env._last_clearance_m > 1.0 and vxy >= 2.0:
                tens_kg.append(float(env._last_tension_N) / 9.81)
                az_list.append(az)
            if terminated or truncated or len(env._laps_summary) >= 1:
                break
        lap0 = env._laps_summary[0] if env._laps_summary else {}
        q_kg = float(env._m_payload_kg)
        out = {
            "label": cfg["label"],
            "site_id": site_spec["site_id"],
            "lap_time_s": round(float(lap0.get("lap_time_s", 0.0)), 2),
            "lap_energy_wh": round(float(lap0.get("lap_energy_wh", 0.0)), 2),
            "min_clearance_m": round(float(lap0.get("min_clearance_m", 0.0)), 2),
            "loaded_max_swing_deg": round(float(lap0.get("loaded_max_swing_deg", 0.0)), 2),
            "uav_az_std_ms2": round(float(np.std(az_list)), 3) if az_list else None,
            "tension": _hp21_and_raw(np.asarray(tens_kg, dtype=np.float64), q_kg),
        }
        env.close()
        return out
    finally:
        env_mod._advance_pos_vel = orig_advance


def main() -> None:
    t0 = time.time()
    real_vz = measure_real_cruise_vz_az(5)
    print("[REAL_CRUISE_VZ_AZ]", json.dumps(real_vz, indent=2), flush=True)

    manifest = load_site_manifest()
    by_id = {str(s["site_id"]): s for s in manifest}

    cfgs = [
        {"label": "zsmooth_az0.8_kp0.8_basecable", "cruise_az_max": 0.8, "z_kp": 0.8, "sling_damping": 0.4, "sling_stiffness": 0.05, "weld_timeconst": 0.03, "weld_dampratio": 1.0},
        {"label": "zsmooth_az0.6_kp0.6_damp1.8_w0.08", "cruise_az_max": 0.6, "z_kp": 0.6, "sling_damping": 1.8, "sling_stiffness": 0.10, "weld_timeconst": 0.08, "weld_dampratio": 1.5},
        {"label": "zsmooth_az0.4_kp0.5_damp2.5_w0.08", "cruise_az_max": 0.4, "z_kp": 0.5, "sling_damping": 2.5, "sling_stiffness": 0.10, "weld_timeconst": 0.08, "weld_dampratio": 1.5},
    ]
    jobs = [(c, by_id[sid]) for c in cfgs for sid in TARGET_SITES]
    results = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(run_smooth_test, c, sp) for c, sp in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            tr = r["tension"]
            print(
                f"  {r['label']:34s} | {r['site_id']} | hp21={tr.get('hp21_10hz_std_kg')} kg | "
                f"raw={tr.get('raw_std_kg')} kg | az_std={r['uav_az_std_ms2']} | "
                f"sw={r['loaded_max_swing_deg']} deg | clr={r['min_clearance_m']}m | f={tr.get('peak_freq_hz')}Hz",
                flush=True,
            )

    out_path = OUT_DIR / "mujoco_zsmooth_alignment.json"
    out_path.write_text(json.dumps({"wall_s": round(time.time() - t0, 2), "real_cruise_vz_az": real_vz, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ZSMOOTH] DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
