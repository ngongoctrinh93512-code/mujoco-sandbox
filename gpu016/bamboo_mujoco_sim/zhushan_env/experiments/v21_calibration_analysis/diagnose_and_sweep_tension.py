from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import mujoco
import numpy as np

from src.physics import aerodynamics_wind as aero_mod
from zhushan_env.env_gym import ZhushanSlingEnv
from zhushan_env.site_library import load_site_manifest

OUT_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/v21_calibration_analysis")

# 3 representative scenes spanning low/mid/high baseline tension std
SWEEP_SITES = ["A0058_S0019", "A0048_S0035", "A0058_S0132"]


def _hp21_and_raw(seg20: np.ndarray) -> Dict[str, float]:
    if len(seg20) < 60:
        return {"n": int(len(seg20)), "hp21": float("nan"), "raw": float("nan")}
    trim20 = seg20[20:-20] if len(seg20) > 100 else seg20
    seg10 = trim20[::2]
    k21 = np.ones(21, dtype=np.float64) / 21.0
    hp21 = float(np.std(seg10[10:-10] - np.convolve(seg10, k21, mode="valid"))) if len(seg10) >= 30 else float("nan")
    raw = float(np.std(seg10))
    p05, p95 = np.quantile(seg10, [0.05, 0.95])
    return {
        "n_10hz": int(len(seg10)),
        "hp21_10hz_std_kg": round(hp21, 3),
        "raw_std_kg": round(raw, 3),
        "p05_kg": round(float(p05), 2),
        "p95_kg": round(float(p95), 2),
        "max_kg": round(float(np.max(seg10)), 2),
    }


def run_config(cfg: Dict[str, Any], site_spec: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    wind_ms = float(cfg.get("wind_ms", 4.0))
    gust_ms = float(cfg.get("gust_amp_ms", 1.0))
    sling_damping = float(cfg.get("sling_damping", 0.4))
    sling_stiffness = float(cfg.get("sling_stiffness", 0.05))
    weld_tc = float(cfg.get("weld_timeconst", 0.03))
    weld_dr = float(cfg.get("weld_dampratio", 1.0))
    bundle_cda_scale = float(cfg.get("bundle_cda_scale", 1.0))
    uav_cda_scale = float(cfg.get("uav_cda_scale", 1.0))
    bundle_krot_scale = float(cfg.get("bundle_krot_scale", 1.0))
    tension_lpf_tau_s = float(cfg.get("tension_lpf_tau_s", 0.0))

    # Temporarily scale aerodynamic constants in this worker process
    orig_b_cda = aero_mod._BUNDLE_CDA_BODY.copy()
    orig_u_cda = aero_mod._UAV_CDA_BODY.copy()
    orig_b_krot = aero_mod._BUNDLE_KROT_BODY.copy()
    aero_mod._BUNDLE_CDA_BODY = orig_b_cda * bundle_cda_scale
    aero_mod._UAV_CDA_BODY = orig_u_cda * uav_cda_scale
    aero_mod._BUNDLE_KROT_BODY = orig_b_krot * bundle_krot_scale

    try:
        env = ZhushanSlingEnv(
            backend="mujoco",
            airframe="T100S",
            site_spec=site_spec,
            max_laps=1,
            start_soc_pct=99.0,
            wind_ms=wind_ms,
            wind_dir_deg=90.0,
            gust_amp_ms=gust_ms,
            control_hz=20.0,
            anti_swing=True,
            include_arming=False,
            seed=42,
        )
        obs, info = env.reset(seed=42)

        # Patch MuJoCo model parameters in-place after build
        m = env._model
        assert m is not None
        for j in range(m.njnt):
            jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            if jname.startswith("sling_ball_"):
                dof_adr = int(m.jnt_dofadr[j])
                # ball joint has 3 DOFs
                m.dof_damping[dof_adr : dof_adr + 3] = sling_damping
                m.jnt_stiffness[j] = sling_stiffness
        if env._hook_weld_id >= 0:
            m.eq_solref[env._hook_weld_id, 0] = weld_tc
            m.eq_solref[env._hook_weld_id, 1] = weld_dr
        mujoco.mj_forward(m, env._data)

        zero_act = np.zeros(4, dtype=np.float32)
        tens_kg: List[float] = []
        tens_lpf_kg: List[float] = []
        rigid_az_kg: List[float] = []
        uav_vz_list: List[float] = []
        swing_list: List[float] = []
        prev_uav_vz = 0.0
        lpf_val = float(env._m_payload_kg)
        dt_ctrl = 0.05

        for _ in range(7000):
            obs, reward, terminated, truncated, info = env.step(zero_act)
            uav_pos, uav_quat, uav_vel, uav_angvel = env._get_uav_state()
            vxy = float(math.hypot(uav_vel[0], uav_vel[1]))
            uav_vz = float(uav_vel[2])
            uav_az = (uav_vz - prev_uav_vz) / dt_ctrl
            prev_uav_vz = uav_vz

            t_kg = float(env._last_tension_N) / 9.81
            if tension_lpf_tau_s > 0.0:
                a_lpf = dt_ctrl / (tension_lpf_tau_s + dt_ctrl)
                lpf_val = lpf_val + a_lpf * (t_kg - lpf_val)
            else:
                lpf_val = t_kg

            if env._is_loaded and env._phase == "CLIMB_CRUISE_TO_A" and env._last_clearance_m > 1.0 and vxy >= 2.0:
                tens_kg.append(t_kg)
                tens_lpf_kg.append(lpf_val)
                # Rigid-body apparent weight m * (g + a_z) / g
                rigid_az_kg.append(float(env._m_payload_kg) * (1.0 + uav_az / 9.81))
                uav_vz_list.append(uav_vz)
                swing_list.append(float(env._last_swing_deg))

            if terminated or truncated or len(env._laps_summary) >= 1:
                break

        lap0 = env._laps_summary[0] if env._laps_summary else {}
        out = {
            "label": cfg["label"],
            "site_id": site_spec["site_id"],
            "cfg": cfg,
            "wall_s": round(time.time() - t0, 2),
            "lap_time_s": round(float(lap0.get("lap_time_s", 0.0)), 2),
            "lap_energy_wh": round(float(lap0.get("lap_energy_wh", 0.0)), 2),
            "loaded_max_swing_deg": round(float(lap0.get("loaded_max_swing_deg", 0.0)), 2),
            "cruise_swing_mean_deg": round(float(np.mean(swing_list)), 2) if swing_list else None,
            "tension_raw_cfrc": _hp21_and_raw(np.asarray(tens_kg, dtype=np.float64)),
            "rigid_uav_az_equiv": _hp21_and_raw(np.asarray(rigid_az_kg, dtype=np.float64)),
            "uav_vz_std_ms": round(float(np.std(uav_vz_list)), 3) if uav_vz_list else None,
        }
        if tension_lpf_tau_s > 0.0:
            out["tension_lpf"] = _hp21_and_raw(np.asarray(tens_lpf_kg, dtype=np.float64))
        env.close()
        return out
    finally:
        aero_mod._BUNDLE_CDA_BODY = orig_b_cda
        aero_mod._UAV_CDA_BODY = orig_u_cda
        aero_mod._BUNDLE_KROT_BODY = orig_b_krot


def main() -> None:
    manifest = load_site_manifest()
    by_id = {str(s["site_id"]): s for s in manifest}

    configs = [
        {"label": "baseline_w4g1", "wind_ms": 4.0, "gust_amp_ms": 1.0, "sling_damping": 0.4, "sling_stiffness": 0.05, "weld_timeconst": 0.03, "weld_dampratio": 1.0, "bundle_cda_scale": 1.0},
        {"label": "zero_wind", "wind_ms": 0.0, "gust_amp_ms": 0.0, "sling_damping": 0.4, "sling_stiffness": 0.05, "weld_timeconst": 0.03, "weld_dampratio": 1.0, "bundle_cda_scale": 1.0},
        {"label": "damp_1.5", "wind_ms": 4.0, "gust_amp_ms": 1.0, "sling_damping": 1.5, "sling_stiffness": 0.05, "weld_timeconst": 0.03, "weld_dampratio": 1.0, "bundle_cda_scale": 1.0},
        {"label": "damp_3.0", "wind_ms": 4.0, "gust_amp_ms": 1.0, "sling_damping": 3.0, "sling_stiffness": 0.15, "weld_timeconst": 0.03, "weld_dampratio": 1.0, "bundle_cda_scale": 1.0},
        {"label": "weld_soft_0.08_1.5", "wind_ms": 4.0, "gust_amp_ms": 1.0, "sling_damping": 0.4, "sling_stiffness": 0.05, "weld_timeconst": 0.08, "weld_dampratio": 1.5, "bundle_cda_scale": 1.0},
        {"label": "damp2.5_weld0.08_1.5", "wind_ms": 4.0, "gust_amp_ms": 1.0, "sling_damping": 2.5, "sling_stiffness": 0.10, "weld_timeconst": 0.08, "weld_dampratio": 1.5, "bundle_cda_scale": 1.0},
        {"label": "cda_0.5_damp2.5_weld0.08", "wind_ms": 4.0, "gust_amp_ms": 1.0, "sling_damping": 2.5, "sling_stiffness": 0.10, "weld_timeconst": 0.08, "weld_dampratio": 1.5, "bundle_cda_scale": 0.5, "bundle_krot_scale": 1.5},
        {"label": "cda_1.5_damp2.5_weld0.08", "wind_ms": 4.0, "gust_amp_ms": 1.0, "sling_damping": 2.5, "sling_stiffness": 0.10, "weld_timeconst": 0.08, "weld_dampratio": 1.5, "bundle_cda_scale": 1.5, "bundle_krot_scale": 1.5},
        {"label": "damp5.0_weld0.12_2.0", "wind_ms": 4.0, "gust_amp_ms": 1.0, "sling_damping": 5.0, "sling_stiffness": 0.20, "weld_timeconst": 0.12, "weld_dampratio": 2.0, "bundle_cda_scale": 0.7, "bundle_krot_scale": 2.0, "tension_lpf_tau_s": 0.35},
    ]

    jobs = [(cfg, by_id[sid]) for cfg in configs for sid in SWEEP_SITES]
    print(f"[SWEEP] running {len(jobs)} 1-lap MuJoCo jobs with 6 workers...", flush=True)
    t0 = time.time()
    results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(run_config, cfg, sp) for cfg, sp in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            tr = r["tension_raw_cfrc"]
            rg = r["rigid_uav_az_equiv"]
            print(
                f"  {r['label']:24s} | {r['site_id']} | hp21={tr.get('hp21_10hz_std_kg')} kg | "
                f"raw={tr.get('raw_std_kg')} kg | rigid_az_hp21={rg.get('hp21_10hz_std_kg')} kg | "
                f"sw_max={r['loaded_max_swing_deg']} deg | t={r['lap_time_s']}s",
                flush=True,
            )

    out_path = OUT_DIR / "mujoco_tension_sweep.json"
    out_path.write_text(json.dumps({"wall_s": round(time.time() - t0, 2), "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SWEEP] DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
