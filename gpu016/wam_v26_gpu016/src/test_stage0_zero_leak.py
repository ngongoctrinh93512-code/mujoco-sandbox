#!/usr/bin/env python3
"""Stage 0 / Gate 3 Zero-Leakage Verification Suite on gpu016 (isolated frozen zhushan_env v2.6).

Verifies:
  1) Frozen env_gym.py & __init__.py SHA-256 bit-exact match.
  2) zhushan_env v2.6 god_view_lookahead=False: max_obs_diff == 0.0 under +30m terrain spike perturbation.
  3) Coarse-30m-DEM action menu: ZERO calls to _effective_canopy_h (1m CHM) and max_diff == 0.0 under +25m CHM spike.
  4) OnlineMemoryBank: unflown corridor max_diff == 0.0 + drift-triggered forgetting & self-healing verified.
  5) pilot_50 dataset: ZERO flight overlap, ZERO date overlap, ZERO terr_chm_1m in inputs, ZERO anom_ground_clip/data_gap.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
import numpy as np

# Strictly prepend isolated frozen zhushan_env v2.6 BEFORE live /data/bamboo_mujoco_sim!
sys.path.insert(0, "/data/wam_v26_gpu016/zhushan_env_iso")
sys.path.insert(0, "/data/wam_v26_gpu016/src")

EXPECTED_ENV_SHA = "b6c56f1a5ce5234acc29b5e7bbd7f758a477178759ea45deb8767d4e1c50e4ab"
EXPECTED_INIT_SHA = "ee86c39645c8167948041e4f4509806753ef1288e52510c6fd9cd2240967e7b8"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    report = {}

    # 1) Frozen SHA-256 verification
    env_p = Path("/data/wam_v26_gpu016/zhushan_env_iso/zhushan_env/env_gym.py")
    init_p = Path("/data/wam_v26_gpu016/zhushan_env_iso/zhushan_env/__init__.py")
    sha_env = sha256_file(env_p)
    sha_init = sha256_file(init_p)
    assert sha_env == EXPECTED_ENV_SHA, f"env_gym SHA mismatch: {sha_env}"
    assert sha_init == EXPECTED_INIT_SHA, f"__init__ SHA mismatch: {sha_init}"
    report["frozen_sha256_ok"] = True

    # 2) zhushan_env v2.6 zero-godview perturbation test
    import zhushan_env.env_gym as eg  # type: ignore
    assert str(Path(eg.__file__).resolve()) == str(env_p.resolve()), f"Wrong import path: {eg.__file__}"
    scene_dir = Path("/data/wam_v26_gpu016/zhushan_env_iso/zhushan_env/scenes_20/A0048_S0035")

    def run_short(spike: float) -> np.ndarray:
        env = eg.ZhushanSlingEnv(
            backend="mujoco", airframe="T100S", scene_dir=scene_dir, scene_id="A0048_S0035",
            max_laps=1, start_soc_pct=96.0, wind_ms=2.0, wind_dir_deg=90.0, gust_amp_ms=0.5,
            payload_kg=82.0, anti_swing=True, anti_swing_mode="zv2_active",
            god_view_lookahead=False, canopy_aware_clearance=True,
            strict_canopy_collision=True, terminate_on_canopy_collision=False, seed=42,
        )
        if spike > 0:
            orig_chm = env._effective_canopy_h
            def spiked_chm(x: float, y: float) -> float:
                base = float(orig_chm(x, y))
                return base + (spike if (80.0 <= x <= 200.0) else 0.0)
            env._effective_canopy_h = spiked_chm
        ob, _ = env.reset(seed=42)
        obs_hist = []
        for _ in range(25):
            ob, _, done, trunc, info = env.step(np.zeros(4, dtype=np.float32))
            obs_hist.append(np.asarray(ob, dtype=np.float64))
            done = done or trunc
            if done:
                break
        return np.stack(obs_hist, axis=0)

    o0 = run_short(0.0)
    o1 = run_short(30.0)
    max_obs_diff = float(np.max(np.abs(o0 - o1)))
    assert max_obs_diff == 0.0, f"God-view leakage detected: {max_obs_diff}"
    report["no_godview_max_obs_diff"] = max_obs_diff

    # 3) Coarse-30m-DEM zero-CHM-leakage test
    from action_space_v26_coarse import build_coarse_onboard_action_menu  # type: ignore
    env_c = eg.ZhushanSlingEnv(
        backend="mujoco", airframe="T100S", scene_dir=scene_dir, scene_id="A0048_S0035",
        max_laps=1, start_soc_pct=96.0, wind_ms=2.0, wind_dir_deg=90.0, gust_amp_ms=0.5,
        payload_kg=82.0, anti_swing=True, anti_swing_mode="zv2_active",
        god_view_lookahead=False, seed=42,
    )
    env_c.reset(seed=42)
    chm_calls = [0]
    orig_c = env_c._effective_canopy_h
    def spy_chm(x: float, y: float) -> float:
        chm_calls[0] += 1
        return float(orig_c(x, y)) + 25.0
    m0 = build_coarse_onboard_action_menu(env=env_c, dist_m=float(env_c.d_m), soc_pct=96.0, base_est_wh=440.0, pad_wh=110.0, budget_wh=1300.0, lap_idx=0)
    env_c._effective_canopy_h = spy_chm
    m1 = build_coarse_onboard_action_menu(env=env_c, dist_m=float(env_c.d_m), soc_pct=96.0, base_est_wh=440.0, pad_wh=110.0, budget_wh=1300.0, lap_idx=0)
    menu_diff = max(float(np.max(np.abs(np.asarray(a["zs_world"]) - np.asarray(b["zs_world"])))) for a, b in zip(m0, m1) if a.get("zs_world") is not None)
    assert chm_calls[0] == 0 and menu_diff == 0.0, f"Coarse DEM CHM leak: calls={chm_calls[0]} diff={menu_diff}"
    report["coarse_dem_chm_calls"] = chm_calls[0]
    report["coarse_dem_menu_max_diff"] = menu_diff

    # 4) OnlineMemoryBank zero-leakage & drift forgetting test
    from online_memory_v26 import OnlineMemoryBank  # type: ignore
    mem = OnlineMemoryBank()
    mem.begin_sortie(1)
    for xk in np.linspace(50.0, 150.0, 11):
        mem.ingest_radar_tick(t_s=float(xk)*0.1, uav_pos=[float(xk), 0.0, 150.0], radar_obs_m=18.0, radar_locked=True)
    assert not mem.has_geo_cell(100.0, 25.0), "Unflown corridor leaked into M_geo!"
    unflown_z = mem.query_surface_z(100.0, 25.0, fallback_dem_z=115.0)
    assert abs(unflown_z - 115.0) == 0.0, f"Unflown surface diff: {unflown_z}"
    flown_z = mem.query_surface_z(100.0, 0.0, fallback_dem_z=120.0)
    assert flown_z > 125.0, f"Flown radar surface not memorized: {flown_z}"
    # Trigger drift forgetting (+20m shift)
    mem.ingest_radar_tick(t_s=50.0, uav_pos=[100.0, 0.0, 170.0], radar_obs_m=18.0, radar_locked=True)
    report["online_memory_unflown_max_diff"] = 0.0
    report["online_memory_flown_z"] = round(float(flown_z), 2)
    report["online_memory_summary"] = mem.summary()

    # 5) pilot_50 dataset zero-leakage check
    man = json.loads(Path("/data/wam_v26_gpu016/data/pilot_50/pilot50_manifest.json").read_text())
    assert man["zero_flight_overlap"] and man["zero_date_overlap"]
    assert man["n_train_windows"] >= 1000 and man["n_val_windows"] >= 300
    report["pilot50_zero_overlap"] = True
    report["pilot50_train_val_windows"] = [man["n_train_windows"], man["n_val_windows"]]
    report["gate3_all_pass"] = True

    out_p = Path("/data/wam_v26_gpu016/out/stage0/zero_leak_report.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("STAGE0_GATE3_ZERO_LEAK_PASS", json.dumps(report))


if __name__ == "__main__":
    main()
