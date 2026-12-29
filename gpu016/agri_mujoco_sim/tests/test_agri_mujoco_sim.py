"""Comprehensive unit & physics verification test suite for agri_mujoco_sim."""
from __future__ import annotations

import numpy as np
import mujoco
from gymnasium.utils.env_checker import check_env

from core import (
    build_agri_uav_mjcf,
    update_payload_mass_in_mj,
    build_regular_bund_scene,
    build_pucheng_p08882283_scene,
    CoupledWindDownwashField,
    WindConfig,
)
from fertilizer import (
    FertilizerSpreadMuJoCoEnv,
    UniformSpreadPolicy,
    BundAwarePredictivePolicy,
    evaluate_single_pass_anchor,
)
from spraying import (
    CropSprayMuJoCoEnv,
    UniformSprayPolicy,
    DriftMitigationAdaptivePolicy,
    DropletCloud3D,
    DropletConfig,
    CanopyProfile,
    centrifugal_vmd_um,
)


def test_dynamic_mass_update_preserves_state():
    xml = build_agri_uav_mjcf('T100S', mode='spread', init_payload_kg=60.0, spawn_xyz=(10.0, -5.0, 4.0))
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qpos[:3] = np.array([12.5, -3.2, 4.5])
    d.qvel[:3] = np.array([3.0, -1.5, 0.2])
    d.time = 1.234
    mujoco.mj_forward(m, d)
    pid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'payload_mass_body')
    update_payload_mass_in_mj(m, d, pid, 25.0)
    assert abs(float(m.body_mass[pid]) - 25.0) < 1e-6
    assert np.allclose(d.qpos[:3], [12.5, -3.2, 4.5])
    assert np.allclose(d.qvel[:3], [3.0, -1.5, 0.2])
    assert abs(d.time - 1.234) < 1e-9


def test_fertilizer_calibration_anchor_cv30_10m():
    res = evaluate_single_pass_anchor(H_m=3.0, omega_rpm=1100.0, v_forward=5.0, n_parcels=60000)
    assert 9.5 <= res['effective_width_cv30_m'] <= 10.5
    assert res['mass_conservation_err_kg'] < 1e-9


def test_gymnasium_check_env_both_modes():
    sc = build_pucheng_p08882283_scene()
    for backend in ('reduced', 'mujoco'):
        env_sp = FertilizerSpreadMuJoCoEnv(scene=sc, backend=backend, max_steps=50)
        check_env(env_sp, skip_render_check=True)
        env_cr = CropSprayMuJoCoEnv(scene=sc, backend=backend, max_steps=50)
        check_env(env_cr, skip_render_check=True)


def test_spraying_evaporation_and_vmd_monotonicity():
    # Higher RPM -> finer droplets
    assert centrifugal_vmd_um(16000, 3.0) < centrifugal_vmd_um(8000, 3.0)
    # Higher RH -> less evaporation
    w_calm = CoupledWindDownwashField(WindConfig(wind_speed_ms=1.0, gust_amp_ms=0.0))
    evap_by_rh = {}
    for rh in (35.0, 85.0):
        c = DropletCloud3D(DropletConfig(temp_c=34.0, rh_pct=rh, seed=7), CanopyProfile(height_m=0.8, lai=3.0))
        c.emit_from_nozzles(0.5, [(0.0, 0.0, 3.5)], (0.0, 4.0, 0.0), np.eye(3), dv50_um=140.0)
        c.step(8.0, wind_downwash=w_calm)
        evap_by_rh[rh] = c.evaporated_kg
    assert evap_by_rh[35.0] > evap_by_rh[85.0]


def test_downwash_scales_with_payload_thrust():
    wd = CoupledWindDownwashField(WindConfig(wind_speed_ms=0.0, gust_amp_ms=0.0))
    pts = np.array([[0.0, 0.0, 2.0]])
    v_heavy = wd.query_field_vectorized(pts, [0.0, 0.0, 4.0], [0.0, 0.0, 0.0], np.eye(3), thrust_N=140.0 * 9.81)
    v_light = wd.query_field_vectorized(pts, [0.0, 0.0, 4.0], [0.0, 0.0, 0.0], np.eye(3), thrust_N=55.0 * 9.81)
    assert abs(v_heavy[0, 2]) > abs(v_light[0, 2]) * 1.3


def test_mass_conservation_short_rollout():
    sc = build_pucheng_p08882283_scene()
    env_sp = FertilizerSpreadMuJoCoEnv(scene=sc, backend='mujoco', init_payload_kg=25.0, max_steps=120)
    s1 = env_sp.run_episode(BundAwarePredictivePolicy())
    assert s1['mass_conservation_err_kg'] < 1e-5
    assert s1['total_landed_kg'] > 0.5

    env_cr = CropSprayMuJoCoEnv(scene=sc, backend='mujoco', init_tank_kg=25.0, max_steps=120)
    s2 = env_cr.run_episode(DriftMitigationAdaptivePolicy())
    assert s2['mass_conservation_err_kg'] < 1e-5
    assert s2['canopy_and_drift']['total_emitted_kg'] > 0.5
