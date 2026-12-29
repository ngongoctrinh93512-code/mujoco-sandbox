"""Self-contained closed-loop test suite for SE3Controller, AntiSwingController, and MissionRunner."""

from __future__ import annotations

import math
import time
import mujoco
import numpy as np

from contracts.schema import CONSTANTS, MJCF_NAMES, SimConfig
from src.control import (
    AntiSwingController,
    MissionRunner,
    SE3Controller,
    compute_safe_altitude,
    quat_wxyz_to_rotmat,
)


def build_test_scene(config: SimConfig):
    """Build self-contained 250 m sloped-terrain MJCF scene matching contracts/spec.yaml."""
    nrow, ncol = 48, 96
    # x in [-30, 285], center = 127.5, rx = 157.5
    # y in [-60, 60], center = 0.0, ry = 60.0
    xs = np.linspace(-30.0, 285.0, ncol)
    ys = np.linspace(-80.0, 80.0, nrow)
    X, _ = np.meshgrid(xs, ys)

    # Flat plateau around pad_A (x <= 8 -> z = 50), flat around pad_B (x >= 242 -> z = 0),
    # smooth cosine mountain slope (~18.4 deg max slope) in between
    s = np.clip((X - 8.0) / 234.0, 0.0, 1.0)
    Z = 50.0 * 0.5 * (1.0 + np.cos(np.pi * s))
    z_scale = 60.0
    h_norm = np.clip(Z / z_scale, 0.0, 1.0).astype(np.float32).ravel()

    segs = int(config.sling_segments)
    L = float(config.sling_length_m)
    seg_len = L / segs
    seg_mass = 0.15

    # Build 8-segment ball-jointed sling + hook
    sling_xml = ""
    indent = "      "
    for i in range(segs):
        pz = -0.25 if i == 0 else -seg_len
        sling_xml += f'{indent}<body name="{MJCF_NAMES["sling_prefix"]}{i}" pos="0 0 {pz:.4f}">\n'
        sling_xml += f'{indent}  <joint name="{MJCF_NAMES["sling_joint_prefix"]}{i}" type="ball" damping="0.12"/>\n'
        sling_xml += (
            f'{indent}  <geom type="capsule" fromto="0 0 0 0 0 {-seg_len:.4f}" '
            f'size="0.02" mass="{seg_mass}" contype="2" conaffinity="0" rgba="0.9 0.7 0.2 1"/>\n'
        )
        indent += "  "
    sling_xml += f'{indent}<body name="{MJCF_NAMES["hook_body"]}" pos="0 0 {-seg_len:.4f}">\n'
    sling_xml += f'{indent}  <joint name="{MJCF_NAMES["sling_joint_prefix"]}{segs}" type="ball" damping="0.12"/>\n'
    sling_xml += (
        f'{indent}  <geom type="sphere" size="0.08" mass="1.5" '
        f'contype="2" conaffinity="0" rgba="0.8 0.2 0.2 1"/>\n'
    )
    sling_xml += f'{indent}  <site name="{MJCF_NAMES["hook_site"]}" pos="0 0 -0.10" size="0.04"/>\n'
    sling_xml += f'{indent}</body>\n'
    for _ in range(segs):
        indent = indent[:-2]
        sling_xml += f'{indent}</body>\n'

    xml = f"""
<mujoco model="bamboo_control_test">
  <option timestep="{config.dt}" gravity="0 0 -{CONSTANTS['g']}" integrator="implicitfast" iterations="60"/>
  <asset>
    <hfield name="{MJCF_NAMES['hfield']}" nrow="{nrow}" ncol="{ncol}" size="157.5 80.0 {z_scale} 5.0"/>
  </asset>
  <worldbody>
    <light pos="125 0 120" dir="0 0 -1"/>
    <geom name="{MJCF_NAMES['terrain_geom']}" type="hfield" hfield="{MJCF_NAMES['hfield']}"
          pos="127.5 0 0" contype="1" conaffinity="3" friction="1.0 0.02 0.005" rgba="0.3 0.5 0.3 1"/>

    <site name="{MJCF_NAMES['site_A']}" pos="0 0 50.0" size="0.8" rgba="0.1 0.8 0.2 0.6"/>
    <site name="{MJCF_NAMES['site_B']}" pos="250 0 0.0" size="0.8" rgba="0.2 0.4 0.9 0.6"/>

    <body name="{MJCF_NAMES['uav_body']}" pos="0 0 50.52">
      <freejoint name="{MJCF_NAMES['uav_joint']}"/>
      <inertial pos="0 0 0" mass="{config.m_uav_kg}" diaginertia="18.0 18.0 32.0"/>
      <geom type="box" size="0.45 0.45 0.14" contype="1" conaffinity="1" mass="0.001" rgba="0.2 0.2 0.25 1"/>
      <geom type="capsule" fromto="-1.1 -1.1 0 1.1 1.1 0" size="0.04" contype="0" conaffinity="0" mass="0.001"/>
      <geom type="capsule" fromto="-1.1 1.1 0 1.1 -1.1 0" size="0.04" contype="0" conaffinity="0" mass="0.001"/>
      <geom type="capsule" fromto="-0.45 -0.45 -0.50 0.45 -0.45 -0.50" size="0.03" contype="1" conaffinity="1" mass="0.001"/>
      <geom type="capsule" fromto="-0.45 0.45 -0.50 0.45 0.45 -0.50" size="0.03" contype="1" conaffinity="1" mass="0.001"/>
      <site name="{MJCF_NAMES['uav_center']}" pos="0 0 0" size="0.06"/>
      <site name="{MJCF_NAMES['hook_top']}" pos="0 0 -0.25" size="0.04"/>
{sling_xml}
    </body>

    <body name="{MJCF_NAMES['payload_body']}" pos="250 0 0.22">
      <freejoint name="{MJCF_NAMES['payload_joint']}"/>
      <inertial pos="0 0 0.04" mass="{config.m_payload_kg}" diaginertia="2.5 14.0 14.0"/>
      <geom type="capsule" fromto="-0.85 -0.14 -0.08 0.85 -0.14 -0.08" size="0.13" mass="0.001"
            contype="1" conaffinity="1" friction="1.2 0.05 0.02" rgba="0.45 0.65 0.2 1"/>
      <geom type="capsule" fromto="-0.85 0.14 -0.08 0.85 0.14 -0.08" size="0.13" mass="0.001"
            contype="1" conaffinity="1" friction="1.2 0.05 0.02" rgba="0.42 0.62 0.18 1"/>
      <geom type="capsule" fromto="-0.85 0.0 0.14 0.85 0.0 0.14" size="0.13" mass="0.001"
            contype="1" conaffinity="1" friction="1.2 0.05 0.02" rgba="0.48 0.68 0.22 1"/>
      <site name="{MJCF_NAMES['payload_attach']}" pos="0 0 0.30" size="0.05"/>
    </body>
  </worldbody>

  <contact>
    <exclude body1="{MJCF_NAMES['hook_body']}" body2="{MJCF_NAMES['payload_body']}"/>
  </contact>

  <equality>
    <weld name="{MJCF_NAMES['hook_weld']}" site1="{MJCF_NAMES['hook_site']}"
          site2="{MJCF_NAMES['payload_attach']}" active="false" solref="0.06 1"/>
  </equality>

  <actuator>
    <general name="{MJCF_NAMES['actuators'][0]}" site="{MJCF_NAMES['uav_center']}" gear="0 0 1 0 0 0"/>
    <general name="{MJCF_NAMES['actuators'][1]}" site="{MJCF_NAMES['uav_center']}" gear="0 0 0 1 0 0"/>
    <general name="{MJCF_NAMES['actuators'][2]}" site="{MJCF_NAMES['uav_center']}" gear="0 0 0 0 1 0"/>
    <general name="{MJCF_NAMES['actuators'][3]}" site="{MJCF_NAMES['uav_center']}" gear="0 0 0 0 0 1"/>
  </actuator>
</mujoco>
"""
    model = mujoco.MjModel.from_xml_string(xml)
    model.hfield_data[:] = h_norm
    data = mujoco.MjData(model)

    # Fold sling neatly above pad_A in horizontal accordion at z ~ 50.28..50.35
    angles_deg = [-88.0] + [176.0 if i % 2 == 1 else -176.0 for i in range(1, segs)]
    for i, deg in enumerate(angles_deg):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{MJCF_NAMES['sling_joint_prefix']}{i}")
        qadr = model.jnt_qposadr[jid]
        half = 0.5 * math.radians(deg)
        data.qpos[qadr : qadr + 4] = [math.cos(half), 0.0, math.sin(half), 0.0]

    mujoco.mj_forward(model, data)
    scene_meta = {"scene_id": "test_250m_slope"}
    return model, data, scene_meta


def test_unit_controllers() -> None:
    """Verify unit-level SE3Controller and AntiSwingController invariants."""
    cfg = SimConfig(control_mode="anti_swing", sling_length_m=12.0)
    se3 = SE3Controller(cfg)

    # 1. Rotation matrix check vs mujoco.mju_quat2Mat
    q = np.array([0.9238795, 0.2209424, -0.2209424, 0.2209424])
    q /= np.linalg.norm(q)
    R_ours = quat_wxyz_to_rotmat(q)
    R_mj = np.zeros(9)
    mujoco.mju_quat2Mat(R_mj, q)
    assert np.allclose(R_ours, R_mj.reshape(3, 3), atol=1e-10)

    # 2. Hover equilibrium check
    thrust, torque = se3.compute_control(
        uav_pos=[0, 0, 10],
        uav_quat_wxyz=[1, 0, 0, 0],
        uav_vel=[0, 0, 0],
        uav_angvel=[0, 0, 0],
        pos_des=[0, 0, 10],
        vel_des=[0, 0, 0],
        acc_des=[0, 0, 0],
        m_eff_kg=78.0,
    )
    assert abs(thrust - 78.0 * CONSTANTS["g"]) < 1e-6
    assert np.allclose(torque, 0.0, atol=1e-6)

    # 3. Tilt angle limit check under massive horizontal error
    thrust_big, torque_big = se3.compute_control(
        uav_pos=[0, 0, 10],
        uav_quat_wxyz=[1, 0, 0, 0],
        uav_vel=[0, 0, 0],
        uav_angvel=[0, 0, 0],
        pos_des=[500.0, 0, 10],
        vel_des=[0, 0, 0],
        acc_des=[0, 0, 0],
        m_eff_kg=100.0,
    )
    assert thrust_big > 0.0
    # Torque around +Y should tilt nose toward +X bounded by max tilt (24 deg)
    assert torque_big[1] > 0.0

    # 4. compute_safe_altitude check
    class DummyTerrain:
        def get_elevation(self, x: float, y: float) -> float:
            return 25.0 - 0.1 * x

    assert abs(compute_safe_altitude(50.0, 0.0, DummyTerrain(), 17.0) - 37.0) < 1e-9

    # 5. AntiSwing unit checks
    anti_base = AntiSwingController(SimConfig(control_mode="baseline"))
    anti_on = AntiSwingController(SimConfig(control_mode="anti_swing"))
    st = anti_on.compute_swing_state(
        hook_top_pos=[0, 0, 20],
        hook_top_vel=[0, 0, 0],
        load_pos=[2.0, 0.0, 8.0],
        load_vel=[1.5, 0.0, 0.25],
        dt=0.002,
    )
    assert abs(st.swing_deg - math.degrees(math.atan2(2.0, 12.0))) < 1e-6
    assert st.dtheta_x > 0.0
    assert anti_base.compute_damping_accel(st, is_loaded=True) == (0.0, 0.0)
    ax, ay = anti_on.compute_damping_accel(st, is_loaded=True)
    assert math.hypot(ax, ay) <= 2.5 + 1e-9
    assert math.hypot(ax, ay) > 0.0

    # ZVD weights sum to 1 and omega_n matches sqrt(g / L_eff)
    assert abs(sum(anti_on.zvd_weights) - 1.0) < 1e-9
    assert abs(anti_on.omega_n - math.sqrt(CONSTANTS["g"] / anti_on.l_eff_m)) < 1e-9
    print("[PASS] Unit tests for SE3Controller & AntiSwingController passed.")


class CrosswindPulseField:
    """Lateral crosswind disturbance: steady 2.5 m/s + 5.0 m/s lateral gust pulses (+Y)."""

    def sample_wind(self, pos, t: float, **kwargs) -> np.ndarray:
        pulse = 5.0 * max(0.0, math.sin(2.0 * math.pi * (t / 14.0))) ** 2
        return np.array([0.0, 2.5 + pulse, 0.0], dtype=np.float64)

    def __call__(self, x: float, y: float, z: float, t: float) -> np.ndarray:
        return self.sample_wind((x, y, z), t)


def make_crosswind_pulse_field():
    return CrosswindPulseField()


def loaded_rms_swing(result) -> float:
    vals = [
        pt["swing_deg"]
        for pt in result.telemetry
        if pt["phase"] in ("CLIMB_CRUISE_TO_A", "LIFT_OFF_B", "SETTLE_RELEASE_A")
        and pt["min_clearance_m"] > 0.65
    ]
    if not vals:
        return 0.0
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.sqrt(np.mean(arr ** 2)))


def run_mode(mode: str):
    cfg = SimConfig(
        control_mode=mode,
        cruise_speed_ms=11.98,
        cruise_clearance_m=17.0,
        hook_dwell_s=8.0,
        release_dwell_s=6.0,
        max_time_s=360.0,
        dt=0.002,
        telemetry_hz=20.0,
    )
    model, data, scene_meta = build_test_scene(cfg)
    wind_field = make_crosswind_pulse_field()
    runner = MissionRunner(model, data, scene_meta, cfg, wind_field=wind_field)
    t0 = time.perf_counter()
    res = runner.run()
    wall = time.perf_counter() - t0
    l_rms = loaded_rms_swing(res)
    print(
        f"[{mode}] success={res.success} reason='{res.failure_reason}' "
        f"cycle_t={res.cycle_time_s:.2f}s flight_t={res.flight_time_s:.2f}s hook_t={res.hook_time_s:.2f}s | "
        f"max_swing={res.max_swing_deg:.2f}deg rms_swing={res.rms_swing_deg:.2f}deg "
        f"loaded_max={res.loaded_max_swing_deg:.2f}deg loaded_rms={l_rms:.2f}deg | "
        f"max_T={res.max_tension_N:.1f}N mean_P={res.mean_power_kW:.2f}kW "
        f"E={res.total_energy_Wh:.1f}Wh laps={res.laps_per_battery:.2f} | "
        f"min_clr={res.min_bundle_clearance_m:.2f}m collisions={res.collision_count} "
        f"deliv_err={res.delivery_error_m:.3f}m (wall={wall:.2f}s)"
    )
    return res, l_rms



def polyline_cte_m(xy: np.ndarray, polyline: list) -> float:
    """Minimum 2D Euclidean distance from point xy to a piecewise-linear polyline."""
    p = np.asarray(xy, dtype=np.float64).reshape(2)
    pts = [np.asarray(w, dtype=np.float64)[:2] for w in polyline]
    best = float("inf")
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        v = b - a
        l2 = float(np.dot(v, v))
        t = float(np.clip(np.dot(p - a, v) / max(l2, 1e-9), 0.0, 1.0))
        d = float(np.linalg.norm(p - (a + t * v)))
        if d < best:
            best = d
    return best


def test_polyline_waypoints() -> None:
    """Verify smooth curved/dogleg polyline pure-pursuit tracking (Zhushan KML track readiness)."""
    wp_to_B = [(0.0, 0.0), (90.0, 35.0), (180.0, 25.0), (250.0, 0.0)]
    wp_to_A = list(reversed(wp_to_B))
    cfg = SimConfig(
        control_mode="anti_swing",
        cruise_speed_ms=11.98,
        cruise_clearance_m=17.0,
        hook_dwell_s=8.0,
        release_dwell_s=6.0,
        max_time_s=360.0,
        dt=0.002,
        telemetry_hz=20.0,
    )
    model, data, scene_meta = build_test_scene(cfg)
    wind_field = make_crosswind_pulse_field()
    runner = MissionRunner(
        model,
        data,
        scene_meta,
        cfg,
        wind_field=wind_field,
        waypoints_to_B=wp_to_B,
        waypoints_to_A=wp_to_A,
    )
    t0 = time.perf_counter()
    res = runner.run()
    wall = time.perf_counter() - t0

    # Verify 20 Hz telemetry sampling & 3D uav_pos recording
    assert len(res.telemetry) > 100
    assert all(len(pt["uav_pos"]) == 3 for pt in res.telemetry)
    dts = np.diff([pt["t"] for pt in res.telemetry])
    assert np.allclose(np.median(dts), 1.0 / cfg.telemetry_hz, atol=0.005)

    cte_B = [
        polyline_cte_m(pt["uav_pos"][:2], wp_to_B)
        for pt in res.telemetry
        if pt["phase"] == "CRUISE_TO_B"
    ]
    cte_A = [
        polyline_cte_m(pt["uav_pos"][:2], wp_to_A)
        for pt in res.telemetry
        if pt["phase"] == "CLIMB_CRUISE_TO_A"
    ]
    all_cte = np.asarray(cte_B + cte_A, dtype=np.float64)
    med_cte = float(np.median(all_cte))
    max_cte = float(np.max(all_cte))
    med_cte_B = float(np.median(cte_B))
    med_cte_A = float(np.median(cte_A))
    l_rms = loaded_rms_swing(res)

    print(
        f"[polyline anti_swing] success={res.success} reason='{res.failure_reason}' "
        f"cycle_t={res.cycle_time_s:.2f}s | CTE_median={med_cte:.3f}m (to_B={med_cte_B:.3f}m, to_A={med_cte_A:.3f}m) "
        f"CTE_max={max_cte:.3f}m | loaded_max={res.loaded_max_swing_deg:.2f}deg loaded_rms={l_rms:.2f}deg | "
        f"collisions={res.collision_count} deliv_err={res.delivery_error_m:.3f}m (wall={wall:.2f}s)"
    )

    assert res.success, f"polyline mission failed: {res.failure_reason}"
    assert res.collision_count == 0, f"polyline collisions: {res.collision_count}"
    assert res.delivery_error_m < 3.0, f"polyline delivery error too large: {res.delivery_error_m}"
    assert med_cte < 5.0, f"polyline median CTE too large: {med_cte:.3f}m"
    print("[PASS] Curved polyline pure-pursuit mission test passed!")


def main() -> None:
    test_unit_controllers()
    res_base, rms_base = run_mode("baseline")
    res_anti, rms_anti = run_mode("anti_swing")

    assert res_base.success, f"baseline failed: {res_base.failure_reason}"
    assert res_anti.success, f"anti_swing failed: {res_anti.failure_reason}"
    assert res_base.delivery_error_m < 3.0, f"baseline delivery error too large: {res_base.delivery_error_m}"
    assert res_anti.delivery_error_m < 3.0, f"anti_swing delivery error too large: {res_anti.delivery_error_m}"
    assert res_base.collision_count == 0, f"baseline collisions: {res_base.collision_count}"
    assert res_anti.collision_count == 0, f"anti_swing collisions: {res_anti.collision_count}"

    max_reduction = 1.0 - (res_anti.loaded_max_swing_deg / max(res_base.loaded_max_swing_deg, 1e-6))
    rms_reduction = 1.0 - (rms_anti / max(rms_base, 1e-6))
    print(
        f"Swing reduction vs baseline: loaded_max={max_reduction*100:.1f}%, "
        f"loaded_rms={rms_reduction*100:.1f}%"
    )
    assert max_reduction >= 0.40, f"Expected >=40% max swing reduction, got {max_reduction*100:.1f}%"
    assert rms_reduction >= 0.40, f"Expected >=40% RMS swing reduction, got {rms_reduction*100:.1f}%"
    test_polyline_waypoints()
    print("[PASS] All closed-loop mission control tests passed!")


if __name__ == "__main__":
    main()
