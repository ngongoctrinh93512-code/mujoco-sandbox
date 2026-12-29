"""Unit and physics verification tests for UAV, flexible sling, wind, and propulsion."""
from __future__ import annotations

import math
import re
import tempfile
from pathlib import Path
import unittest

import mujoco
import numpy as np
from PIL import Image
import trimesh

from contracts.schema import CONSTANTS, MJCF_NAMES, SimConfig
from src.physics.aerodynamics_wind import WindField, apply_aerodynamics
from src.physics.mesh_converter import (
    UAV_ASSETS_DIR,
    convert_t100_airframe,
    generate_bamboo_bundle_obj,
)
from src.physics.propulsion_battery import PropulsionBatteryModel
from src.physics.uav_builder import build_world_mjcf


def _hover_pd_step(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    uav_id: int,
    target_pos: np.ndarray,
    mass_eff: float,
    pb: PropulsionBatteryModel,
    dt: float,
    is_loaded: bool,
    wind_field: WindField | None = None,
    t: float = 0.0,
) -> dict:
    """Self-contained SE(3) PD hover helper for standalone physics tests."""
    if wind_field is not None:
        apply_aerodynamics(model, data, wind_field, terrain_query=None, t=t)

    pos = data.xpos[uav_id].copy()
    vel = data.qvel[0:3].copy()
    omega_body = data.qvel[3:6].copy()
    R = data.xmat[uav_id].reshape(3, 3).copy()

    pos_err = target_pos - pos
    acc_des = np.array(
        [
            3.0 * pos_err[0] - 4.0 * vel[0],
            3.0 * pos_err[1] - 4.0 * vel[1],
            10.0 * pos_err[2] - 7.0 * vel[2] + CONSTANTS["g"],
        ],
        dtype=float,
    )
    acc_des[2] = max(acc_des[2], 2.0)
    horiz = math.hypot(acc_des[0], acc_des[1])
    max_h = acc_des[2] * math.tan(math.radians(28.0))
    if horiz > max_h:
        acc_des[0] *= max_h / horiz
        acc_des[1] *= max_h / horiz

    fz_cmd = mass_eff * float(np.dot(acc_des, R[:, 2]))
    z_d = acc_des / np.linalg.norm(acc_des)
    x_c = np.array([1.0, 0.0, 0.0])
    y_d = np.cross(z_d, x_c)
    y_d /= np.linalg.norm(y_d)
    x_d = np.cross(y_d, z_d)
    R_d = np.column_stack([x_d, y_d, z_d])
    eR = 0.5 * (R_d.T @ R - R.T @ R_d)
    e_rot = np.array([eR[2, 1], eR[0, 2], eR[1, 0]])
    tau_cmd = -650.0 * e_rot - 130.0 * omega_body

    out = pb.step_actuators_and_power(model, data, fz_cmd, tau_cmd, dt, is_loaded=is_loaded)
    mujoco.mj_step(model, data)
    return out


class TestPhysicsSuite(unittest.TestCase):
    def test_a_mesh_conversion_and_face_count(self) -> None:
        info_t100 = convert_t100_airframe(
            out_obj_path=UAV_ASSETS_DIR / "t100_airframe.obj",
            target_span_m=2.60,
            target_height_m=0.85,
            max_faces=19500,
        )
        info_bun = generate_bamboo_bundle_obj(
            out_obj_path=UAV_ASSETS_DIR / "bamboo_bundle.obj",
            length_m=4.5,
            bundle_radius_m=0.26,
        )
        mesh = trimesh.load(info_t100["out_obj_path"], force="mesh")
        faces = len(mesh.faces)
        ext = mesh.extents
        com = np.asarray(info_t100["center_of_mass"], dtype=float)
        print(
            f"[Test A] T100 OBJ: verts={len(mesh.vertices)}, faces={faces} (<25k), "
            f"extents={np.round(ext, 4).tolist()}, CoM={np.round(com, 6).tolist()}, "
            f"fallback={info_t100['used_fallback']}"
        )
        print(
            f"[Test A] Bundle OBJ: verts={info_bun['vertices']}, faces={info_bun['faces']}, "
            f"extents={np.round(info_bun['extents'], 4).tolist()}"
        )
        self.assertFalse(info_t100["used_fallback"])
        self.assertLess(faces, 25000)
        self.assertLessEqual(faces, 20000)
        self.assertAlmostEqual(max(ext[0], ext[1]), 2.60, delta=0.15)
        self.assertAlmostEqual(ext[2], 0.85, delta=0.05)
        self.assertLess(float(np.linalg.norm(com)), 1e-3)
        self.assertAlmostEqual(info_bun["extents"][0], 4.5, delta=0.05)

    def test_b_empty_and_loaded_static_hover_thrust(self) -> None:
        cfg = SimConfig()
        g = CONSTANTS["g"]
        with tempfile.TemporaryDirectory() as td:
            # 1. Empty hover (UAV + 8-seg sling + hook = 79.6 kg)
            xml_empty = build_world_mjcf(
                None, {}, cfg, str(Path(td) / "empty.xml"),
                start_attached=False, uav_spawn_pos=[0.0, 0.0, 22.0],
            )
            m_e = mujoco.MjModel.from_xml_path(xml_empty)
            d_e = mujoco.MjData(m_e)
            mujoco.mj_forward(m_e, d_e)
            uav_e = mujoco.mj_name2id(m_e, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["uav_body"])
            bun_e = mujoco.mj_name2id(m_e, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["payload_body"])
            # Sum all suspended mass (everything except world & unattached bundle)
            m_empty_eff = float(np.sum(m_e.body_mass[1:])) - float(m_e.body_mass[bun_e])
            pb_e = PropulsionBatteryModel(cfg, initial_thrust_N=m_empty_eff * g)
            target = np.array([0.0, 0.0, 22.0])
            thrusts_e = []
            for step in range(3000):  # 6.0 s
                out = _hover_pd_step(
                    m_e, d_e, uav_e, target, m_empty_eff, pb_e, cfg.dt, is_loaded=False
                )
                if step >= 2000:
                    thrusts_e.append(out["thrust_N"])
            mean_T_e = float(np.mean(thrusts_e))
            exp_T_e = m_empty_eff * g
            err_e_pct = 100.0 * abs(mean_T_e - exp_T_e) / exp_T_e

            # 2. Loaded hover (UAV + sling + hook + 70.4 kg bundle = 150.0 kg)
            xml_loaded = build_world_mjcf(
                None, {}, cfg, str(Path(td) / "loaded.xml"),
                start_attached=True, uav_spawn_pos=[0.0, 0.0, 22.0],
            )
            m_l = mujoco.MjModel.from_xml_path(xml_loaded)
            d_l = mujoco.MjData(m_l)
            mujoco.mj_forward(m_l, d_l)
            uav_l = mujoco.mj_name2id(m_l, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["uav_body"])
            m_loaded_eff = float(np.sum(m_l.body_mass[1:]))
            pb_l = PropulsionBatteryModel(cfg, initial_thrust_N=m_loaded_eff * g)
            thrusts_l = []
            for step in range(3000):  # 6.0 s
                out = _hover_pd_step(
                    m_l, d_l, uav_l, target, m_loaded_eff, pb_l, cfg.dt, is_loaded=True
                )
                if step >= 2000:
                    thrusts_l.append(out["thrust_N"])
            mean_T_l = float(np.mean(thrusts_l))
            exp_T_l = m_loaded_eff * g
            err_l_pct = 100.0 * abs(mean_T_l - exp_T_l) / exp_T_l

        print(
            f"[Test B] Empty hover: sim={mean_T_e:.2f} N vs m*g={exp_T_e:.2f} N "
            f"(mass={m_empty_eff:.2f} kg, err={err_e_pct:.4f}%)"
        )
        print(
            f"[Test B] Loaded hover: sim={mean_T_l:.2f} N vs m*g={exp_T_l:.2f} N "
            f"(mass={m_loaded_eff:.2f} kg, err={err_l_pct:.4f}%)"
        )
        self.assertLess(err_e_pct, 1.0)
        self.assertLess(err_l_pct, 1.0)

    def test_c_pendulum_period_12m_sling(self) -> None:
        cfg = SimConfig()
        with tempfile.TemporaryDirectory() as td:
            xml_path = build_world_mjcf(
                None, {}, cfg, str(Path(td) / "pendulum.xml"),
                start_attached=True, uav_spawn_pos=[0.0, 0.0, 22.0],
            )
            xml_str = Path(xml_path).read_text(encoding="utf-8")
            # Bolt UAV airframe rigidly to world so hook_top acts as exact inertial pivot
            xml_bolted = re.sub(r'<freejoint\s+name="uav_freejoint"\s*/>', "", xml_str)
            model = mujoco.MjModel.from_xml_string(xml_bolted)
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)

            hook_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["hook_body"])
            hook_top_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["hook_top"])

            times, hook_y = [], []
            for step in range(18000):  # 36.0 s at dt=0.002
                if 250 <= step < 750:
                    data.xfrc_applied[hook_id, 1] = 150.0
                else:
                    data.xfrc_applied[hook_id, 1] = 0.0
                mujoco.mj_step(model, data)
                if step >= 1500:
                    times.append(data.time)
                    hook_y.append(float(data.xpos[hook_id, 1] - data.site_xpos[hook_top_id, 1]))

        t_arr = np.asarray(times)
        y_arr = np.asarray(hook_y)
        crossings = t_arr[:-1][(y_arr[:-1] < 0.0) & (y_arr[1:] >= 0.0)]
        periods = np.diff(crossings)
        t_sim = float(np.mean(periods))
        t_theo = 2.0 * math.pi * math.sqrt(cfg.sling_length_m / CONSTANTS["g"])
        err_pct = 100.0 * abs(t_sim - t_theo) / t_theo
        print(
            f"[Test C] 12m Sling+Bundle Pendulum: periods={np.round(periods, 4).tolist()} s, "
            f"mean={t_sim:.4f} s vs theoretical={t_theo:.4f} s (err={err_pct:.3f}%)"
        )
        self.assertGreaterEqual(len(periods), 3)
        self.assertLess(err_pct, 3.0)

    def test_d_crosswind_loaded_stability_20s(self) -> None:
        cfg = SimConfig(wind_speed_ms=12.0, wind_dir_deg=90.0, gust_amp_ms=2.0, dt=0.002)
        with tempfile.TemporaryDirectory() as td:
            xml_path = build_world_mjcf(
                None, {}, cfg, str(Path(td) / "crosswind.xml"),
                start_attached=True, uav_spawn_pos=[0.0, 0.0, 22.0],
            )
            model = mujoco.MjModel.from_xml_path(xml_path)
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)

            uav_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["uav_body"])
            bun_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["payload_body"])
            hook_top_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["hook_top"])
            hook_tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["hook_site"])
            bun_att_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["payload_attach"])

            m_total = float(np.sum(model.body_mass[1:]))
            pb = PropulsionBatteryModel(cfg, initial_thrust_N=m_total * CONSTANTS["g"])
            wf = WindField(
                wind_speed_ms=cfg.wind_speed_ms,
                wind_dir_deg=cfg.wind_dir_deg,
                gust_amp_ms=cfg.gust_amp_ms,
                seed=cfg.seed,
            )
            target = np.array([0.0, 0.0, 22.0])
            max_pos_err = 0.0
            max_swing_deg = 0.0
            max_weld_gap = 0.0

            for step in range(10000):  # 20.0 s at dt=0.002 s
                t = step * cfg.dt
                _hover_pd_step(
                    model, data, uav_id, target, m_total, pb, cfg.dt,
                    is_loaded=True, wind_field=wf, t=t,
                )
                self.assertTrue(np.all(np.isfinite(data.qpos)), f"Non-finite qpos at t={t}")
                self.assertTrue(np.all(np.isfinite(data.qvel)), f"Non-finite qvel at t={t}")
                self.assertTrue(np.all(np.isfinite(data.qacc)), f"Non-finite qacc at t={t}")

                pos_err = float(np.linalg.norm(data.xpos[uav_id] - target))
                rel = data.xpos[bun_id] - data.site_xpos[hook_top_id]
                swing = math.degrees(math.atan2(math.hypot(rel[0], rel[1]), max(-float(rel[2]), 0.1)))
                weld_gap = float(
                    np.linalg.norm(data.site_xpos[hook_tip_id] - data.site_xpos[bun_att_id])
                )
                max_pos_err = max(max_pos_err, pos_err)
                max_swing_deg = max(max_swing_deg, swing)
                max_weld_gap = max(max_weld_gap, weld_gap)

        print(
            f"[Test D] 20s 12m/s crosswind + 2m/s gust (dt=0.002s): "
            f"max_uav_err={max_pos_err:.3f} m, max_swing={max_swing_deg:.2f} deg, "
            f"max_weld_gap={max_weld_gap:.4f} m, mean_P={pb.mean_power_kW:.2f} kW, "
            f"E={pb.energy_Wh:.2f} Wh, SOC={pb.soc:.4f}"
        )
        self.assertLess(max_pos_err, 2.0)
        self.assertGreater(max_swing_deg, 10.0)
        self.assertLess(max_swing_deg, 45.0)
        self.assertLess(max_weld_gap, 0.05)

    def test_e_power_and_battery_calibration(self) -> None:
        cfg = SimConfig()
        g = CONSTANTS["g"]
        pb = PropulsionBatteryModel(cfg)

        p_hover_148 = pb.compute_power_kW(148.4 * g, [0.0, 0.0, 0.0], is_loaded=True)
        p_hover_78 = pb.compute_power_kW(78.0 * g, [0.0, 0.0, 0.0], is_loaded=False)
        p_cruise_148 = pb.compute_power_kW(148.4 * g, [11.98, 0.0, 0.0], is_loaded=True)
        p_cruise_78 = pb.compute_power_kW(78.0 * g, [11.98, 0.0, 0.0], is_loaded=False)

        # Simulate a representative 250 m cycle (116.3 s per whitebox_v2) through step_actuators_and_power
        with tempfile.TemporaryDirectory() as td:
            xml_path = build_world_mjcf(None, {}, cfg, str(Path(td) / "pwr.xml"))
            model = mujoco.MjModel.from_xml_path(xml_path)
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)

            pb_cyc = PropulsionBatteryModel(cfg, initial_thrust_N=79.6 * g)
            dt = 0.05
            # Phase profile summing to 116.3 s:
            # (dur_s, thrust_N, vel_xyz, is_loaded)
            phases = [
                (8.0, 82.0 * g, [0.0, 0.0, 1.8], False),       # empty takeoff/climb
                (21.0, 80.5 * g, [11.98, 0.0, 0.0], False),    # empty 250m cruise
                (16.0, 79.6 * g, [0.0, 0.0, -0.4], False),     # descend & hook dwell
                (12.0, 154.0 * g, [0.0, 0.0, 1.5], True),      # loaded climb
                (21.0, 151.0 * g, [11.98, 0.0, 0.0], True),    # loaded 250m cruise
                (16.0, 148.4 * g, [0.0, 0.0, -0.3], True),     # descend & release dwell
                (10.0, 79.6 * g, [0.0, 0.0, -0.5], False),     # final descent
                (12.3, 0.0, [0.0, 0.0, 0.0], False),           # pad turnaround
            ]
            uav_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["uav_body"])
            for dur, T_cmd, v_vec, loaded in phases:
                n_steps = int(round(dur / dt))
                for _ in range(n_steps):
                    data.qvel[0:3] = v_vec
                    mujoco.mj_forward(model, data)
                    pb_cyc.step_actuators_and_power(
                        model, data, T_cmd, [0.0, 0.0, 0.0], dt, is_loaded=loaded
                    )
            laps_proj = pb_cyc.estimate_laps_per_battery(cycle_time_s=pb_cyc.elapsed_s)

        print(
            f"[Test E] Hover @148.4kg={p_hover_148:.3f} kW (DJI=19.2 kW), "
            f"Hover @78kg={p_hover_78:.3f} kW | Cruise @148.4kg={p_cruise_148:.3f} kW, "
            f"@78kg={p_cruise_78:.3f} kW"
        )
        print(
            f"[Test E] 250m Cycle ({pb_cyc.elapsed_s:.1f}s): mean_P={pb_cyc.mean_power_kW:.3f} kW "
            f"(whitebox_v2=11.0 kW), energy={pb_cyc.energy_Wh:.2f} Wh, "
            f"SOC={pb_cyc.soc:.4f}, laps/batt={laps_proj:.2f}"
        )
        self.assertGreaterEqual(p_hover_148, 18.5)
        self.assertLessEqual(p_hover_148, 19.5)
        self.assertGreaterEqual(p_hover_78, 7.0)
        self.assertLessEqual(p_hover_78, 9.0)
        self.assertGreaterEqual(pb_cyc.mean_power_kW, 10.5)
        self.assertLessEqual(pb_cyc.mean_power_kW, 12.0)
        self.assertAlmostEqual(laps_proj, 5.4, delta=0.6)

    def test_f_terrain_xml_parsing_cameras_and_slope_wind(self) -> None:
        cfg = SimConfig()
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # Create a mock heightfield PNG + terrain.xml with relative path
            h_img = np.zeros((64, 64), dtype=np.uint8)
            h_img[:, 32:] = 128  # step/ridge on +X side
            Image.fromarray(h_img).save(td_path / "dem.png")

            terrain_xml = td_path / "terrain.xml"
            terrain_xml.write_text(
                """<mujoco model="mock_terrain">
  <asset>
    <hfield name="terrain_hfield" file="dem.png" size="200 100 40 2"/>
  </asset>
  <worldbody>
    <light pos="0 0 200" dir="0 0 -1"/>
    <geom name="terrain_geom" type="hfield" hfield="terrain_hfield" contype="1" conaffinity="1"/>
    <site name="pad_A" pos="0 0 0" size="1.5"/>
    <site name="pad_B" pos="150 0 20" size="1.5"/>
  </worldbody>
</mujoco>
""",
                encoding="utf-8",
            )
            world_out = td_path / "sub" / "world.xml"
            built = build_world_mjcf(
                str(terrain_xml),
                {"pad_A": [0.0, 0.0, 0.0], "pad_B": [150.0, 0.0, 20.0]},
                cfg,
                str(world_out),
                start_attached=False,
            )
            model = mujoco.MjModel.from_xml_path(built)
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)

            for _ in range(250):  # 0.5 s ground settle with folded sling
                mujoco.mj_step(model, data)
            self.assertTrue(np.all(np.isfinite(data.qpos)))

            # Verify all 4 cameras render cleanly via OSMesa
            renderer = mujoco.Renderer(model, height=120, width=160)
            for cam in MJCF_NAMES["cameras"]:
                renderer.update_scene(data, camera=cam)
                rgb = renderer.render()
                self.assertEqual(rgb.shape, (120, 160, 3))
            renderer.close()

        # Verify WindField ridge speedup & slope-induced vertical turbulence for slope > 25 deg
        wf = WindField(wind_speed_ms=10.0, wind_dir_deg=90.0, gust_amp_ms=0.0, seed=42)
        ts = np.linspace(0.0, 20.0, 100)
        w_flat_seq = np.array([wf.sample_wind([10.0, 0.0, 20.0], float(t), terrain_slope_deg=0.0) for t in ts])
        w_steep_seq = np.array([wf.sample_wind([10.0, 0.0, 20.0], float(t), terrain_slope_deg=35.0) for t in ts])
        mean_h_flat = float(np.mean(np.linalg.norm(w_flat_seq[:, :2], axis=1)))
        mean_h_steep = float(np.mean(np.linalg.norm(w_steep_seq[:, :2], axis=1)))
        rms_z_flat = float(np.sqrt(np.mean(w_flat_seq[:, 2] ** 2)))
        rms_z_steep = float(np.sqrt(np.mean(w_steep_seq[:, 2] ** 2)))
        self.assertGreater(mean_h_steep, mean_h_flat)
        self.assertGreater(rms_z_steep, rms_z_flat)
        print(
            f"[Test F] Terrain XML + 4 cameras OK | Wind speedup flat={mean_h_flat:.2f} m/s "
            f"vs 35deg ridge={mean_h_steep:.2f} m/s (wz_rms flat={rms_z_flat:.2f} vs steep={rms_z_steep:.2f} m/s)"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
