"""Static V3.3 checks only. No flights, integration steps or DEM generation."""
import csv
import json
import unittest

import mujoco
import numpy as np

from model_ab.core.uav_mjcf_builder import build_agri_uav_mjcf
from model_ab.physics_v3 import make_ballistic_cfg_v3
from terrain_ab import measure, profiles
from t100s_rotor import T100SRotor
from t100s_rotor.geometry import BASE, CFG
from t100s_rotor.library import GRID, MANIFEST, filename, load, nearest
from t100s_rotor.replay import project


class AssetTests(unittest.TestCase):
    def test_rotation_evidence(self):
        with (BASE / "rotation_tracks.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.reader(f))[1:]
        self.assertEqual(len(rows), 27)
        for clip in ("1", "2", "3"):
            phase = [float(r[-1]) for r in rows if r[0] == clip]
            self.assertGreater(len(phase), 1)
            self.assertTrue(np.all(np.diff(phase) > 0))
        self.assertEqual(T100SRotor().direction, "ccw")
        with self.assertRaises(ValueError):
            T100SRotor("unknown")

    def test_mjcf_and_defaults(self):
        xml = build_agri_uav_mjcf(airframe="T100S", mode="spread")
        original = mujoco.MjModel.from_xml_string(xml)
        self.assertIsNotNone(original.geom("disc_plate"))
        for name, sign in [("ccw", 1), ("cw", -1)]:
            rotor = T100SRotor(name)
            cloud = rotor.make_cloud(make_ballistic_cfg_v3(), 0.1)
            self.assertEqual(cloud.sign, sign)
            model = mujoco.MjModel.from_xml_string(rotor.assemble(xml))
            self.assertEqual(model.nmesh, 37)
            np.testing.assert_equal(model.joint("disc_spin_joint").axis, [0, 0, sign])
            np.testing.assert_equal(model.body_mass, original.body_mass)
            np.testing.assert_equal(model.body_inertia, original.body_inertia)
            np.testing.assert_equal(model.site("emitter_center").pos, original.site("emitter_center").pos)
            for part, parent in [("disc", "spreader_disc"), ("vane1_0_1", "spreader_disc"),
                                 ("hood", "uav_chassis"), ("helix", "uav_chassis")]:
                geom = model.geom("ds125l_" + part)
                self.assertEqual(geom.bodyid[0], model.body(parent).id)
                self.assertEqual(geom.contype[0], 0)

    def test_viewer_and_mesh(self):
        assembly = json.loads((BASE / "assembly.json").read_text(encoding="utf8"))
        viewer = (BASE / "viewer_data.js").read_text(encoding="utf8").splitlines()
        self.assertEqual(json.loads(viewer[0].removeprefix("const parts=").rstrip(";")), assembly)
        frames, = json.loads(viewer[1].removeprefix("const data=").rstrip(";"))
        self.assertGreater(len(frames), 90)
        self.assertLessEqual(max(len(xyz) for ms,xyz in frames),192*3)
        plate = next(np.reshape(p[5], (-1, 3)) for p in assembly if p[1] == "disc")
        radius = np.linalg.norm(plate[:, :2], axis=1).max() / 1000
        self.assertAlmostEqual(radius, CFG["reference_radius_m"], places=6)
        self.assertEqual(sum(p[1].startswith("vane") for p in assembly), 8)
        self.assertEqual((BASE / "T100S_DS125L.glb").read_bytes()[:4], b"glTF")

    def test_archive(self):
        keys = [(rpm, flow) for rpm, flow in GRID if filename(rpm,flow) in MANIFEST["files"]]
        self.assertEqual(MANIFEST["solver"], "LAMMPS")
        self.assertEqual(MANIFEST["top_m"], .085)
        self.assertEqual(len(keys), 11)
        self.assertEqual(sum(len(load(*k)[0]) for k in keys), 12654)
        self.assertEqual(sum(load(*k)[1]*1152 for k in keys),7)
        self.assertEqual(sum(load(*k)[2]*1152 for k in keys),11)
        self.assertEqual(nearest(998,1.13), ((1000,1.15),False))
        with self.assertRaisesRegex(ValueError, "No LAMMPS data"):
            load(-1000,.55)
        with self.assertRaisesRegex(ValueError, "No LAMMPS data"):
            load(700,1.)
        self.assertEqual(nearest(1100, .2), ((1000, .2), True))
        self.assertEqual(nearest(999, .56), ((1000, .55), False))
        with self.assertRaises(ValueError):
            nearest(0, 1.)

    def test_top_exclusion(self):
        cloud = T100SRotor().make_cloud(make_ballistic_cfg_v3(),.1)
        cloud.emit_from_uav(.055,np.zeros(3),np.zeros(3),np.eye(3),1000.)
        self.assertAlmostEqual(cloud.top_removed_kg,.055/1152)
        self.assertEqual(cloud.retained_kg,0.)
        self.assertAlmostEqual(cloud.airborne_mass_kg+cloud.top_removed_kg,.055)
        self.assertEqual(cloud.batches[0]["engine"],"LAMMPS")
        cloud.reset()
        self.assertEqual(cloud.top_removed_kg,0.)
        cloud.emit_from_uav(.02,np.zeros(3),np.zeros(3),np.eye(3),400.)
        self.assertEqual(cloud.top_removed_kg,0.)
        self.assertAlmostEqual(cloud.retained_kg,.02*5/1152)
        self.assertAlmostEqual(cloud.airborne_mass_kg+cloud.retained_kg,.02)

    def test_vector_convention(self):
        # Two signed tangents at +X, then a 90 degree body yaw.
        rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        p, v = project(np.ones(2), np.zeros(2), np.array([[1, 2, 3, .01], [1, -2, 3, .01]]),
                       .11, [0, 0, 4], [6, 0, 0], rot)
        np.testing.assert_allclose(p, [[0, .11, 4.01]] * 2)
        np.testing.assert_allclose(v, [[4, 1, 3], [8, 1, 3]])

    def test_percentage_denominator(self):
        # Fixed accounting fixture. No ballistic computation.
        flat = profiles()["flat"]
        xy = np.array([[0., 0.], [1., 0.]])
        landed = np.array([.7, .56])
        result = measure(flat, xy, landed, unresolved_kg=.14)
        self.assertAlmostEqual(result["strip_pct"], 50)
        self.assertAlmostEqual(result["right_field_pct"], 40)
        with self.assertRaises(ArithmeticError):
            measure(flat, xy, landed)
        self.assertAlmostEqual(measure(flat, xy, np.array([.7, .7]))["strip_pct"], 50)


if __name__ == "__main__":
    unittest.main()
