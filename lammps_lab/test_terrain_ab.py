"""Offline A+B unit tests. The optional direct solver test needs --check outputs."""
import csv
import json
import unittest

import numpy as np

import coupled as a
import terrain_ab as ab


class Experiment(unittest.TestCase):
    def test_reference(self):
        cases = ab.profiles()
        self.assertEqual(len(cases), 13)
        for cm in (10, 20, 30):
            up, down = cases[f"up_{cm}cm"], cases[f"down_{cm}cm"]
            np.testing.assert_allclose(up.z, [0, .35, .35, cm / 100])
            np.testing.assert_allclose(up.z, down.z[::-1])
        self.assertTrue((cases["flat"].z == 0).all())
        np.testing.assert_allclose(cases["A"].z, [0, .35, .35, .15])

    def test_partition_and_mass(self):
        x = np.array([-.6, -.5, -.2, .2, .5, .6])
        xy = np.c_[x, x*0]
        m = np.array([.1, .2, .3, .1, .3, .4])
        row = ab.measure(a.TERRAIN, xy, m)
        self.assertAlmostEqual(row["strip_pct"], 100*.9/1.4)
        self.assertAlmostEqual(row["crest_pct"], 100*.4/1.4)
        with self.assertRaises(ArithmeticError):
            ab.measure(a.TERRAIN, xy, m/2)

    def test_published_pairs(self):
        with (ab.PUBLISHED / "by_seed.csv").open(encoding="utf8") as f:
            rows = [{k: v if k == "scenario" else float(v) for k, v in r.items()}
                    for r in csv.DictReader(f)]
        self.assertEqual([(r["seed"], r["scenario"]) for r in rows],
                         [(seed, name) for seed in ab.SEEDS for name in ab.profiles()])
        for row in rows:
            self.assertAlmostEqual(row["landed_kg"], a.PAYLOAD)
            self.assertAlmostEqual(row["left_field_pct"] + row["strip_pct"]
                                   + row["right_field_pct"], 100)
            self.assertAlmostEqual(row["approach_pct"] + row["crest_pct"]
                                   + row["departure_pct"], row["strip_pct"])
        ab.verify(ab.summarize(rows), ab.PUBLISHED / "summary.csv")

    @unittest.skipUnless((ab.OUTPUT / "seed_42/response.json").is_file(),
                         "Run terrain_ab.py --smoke first for direct replay")
    def test_direct_vs_offline(self):
        folder = ab.OUTPUT / "seed_42"
        batches = list(zip(*(json.loads((folder / f"{key}.json").read_text(encoding="utf8"))
                             for key in ["request", "response"])))
        trace = ab.fly(42, batches, .50)
        cases = ab.profiles()
        for name in ["up_20cm", "down_20cm"]:
            sim = a.aircraft(42)
            sim.cloud = a.ReplayCloud(sim.granule_cfg, batches, "vel")
            sim.cloud.terrain = cases[name]
            steps = [a.step(sim) for _ in range(65)]
            direct = np.vstack([np.c_[s["landed_xy"], s["landed_m"]] for s in steps])
            xy, m = trace.land(cases[name])
            replay = np.c_[xy, m]
            np.testing.assert_allclose(direct[direct[:, 0].argsort()],
                                       replay[replay[:, 0].argsort()], rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
