import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from simulate import frames, plan, sample, single, export

HERE = Path(__file__).resolve().parent


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = json.loads((HERE / "params_v45.json").read_text())
        cls.cfg = json.loads((HERE / "example.json").read_text())

    def test_cases(self):
        for model, p in self.params.items():
            for kg in [0.001, 35, 164, 2000, 7838.731]:
                c = dict(self.cfg, model=model, target_kg=kg)
                s, b = plan(c, p, 417)
                self.assertEqual(round(sum(a["kg"] for a in b) * 1000), round(kg * 1000))
                self.assertTrue(all(0 < a["kg"] <= p["weights"]["cap_kg"] for a in b))
                self.assertAlmostEqual(s["pp"], sum(a["soc_start"] - a["soc_end"] for a in b))
                self.assertAlmostEqual(s["wall_s"], s["s"] + c.get("swap_s", 90) * (s["sorties"] - 1))
                self.assertTrue(all(a["soc_end"] >= a["soc_reserve"] - 1e-7 or a["over_budget"] for a in b))

            # Pinned start/reserve mode compatibility
            c_pin = dict(self.cfg, model=model, target_kg=164, start_pct=100.0, reserve_pct=10.0)
            s_pin, b_pin = plan(c_pin, p, 417)
            self.assertTrue(all(a["soc_start"] == 100.0 for a in b_pin if a["first"]))
            self.assertTrue(all(a["soc_reserve"] == 10.0 for a in b_pin))
            self.assertTrue(all(a["soc_end"] >= 10.0 - 1e-7 or a["over_budget"] for a in b_pin))
            self.assertAlmostEqual(s_pin["pp"], sum(a["soc_start"] - a["soc_end"] for a in b_pin))

    def test_no_leak(self):
        p = self.params["T100S"]
        for k in [
            "obs_s",
            "platform_laps",
            "net_payload_per_lap_kg",
            "obs_pp",
            "battery_end_pct",
            "margin_above_reserve_pp",
            "predicted_remaining_unclipped",
        ]:
            with self.assertRaises(ValueError):
                plan(dict(self.cfg, **{k: 1}), p, 1)
            with self.assertRaises(ValueError):
                plan(dict(self.cfg, routes=[dict(self.cfg["routes"][0], **{k: 1})]), p, 1)

    def test_budget(self):
        s, b = plan(dict(self.cfg, target_kg=190, capacity_wh=100), self.params["T100S"], 42)
        self.assertEqual(s["over_budget"], len(b))
        self.assertEqual(s["sorties"], len(b))

    def test_reproduce(self):
        p = json.loads((HERE / "example_fit.json").read_text())["T100S"]
        s, b = sample(self.cfg, p)
        original = json.loads((HERE / "example" / "summary.json").read_text())
        for k in ["s", "laps", "sorties", "pp", "wh", "seed"]:
            self.assertEqual(s[k], original[k])
        with gzip.open(HERE / "example" / "trajectory.csv.gz", "rt") as f:
            previous = -1.0
            wh = 0.0
            i = -1
            for i, r in enumerate(csv.DictReader(f)):
                t = float(r["day_s"])
                self.assertTrue(previous < t <= previous + 1.00001)
                self.assertGreaterEqual(float(r["day_wh"]), wh)
                wh = float(r["day_wh"])
                previous = t
            self.assertAlmostEqual(wh, s["wh"], 5)
            self.assertEqual(i + 1, original["frames"])
        # Verify frames() matches reproduced summary/frames count
        re_frames = list(frames(self.cfg, b, params=p))
        self.assertEqual(len(re_frames), original["frames"])

    def test_multiple_sites(self):
        c = dict(self.cfg, target_kg=500.003, routes=self.cfg["routes"] * 2)
        s, b = plan(c, self.params["T100S"], 42)
        self.assertTrue(next(a for a in b if a["site"] == 2)["first"])
        self.assertEqual(s["kg"], c["target_kg"])
        self.assertEqual(len({a["sortie"] for a in b}), s["sorties"])

    def test_physical_monotonicity(self):
        base = dict(
            x_m=300.0,
            y_m=0.0,
            dz_m=50.0,
            wind_ms=1.0,
            elev_base_m=600.0,
            slope_far_deg=25.0,
        )
        for model, p in self.params.items():
            # 1. Increasing wind_ms (0 -> 6 m/s)
            prev_s = prev_wh = -1.0
            for w in [0.0, 2.0, 4.0, 6.0]:
                sec, wh = single(dict(base, wind_ms=w), 70.0, p, target_kg=8000.0)
                self.assertGreaterEqual(sec, prev_s - 1e-12)
                self.assertGreaterEqual(wh, prev_wh - 1e-12)
                prev_s, prev_wh = sec, wh

            # 2. Uphill dh_m (0 -> +100 m) and downhill dh_m (0 -> -100 m)
            for dz_seq in ([0.0, 50.0, 100.0], [0.0, -50.0, -100.0]):
                prev_s = prev_wh = -1.0
                for dz in dz_seq:
                    sec, wh = single(dict(base, dz_m=dz), 70.0, p, target_kg=8000.0)
                    self.assertGreaterEqual(sec, prev_s - 1e-12)
                    self.assertGreaterEqual(wh, prev_wh - 1e-12)
                    prev_s, prev_wh = sec, wh

            # 3. Payload kg (50 -> 85 kg)
            prev_s = prev_wh = -1.0
            for kg in [50.0, 60.0, 70.0, 80.0, 85.0]:
                sec, wh = single(base, kg, p, target_kg=8000.0)
                self.assertGreaterEqual(sec, prev_s - 1e-12)
                self.assertGreaterEqual(wh, prev_wh - 1e-12)
                prev_s, prev_wh = sec, wh

            # 4. Base elevation elev_base_m (400 -> 1200 m)
            prev_s = prev_wh = -1.0
            for elev in [400.0, 800.0, 1200.0]:
                sec, wh = single(dict(base, elev_base_m=elev), 70.0, p, target_kg=8000.0)
                self.assertGreaterEqual(sec, prev_s - 1e-12)
                self.assertGreaterEqual(wh, prev_wh - 1e-12)
                prev_s, prev_wh = sec, wh

            # 5. Far-pad slope slope_far_deg (10 -> 40 deg)
            prev_s = prev_wh = -1.0
            for slope in [10.0, 25.0, 40.0]:
                sec, wh = single(dict(base, slope_far_deg=slope), 70.0, p, target_kg=8000.0)
                self.assertGreaterEqual(sec, prev_s - 1e-12)
                self.assertGreaterEqual(wh, prev_wh - 1e-12)
                prev_s, prev_wh = sec, wh

    def test_no_safety_margin_outputs(self):
        forbidden = {"margin_above_reserve_pp", "predicted_remaining_unclipped"}
        p = self.params["T100S"]
        s1, b1 = plan(self.cfg, p, 42)
        self.assertTrue(forbidden.isdisjoint(s1))
        for r in b1:
            self.assertTrue(forbidden.isdisjoint(r))
        s2, b2 = sample(dict(self.cfg, draws=5), p)
        self.assertTrue(forbidden.isdisjoint(s2))
        for r in b2:
            self.assertTrue(forbidden.isdisjoint(r))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            export(self.cfg, s2, b2, out, params=p)
            exp_sum = json.loads((out / "summary.json").read_text())
            self.assertTrue(forbidden.isdisjoint(exp_sum))
            with (out / "sorties.csv").open() as f:
                for row in csv.DictReader(f):
                    self.assertTrue(forbidden.isdisjoint(row))
            with (out / "laps.csv").open() as f:
                for row in csv.DictReader(f):
                    self.assertTrue(forbidden.isdisjoint(row))


if __name__ == "__main__":
    unittest.main()
