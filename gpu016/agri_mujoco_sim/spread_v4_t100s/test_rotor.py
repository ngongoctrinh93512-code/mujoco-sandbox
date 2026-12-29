"""Regression checks for V4 rotor data, frame conversion and pending mass."""
import json
import unittest
import numpy as np
from physics_v4_t100s import make_ballistic_cfg_v4
from coaxial_adapter import CoaxialCloud
from t100s_rotor.coaxial.paired import load, select, TABLES, POINTS


class RotorTests(unittest.TestCase):
    def test_inputs_and_contact_switch(self):
        for rpm,flow in POINTS:
            inputs = []
            for mode in ("on","off"):
                events,top,retained = load(rpm,flow,mode)
                with np.load(TABLES/f"{rpm}_{flow:g}_{mode}.npz",allow_pickle=False) as f:
                    s = json.loads(str(f["stats"]))
                inputs.append((s["injected"],s["feed_sha256"],[line[1] for line in s["ledger"]]))
                self.assertEqual(bool(s["pair_steps"]),mode=="on")
                self.assertAlmostEqual(len(events)/s["injected"]+top+retained,1.)
            self.assertEqual(*inputs)

    def test_exit_transform(self):
        cloud = CoaxialCloud(make_ballistic_cfg_v4(),.1,"on")
        rows = load(1000,.55,"on")[0][:30]
        rotation = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        center,vel = np.array([1.,2.,5.]),np.array([4.,-1.,.5])
        cloud.append_exits(rows,np.full(len(rows),.001),center,vel,rotation)
        np.testing.assert_allclose((cloud.pos-center)@rotation,rows[:,4:7],atol=1e-12)
        np.testing.assert_allclose((cloud.vel-vel)@rotation,rows[:,7:10],atol=1e-12)

    def test_drain_and_reset(self):
        for mode in ("on","off"):
            cloud = CoaxialCloud(make_ballistic_cfg_v4(),.1,mode)
            args = np.zeros(3),np.zeros(3),np.eye(3),1000.
            cloud.emit_from_uav(.055,*args)
            self.assertGreater(cloud.pending_kg,0)
            for _ in range(5):
                cloud.emit_from_uav(0.,*args)
                self.assertAlmostEqual(cloud.unresolved_kg+cloud.airborne_mass_kg,.055)
            self.assertEqual(cloud.pending_kg,0.)
            self.assertEqual(cloud.n_airborne,cloud.cfg.parcels_per_step)
            cloud.reset()
            self.assertEqual(cloud.unresolved_kg+cloud.airborne_mass_kg,0.)
            self.assertFalse(cloud.queue)

    def test_unsupported(self):
        for point in [(1100.,.55),(800.,.55),(950.,1.)]:
            with self.assertRaises(ValueError):
                select(*point)
        cfg = make_ballistic_cfg_v4()
        cfg.d_p_mean_m = .004
        with self.assertRaises(ValueError):
            CoaxialCloud(cfg,.1,"on").emit_from_uav(.055,np.zeros(3),np.zeros(3),np.eye(3),1000.)


if __name__=="__main__":
    unittest.main()
