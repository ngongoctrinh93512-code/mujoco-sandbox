"""Local regression checks for reconstructed trajectories, with synthetic inputs."""
import math
import unittest

if __package__:
    from .trajectory import trace
else:
    from trajectory import trace


class TrajectoryTest(unittest.TestCase):
    lap = dict(model='T100S', kg=69.3, seconds=126.3, wh=402.5, soc_start=98.5,
               soc_end=79.1, first=True, last=True, seed=709)
    route = dict(x_m=-240, y_m=180, dz_m=87, terrain_m=[0, 65, 70, 87],
                 corridor_m=[0, 25, 0], lateral_sd_m=0)

    def test_complete(self):
        rows = trace(self.lap, self.route)
        self.assertEqual(rows, trace(self.lap, self.route))
        self.assertTrue(set(range(127)).issubset(r['t_s'] for r in rows))
        self.assertEqual(rows[0]['t_s'], 0.)
        self.assertEqual(rows[-1]['t_s'], self.lap['seconds'])
        self.assertEqual(rows[0]['energy_wh'], 0.)
        self.assertEqual(rows[-1]['energy_wh'], self.lap['wh'])
        self.assertEqual(rows[0]['soc_pct'], self.lap['soc_start'])
        self.assertEqual(rows[-1]['soc_pct'], self.lap['soc_end'])
        for r in (rows[0], rows[-1]):
            self.assertEqual((r['x_m'], r['y_m'], r['z_m']), (0, 0, 0))
        phases = {}
        for r in rows:
            phases.setdefault(r['phase'], r)
            self.assertEqual(r['bundle_z_m'] is None, r['payload_kg']==0)
            self.assertGreaterEqual(r['hook_z_m'], r['ground_z_m'])
            self.assertGreater(r['power_kw'], 0)
            if r['payload_kg']:
                self.assertEqual(r['payload_kg'], self.lap['kg'])
                self.assertAlmostEqual(math.sqrt(sum((r['bundle_'+a]-r[a])**2
                                            for a in ('x_m','y_m','z_m'))), 10.)
        self.assertEqual(list(phases), ['takeoff', 'empty_cruise', 'descend_pickup',
                                         'hook', 'lift', 'loaded_cruise', 'descend_drop',
                                         'release', 'land'])
        for r in phases.values():
            self.assertEqual((r['vx_ms'],r['vy_ms'],r['vz_ms']), (0.,0.,0.))
        self.assertEqual(phases['lift']['bundle_z_m'], 87)
        self.assertEqual(phases['release']['bundle_z_m'], 0)
        self.assertGreater(max(abs(r['hook_x_m']-r['x_m']) for r in rows), .01)
        self.assertGreater(max(-.6*r['x_m']-.8*r['y_m'] for r in rows), 23)
        total = 0.
        for p, r in zip(rows, rows[1:]):
            dt = r['t_s']-p['t_s']
            self.assertGreater(dt, 0)
            self.assertLessEqual(dt, 1.+1e-8)
            self.assertLess(r['soc_pct'], p['soc_pct'])
            total += dt*(p['power_kw']+r['power_kw'])/7.2
            self.assertAlmostEqual(total, r['energy_wh'], places=9)

    def test_reclimb_downhill_and_landing(self):
        route = dict(x_m=210., y_m=0., dz_m=-57., sling_m=12.)
        a = trace(dict(self.lap, last=False), route)
        b = trace(dict(self.lap, first=False, last=False), route)
        c = trace(dict(self.lap, first=False), route)
        self.assertEqual(b[0]['phase'], 'reclimb')
        for p in (a[-1], b[0], b[-1], c[0]):
            self.assertEqual((p['x_m'],p['y_m'],p['z_m'],p['payload_kg']), (0,0,12,0))
        self.assertAlmostEqual(min(r['hook_z_m'] for r in b), -57.)
        self.assertEqual(c[-1]['z_m'], 0)

    def test_inputs(self):
        for bad in (dict(terrain_m=[0]), dict(clearance_m=9), dict(sling_m=-1),
                    dict(x_m=0,y_m=0), dict(corridor_m=[0,math.nan,0])):
            with self.assertRaises(ValueError):
                trace(self.lap, dict(self.route,**bad))
        with self.assertRaises(ValueError):
            trace(dict(self.lap, soc_end=100), self.route)


if __name__ == '__main__':
    unittest.main()
