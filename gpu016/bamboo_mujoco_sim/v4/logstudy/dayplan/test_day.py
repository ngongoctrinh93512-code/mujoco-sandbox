import unittest, json, math, csv, gzip
from pathlib import Path
from simulate import plan, sample, frames

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params=json.loads(Path('params.json').read_text())
        cls.cfg=json.loads(Path('example.json').read_text())
    def test_cases(self):
        for model,p in self.params.items():
            for kg in [.001,35,164,2000,7838.731]:
                c=dict(self.cfg,model=model,target_kg=kg)
                s,b=plan(c,p,417)
                self.assertEqual(round(sum(a['kg'] for a in b)*1000),round(kg*1000))
                self.assertTrue(all(0<a['kg']<=p['weights']['cap_kg'] for a in b))
                self.assertAlmostEqual(s['pp'],sum(a['soc_start']-a['soc_end'] for a in b))
                self.assertAlmostEqual(s['wall_s'],s['s']+90*(s['sorties']-1))
                self.assertTrue(all(a['soc_end']>=10-1e-7 or a['over_budget'] for a in b))
    def test_no_leak(self):
        p=self.params['T100S']
        for k in ['obs_s','platform_laps','net_payload_per_lap_kg','obs_pp','battery_end_pct']:
            with self.assertRaises(ValueError):plan(dict(self.cfg,**{k:1}),p,1)
            with self.assertRaises(ValueError):plan(dict(self.cfg,routes=[dict(self.cfg['routes'][0],**{k:1})]),p,1)
    def test_budget(self):
        s,b=plan(dict(self.cfg,target_kg=190,capacity_wh=100),self.params['T100S'],42)
        self.assertEqual(s['over_budget'],len(b))
        self.assertEqual(s['sorties'],len(b))
    def test_reproduce(self):
        p=json.loads(Path('example_fit.json').read_text())['T100S']
        s,b=sample(self.cfg,p)
        original=json.loads(Path('example/summary.json').read_text())
        for k in ['s','laps','sorties','pp','wh','seed']:self.assertEqual(s[k],original[k])
        with gzip.open('example/trajectory.csv.gz','rt') as f:
            previous=-1
            wh=0.
            for i,r in enumerate(csv.DictReader(f)):
                t=float(r['day_s'])
                self.assertTrue(previous<t<=previous+1.00001)
                self.assertGreaterEqual(float(r['day_wh']),wh)
                wh=float(r['day_wh'])
                previous=t
            self.assertAlmostEqual(wh,s['wh'],5)
            self.assertEqual(i+1,original['frames'])
    def test_multiple_sites(self):
        c=dict(self.cfg,target_kg=500.003,routes=self.cfg['routes']*2)
        s,b=plan(c,self.params['T100S'],42)
        self.assertTrue(next(a for a in b if a['site']==2)['first'])
        self.assertEqual(s['kg'],c['target_kg'])
        self.assertEqual(len({a['sortie'] for a in b}),s['sorties'])
if __name__=='__main__':unittest.main()
