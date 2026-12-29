"""Offline integrity check. Numeric audit and tests of the policy's information set."""
from learn import *
from freeze import fit
import hashlib,copy
import pandas as pd
R=Path('results')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run():
    meta=read('provenance')
    assert len(meta['raw'])==976
    for path,h in meta['weights'].items():assert digest(path)==h
    assert sum('env_gym.py' in k and h==data['sha'] for k,h in meta['sources'].items())==1
    models=read('models')
    learned=fit()
    assert set(learned)==set(models)
    for k,v in learned.items():
        if 'w' in v:assert np.allclose(v['w'],models[k]['w'],atol=1.e-4)
        else:assert models[k]==v
    print('Constrained optimization, all actor refits and raw manifest counts passed')
    t=read('test6')['sites']
    d=read('dev6')['sites']
    keys=set()
    n=0
    for s,z in {**d,**t}.items():
        for name,file in [('video','view.mp4'),('request','req.json')]:
            p=Path('render')/s/file
            if p.exists():assert digest(p)==z['enc'][name]
        for b,row in enumerate(z['rows']):
            for i,r in enumerate(row):
                n+=1
                assert (r['seed'],r['i']) not in keys
                keys.add((r['seed'],r['i']))
                assert (b,i)==(r['b'],r['i'])
                assert not r['loaded_commands'] or r['loaded_commands']==[M[i,1]]
                assert 'results/bank/%s_%s_%s.json'%(s,b,i) in meta['raw']
                assert r['valid_kg_schemeA']==(r['raw_kg'] if r['safe_pass'] else 0)
        # Exact minimum online data; no current rewards, actions, future rows, clearance or offset.
        def sensed(r):return {k:r[k] for k in ['max_swing_deg','end_soc_pct','energy_wh','laps']}
        x=dict(probe={k:z['probe'][k] for k in ['d','rad','gain']},enc=z['enc'],rows=[[sensed(z['rows'][0][0])]])
        for key,pol in models.items():
            for steps in [(1,2,3),(4,5)]:
                last=x['rows'][0][0]
                for b,r in zip(steps,play(z,pol,steps)):
                    assert r['i']==act(x,b,last,pol)==act(x,b,last,learned[key])
                    last=sensed(r)
    assert n==840
    for r in read('fresh'):
        assert (r['seed'],r['i']) not in keys
        keys.add((r['seed'],r['i']))
        assert 'results/fresh/%s_%s_%s.json'%(r['site'],r['b'],r['i']) in meta['raw']
    assert len(keys)==964
    print('All online decisions reproduce without current and future results')
    def csv(f):return pd.read_csv(R/(f+'.csv'))
    checks=csv('landing')
    assert len(checks)==24 and not checks.passed.any()
    assert len(csv('field'))==1340 and len(csv('replay'))==43
    assert csv('endpoint').joint.tolist()==[295,502,721,4,7,8]
    assert csv('endpoint').direct.tolist()==[32,130,365,2,2,3]
    assert csv('main_summary').query("account=='run' and policy=='Full'").passed.item()==26
    assert csv('stress_summary').query("account=='run' and policy=='Full'").passed.item()==17
    assert csv('fresh_summary').query("scope=='all' and policy=='Robust'").passed.item()==35
    assert csv('main_ranksum').query("endpoint=='net_yuan_per_h_schemeA' and mode=='dit5b'").right.item()==342
    assert np.allclose(csv('forecast_table').MAE[:4],[1.43189236,1.52999719,3.13228329,5.89907951])
    assert len(csv('blocked_table'))==24
    assert read('route')['over_millimetre']==0
    for p in [*R.glob('*.csv'),*R.glob('*.json'),*Path('encoder').glob('*.json')]:
        import re
        assert not re.search(r'\bR\d{8,}\b|\b(?:base_lon|base_lat|far_lon|far_lat|meas_lat|meas_lon)\b',p.read_text()),p
    print('PASS: numeric checks and absence of raw flight keys / coordinate fields')
if __name__=='__main__':run()
