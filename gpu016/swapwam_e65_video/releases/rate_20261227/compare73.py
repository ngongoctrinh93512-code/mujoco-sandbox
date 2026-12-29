"""Grade policy probes against the same seeded workload. Never match a retrospective reconstruction to a new policy."""
from pathlib import Path
import numpy as np,sys,json,csv,math,os
P=Path(__file__).resolve().parent
os.chdir(P)
server=Path('/data/swapwam_e65_video/releases')
C=P.parent/'E70';Q=P.parent/'E66/policy'
if not (C/'benchmark70.py').is_file():C=server/'clearance_20261227';Q=server/'mission_20261227/policy'
sys.path.insert(0,str(C))
from benchmark70 import evaluate
def read(p):return json.loads(p.read_text())
def compare():
    ids=['R2736796899','R0731036316']
    methods=['follow','faster','slower','keep','fixed']
    pool=read(Q/'pool.json')['long']
    kg=np.random.default_rng(np.random.SeedSequence([4298,6227])).choice(pool,size=3,replace=False).tolist()
    tasks={rid:dict(case=rid,orders=3,seed=4298,kg=kg,known=True,initial_soc=read(Q/'static'/rid/'inputs.json')['soc_start'],view='no_render',swap_seconds=60.,limit=250.,weight=.25,event_order=0,rise=5.,wind=0.,physics='E73-rate',workload='E66 exogenous',camera_mode='no_render',video_history='variable_dt_v1',score73='reserve_receipt_time_energy_v1',manual_input=False) for rid in ids}
    runs={rule:{rid:read(P/'fair/runs'/f'{rid}_{rule}_3_4298_no_render.json') for rid in ids} for rule in methods}
    by_case=[];results={}
    for rule,group in runs.items():
        ev=evaluate(tasks,runs['follow'],group)
        results[rule]=ev
        for name,report in group.items():
            assert report['arm']==rule
            m=report['metrics'];cmd=np.array(report['commands']);assert np.isfinite(cmd).all() and np.all(cmd[:,-1]>0)
            actions=[x[2] for x in report['log']];allowed={0,8,10,12}
            if rule in ('faster','slower'):allowed.add(2 if rule=='faster' else 1)
            assert set(actions)<=allowed
            assert bool(np.any(cmd[:,3]))==(rule in ('faster','slower'))
            assert m['low']==sum(e[4]<20 for e in report['records'] if e[1]=='land')+int(not m['finished'] and report['records'][-1][1]!='land' and report['log'][-1][3]<20)
            q=report['score73']
            assert q['edits']==[report['updates'],0,0] and q['manual_sim']==0 and q['manual_real'] is None
            expect=m['delivered']-16*int(bool(m['failure']))-4*m['low']-.5*m['seconds']/(360+m['seconds'])-.5*m['wh']/(1200+m['wh'])
            assert abs(q['undiscounted_return']-expect)<1.e-7 and abs(sum(q['components'].values())-expect)<1.e-7
            by_case.append(dict(case=name,policy=rule,finished=m['finished'],delivered=m['delivered'],failure=m['failure'],low=m['low'],swaps=m['swaps'],kg=m['kg'],seconds=m['seconds'],wh=m['wh'],interventions=m['interventions'],updates=report['updates'],net=expect,change=' '.join(str(j) for j in actions if j>=8),mean_request=float(cmd[:,-1].mean()),status=next(i['status'] for i in ev['rows'] if i['id']==name)))
    for k,r in results.items():print(k,r['status'],r.get('equal_work_only',{}).get('wh'))
    if '--write' in sys.argv:
        Path('fair_result.json').write_text(json.dumps(results,indent=2,allow_nan=False))
        with open('fair_cases.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(by_case[0]));w.writeheader();w.writerows(by_case)
    assert results==read(P/'fair_result.json')
    data=list(csv.DictReader(open('fair_cases.csv')))
    assert len(data)==len(by_case)==10
    for x,y in zip(by_case,data):
        for k,v in x.items():
            if str(v)!=y[k]:assert abs(float(v)-float(y[k]))<1e-6
if __name__=='__main__':compare()

