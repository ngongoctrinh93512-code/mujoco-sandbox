"""Offline acceptance. Recompute from reports with stdlib and NumPy, never in policy."""
from pathlib import Path
import csv,json,sys
from collections import Counter
import numpy as np
P=Path(__file__).resolve().parent
def read(name):
    with (P/name).open() as f:return list(csv.DictReader(f))
def yes(x):
    assert x in ('False','True')
    return x=='True'
def route(a,b,r):
    cases=[x for x in a if x['route']==r]
    done=[x for x in cases if yes(x['completed'])]
    other=[x for x in cases if not yes(x['completed'])]
    ids={x['rid'] for x in cases};good={x['rid'] for x in done}
    stages=[x for x in b if x['rid'] in ids and x['stage']=='next_decision']
    assert len({(x['rid'],x['lap']) for x in stages})==len(stages)
    max_next=sum(int(x['orders'])-1 for x in cases)
    assert len(stages)<=max_next
    errs=np.array([float(x['end_error']) for x in done])
    loss=np.array([abs(float(x['dp'])) for x in stages])
    success_loss=np.array([abs(float(x['dp'])) for x in stages if x['rid'] in good])
    def m(z):return float(z.mean()) if len(z) else None
    assert np.isfinite(errs).all() and np.isfinite(loss).all()
    for x in done:
        assert int(x['orders'])==int(x['delivered'])
        assert abs(float(x['last_soc'])-float(x['real_end'])-float(x['end_error']))<1.e-5
        assert yes(x['real_low'])==(float(x['real_end'])<20) and yes(x['sim_low'])==(float(x['last_soc'])<20)
    wape=sum(abs(float(x['dt'])) for x in done)/sum(float(x['real_seconds']) for x in done)*100 if done else None
    z=dict(n=len(cases),done=len(done),orders=sum(int(x['orders']) for x in cases),delivered=sum(int(x['delivered']) for x in cases),
      failures=dict(Counter(x['reason'] for x in other)),time_wape=wape,mae=m(abs(errs)),p90=float(np.percentile(abs(errs),90)) if done else None,bias=m(errs),
      low=sum(yes(x['real_low']) for x in done),miss=sum(yes(x['real_low']) and not yes(x['sim_low']) for x in done),
      fp=sum(not yes(x['real_low']) and yes(x['sim_low']) for x in done),low_unscored=sum(yes(x['real_low']) for x in other),
      possible_next=max_next,next_n=len(stages),next_mae=m(loss),next_mae_on_success=m(success_loss))
    return z
def main():
    a=read('sortie.csv');b=read('stage.csv')
    snapshot={};reasons=[]
    for arm in ('dock','fixed'):
        x=[v for v in a if v['arm']==arm];y=[v for v in b if v['arm']==arm]
        assert len(x)==len(set(v['rid'] for v in x))==96 and sum(int(v['orders']) for v in x)==341
        assert sum(yes(v['over100']) for v in x)==5 and sum(yes(v['over_nominal']) for v in x)==19
        snapshot[arm]={}
        for k,group in [('all',x),('nominal',[v for v in x if not yes(v['over_nominal'])]),('stress',[v for v in x if yes(v['over100'])]),('reused',[v for v in x if yes(v['reused'])]),('rest',[v for v in x if not yes(v['reused'])])]:
            snapshot[arm][k]={r:route(group,y,r) for r in ('short','long')}
    for r in ('short','long'):
        v=snapshot['fixed']['all'][r]
        if v['done']<v['n']:reasons.append(r+' incomplete missions')
        for k,lim in [('time_wape',10),('mae',5),('p90',10),('next_mae',3),('miss',0)]:
            if v[k] is None or v[k]>lim:reasons.append(r+' '+k)
        if v['next_n']!=v['possible_next']:reasons.append(r+' next-decision coverage')
    pairs=read('touch_pairs.csv');pairs=[x for x in pairs if x['tag']=='fixed']
    assert len(pairs)==len({x['rid'] for x in pairs})==96
    for row in pairs:
        for arm,key in [('dock','original'),('fixed','updated')]:
            (item,)=[x for x in a if x['arm']==arm and x['rid']==row['rid']]
            assert row[key]==(item['reason'] or 'ok')
    reasons.extend(['Only retrospective scenarios, geometry supplied','Real video timing and native replay labels unresolved','No independent validation of the free workload or exchange model'])
    report=dict(ready_for_rl=not reasons,blocked_by=reasons,details=snapshot,common_frames=sum(int(z['prefix_frames']) for z in pairs))
    print(json.dumps(report['details']['fixed']['all'],indent=2))
    print('READY',report['ready_for_rl'],reasons)
    if '--write' in sys.argv:(P/'gate66.json').write_text(json.dumps(report,indent=2))
    if (P/'gate66.json').exists():
        reference=json.loads((P/'gate66.json').read_text())
        def match(x,y):
            if isinstance(x,dict):
                assert set(x)==set(y)
                for k in x:match(x[k],y[k])
            elif isinstance(x,float):assert abs(x-y)<1.e-7
            else:assert x==y
        match(reference,report)
if __name__=='__main__':main()
