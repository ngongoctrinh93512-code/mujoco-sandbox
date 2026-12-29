"""Recalculate denominators and acceptance. Research archive only, never a flight permission."""
import hashlib,csv,json,sys
from pathlib import Path
import numpy as np
from collections import Counter
P=Path(__file__).resolve().parent
def read(path):
    with (P/path).open() as f:return list(csv.DictReader(f))
def yes(x):
    assert x in ('True','False')
    return x=='True'
def check(v,key,a):
    assert abs(float(v[key])-float(a))<1.e-5,(key,v[key],a)
def analyze():
    assert __debug__
    x=read('sorties.csv');ph=read('phases.csv')
    table=read('energy/review/coverage.csv')
    assert len(x)==len({(z['arm'],z['rid']) for z in x})==288
    seen={};report={}
    for arm in ('stock','brake','joint'):
        data=[r for r in x if r['arm']==arm]
        assert len(data)==96 and sum(int(r['orders']) for r in data)==341
        assert sum(yes(r['over100']) for r in data)==5
        for r in data:
            k=r['rid']
            spec=tuple(r[j] for j in ['orders','route','real_end','real_seconds','real_low','over100','over_nominal'])
            assert spec==seen.setdefault(k,spec)
            if yes(r['completed']):
                assert int(r['delivered'])==int(r['orders']) and not r['reason']
                check(r,'end_error',float(r['last_soc'])-float(r['real_end']))
                check(r,'dt',float(r['seconds'])-float(r['real_seconds']))
                assert yes(r['real_low'])==(float(r['real_end'])<20) and yes(r['sim_low'])==(float(r['last_soc'])<20)
            else:assert r['reason']
        trial=dict();reasons=[]
        for line in ['short','long']:
            cases=[r for r in data if r['route']==line]
            ids=set(r['rid'] for r in cases)
            d=[r for r in cases if yes(r['completed'])]
            u=[r for r in cases if not yes(r['completed'])]
            e=np.array([abs(float(r['end_error'])) for r in d])
            nxt=[r for r in ph if r['arm']==arm and r['rid'] in ids and r['stage']=='next_decision']
            count=sum(int(r['orders'])-1 for r in cases)
            assert len(nxt)==len({(r['rid'],r['lap']) for r in nxt})<=count
            z=dict(n=len(cases),ok=len(d),delivered=sum(int(r['delivered']) for r in cases),orders=sum(int(r['orders']) for r in cases),
                mae=float(e.mean()),p90=float(np.quantile(e,.9)),next_n=len(nxt),next_expected=count,
                next_mae=float(np.mean([abs(float(r['dp'])) for r in nxt])),
                wape=sum(abs(float(r['dt'])) for r in d)*100/sum(float(r['real_seconds']) for r in d),
                real_low=sum(yes(r['real_low']) for r in d),low_unscored=sum(yes(r['real_low']) for r in u),
                miss=sum(yes(r['real_low']) and not yes(r['sim_low']) for r in d),
                fp=sum(yes(r['sim_low']) and not yes(r['real_low']) for r in d))
            v,=[j for j in table if j['arm']==arm and j['route']==line]
            for k,b in z.items():check(v,k,b)
            z['failures']=dict(Counter(r['reason'] for r in u))
            for k,limit in dict(wape=10,mae=5,p90=10,next_mae=3,miss=0).items():
                if z[k]>limit:reasons.append(line+' '+k)
            if u:reasons.append(line+' unfinished')
            if len(nxt)!=count:reasons.append(line+' incomplete periods')
            trial[line]=z
        report[arm]=dict(lines=trial,failed_checks=reasons)
    assert len(seen)==96
    for g in read('pair_summary.csv'):
        if g['route']!='all':continue
        ids=set.intersection(*[{r['rid'] for r in x if r['arm']==a and yes(r['completed'])} for a in [g['control'],g['test']]])
        rows=[r for r in x if r['arm']==g['arm'] and r['rid'] in ids]
        check(g,'common',len(rows))
        for k in ['seconds','kg','wh']:check(g,k,sum(float(r[k]) for r in rows))
    m=read('service/power/errors.csv')
    selected=[z for z in m if z['rise_fall_candidate']=='1']
    assert len(m)==175 and len(selected)==16 and sum(float(z['pp']) for z in selected)==195
    assert all(abs(float(z['sensor_error']))<abs(float(z['hook_error'])) for z in selected)
    tran=read('independent/score/sorties.csv')
    assert len(tran)==51==len(set(v['rid'] for v in tran)) and sum(int(v['orders']) for v in tran)==131
    assert json.loads((P/'independent/score/status.json').read_text())['final']
    q=read('vertical_sorties.csv')
    assert Counter(r['arm'] for r in q)==dict(transfer=31,vertical=31,direct=24,home2=24)
    assert all(int(r['first_frames'])>0 for r in q)
    for file in ['direct_pairs.csv','home2_pairs.csv']:
        r=read(file);assert len(r)==24 and all(int(v['same_frames'])>0 for v in r)
    limits=['No untouched holdout','Native replay labels and video clock not verified','Station event frequency, pack changes and workload model unvalidated','Coarse terrain and unverified sling contact']
    return dict(ready_for_formal_rl=False,open_checks=limits,arms=report)
if __name__=='__main__':
    a=analyze();f=P/'gate68.json'
    if '--write' in sys.argv:f.write_text(json.dumps(a,indent=2))
    def match(x,y):
        if isinstance(x,dict):
            assert set(x)==set(y)
            for k in x:match(x[k],y[k])
        elif isinstance(x,float):assert abs(x-y)<1.e-6
        else:assert x==y
    match(a,json.loads(f.read_text()))
    print('PASS integrity checks. Ready for formal RL:',a['ready_for_formal_rl'])
