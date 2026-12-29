"""No raw telemetry needed. Rebuild counts, timing and risk metrics from archived test output."""
from pathlib import Path
import csv,json,numpy as np
from service import Visits
from observer import Observer
P=Path(__file__).resolve().parent
def load(name):
    with open(P/(name+'.csv')) as f:return list(csv.DictReader(f))
def obs_tests():
    def probe(track,unknown=False):
        c=Observer((100.,0.),(0.,0.));out=[]
        for j,x in enumerate(track):
            e=c.step(j/10,x,0.,float('nan') if unknown and 25<j<40 else 65.)
            if e:out.append(e)
        for i in range(25):
            e=c.step((j+i+1)/10,track[-1],0.,0.)
            if e:
                assert i==20 and e.confirmed-e.released>1.99
                out.append(e)
        try:c.step(c.t,0.,0.,0.)
        except ValueError:pass
        else:raise AssertionError('duplicate packet')
        return [e.label for e in out]
    assert probe(np.arange(101))==['transfer']
    assert probe(np.zeros(50))==['pickup_local'] and probe(np.full(60,95.))==['drop_local']
    assert not probe(np.arange(6)) and 'transfer' not in probe(np.arange(101),True)
    for line in ['short','long']:
        for seed in range(100):
            a,b=Visits(line,seed),Visits(line,seed)
            try:a.visit('finish')
            except ValueError:pass
            else:raise AssertionError('invalid finish')
            for k in ['start']+['pickup','drop']*4+['finish']:
                x=a.visit(k);assert x==b.visit(k) and not x.deliveries and min(x.seconds,x.soc_points)>=0
def validate():
    assert __debug__
    trials=load('paired_cases');stats=load('paired_summary')
    assert len(trials)==len({row['rid'] for row in trials})==96
    assert sum(x['sample']=='feedback80' for x in trials)==80
    assert sum(x['old_finished']=='True' for x in trials)==86
    assert sum(int(x['orders']) for x in trials)==341
    common=[x for x in trials if x['old_finished']==x['new_finished']=='True']
    assert all(abs(float(x['old_kg'])-float(x['new_kg']))<1.e-5 for x in common)
    assert all(int(x['first_equal'])>50 for x in trials)
    for row in stats:
        g,k=row['group'],row['arm']
        subset=[x for x in common if g=='all' or g==x['route'] or (g=='additional' and x['sample']=='feedback80') or (g=='original' and x['sample']=='feedback')]
        assert len(subset)==int(row['n'])
        def take(name):return np.array([float(x[name]) for x in subset])
        time,wh,soc,real=map(take,[k+'_t',k+'_wh',k+'_end','truth'])
        assert abs(time.sum()-float(row['seconds']))<1.e-5 and abs(wh.sum()-float(row['wh']))<1.e-5
        assert abs(abs(soc-real).mean()-float(row['mae']))<1.e-5
        assert sum((real<20)&(soc>=20))==int(row['miss'])
    print('PASS paired damping intervention, joint completions',len(common))
    obs_tests()
    from decision import Decisions
    for side in ('A','B'):
        unit=Decisions((100.,0.),(0.,0.),side);seen=[]
        for j in range(250):
            x=min(100.,j) if j<130 else max(0.,230-j)
            event,q=unit.step(j/10,x,0.,65. if j<101 else 0.,90.)
            if q:seen.append(q)
        assert len(seen)==1 and seen[0].time==(12.1 if side=='A' else 21.5)
    rows=load('issued');assert len(rows)==341
    assert len(set((r['rid'],r['lap']) for r in rows))==341
    assert sum(abs(float(r['dt']))<=2.0001 for r in rows)==335
    for r in rows:
        assert abs(float(r['time'])-float(r['decision_s'])-float(r['dt']))<1.e-5
        assert abs(float(r['soc'])-float(r['decision_soc'])-float(r['ds']))<1.e-5
        assert float(r['time'])>=float(r['confirmed']) and abs(float(r['ds']))<=1 and r['prior']!=r['rid']
    print('PASS 341 decision points, 335 within two seconds')
    a=load('history_scores');b=load('history_events')
    assert len(a)==len({r['rid'] for r in a})==199
    seen={'short':set(),'long':set()}
    for r in a:
        code=r['rid'];line=r['route']
        if not seen[line]:seen[line].add(r['prior'])
        assert code not in seen[line] and r['prior'] in seen[line]
        seen[line].add(code)
        y=[j for j in b if j['rid']==code]
        n=sum(k['label']=='transfer' for k in y)
        m=sum(bool(k['match']) for k in y)
        assert n==int(r['count']) and m==int(r['tp']) and m+int(r['fn'])==int(r['n'])
        assert n-m==int(r['fp']) and int(r['same_n'])==(n==int(r['n']))
        assert int(r['exact'])==(n==m==int(r['n']))
        assert all(float(k['confirmed'])-float(k['released'])>=1.9998 for k in y if k['label']!='unknown')
    assert sum(len(z) for z in seen.values())==201
    nums=[sum(int(r[k]) for r in a) for k in ('n','tp','fp','fn','same_n','exact')]
    assert nums==[668,661,6,7,198,192],nums
    assert len([r for r in a if int(r['count'])==int(r['n'])==0])==4
    print('PASS synthetic streams, causal visits, previous-flight geometry',nums)
    q=load('scores');u=load('summary');assert len(q)==96
    for row in u:
        z=[r for r in q if r['route']==row['route'] and r['ok']=='True']
        r=np.array([float(v['real']) for v in z]);p=np.array([float(v[row['arm']]) for v in z]);d=p-r
        assert len(z)==int(row['n'])
        for k,v in [('mae',abs(d).mean()),('p90',np.quantile(abs(d),.9)),('bias',d.mean()),('miss',sum((p>=20)&(r<20))),('fp',sum((p<20)&(r>=20)))]:assert abs(float(row[k])-v)<1.e-7
    print('PASS 96 decisions on outcome inclusion and 14 error summaries')
    f=load('events')
    for t in [5,10,15,20]:
        ids={r['rid'] for r in f if r['label'].endswith('local') and float(r['seconds'])>=t}
        cases=[r for r in q if r['ok']=='True']
        d=np.array([abs(float(x['stock'])-float(x['real'])) for x in cases])
        flag=np.array([x['rid'] in ids for x in cases]);assert len(d)==86
        print(t,'seconds',flag.sum(),round(d[flag].mean(),2),round(d[~flag].mean(),2),round(d[flag].sum()/d.sum(),4))
if __name__=='__main__':validate()
