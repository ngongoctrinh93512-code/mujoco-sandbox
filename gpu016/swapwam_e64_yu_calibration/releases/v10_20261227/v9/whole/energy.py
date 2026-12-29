import numpy as np,sys,pandas as pd,json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
R=P.parents[1]
V=R/'v8'
sys.path.insert(0,str(V/'adaptive'))
import compare as c
ev=c.ev
c.check()
orig=ev.transit
for row in (V/'adaptive/stability.sha256').read_text().splitlines():
    h,f=row.split()
    assert hashlib.sha256((V/'adaptive'/f).read_bytes()).hexdigest()==h
records=pd.read_csv(R/'v6/shift/no_delivery.csv')
aux={round(r.seconds,1):r.soc_before-r.soc_after for r in records.itertuples()}
assert len(aux)==4
def trace(m,kg,d,h,soc,last,age,go,U,sc):
    z=orig(m,kg,d,h,soc,last,age,go,U,sc)
    _,after,_,reset,neg,low,fail,zero,fin,ft,lost=z
    arr=m['supply']
    if sc=='routine':arr=arr[arr[:,4]==0]
    _,work,count,charge,*_=ev.draw(arr,U[4])
    assert np.array_equal(zero,reset*count)
    ledger['initial']+=charge*reset
    ledger['empty']+=np.sum([np.isclose(work,k)*v for k,v in aux.items()],axis=0)*reset
    ledger['replenish']+=reset
    ledger['neg']+=np.maximum(0.,-fin)*reset
    t1,draw1=ev.segment(m,'first',kg,d,h,charge,U[5],age+1,last,sc)
    tc,drawc=ev.segment(m,'cycle',kg,d,h,soc,U[3],age,last,sc)
    ledger['first']+=draw1*reset
    ledger['cycle']+=drawc*((~reset)|lost)
    ledger['closing']+=(soc-fin)*(reset&~lost)
    return z
ev.transit=trace
def bench(line,sc,j,kind):
    global ledger
    N=1024
    ledger={k:np.zeros(N) for k in ('initial','empty','replenish','neg','first','cycle','closing')}
    ledger['initial']+=j['initial']
    rng=np.random.default_rng(7417);m=ev.spec(line)
    ledger['first']+=ev.segment(m,'first',*j['cargo'][0],np.full(N,j['initial']),rng.random(N),np.zeros(N),np.full(N,np.nan),sc)[1]
    x=ev.bench(line,j['cargo'],j['initial'],sc,N,7417,kind)
    for _ in range(len(j['cargo'])-1):rng.random((6,N))
    ledger['closing']+=ev.draw(m['stop'],rng.random(N))[1]
    assert not x['unfinished'].any() and np.allclose(x['kg'],sum(v[0] for v in j['cargo']))
    y=ledger['first']+ledger['cycle']+ledger['closing']
    assert np.allclose(y,ledger['initial']-x['charge'],atol=1e-8,rtol=0)
    assert np.array_equal(ledger['replenish'],x['flights']-1)
    x.update(ledger)
    x['total']=y+x['empty']
    return x
if __name__=='__main__':
    prior=pd.read_csv(V/'adaptive/stability_scores.csv')
    cfg=json.loads((V/'adaptive/stability_policies.json').read_text())
    scores=[];pairs=[]
    for line,j in ev.read('jobs.json').items():
        for sc in ['iid','persistent']:
            data={}
            for tag,pol in cfg[line+'_'+sc].items():
                x=bench(line,sc,j,pol if tag=='Q' else tuple(pol))
                v=ev.stats(x)
                ref=prior.query('line==@line and scene==@sc and policy==@tag').iloc[0]
                assert all(abs(ref[k]-v[k])<1e-6 for k in v)
                scores.append(dict(line=line,scene=sc,tag=tag,**v,**{k:x[k].mean() for k in ['total','replenish','first','cycle','closing','empty','seconds','zero']},pp_per_t=1000*x['total'].sum()/x['kg'].sum()))
                data[tag]=x
            rng=np.random.default_rng(836);b=rng.integers(0,1024,(1500,1024))
            for ref in ['linear','cut']:
                a=data['Q'];d=data[ref];pct=100*(a['total'][b].mean(1)/d['total'][b].mean(1)-1)
                valid=(a['negative']==0)&(d['negative']==0)
                pairs.append(dict(line=line,scene=sc,ref=ref,diff_pp=(a['total']-d['total']).mean(),diff_pct=100*(a['total'].mean()/d['total'].mean()-1),lo=np.quantile(pct,.025),hi=np.quantile(pct,.975),replenish=(a['replenish']-d['replenish']).mean(),no_debt=valid.sum(),check_pct=100*(a['total'][valid].mean()/d['total'][valid].mean()-1)))
    for name,rows in [('ledger',scores),('paired_energy',pairs)]:
        df=pd.DataFrame(rows);df.to_csv(P/(name+'.csv'),index=False)
        print(df.round(4).to_string(index=False))
    print('PASS 12,288 paired-scenario shifts. Segment sum matches start minus end. All prior scores reproduced.')
