from pathlib import Path
import sys,hashlib,json
import pandas as pd,numpy as np
B=Path('../E68')
sys.path.insert(0,str(B/'independent'))
from score_transfer import decode,get
def check(d):
    for name in ['inputs.sha','frozen.sha']:
        for row in (d/name).read_text().splitlines():
            h,k=row.split(None,1);assert hashlib.sha256((d/k).read_bytes()).hexdigest()==h,k
m=pd.read_csv(B/'independent/missions.csv').query("orders>0")
t=pd.read_csv(B/'independent/targets.csv').merge(pd.read_csv('../telemetry/trips_checked.csv',usecols=['rid','lap','level_hi','level_lo']),on=['rid','lap'],validate='1:1')
assert len(m)==51 and m.orders.sum()==131
rows=[]
for test,ref,day,n in [('may8','transfer','2026-05-19',20),('hills','vertical','2026-08-29',31)]:
    base=B/ref;trial=Path(test)
    check(base);check(trial)
    for f in ('homes.json','inputs.sha','test_fix.py','dock.py','topology.py'):
        assert (base/f).read_bytes()==(trial/f).read_bytes()
    jobs=m[m.day==day]
    assert len(jobs)==n and set(jobs.rid)==set(pd.read_csv(trial/'audit.csv').rid)
    for q in jobs.itertuples():
        gx=t[t.rid==q.rid].sort_values('lap')
        for d,length in [(base,12),(trial,8)]:
            p=d/'continuous'/(q.rid+'_coarse_keep')
            if not (p/'result.json').exists():
                assert '--final' not in sys.argv and d==trial
                continue
            z=get(p/'result.json');a,laps,ph=decode(z,p/'trace.npz',q,gx,True)
            rows.append(dict(day=day,arm=d.name,length=length,rid=q.rid,over100=q.over100,open_return=q.open_return,orders=q.orders,real_seconds=q.duration_s,real_end=q.soc_end,real_low=q.soc_end<20,**a))
r=pd.DataFrame(rows);assert not r.duplicated(['rid','length']).any()
stats=[]
for k,g in r.groupby('day'):
    x=g[g.completed].groupby('rid')
    ids=x.size();ids=ids[ids==2].index
    assert x.kg.agg(lambda y:y.max()-y.min()).max()<1.e-5
    for label,u in [('all',g),('closed_up_to100',g[~g.open_return&~g.over100]),('paired',g[g.rid.isin(ids)])]:
        for d,t in u.groupby('arm'):
            y=t[t.completed];e=y.end_error.abs();low=y.real_low;pred=y.sim_end<20.
            stats.append(dict(day=k,group=label,arm=d,n=len(t),orders=t.orders.sum(),done=len(y),delivered=t.delivered.sum(),failures=json.dumps(t[~t.completed].reason.value_counts().to_dict()),real_low=t.real_low.sum(),unscored_low=t.real_low.sum()-low.sum(),miss=(low&~pred).sum(),fp=(~low&pred).sum(),bias=y.end_error.mean(),mae=e.mean(),p90=e.quantile(.9),wape=100*y.dt.abs().sum()/y.real_seconds.sum() if len(y) else np.nan,wh=y.wh.sum(),kg=y.kg.sum(),seconds=y.seconds.sum()))
h=pd.DataFrame(stats)
r.to_csv('other_sorties.csv',index=False);h.to_csv('other_scores.csv',index=False)
print(h.query("group!='closed_up_to100'")[['arm','group','n','done','delivered','unscored_low','miss','mae','wape','wh']].round(2).to_string(index=False))

