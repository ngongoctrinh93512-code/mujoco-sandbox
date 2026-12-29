"""Prediction reference only. An old trajectory is not a feasible control policy."""
import pandas as pd,numpy as np,json,hashlib
from pathlib import Path
R=Path('..');src=R/'inputs/yu.parquet'
assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((R/'E68/independent/approved_source.json').read_text())['sha256']
e=pd.read_csv(R/'E99/events99.csv').merge(pd.read_csv(R/'E73/anomaly/events.csv').query('kind=="transport"')[['rid','seq','start','end']],left_on=['case','seq'],right_on=['rid','seq'],validate='1:1')
raw=pd.read_parquet(src,columns=['rid','t_s','rel_h_m','vxy','vup'],filters=[('rid','in',list(e.case.unique()))])
d={i:x.sort_values('t_s') for i,x in raw.groupby("rid")}
tr={};spans={}
for r in e.itertuples():
    v=d[r.case].iloc[round(10*r.start):round(10*r.start)+121]
    if len(v)!=121 or r.end-r.start<12:continue
    assert abs(v.t_s.iloc[0]-r.start)<.001 and abs(v.t_s.iloc[-1]-r.start-12)<.001
    y=v[['rel_h_m','vxy','vup']].to_numpy(float)
    y[:,0]-=y[0,0]
    assert np.isfinite(y).all()
    tr[r.key]=y;spans[r.key]=[r.begin,r.finished]
first=e[e.seq==1].set_index('case')
allflights=e.drop_duplicates('case').set_index('case')
selected=pd.read_csv(R/'E85/base/run/jobs.csv').case.tolist()
actual=pd.read_csv('actual107.csv')
out=[]
for case,q in first.iterrows():
    if q.day not in [8,25] or q.key not in tr:continue
    a=allflights[(allflights.day.isin([7,8] if q.day==8 else [22,25]))&(allflights.finished<q.begin)]
    history=a.sort_values('finished',ascending=False).index[:5]
    assert len(history)==5
    groups=[]
    for c in history:
        keys=[r.key for r in e[e.case==c].sort_values('seq').itertuples() if r.key in tr]
        assert keys and max(spans[j][1] for j in keys)<q.begin
        groups.append(np.median([tr[j] for j in keys],axis=0))
    last=e[e.case==history[0]].sort_values('seq').key.iloc[-1];assert last in tr
    now=tr[q.key]
    if case in set(actual.case):assert np.allclose(now,actual[actual.case==case][['z','v','vz']],atol=1.e-5)
    for label,model in [('previous',tr[last]),('recent5',np.median(groups,axis=0))]:
        for title,mask in [('initial',slice(0,31)),('climb',slice(31,61)),('departure',slice(61,121)),('total',slice(None))]:
            row=dict(case=case,day=q.day,source=last,lead=q.begin-spans[last][1],arm=label,window=title,paired=int(case in set(actual.case)),group='late' if case in selected[30:] else ('early' if case in selected else 'outside'))
            for k,err in zip(['z','v','vz'],np.mean(np.abs(now[mask]-model[mask]),axis=0)):row[k+'_mae']=err
            out.append(row)
res=pd.DataFrame(out);assert res.paired.sum()==46*8
res.to_csv('prior110.csv',index=False)
print(res.query("window=='total'").groupby('day').case.nunique())
print(res[res.paired==1].groupby(['arm','window'])[['z_mae','v_mae','vz_mae']].mean().round(3))
