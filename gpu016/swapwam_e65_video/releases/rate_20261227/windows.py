"""Time-accounting only. Segment boundaries and after-the-fact site matching are not inputs to the policy."""
from pathlib import Path
import json,hashlib,os
import pandas as pd,numpy as np
os.chdir(Path(__file__).resolve().parent)
raw=Path('../inputs/yu.parquet')
assert __debug__ and hashlib.sha256(raw.read_bytes()).hexdigest()==json.loads(Path('../E68/independent/approved_source.json').read_text())['sha256']
e=pd.read_csv('anomaly/local_actions.csv')
d=pd.read_parquet(raw,columns='rid t_s soc_pct vxy vup rel_h_m load_kg'.split(),filters=[('rid','in',list(e.rid.unique()))]).sort_values(['rid','t_s'])
f=pd.read_csv('../telemetry/trips_checked.csv')
out=[]
for rid,g in e.groupby('rid'):
    z=d[d.rid==rid].reset_index(drop=True);s=z.soc_pct.to_numpy()
    trs=f[f.rid==rid]
    mask=np.zeros(len(z),bool);busy=mask.copy()
    for k in trs.itertuples():busy[k.hook_i:k.drop_i]=True
    for x in g.sort_values('first').itertuples():
        a=round(x.first*10);b=round(x.release*10)
        assert a<b and not mask[a:b].any() and abs(z.t_s[a]-x.first)<.001 and abs(z.t_s[b]-x.release)<.001
        mask[a:b]=1
        v=z.iloc[a:b]
        n=(trs.drop_i<=a).sum()
        out.append(dict(rid=rid,day=x.day,order=n,region=x.revised,when=x.relationship,
          start=x.first,end=x.release,seconds=(b-a)/10,pp=s[a]-s[b],high=(v.load_kg>=40).sum()*.1,
          overlap=busy[a:b].sum()*.1,prior_gap=(x.first-trs.drop_s.iloc[n-1]) if n else None,
          forward_gap=(trs.hook_s.iloc[n]-x.release) if n<len(trs) else None,
          q=v.load_kg.median(),path=v.vxy.sum()/10,dz=v.rel_h_m.max()-v.rel_h_m.min(),final=s[-1],low=s[-1]<20))
    assert abs(sum(v['pp'] for v in out if v['rid']==rid)+np.diff(s)[mask[:-1]].sum())<1e-7
a=pd.DataFrame(out);assert len(a)==175
a.to_csv('event_windows.csv',index=False,float_format='%.4f')
v=a.groupby(['day','region']).agg(n=('rid','size'),flights=('rid','nunique'),sec=('seconds','sum'),p50=('seconds','median'),p90=('seconds',lambda x:x.quantile(.9)),pp=('pp','sum'),overlap=('overlap','sum'),high=('high','sum'))
v.to_csv('window_stats.csv',float_format='%.4f');print(v.round(2))
print(a[a.day.str.endswith(('08','25'))].sort_values('pp',ascending=False).head(7).round(1).to_string(index=False))
print(a[a.day.str.endswith(('08','25'))].groupby(['region','when']).agg(n=('rid','size'),pp=('pp','sum'),t=('seconds','sum')))

