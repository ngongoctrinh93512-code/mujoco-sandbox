from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
import pandas as pd
import os
os.chdir(Path(__file__).parent)
r=Path('../../E64/routes')
p=pd.read_csv(r/'progress_profiles.csv')
l=pd.read_csv(r/'leg_support.csv').query("phase in ['heavy','light']").copy()
l=l.merge(pd.read_csv('../../inputs/start.csv'),how='left',on='rid',validate='m:1')
assert len(l)==1145 and l.start_ts_ms.notna().all()
t=pq.read_table('../../inputs/yu.parquet',columns=['rid','t_s','lat','lon','mode','local_x_m','local_y_m'],filters=[('work_date','>=','2026-12-01')],use_threads=False).to_pandas(use_threads=False)
t=dict(tuple(t.groupby('rid')))
m=[]
for q in l.itertuples():
    f=t[q.rid].iloc[q.begin_i:q.end_i+1]
    xy=f[['local_x_m','local_y_m']].values.astype(float)
    xy-=xy[0].copy()
    progress=xy@xy[-1]/np.dot(xy[-1],xy[-1])
    a,b=[np.flatnonzero(progress>=x)[0] for x in (.1,.9)]
    mode=f['mode'].iloc[a:b+1].mode()
    assert len(mode)>=1
    x=f[['lon','lat']].iloc[[0,-1]].values.astype(float)*[111320*np.cos(np.radians(28)),111320]
    m.append([q.start_ts_ms/1000+f.t_s.iloc[0].item(),q.start_ts_ms/1000+f.t_s.iloc[-1].item(),*x.flatten(),mode.iloc[0],len(mode)])
l[['start','end','x','y','u','v','modecode','ties']]=m
print('mode ties',sum(l.ties>1),'mode disagreement',sum(l.modecode!=l.mode50))
l=l.sort_values(['day','phase','start']).reset_index(drop=True)
k=['rid','phase','lap']
cols=['cross_m','z_start_m','z_chord_m','vxy']
v=p.pivot(index=k,columns='p',values=cols).reindex(pd.MultiIndex.from_frame(l[k]))
assert v.shape==(1145,36) and np.isfinite(v).all().all()
v=v.to_numpy().reshape(-1,4,9)
out=[]
for rad in (5,10,20):
    for (day,phase),g in l.groupby(['day','phase']):
        assert (g.start.values[1:]>=g.end.values[:-1]).all()
        n=0; epoch=0
        for i in g.index:
            xy=l.loc[i,['x','y','u','v']].values.astype(float).reshape(2,2)
            if not n or np.linalg.norm(xy-anchor,axis=1).max()>rad:
                anchor=xy;epoch+=1;n=0
            n+=1
            j=l.loc[i]
            diff=abs(v[i]-v[i-1]).mean(axis=1) if n>1 else [np.nan]*4
            out.append(dict(radius=rad,day=day,phase=phase,episode=epoch,turn=n,rid=j.rid,lap=j.lap,code=j.modecode,change=(int(j.modecode!=l.modecode[i-1]) if n>1 else np.nan),same_rid=(int(j.rid==l.rid[i-1]) if n>1 else np.nan),**dict(zip(cols,diff))))
df=pd.DataFrame(out)
ids=['radius','day','phase','episode']
df['size_n']=df.groupby(ids).turn.transform('max')
df['period']=pd.cut(df.turn,[0,1,4,7,1e4],labels=['start','early','later','rest']).astype(str)
df.to_csv('legs.csv',index=False,float_format='%.5f')
q=df.query("size_n>=7 and 2<=turn<=7")
q.groupby(ids+['period'])[cols+['change','same_rid']].mean().to_csv('windows.csv',float_format='%.5f')
def report(q,f):
    a=q.groupby(f)[cols+['change','same_rid']].mean()
    a['n']=q.groupby(f).size()
    return a
for name,f,s in [('sensitivity',['radius','period'],q),('days',['day','phase','period'],q.query('radius==10')),('mode',['phase','change'],df.query('radius==10 and turn>1')),('stable',['period'],q.query('radius==10 and change==0'))]:
    a=report(s,f)
    print(a.round(3).to_string())
    a.to_csv(name+'.csv',float_format='%.5f')
sub=q.query('radius==10').copy()
sub['anyswitch']=sub.groupby(ids).change.transform('max')
assert len(sub)==216 and len(sub.groupby(ids))==36
res=[]
for name,sub1 in [('all',sub),('no_mode_switch',sub.query('anyswitch==0')),('exclude_dec25_light',sub[~((sub.day=='2026-12-25')&(sub.phase=='light'))]),('heavy',sub[sub.phase=='heavy']),('light',sub[sub.phase=='light'])]:
    a=sub1.groupby(ids+['period'])[cols].mean().unstack()
    for c in cols:
        d=a[c].later-a[c].early
        res.append(dict(subset=name,metric=c,n=len(d),early=a[c].early.mean(),later=a[c].later.mean(),mean=d.mean(),median=d.median(),fell=(d<0).sum()))
a=pd.DataFrame(res)
print(a.round(3).to_string(index=False))
a.to_csv('paired.csv',index=False,float_format='%.5f')
