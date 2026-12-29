"""Extract offline endpoint summaries. No live policy imports or raw location exports."""
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
R=Path('..')
p=R/'inputs/yu.parquet'
assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((R/'E68/independent/approved_source.json').read_text())['sha256']
s=pd.read_csv(R/'E65/terminal_audit/screen.csv')
starts=pd.read_csv(R/'inputs/start.csv').set_index('rid').start_ts_ms/1000
ev=pd.read_csv(R/'E73/anomaly/events.csv').query("kind=='transport'").merge(s[['rid','order']])
cols='rid t_s rel_h_m f14_agl_src f12_raw_agl_m radar_mmwave_clean_m dem_ground_m true_agl_dem_m vxy'.split()
q=pd.read_parquet(p,columns=cols,filters=[('rid','in',list(s.rid))],use_threads=False)
assert len(q)==899946 and len(ev)==666
raw={i:r.sort_values('t_s')[cols[1:]].to_numpy(float) for i,r in q.groupby('rid')}
rows=[]
for e in ev.itertuples():
    t,z,src,f,clean,dem,est,v=raw[e.rid].T
    b,a=[round(x*10) for x in (e.start,e.end)]
    assert abs(t[b]-e.start)<1e-4 and abs(t[a]-e.end)<1e-4 and e.issued<=t[-1]+.1
    good=(src==6)&(f>=.1)&(f<=59.3)&np.isfinite(clean+dem+z+est)
    r=dict(key=e.rid+'.'+str(e.seq),case=e.rid,day=int(e.day[-2:]),order=e.order,seq=e.seq,begin=starts[e.rid]-starts.min(),finished=starts[e.rid]-starts.min()+t[-1],
        dem=dem[b]-dem[a],body=z[b]-z[a],low=z[a],hook=z[b])
    for tag,pre,post in [('central',6,6),('wide',12,12),('past',12,0)]:
        for k,ix in [('B',b),('A',a)]:
            j=np.arange(max(0,ix-pre),min(len(t),ix+post+1));j=j[good[j]]
            r[tag+k+'n']=len(j)
            r[tag+k]=np.median(z[j]-f[j]) if len(j)>=3 else np.nan
            r[tag+k+'err']=np.median(est[j]-f[j]) if len(j)>=3 else np.nan
            r[tag+k+'sd']=np.std(z[j]-f[j]) if len(j)>=3 else np.nan
        r[tag]=r[tag+'B']-r[tag+'A']
    rows.append(r)
d=pd.DataFrame(rows).sort_values(['begin','seq'])
assert d.key.nunique()==len(d)
d[['begin','finished']]-=d.begin.min()
d[['body','dem']].describe().to_csv('coverage99.csv')
d.to_csv('events99.csv',index=False)
hist=pd.read_csv(R/'E79/history/history.csv').set_index('rid')
order=pd.read_csv(R/'E85/base/run/jobs.csv').case.tolist()
labels=pd.read_csv(R/'E85/truth81.csv').set_index('case')
sim=pd.read_csv(R/'E97/onset97.csv').set_index('case')
idx=[]
for n,i in enumerate(order):
    source=hist.loc[i,'L'];current=d[d.case==i].iloc[0];old=d[d.key==source].iloc[0]
    assert current.begin>old.finished and abs(hist.loc[i,'dh']-old.dem)<.002,(source,hist.loc[i,'dh'],old.dem)
    meta=json.load(open(R/'E79/scene/world'/i/'scene_meta.json'))
    scene=meta['real_B'][2]-meta['real_A'][2]
    ok=i in sim.index
    if ok:assert abs(sim.loc[i,'real_start_z']-current.body)<.001
    idx.append(dict(case=i,group='early' if n<30 else 'late',sequence=n+1,source=source,event=current.key,ok=int(ok),scene=scene,sim=sim.loc[i,'sim_start_z'] if ok else np.nan))
pd.DataFrame(idx).to_csv('match99.csv',index=False)
print(d.groupby('day')[['body','dem','central','wide','past']].agg(['count','mean']).round(3).to_string())
print('done',len(d),len(idx),flush=True)
