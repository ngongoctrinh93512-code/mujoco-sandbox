"""Prequential echo evaluation, relative times and anonymous summaries only."""
from pathlib import Path
import os,hashlib,json,sys
import pandas as pd,numpy as np
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
R=Path('..');workers=int(os.getenv('N_WORKERS','10'))
source=R/'inputs/yu.parquet'
assert hashlib.sha256(source.read_bytes()).hexdigest()==json.loads((R/'E68/independent/approved_source.json').read_text())['sha256']
events=pd.read_csv(R/'E99/events99.csv')[['key','case','seq','begin','finished','day']]
events=events.merge(pd.read_csv(R/'E73/anomaly/events.csv').query('kind=="transport"')[['rid','seq','start','end']],left_on=['case','seq'],right_on=['rid','seq'],validate='1:1')
assert len(events)==666 and events.case.nunique()==196
cols='rid t_s lon lat local_x_m local_y_m rel_h_m f14_agl_src f12_raw_agl_m radar_mmwave_clean_m dem_ground_m vxy'.split()
raw=pd.read_parquet(source,columns=cols,filters=[('rid','in',list(events.case.unique()))],use_threads=False)
assert len(raw)==896206
frames={i:r.sort_values('t_s')[cols[1:]].to_numpy(float) for i,r in raw.groupby('rid')}
times={i:(r.day,r.begin,r.finished) for i,r in events.drop_duplicates('case').set_index('case').iterrows()}
def inventory(c):
    day,begin,finished=times[c]
    t,lo,la,x,y,h,f,a,clean,z,v=frames[c].T
    ref=refs[day]
    p=np.c_[(lo-ref[0])*111320*np.cos(np.radians(ref[1])),(la-ref[1])*111320]
    assert np.isfinite(p).all() and np.isfinite(z[0]) and abs(finished-begin-t[-1])<.01
    good=(f==6)&(a>=.1)&(a<=59.3)&np.isfinite(a+z+h+clean)
    obs=h-a-(z-z[0])
    result=[];used=np.zeros(len(t),bool);phase=np.zeros(len(t),int)
    last=-1;seq=0
    for ev in events[events.case==c].sort_values('seq').itertuples():
        l,j=round(ev.start*10),round(ev.end*10)
        assert l>last and j>l and abs(t[l]-ev.start)<.001 and abs(t[j]-ev.end)<.001
        hook=np.hypot(x-x[l],y-y[l])<10
        low=np.hypot(x-x[j],y-y[j])<10
        assert not (hook&low).any()
        for k,ix in [(1,np.arange(l,j+1)),(0,np.arange(last+1,l) if ev.seq==seq+1 else np.array([],int))]:
            if not len(ix):continue
            assert not used[ix].any()
            used[ix]=True;phase[ix]=k
            for region,m in [('hook',hook),('low',low),('moving',(~hook)&(~low)&(v>=2.))]:
                q=ix[m[ix]]
                if len(q):result.append((ev.key,k,region,q))
        last=j;seq=ev.seq
    stores=[]
    for k in range(2):
        ok=good&used&(phase==k)
        if not np.any(ok):stores.append(None);continue
        d=pd.DataFrame(dict(x=p[ok,0],y=p[ok,1],r=obs[ok]))
        g=d.groupby([np.floor(d.x/5).astype(int).rename('u'),np.floor(d.y/5).astype(int).rename('v')])
        cells=g.median()[g.size()>=2]
        stores.append((cKDTree(cells[['x','y']].to_numpy()),cells.r.to_numpy()) if len(cells) else None)
    return p,obs,good,a,result,stores
refs={}
for earlier,later in [(7,8),(22,25)]:
    x=next(i for i in times if times[i][0]==earlier)
    refs[earlier]=refs[later]=frames[x][0,1:3]
names=list(times)
with ThreadPoolExecutor(max_workers=workers) as pool:cache=dict(zip(names,pool.map(inventory,names)))
print('history',len(names),'ready',flush=True)
