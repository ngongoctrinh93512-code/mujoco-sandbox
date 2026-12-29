"""Offline only. Departure gates relative to detected hook, projected onto actual loaded axis."""
import pandas as pd,numpy as np,json,hashlib
from pathlib import Path
R=Path('..')
src=R/'inputs/yu.parquet'
assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((R/'E68/independent/approved_source.json').read_text())['sha256']
truth=pd.read_csv(R/'E85/truth81.csv').set_index('case')
raw=pd.read_parquet(src,columns='rid t_s local_x_m local_y_m rel_h_m vxy mode'.split(),filters=[('rid','in',list(truth.index))])
records=[]
for i,p in raw.groupby('rid'):
    q=p.sort_values('t_s');t,x,y,z,v,mode=q.iloc[:,1:].to_numpy(float).T
    u,w=truth.loc[i,['h','d']]
    b,e=round(u*10),round(w*10)
    assert abs(t[b]-u)<.001 and abs(t[e]-w)<.001
    xy=np.c_[x,y];a=xy[e]-xy[b]
    dist=(xy-xy[b])@(a/np.linalg.norm(a))
    row=dict(case=i,mode=truth.loc[i,'mode'])
    for g in (2,5,10,20,40,80):
        n=np.flatnonzero((t>t[b])&(dist>=g))[0];assert n<e
        for j,val in enumerate((t[n]-t[b],v[n],z[n]-z[b])):
            assert np.isfinite(val)
            row['tvz'[j]+str(g)]=val
    records.append(row)
assert len(records)==len(truth)==46
pd.DataFrame(records).to_csv('real106.csv',index=False)
