"""Access to real frames for scoring only. No absolute positions exported."""
import pandas as pd,numpy as np,json,hashlib
from pathlib import Path
R=Path('..')
src=R/'inputs/yu.parquet'
assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((R/'E68/independent/approved_source.json').read_text())['sha256']
truth=pd.read_csv(R/'E85/truth81.csv').set_index('case')
raw=pd.read_parquet(src,columns='rid t_s local_x_m local_y_m rel_h_m vxy vup mode load_kg f14_agl_src f12_raw_agl_m radar_mmwave_clean_m'.split(),filters=[('rid','in',list(truth.index))])
rows=[]
for i,p in raw.groupby('rid'):
    q=p.sort_values('t_s');t,x,y,z,v,vz,mode,kg,f,r,c=q.iloc[:,1:].to_numpy(float).T
    b=round(truth.loc[i,'h']*10);e=round(truth.loc[i,'d']*10)
    assert abs(t[b]-truth.loc[i,'h'])<.001 and abs(t[e]-truth.loc[i,'d'])<.001
    xy=np.c_[x,y];a=xy[e]-xy[b];s=(xy-xy[b])@(a/np.linalg.norm(a))
    for j in range(b,b+121):
        assert abs(t[j]-t[b]-(j-b)/10)<.001 and np.isfinite(v[j]+z[j]+vz[j]+s[j])
        good=f[j]==6 and .1<=r[j]<=59.3 and np.isfinite(c[j])
        rows.append(dict(case=i,tick=j-b,s=s[j],z=z[j]-z[b],v=v[j],vz=vz[j],kg=kg[j],code=mode[j],source=int(f[j]) if f[j]>=0 else -1,range_m=r[j] if good else None))
assert len(rows)==46*121
d=pd.DataFrame(rows);d.to_csv('actual107.csv',index=False)
print(d[d.tick<8].source.value_counts(),d.query('tick<8').range_m.notna().sum(),d.query('tick<8').dropna(subset=['range_m']).case.nunique())
print(d[d.tick.isin([0,10,20,30,40,50,60,80,100])].groupby('tick')[['s','z','v','vz','kg']].median().round(2))
