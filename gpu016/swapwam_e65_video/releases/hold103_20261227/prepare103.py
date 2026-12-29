from gates103 import gates
from pathlib import Path
import pandas as pd,numpy as np,json,hashlib
R=Path('..')
src=R/'inputs/yu.parquet'
assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((R/'E68/independent/approved_source.json').read_text())['sha256']
tasks=pd.read_csv(R/'E85/base/run/jobs.csv').case.tolist()
end=pd.read_csv(R/'E73/anomaly/events.csv').query("kind=='transport' and seq==1").set_index('rid')
raw=pd.read_parquet(src,columns='rid t_s local_x_m local_y_m rel_h_m vxy vup mode'.split(),filters=[('rid','in',tasks)])
records=[]
for i,p in raw.groupby('rid'):
    u=end.loc[i].start
    q=p.sort_values('t_s');t,x,y,z,v,vz,mode=q.iloc[:,1:].to_numpy(float).T
    b=round(u*10);assert abs(t[b]-u)<.001
    xy=np.c_[x,y]
    ex=gates(t,xy,z,v,vz,xy[b],u)
    sub=gates(t[::10],xy[::10],z[::10],v[::10],vz[::10],xy[b],u)
    assert len(ex)==len(sub)==25 and np.isfinite(list(ex.values())).all()
    records.append(dict(case=i,code=int(mode[b]),**ex,**{'slow_'+k:w for k,w in sub.items()}))
d=pd.DataFrame(records)
assert len(d)==48
d.to_csv('actual103.csv',index=False)
for k in ('duration','t5','t20','v20','z20','v5','z5'):
    print(k,round(d[k].mean(),3),round((d[k]-d['slow_'+k]).abs().mean(),3))
print(d.code.value_counts())
