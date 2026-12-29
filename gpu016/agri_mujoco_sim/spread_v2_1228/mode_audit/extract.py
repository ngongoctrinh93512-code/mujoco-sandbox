import os,hashlib
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
root=Path(__file__).resolve().parent
db=root.parents[2]/'统一轨迹面板_20261001'
def worker(f):
    d=pq.read_table(f,columns='rid t_s spread_on mode spread_valve spread_rate swath_m vxy radar_alt_m'.split(),use_threads=False).to_pandas()
    fid=d.rid.to_numpy(); active=d.spread_on.to_numpy()==1
    a=d.spread_valve.to_numpy(float);rpm=d.spread_rate.to_numpy(float);mode=d['mode'].to_numpy()
    t=d.t_s.to_numpy(float);v=d.vxy.to_numpy(float);w=d.swath_m.to_numpy(float);h=d.radar_alt_m.to_numpy(float)
    bounds=np.r_[0,np.flatnonzero(fid[1:]!=fid[:-1])+1,len(t)]
    rows=[]
    def med(x):
        y=x[np.isfinite(x)]
        return np.median(y) if len(y) else np.nan
    for l,r in zip(bounds[:-1],bounds[1:]):
        key=hashlib.sha256(fid[l].encode()).hexdigest()[:16]
        b=active[l:r];z=mode[l:r][b];dt=np.diff(t[l:r],prepend=t[l])
        i=np.arange(r-l)
        running=b & ((i-np.maximum.accumulate(np.where(~b,i,-1)))>=21)
        idx=l+i[running];match=idx[(abs(v[idx]-7.5)<=.5)&(abs(h[idx]-4)<=.5)&(abs(w[idx]-6.4)<.051)]
        vals=[key,b.sum(),(z==1).sum(),(z==4).sum(),(z==-1).sum(),np.nansum(a[l:r]*dt),np.nansum(np.where(b,a[l:r],0.)*dt),np.isfinite(a[l:r][b]).sum(),med(v[l:r][b])]
        for j in [idx,match]:
            vals.extend([len(j),med(rpm[j]),med(a[j]),med(v[j]),med(h[j]),med(w[j])])
        rows.append(vals)
    return rows
if __name__=='__main__':
    paths=[p for name in ('16服务器回传_20261219*','余晓韦全量10Hz补采*') for p in sorted(next(db.glob(name+'/parquet_10hz/trajectories_spread')).glob('*.parquet'))]
    rows=[]
    with ProcessPoolExecutor(int(os.environ.get('N_WORKERS','10'))) as pool:
        for i,part in enumerate(pool.map(worker,paths)):
            rows.extend(part)
            if i%25==0:print('shards',i,'flights',len(rows),flush=True)
    d=pd.DataFrame(rows,columns='fid active manual auto missing rot rot_on r_count speed'.split()+[a+b for a in ['steady_','match_'] for b in ['n','rpm','auger','v','h','w']])
    assert d.fid.is_unique and len(d)==82853
    d.to_parquet(root/'frames.parquet',index=False)
    print(d[['active','manual','auto','missing']].sum())
