"""Read-only 10 Hz inventory, unit cross-check and isolated gate transitions."""
import os, hashlib, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
DB=Path('/data/dji_agras_db_20261219/tables')
OUT=Path('out')
N_WORKERS=int(os.getenv('N_WORKERS','10'))
def digest(s):
    return hashlib.sha256(str(s).encode()).hexdigest()
def index():
    df=pd.read_parquet(DB/'flights_index.parquet',filters=[('op_bucket','=','spread')])
    assert df.rid.is_unique and not df.owner_hash.isna().any()
    df['fid']=df.rid.map(lambda x:digest(x)[:16])
    df['account']=df.owner_hash.map(lambda x:digest(x)[:12])
    df['fold']=df.account.map(lambda s:int(s,16)%5)
    assert df.fid.is_unique
    return df.set_index('rid')
def groups(path):
    cols='rid t_s spread_on disc_rpm spread_rate spread_valve hopper_g vxy swath_m radar_alt_m'.split()
    d=pq.read_table(DB/path,columns=cols,use_threads=False).to_pandas()
    for rid,g in d.groupby('rid',sort=False):
        yield rid,g
def series(g):
    t=g.t_s.to_numpy(float)
    on=g.spread_on.to_numpy()==1
    flow=np.nan_to_num(g.disc_rpm.to_numpy(float),nan=0.)*.001
    h=g.hopper_g.to_numpy(float)*.001
    return t,on,flow,h
def scan(path):
    rows=[]; events=[]; checks=[]
    for rid,g in groups(path):
        t,on,q,h=series(g)
        fid=digest(rid)[:16]
        if rid in old:
            z=old[rid]
            a=np.rint(t*10).astype(int); b=np.rint(z.t_s.to_numpy()*10).astype(int)
            if np.array_equal(a,b):
                for k,m,scale in [('spread_rate','disc_or_nozzle_rpm',1),('disc_rpm','flow_raw',1),('spread_valve','auger_or_pump_rpm',1),('hopper_g','remain_kg',.001)]:
                    x=g[k].to_numpy(float)*scale; y=z[m].to_numpy(float)
                    valid=np.isfinite(x)&np.isfinite(y)
                    checks.append((fid,k,m,valid.sum(),np.sum(valid & (np.abs(x-y)<.0001)),np.sum(np.isfinite(x)!=np.isfinite(y))))
        dt=np.diff(t,prepend=t[0])
        reason='ok'
        if len(t)<300 or not np.all((dt[1:]>.09)&(dt[1:]<.11)): reason='clock_or_short'
        elif on[:15].any() or on[-15:].any() or on.sum()<50: reason='gate_window'
        elif min(np.isfinite(h[:15]).sum(),np.isfinite(h[-15:]).sum())<10: reason='scale_missing'
        elif not (5<=np.nanmedian(h[:15])-np.nanmedian(h[-15:])<=120): reason='scale_delta'
        elif np.dot(q,dt)<1 or q.max()>20 or q.min()<0: reason='flow_missing_or_range'
        valid=on & (q>0)
        med=lambda a:np.nanmedian(a) if np.isfinite(a).any() else np.nan
        rows.append((fid,len(t),reason,med(h[:15]),med(h[-15:]),np.dot(q,dt),np.dot(q*on,dt),on.sum(),valid.sum(),
                     med(g.spread_rate.to_numpy()[on]),med(g.vxy.to_numpy()[on]),med(g.swath_m.to_numpy()[on]),med(g.radar_alt_m.to_numpy()[on])))
        if reason!='ok': continue
        # Isolated transitions: stable on plateau >=3 s and off >=2 s.
        for i in np.flatnonzero(np.diff(on))+1:
            rise=on[i]
            l,r=(20,30) if rise else (30,20)
            if i<l or i+r>len(t) or (on[i-l:i]==rise).any() or (on[i:i+r]!=rise).any(): continue
            pre=q[i+20:i+30] if rise else q[i-30:i-20]
            base=np.median(pre)
            if base<.15 or np.std(pre)>.35*base: continue
            curve=q[i-5:i+20]/base
            events.append((fid,'rise' if rise else 'fall',i,base,*curve))
    return rows,events,checks
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    idx=index()
    old=dict(list(pd.read_parquet('../data_10hz/spread_10hz_trajectories.parquet').groupby('record_id')))
    files=sorted(idx.parquet_shard.unique())
    R=[]; E=[]; C=[]
    with ProcessPoolExecutor(N_WORKERS) as pool:
        for i,(rows,ev,checks) in enumerate(pool.map(scan,files)):
            R.extend(rows); E.extend(ev); C.extend(checks)
            if i%10==0: print(i+1,len(files),len(R),len(E),flush=True)
    a=pd.DataFrame(R,columns='fid n reason start end raw active_raw on_frames flow_frames rpm speed swath radar'.split())
    b=idx['fid account fold drone_type gps_cross_qc_pass n_frames'.split()].merge(a,on='fid',validate='1:1')
    assert len(b)==len(idx) and (b.n_frames==b.n).all()
    b.to_parquet(OUT/'inventory.parquet',index=False)
    pd.DataFrame(E,columns=['fid','edge','frame','plateau']+[f't{i}' for i in range(-5,20)]).to_parquet(OUT/'edges.parquet',index=False)
    c=pd.DataFrame(C,columns=['fid','database','legacy','both','match','one_missing'])
    c.merge(b[['fid','drone_type']]).groupby(['drone_type','database','legacy']).agg({'fid':'size','both':'sum','match':'sum','one_missing':'sum'}).to_csv(OUT/'fields.csv')
    print(b.groupby(['drone_type','reason']).size().unstack(),flush=True)
    print((OUT/'fields.csv').read_text(),flush=True)
