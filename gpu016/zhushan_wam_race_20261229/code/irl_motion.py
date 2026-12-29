"""Comparable flight profile features. Height is relative to the line joining
low operating heights at both endpoints, NEVER radar AGL or true clearance."""
import numpy as np
def profile(a,sim=False):
    t,x,y,h,v,w,load,soc=a.T
    dt=np.diff(t)
    if len(t)<80 or (dt<=0).any() or dt.max()>1 or t[-1]<15:return
    r=np.hypot(x-x[0],y-y[0]);d=np.quantile(r,.98)
    if not 60<=d<=3200:return
    f=r/d
    def floor(j):
        q=h[j & np.isfinite(h)]
        return np.percentile(q,15) if len(q)>=5 else np.nan
    ha= floor(f<=.09);hb=floor(f>=.91)
    if not np.isfinite(ha+hb):return
    if np.nanmax(np.abs(np.diff(h))[dt<=.3],initial=0)>7:return
    idx=np.where((f<=.2)|(f>=.8))[0]
    # Each accepted traverse passes BOTH the inner and outer gate.
    cross=np.flatnonzero(np.diff(f[idx]>.5))
    legs=[]
    for k in cross:
        lo,hi=idx[k],idx[k+1];u=slice(lo,hi+1)
        if hi-lo<6 or t[hi]-t[lo]>180:continue
        q=load[u];q=q[np.isfinite(q)]
        if not sim and len(q)<.65*(hi-lo):continue
        g=h[u]-ha-(hb-ha)*f[u]
        if np.isfinite(g).mean()<.85 or np.isfinite(v[u]).mean()<.9:continue
        if np.nanmedian(v[u])<2:continue
        legs.append((lo,hi,int(f[hi]>.5),np.median(q) if len(q) else 0,g))
    vals=[]
    for l,e in zip(legs[::2],legs[1::2]):
        if l[2]!=1 or e[2]!=0:continue
        if not sim and (abs(l[3]-e[3])<23 or min(l[3],e[3])>28 or not 30<=max(l[3],e[3])<=140):continue
        high,low=(e,l) if sim or e[3]>l[3] else (l,e)
        row=[high[2],high[3],low[3],t[e[0]]-t[l[1]],t[e[1]]-t[l[0]],(t[high[0]]+t[high[1]])/2]
        for p in (high,low):
            s,b,_,_,g=p;u=slice(s,b+1)
            row.extend([np.nanmedian(v[u]),np.nanmedian(g),np.nanmedian(np.abs(w[u])),t[b]-t[s],
                        np.nanpercentile(v[u],90),np.mean((np.abs(w[u])>=1.5)&(v[u]>=5)),
                        np.nanmedian(g[(f[u]>.4)&(f[u]<.6)])])
        vals.append(row)
    if not vals:return
    vals=np.array(vals)
    if vals[:,0].min()!=vals[:,0].max():return
    q=np.nanmedian(vals,axis=0)
    out=dict(dist=d,dz=(hb-ha)*(2*q[0]-1),outbound=int(q[0]),loaded=q[1],empty=q[2],
             netload=q[1]-q[2],turnB=q[3],round_gate=q[4],pairs=len(vals),
             cycle=np.median(np.diff(vals[:,5])) if len(vals)>1 else np.nan,
             end_soc=soc[np.isfinite(soc)][-1] if np.isfinite(soc).any() else np.nan,
             duration=t[-1]-t[0],slow_s=dt[(v[1:]<1)&(np.abs(w[1:])<.5)].sum())
    for off,k in [(6,'L'),(13,'E')]:
        for j,name in enumerate(['speed','excess','vertical','seconds','p90','joint','mid']):
            out[k+'_'+name]=q[off+j]
    return out

if __name__=='__main__':
    import os,pandas as pd,concurrent.futures as cf,sys,warnings,time
    from pathlib import Path
    warnings.filterwarnings('ignore',category=RuntimeWarning)
    r=Path('/data/dji_agras_db_20261219/tables')
    dest=Path('work_irl');dest.mkdir(exist_ok=True)
    cols='rid t_s local_x_m local_y_m rel_h_m vxy vup load_kg soc_pct'.split()
    def shard(z):
        path,idx=z
        df=pd.read_parquet(path,columns=cols,use_threads=False)
        df=df[df.rid.isin(idx.rid)]
        ix=pd.factorize(df.rid)[0]
        assert np.all(np.diff(ix)>=0)
        a=df[cols[1:]].to_numpy(dtype='float64')
        rows=[]
        for start,end in zip(b:=np.r_[0,np.where(np.diff(ix)!=0)[0]+1,len(ix)],b[1:]):
            if start==end:continue
            q=profile(a[start:end])
            if q:rows.append(dict(rid=df.rid.iat[start],**q))
        return pd.DataFrame(rows)
    if sys.argv[1]=='nation':
        d=pd.read_parquet(r/'flights_index.parquet')
        d=d[d.in_v2_lift_base.eq(True)&(d.duration_s>60)&d.drone_type.eq('T100S')&(d.n_load_laps>0)&(d.loaded_kg_median<=140)]
        assert len(d)==25979 and d.rid.is_unique
        ds=[(r/p,g[['rid']]) for p,g in d.groupby('parquet_shard')]
        print('shards',len(ds),'n',len(d),flush=True);t=time.time()
        frames=[]
        with cf.ProcessPoolExecutor(int(os.environ.get("N_WORKERS","10"))) as pool:
            for n,q in enumerate(pool.map(shard,ds),1):
                frames.append(q)
                if n%10==0 or n==len(ds):print(n,sum(map(len,frames)),round(time.time()-t,1),flush=True)
        d=d[['rid','owner_hash','work_date','start_ts_ms','gps_cross_qc_pass','n_load_laps','duration_s']].merge(pd.concat(frames),how='left',on='rid',validate='1:1')
        d.to_parquet(dest/'nation.parquet',index=False)
    else:
        p=Path('work_yu')
        d=pd.read_parquet(p/'index.parquet')
        q=shard((p/'frames.parquet',d))
        print('yu',len(d),'valid motions',len(q))
        d=d.merge(q,on='rid',validate='1:1',how='left')
        d.to_parquet(dest/'yu.parquet',index=False)

