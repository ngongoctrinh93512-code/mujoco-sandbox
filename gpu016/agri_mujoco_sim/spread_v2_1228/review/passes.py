"""Consecutive active-pass spacing, using local tangent XY, across both telemetry stores."""
from spatial import *
import hashlib
def worker(path):
    cols='rid t_s local_x_m local_y_m vxy spread_on swath_m spread_valve spread_rate radar_alt_m hopper_g'.split()
    d=pq.read_table(path,columns=cols,use_threads=False).to_pandas()
    out=[];quality=[]
    for rid,g in d.groupby('rid',sort=False):
        k=hashlib.sha256(rid.encode()).hexdigest()[:16]
        xy=g[['local_x_m','local_y_m']].to_numpy(float)
        gate=g.spread_on.to_numpy()==1; t=g.t_s.to_numpy()
        on=g.loc[gate,cols[6:]].to_numpy(float)
        if not len(on):continue
        def med(z):
            finite=z[np.isfinite(z)]
            return float(np.median(finite)) if len(finite) else np.nan
        quality.append([k,len(on),*(med(s) for s in on.T),*np.isfinite(on).sum(axis=0)])
        bounds=np.flatnonzero(np.diff(np.r_[0,gate,0])).reshape(-1,2)
        last=None
        for i,j in bounds:
            old=last; last=None
            if j-i<20: continue
            z=xy[i:j]; w=z[-1]-z[0]; L=np.linalg.norm(w)
            if L<25 or not np.isfinite(L):continue
            u=w/L; n=np.array([-u[1],u[0]])
            if np.std(z@n)>1.0:continue
            last=(z,u,t[j-1])
            if old is None:continue
            a,b,h=old
            if u@b>-.984807753 or not 0<t[i]-h<=15:continue
            A=a@u;B=z@u
            lo=max(A.min(),B.min());hi=min(A.max(),B.max())
            if hi-lo<15: continue
            mask=(A>=lo)&(A<=hi);mask2=(B>=lo)&(B<=hi)
            if min(mask.sum(),mask2.sum())<8:continue
            span=abs(np.median(a[mask]@n)-np.median(z[mask2]@n))
            plan=med(g.swath_m.to_numpy()[i:j])
            if np.isfinite(span) and 0<plan<=25:out.append([k,i,span,plan,span-plan,abs(span-plan)])
    return out,quality
if __name__=='__main__':
    files=[f for db in SOURCES for f in sorted((db/'trajectories_spread').glob('*.parquet'))]
    rows=[];q=[]
    with ProcessPoolExecutor(N) as pool:
        for i,(r,s) in enumerate(pool.map(worker,files)):
            rows.extend(r);q.extend(s)
            if i%12==0: print(i,len(rows),flush=True)
    a=pd.read_parquet('out/map_audit.parquet')
    a=a[a.keep][['fid','device','drone_type']]
    b=pd.DataFrame(rows,columns='fid frame measured setting diff absdiff'.split()).merge(a,on='fid')
    b.to_parquet('out/pass_pairs.parquet',index=False)
    f=b.groupby(['drone_type','fid'])[['measured','setting','diff','absdiff']].median()
    print(len(b),len(f),b.device.nunique())
    print(f.groupby(level=0).median().join(f.groupby(level=0).size().rename('n')))
    print(f.quantile([.1,.5,.9]))
    z=pd.DataFrame(q,columns='fid on setting auger disc radar load n_setting n_auger n_disc n_radar n_load'.split()).merge(a,on='fid')
    z.to_parquet('out/channels.parquet',index=False)
    print(z.groupby('drone_type')[['setting','auger','disc','radar','load']].median())
