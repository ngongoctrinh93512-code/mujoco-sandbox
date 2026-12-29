"""Independent height check; field contrast only, no controller targets or labels."""
from pathlib import Path
import os,json,pandas as pd,numpy as np,rasterio
from scipy.ndimage import map_coordinates
from scipy.optimize import linear_sum_assignment
from concurrent.futures import ProcessPoolExecutor
import pyarrow.parquet as pq
BASE=Path('/data/dji_agras_db_20261219')
RAD=BASE/'downward_radar_agl'
OUT=Path('work_yu')
VRT='/data/nanping_tea_v2_20261206/dem/nanping_cop30.vrt'
FIELDS='rid t_s lat lon rel_h_m vxy load_kg'.split()
N_WORKERS=int(os.environ.get('N_WORKERS','10'))

def population():
    q=pd.read_parquet(OUT/'qc.parquet')[['rid','eligible','gps_cross_qc_pass']]
    y=pd.read_parquet('work_irl/yu.parquet').merge(q,validate='1:1')
    y=y[y.eligible&y.gps_cross_qc_pass&y.dist.notna()].copy()
    n=pd.read_parquet('work_irl/nation.parquet').merge(pd.read_parquet(OUT/'frozen.parquet'),on='rid',validate='1:1')
    n=n[n.gps_cross_qc_pass.eq(True)&n.dist.notna()].copy()
    n=n.merge(pd.read_parquet(BASE/'tables/flights_index.parquet',columns=['rid','parquet_shard']),on='rid',validate='1:1')
    n=n.merge(pd.read_parquet(RAD/'lift_radar_agl_index.parquet',columns=['rid','dem_source']),on='rid',validate='1:1')
    n=n[~n.owner_hash.isin((OUT/'exclude.txt').read_text().splitlines())]
    return y,n

def pairs(y,n,terrain=False,strict=False):
    # Hard calipers, then max-cardinality minimum squared cost, no replacement.
    def dif(k):
        return y[k].to_numpy()[:,None]-n[k].to_numpy()
    dl=np.log(y.dist.to_numpy()[:,None]/n.dist.to_numpy())/np.log(1.2)
    D=[dl,dif('dz')/20,dif('netload')/15]
    if terrain:D.extend([dif('bend')/10,dif('rough')/10])
    if strict:D=[D[0]*np.log(1.2)/np.log(1.15),D[1]*2,D[2]*2,*D[3:]]
    val=(dif('outbound')==0)
    for d in D:val&=np.abs(d)<=1
    cost=np.where(val,sum(d*d for d in D),1e8)
    a,b=linear_sum_assignment(np.c_[cost,np.full((len(y),len(y)),1e5)])
    k=b<len(n)
    return y.iloc[a[k]].reset_index(drop=True),n.iloc[b[k]].reset_index(drop=True)

def metric(q,meta,mode):
    rid=q.rid.iat[0]
    lat,lon,h,v,kg=q[['lat','lon','rel_h_m','vxy','load_kg']].to_numpy(float).T
    d=np.hypot((lat-lat[0])*110900,(lon-lon[0])*111320*np.cos(np.deg2rad(lat[0])))
    f=d/meta.dist
    # f11.3 refers to takeoff. Never subtract the first nonmissing sample, which may be airborne.
    valid=(f>=.20)&(f<=.80)&(v>=2)&np.isfinite(h+kg)
    low=valid&(kg<=min(meta.empty+10,meta.loaded-10))
    high=valid&(kg>=max(meta.empty+15,meta.loaded-12))
    if min(low.sum(),high.sum())<20:return
    rec={'rid':rid}
    if mode=='terrain':
        x=(lon-tf.c)/tf.a-.5;y=(lat-tf.f)/tf.e-.5
        z=map_coordinates(arr,[y,x],order=1,cval=np.nan,prefilter=False)
        if not np.isfinite(z[0]) or not 1<=z[0]<=4000:return
        z[(z<1)|(z>4000)]=np.nan
        agl=h+z[0]-z
        endpoint=z[f>=.95]
        if np.isfinite(endpoint).sum()<5:return
        residual=(z-z[0]-f*(np.nanmedian(endpoint)-z[0]))[valid]
        rec.update(bend=np.nanmedian(residual),rough=np.nanpercentile(residual,90)-np.nanpercentile(residual,10))
    elif mode=='yu':
        flag=q.f14_agl_src.to_numpy()
        agl=q.f12_raw_agl_m.to_numpy(float)
        raw=flag>=0
        agl[flag!=6]=np.nan
    else:
        flag=q.radar_source_flag.to_numpy()
        agl=q.radar_alt_clean_m.to_numpy(float)
        raw=np.ones(len(q),bool)
        agl[flag!=0]=np.nan
    if mode!='terrain':agl[(agl<.1)|(agl>59.3+1e-4)]=np.nan
    for k,mask in [('L',high),('E',low)]:
        if mode!='terrain':mask=mask&raw
        if mask.sum()<10:return
        a=agl[mask];good=np.isfinite(a)
        rec[k+'_cov']=good.mean()
        rec[k+'_h']=np.nanmedian(a) if good.sum()>=10 else np.nan
        rec[k+'_h90']=np.nanpercentile(a,90) if good.sum()>=10 else np.nan
        rec[k+'_near']=np.mean(a[good]<15) if good.any() else np.nan
        if mode=='yu':rec[k+'_f8']=np.mean(flag[mask]==8)
    rec['diff']=rec['L_h']-rec['E_h']
    return rec

def extract(job):
    p,m,mode=job
    if m.empty:return []
    extra={'terrain':[],'yu':['f14_agl_src','f12_raw_agl_m'],'national':['radar_alt_clean_m','radar_source_flag']}[mode]
    f=pd.read_parquet(p,columns=FIELDS+extra,filters=[('rid','in',list(m.rid))],use_threads=False)
    lookup={z.rid:z for z in m.itertuples()}
    result=[]
    for rid,q in f.groupby('rid',sort=False):
        b=metric(q,lookup[rid],mode)
        if b is not None:result.append(b)
    return result

def produce(y,n):
    global arr,tf
    with rasterio.open(VRT) as ds:
        arr=ds.read(1);tf=ds.transform
    cn=n[n.dem_source.str.match(r'Cop30_N2[678]E11[6789]')]
    yu=RAD/'pilot_A0068_2026_lift_10hz_native_f12_f14.parquet'
    for kind,jobs in [
        ('terrain',[(yu,y,'terrain')]+[(BASE/'tables'/p,t,'terrain') for p,t in cn.groupby('parquet_shard')]),
        ('radar',[(yu,y,'yu')]+[(RAD/(p+'_10hz_radar_agl.parquet'),n,'national') for p in ('expert','scenes20')])]:
        print('start',kind,len(jobs),flush=True)
        rows=[]
        with ProcessPoolExecutor(max_workers=min(N_WORKERS,len(jobs))) as pool:
            for j,res in enumerate(pool.map(extract,jobs)):
                rows.extend(res)
                if (j+1)%10==0 or j+1==len(jobs):print(kind,j+1,'of',len(jobs),len(rows),flush=True)
        f=pd.DataFrame(rows)
        assert f.rid.is_unique
        f.to_parquet(OUT/(kind+'.parquet'),index=False)

def summarize(y,n):
    rows=[]
    for kind in ['terrain','radar']:
        z=pd.read_parquet(OUT/(kind+'.parquet'))
        for label,cov,terrain in ([('basic',.9,False),('terrain_matched',.9,True),('exclude_details',.9,True),('strict',.9,True),('pre_december',.9,True)] if kind=='terrain' else [('all_lock_rates',0,False),('both_lock80',.8,False)]):
            keep=z[(z.L_cov>=cov)&(z.E_cov>=cov)]
            a=y.merge(keep,on='rid',validate='1:1')
            b=n.merge(keep,on='rid',validate='1:1')
            if label in ('exclude_details','strict','pre_december'):b=b[b.owner_hash.ne('details')]
            if label=='pre_december':
                a=a[a.work_date<'2026-12-01']
                b=b[b.work_date<'2026-12-01']
            print(kind,label,'available',len(a),len(b),flush=True)
            u,v=pairs(a,b,terrain,label=='strict')
            for direction in [-1,0,1]:
                idx=(u.outbound==direction) if direction!=-1 else np.ones(len(u),bool)
                r,s=u[idx],v[idx]
                if not len(r):continue
                for name in ['dist','dz','netload','L_cov','E_cov','L_h','E_h','diff','L_h90','E_h90','L_excess','E_excess']+(['bend','rough'] if kind=='terrain' else ['L_f8','E_f8']):
                    mask=r[name].notna()&s[name].notna() if not name.endswith('f8') else r[name].notna()
                    ar,bs=r[mask],s[mask]
                    if not len(ar):continue
                    deltas=ar[name]-bs[name]
                    days=deltas.groupby(ar.work_date).mean()
                    omit=deltas.groupby(bs.account_fe).agg(['sum','size'])
                    loo=(deltas.sum()-omit['sum'])/(len(deltas)-omit['size']).replace(0,np.nan) if deltas.notna().any() else pd.Series(dtype=float)
                    rows.append(dict(kind=kind,scenario=label,direction=direction,metric=name,n=len(ar),days=ar.work_date.nunique(),control_days=bs.work_date.nunique(),accounts=bs.account_fe.nunique(),pilot_keys=bs.pilot_fe.nunique(),yu_mean=ar[name].mean(),ctrl_mean=bs[name].mean(),mean_diff=deltas.mean(),median_diff=deltas.median() if deltas.notna().any() else np.nan,omit_min=loo.min(),omit_max=loo.max(),day_equal=days.mean(),day_low=days.min(),day_high=days.max()))
    pd.DataFrame(rows).to_csv(OUT/'height_summary.csv',float_format='%.6f',index=False)

if __name__=='__main__':
    os.umask(0o077)
    y,n=population()
    if not os.environ.get('SUMMARY_ONLY'):produce(y,n)
    summarize(y,n)
