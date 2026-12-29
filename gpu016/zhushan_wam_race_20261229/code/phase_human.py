"""Flight preferences learned only from national records outside the 20-scene overlay."""
import os,sys,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd,numpy as np,rasterio
from scipy.ndimage import map_coordinates
BASE=Path('/data/dji_agras_db_20261219')
RAD=BASE/'downward_radar_agl'
OUT=Path('phase_human')
N_WORKERS=int(os.environ.get('N_WORKERS','10'))
HOLD=['2026-12-08','2026-12-25']
FIELDS=['L_excess','E_excess','L_joint','E_joint','L_speed','E_speed','gap']
PROBE='site dist dz span rough'.split()

def read_sites():
    t=pd.read_csv('irl_policy/actions.csv',usecols=PROBE).drop_duplicates()
    c=pd.read_csv('behavior/context.csv',usecols=['site','ref_n','ref_pilots'])
    assert len(t)==20 and set(t.site)==set(c.site)
    return t.merge(c,on='site',validate='1:1')

def endpoints(job):
    path,rids=job
    a=pd.read_parquet(BASE/'tables'/path,columns=['rid','lat','lon','local_x_m','local_y_m'],filters=[('rid','in',rids)],use_threads=False)
    rows=[]
    for rid,f in a.groupby('rid',sort=False):
        x,y,lat,lon=f[['local_x_m','local_y_m','lat','lon']].to_numpy(dtype=float).T
        d=np.hypot(x-x[0],y-y[0])
        far=d>=np.quantile(d,.98)
        rows.append((rid,lon[0],lat[0],np.median(lon[far]),np.median(lat[far])))
    return rows

def dem(source):
    if source=='FABDEM_pingshan':
        return Path('/data/bamboo_econ_20261103/dem/FABDEM_pingshan.tif')
    lat=int(source[7:9]);lon=int(source[10:])
    if lon<=104:
        return Path(f'/data/bamboo_econ_20261103/dem/Cop30_N{lat}_00_E{lon}_00.tif')
    base='nanping_tea_v2_20261206' if lat>=26 else 'quanzhou_alphaearth_20261204'
    return Path(f'/data/{base}/dem/Copernicus_DSM_COG_10_N{lat}_00_E{lon}_00_DEM.tif')

def terrain(f):
    path=dem(f.dem_source.iat[0])
    with rasterio.open(path) as ds:
        tf=ds.transform
        assert ds.crs.to_epsg()==4326 and tf.b==tf.d==0
        z=ds.read(1).astype(np.float32)
        if ds.nodata is not None:z[z==ds.nodata]=np.nan
    alpha=np.linspace(0,1,51)
    def proj(a,b):return a.to_numpy()[:,None]*(1-alpha)+b.to_numpy()[:,None]*alpha
    X=(proj(f.x0,f.x1)-tf.c)/tf.a-.5
    Y=(proj(f.y0,f.y1)-tf.f)/tf.e-.5
    h=map_coordinates(z,[Y,X],order=1,prefilter=False,cval=np.nan)
    # Ground B-A is the direction of empty departure. Loaded travel reverses it.
    return f.assign(ground_dz=h[:,-1]-h[:,0],rough=np.std(np.diff(h,axis=1),axis=1),span=np.ptp(h,axis=1))

def build():
    n=pd.read_parquet('work_irl/nation.parquet',filters=[('work_date','not in',HOLD)])
    n=n[n.gps_cross_qc_pass & n.outbound.eq(0) & n.netload.between(56,100)].copy()
    a=pd.read_parquet('work_yu/frozen.parquet')
    n=n.merge(a,validate='1:1')
    scene=pd.read_parquet(RAD/'scenes20_10hz_radar_agl.parquet',columns=['rid']).rid.unique()
    orig=len(n)
    n=n[~n.rid.isin(scene)&~n.owner_hash.isin(Path('work_yu/exclude.txt').read_text().splitlines())]
    count=len(n)
    n=n.merge(pd.read_parquet(RAD/'lift_radar_agl_index.parquet',columns=['rid','dem_source']),on='rid',validate='1:1')
    n=n[n.dem_source.str.startswith(('Cop30','FABDEM'),na=False)]
    n=n.merge(pd.read_parquet(BASE/'tables/flights_index.parquet',columns=['rid','parquet_shard']),on='rid',validate='1:1')
    jobs=[(k,g.rid.tolist()) for k,g in n.groupby('parquet_shard')]
    print('initial/excluded/DEM',orig,count,len(n),len(jobs),flush=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        for i,r in enumerate(pool.map(endpoints,jobs),1):
            rows.extend(r)
            if i%15==0 or i==len(jobs):print(i,len(jobs),len(rows),flush=True)
    b=n.merge(pd.DataFrame(rows,columns=['rid','x0','y0','x1','y1']),on='rid',validate='1:1')
    assert len(b)==len(n)
    d=pd.concat([terrain(g) for _,g in b.groupby('dem_source')]).dropna(subset=['ground_dz','rough'])
    d=d[(d.ground_dz+d.dz).abs()<=35].copy()
    d['gap']=d.L_excess-d.E_excess
    d=d[['account_fe','pilot_fe','work_date','netload','ground_dz','rough','span','dist','dz','dem_source']+FIELDS]
    assert np.isfinite(d[FIELDS].values).all()
    d.to_parquet(OUT/'_training.parquet',index=False)
    counts={'source':orig,'after_exclusion':count,'dem_index':len(n),'training':len(d),'accounts':d.account_fe.nunique(),'pilots':d.pilot_fe.nunique(),'days':d.work_date.nunique()}
    print(counts,flush=True)
    (OUT/'population.json').write_text(json.dumps(counts,indent=2)+'\n')
    return d

if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    if '--build' in sys.argv:build()

def quant(x,w):
    v=x.to_numpy()
    order=np.argsort(v,kind='stable')
    cum=np.cumsum(w[order])
    return v[order[np.searchsorted(cum,np.array([.10,.50,.90])*cum[-1])]]

def stats(c,w):
    probs=(c.gap>0).to_numpy()
    w=w/w.sum()
    row=dict(ref_n=len(c),ref_accounts=c.account_fe.nunique(),ref_pilots=c.pilot_fe.nunique(),
             ref_days=c.work_date.nunique(),ref_account_days=c.groupby(['account_fe','work_date']).ngroups,
             p_lower=w@probs,p_lower3=w@(c.gap>3).to_numpy(),p_higher3=w@(c.gap< -3).to_numpy())
    for field in FIELDS+['avg_excess','ground_dz','dist','netload','rough']:
        for tag,value in zip(['lo','center','hi'],quant(c[field],w)):
            row[field+'_'+tag]=value
    return row

def balanced(c,k):
    # Equal accounts, then equal days within account. Geometry kernel within day.
    v=c[['account_fe','work_date']].copy()
    v['k']=k
    a=v.groupby(['account_fe','work_date']).k.transform('sum')
    b=v.groupby('account_fe').work_date.transform('nunique')
    return np.array(k/(a*b))

def main():
    sites=read_sites()
    d=pd.read_parquet(OUT/'_training.parquet')
    d['avg_excess']=(d.L_excess+d.E_excess)/2
    rows=[]
    for z in sites.itertuples():
        t=np.stack([np.log(d.dist/z.dist)/np.log(1.25),(d.ground_dz-z.dz)/min(35.,15+.03*z.dist),
                    (d.rough-z.rough)/max(.45,.45*z.rough)],axis=1)
        sel=(np.abs(t)<=1).all(axis=1)
        c=d[sel]
        k=np.exp(-.5*np.square(t[sel]).sum(axis=1))
        w=balanced(c,k)
        row=stats(c,w)
        loo=[]
        for a in c.account_fe.unique():
            use=(c.account_fe!=a).to_numpy()
            w0=w[use]/w[use].sum()
            loo.append((w0@(c.gap[use]>0).values,quant(c.gap[use],w0)[1]))
        p0,g0=np.min(loo,axis=0)
        p1,g1=np.max(loo,axis=0)
        ok=int(len(c)>=40 and row['ref_accounts']>=3 and row['ref_days']>=4)
        scale=ok*min(1,len(c)/200.)*min(1,row['ref_accounts']/8.)*min(1,row['ref_days']/12.)
        direction=1 if p0>=.6 and g0>=3 else (-1 if p1<=.4 and g1<=-3 else 0)
        row.update(site=z.site,target_dist=z.dist,target_dz=z.dz,target_rough=z.rough,ref_ok=ok,
               weight=scale,direction=direction,gap_weight=scale*abs(2*row['p_lower']-1)*abs(direction),
               loo_p_min=p0,loo_p_max=p1,loo_gap_min=g0,loo_gap_max=g1,
               unweighted_gap=c.gap.median(),unweighted_p_lower=(c.gap>0).mean(),
               prev_n=z.ref_n,prev_pilots=z.ref_pilots)
        rows.append(row)
    out=pd.DataFrame(rows)
    out=out[['site']+[x for x in out if x!='site']]
    assert out.site.is_unique and len(out)==20 and out.ref_ok.min()==1 and not out.isna().any().any()
    out.to_csv(OUT/'context.csv',index=False,float_format='%.8f')
    print(out[['site','ref_n','ref_accounts','ref_days','p_lower','gap_center','weight','gap_weight','direction']].round(2).to_string(index=False),flush=True)

if __name__=='__main__' and '--build' not in sys.argv:main()
