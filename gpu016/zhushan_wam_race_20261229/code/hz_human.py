"""One-second field motion profiles. The runtime path needs only Python's standard library."""
import math
from types import SimpleNamespace
import os
from pathlib import Path
import json
OUT=Path('hz_human')
BASE=Path('/data/dji_agras_db_20261219')
RAD=BASE/'downward_radar_agl'
YU=RAD/'pilot_A0068_2026_lift_10hz_native_f12_f14.parquet'
N_WORKERS=min(4,int(os.environ.get('N_WORKERS','4')))
COLS=['progress','dist','slope','speed','vup','remaining_seconds','dz']
OBS='rid t_s local_x_m local_y_m vxy vup load_kg'.split()
# Calendar holdout days independent of flight count and observed behavior.
YU_DAYS=['2026-12-25','2026-12-08']
def reference(model,loaded,progress,dist,dz,speed,vup,horizon=2):
    """dz is ground B minus A. Positive vup climbs. dv adds to speed after horizon seconds."""
    if horizon not in (1,2,3):raise ValueError('horizon must be 1, 2 or 3')
    if (not all(math.isfinite(x) for x in [progress,dist,dz,speed,vup]) or not 0.03<=progress<=.97 or
            not 60<=dist<=3200 or abs(dz)>0.9*dist or not 1<=speed<=15 or not -8<=vup<=6):
        return dict(dv=0.,vz=0.,dv_lo=0.,dv_hi=0.,vz_lo=0.,vz_hi=0.,weight=0.)
    row=(progress,dist,dz/dist,speed,vup,(1.-progress)*dist/max(speed,3.),dz)
    tree=model['L' if loaded else 'E']
    j=0
    while tree[j][0]>=0:
        key,value,a,b=tree[j]
        j=a if row[key]<=value else b
    _,w,lo,hi,values=tree[j]
    for i,x in enumerate(row):
        if x<lo[i] or x>hi[i]:w*=.5
    d0,d1,d2,z0,z1,z2=values[int(horizon)-1]
    return dict(dv=d1,vz=z1+vup,dv_lo=d0,dv_hi=d2,vz_lo=z0+vup,vz_hi=z2+vup,weight=w)

def batch(job):
    file,rids,compute=job
    cols=OBS if compute is not None else ['rid','local_x_m','local_y_m','lat','lon']
    a=pd.read_parquet(file,columns=cols,filters=[('rid','in',rids)],use_threads=False)
    rows=[]
    for rid,f in a.groupby('rid',sort=False):
        if compute is not None:
            sub=motion(f,compute[rid])
            if len(sub):rows.append(sub)
            continue
        x,y,lat,lon=f[cols[1:]].to_numpy(float).T
        d=np.hypot(x-x[0],y-y[0])
        if not np.isfinite(d).all():continue
        far=d>=np.quantile(d,.98)
        rows.append((rid,lon[0],lat[0],np.median(lon[far]),np.median(lat[far])))
    if compute is None:return rows
    return np.concatenate(rows) if rows else np.empty((0,16))

def motion(f,m):
    # B and ground heights are fixed before the current flight, using a completed
    # same-day predecessor. No current flight extrema or future samples in X.
    t,x,y,speed,w,load=f[OBS[1:]].to_numpy(float).T
    d=m.dist
    if len(t)<45 or (np.diff(t)<=0).any():return []
    clocks=np.arange(1,int(t[-1]-3)+1,dtype=float)
    if not len(clocks):return []
    ii=np.searchsorted(t,clocks,side='right')-1
    i1=np.searchsorted(t,clocks-1,side='right')-1
    jj=np.searchsorted(t,clocks[:,None]+[1,2,3],side='right')-1
    valid=(i1>=0)&(clocks-t[ii]<.16)&(clocks-1-t[i1]<.16)&((clocks[:,None]+[1,2,3]-t[jj])<.16).all(axis=1)
    cumulative=np.r_[0,((np.diff(t)>.22)|~np.isfinite(w[1:])).cumsum()]
    valid&=cumulative[jj[:,2]]==cumulative[i1]
    x=x-x[0];y=y-y[0]
    # Project only current and past observations onto known A->B axis.
    proj=(x*m.bx+y*m.by)/d
    cross=np.abs(x*m.by-y*m.bx)/d
    dx=proj[ii]-proj[i1]
    heavy=(dx< -1.)&(load[ii]>=30.)
    empty=(dx>1.)&(load[ii]<=20.)
    p=np.where(heavy,1-proj[ii]/d,proj[ii]/d)
    valid&=(heavy|empty)&(p>=.03)&(p<=.97)&(cross[ii]<=max(15.,.15*d))
    valid&=(speed[ii]>=1)&(speed[ii]<=15)&np.isfinite(w[ii]+speed[jj].sum(axis=1))
    if not valid.any():return []
    i=ii[valid];j=jj[valid];u=p[valid];v=speed[i]
    feat=[u,np.full(len(i),d),np.full(len(i),m.dz/d),v,w[i],(1.-u)*d/np.maximum(v,3),np.full(len(i),m.dz)]
    integ=np.r_[0,np.cumsum(np.nan_to_num(.5*(w[1:]+w[:-1])*np.diff(t)))]
    targets=[]
    for a in j.T:
        targets.extend([speed[a]-v,(integ[a]-integ[i])/(t[a]-t[i])])
    return np.column_stack([np.full(len(i),m.seq),heavy[valid].astype(int),clocks[valid],*feat,*targets]).astype('float32')

def parallel(b,compute=False):
    jobs=[]
    for k,f in b.groupby('file'):
        lookup={row.rid:SimpleNamespace(dist=row.dist,bx=row.bx,by=row.by,dz=row.dz,seq=row.seq) for row in f.itertuples()} if compute else None
        jobs.append((k,f.rid.tolist(),lookup))
    rows=[];n=0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        for i,out in enumerate(pool.map(batch,jobs),1):
            n+=len(out)
            if i%20==0 or i==len(jobs):print('ticks' if compute else 'axes',i,len(jobs),n,flush=True)
            if compute:rows.append(out)
            else:rows.extend(out)
    return np.concatenate(rows) if compute else rows

def sample(g):
    from phase_human import dem
    import rasterio
    from scipy.ndimage import map_coordinates
    with rasterio.open(dem(g.dem_source.iat[0])) as ds:
        tf=ds.transform
        arr=ds.read(1).astype('float32')
        if ds.nodata is not None:arr[arr==ds.nodata]=np.nan
    def z(x,y):return map_coordinates(arr,[(y.to_numpy()-tf.f)/tf.e-.5,(x.to_numpy()-tf.c)/tf.a-.5],order=1,prefilter=False,cval=np.nan)
    return g.assign(dz=z(g.x1,g.y1)-z(g.x0,g.y0))

def prepare():
    n=pd.read_parquet('work_irl/nation.parquet')
    ids=pd.read_parquet(RAD/'scenes20_10hz_radar_agl.parquet',columns=['rid']).rid.unique()
    n=n[~n.rid.isin(ids)&~n.owner_hash.isin(Path('work_yu/exclude.txt').read_text().splitlines())]
    n=n.merge(pd.read_parquet('work_yu/frozen.parquet'),on='rid',validate='1:1')
    n=n.merge(pd.read_parquet(BASE/'tables/flights_index.parquet',columns=['rid','parquet_shard']),on='rid',validate='1:1')
    n=n.merge(pd.read_parquet(RAD/'lift_radar_agl_index.parquet',columns=['rid','dem_source']),on='rid',validate='1:1')
    n['file']=n.parquet_shard.map(lambda k:str(BASE/'tables'/k))
    y=pd.read_parquet('work_irl/yu.parquet').merge(pd.read_parquet('work_yu/qc.parquet')[['rid','gps_cross_qc_pass','eligible','duration_s']],on='rid',validate='1:1')
    y=y[y.eligible].copy()
    y['account_fe']=-1;y['aircraft_fe']=-1
    y['file']=str(YU);y['dem_source']='yu'
    q=pd.concat([n,y],ignore_index=True)
    q=q[q.dem_source.str.startswith(('Cop30','FABDEM','yu'),na=False)&q.gps_cross_qc_pass].copy()
    print('QC flights',len(q),flush=True)
    x=parallel(q)
    q=q.merge(pd.DataFrame(x,columns=['rid','x0','y0','far_lon','far_lat']),on='rid',validate='1:1')
    key=['account_fe','aircraft_fe','work_date']
    q=q.sort_values(key+['start_ts_ms'])
    earlier=q.groupby(key)[['x0','y0','far_lon','far_lat','outbound','start_ts_ms','duration_s','netload']].shift(1)
    q['x1']=earlier.far_lon;q['y1']=earlier.far_lat
    delay=(q.start_ts_ms-earlier.start_ts_ms)/1000-earlier.duration_s
    sx=np.cos(np.deg2rad(q.y0))*111320.
    near=np.hypot((q.x0-earlier.x0)*sx,(q.y0-earlier.y0)*110900.)
    q['bx']=(q.x1-q.x0)*sx;q['by']=(q.y1-q.y0)*110900.
    q['dist']=np.hypot(q.bx,q.by)
    q=q[(near<=25.)&earlier.outbound.eq(0)&earlier.netload.between(56,100)&delay.between(0,3600)&q.dist.between(60,3200)].copy()
    yu=q.account_fe.eq(-1)
    q.loc[yu,'dem_source']=['Cop30_N%dE%d'%(a,b) for a,b in zip(q.loc[yu,'y0'],q.loc[yu,'x0'])]
    q=pd.concat([sample(g) for _,g in q.groupby('dem_source')])
    q=q[q.dz.abs()<=.9*q.dist].copy()
    q['seq']=np.arange(len(q))
    q['validation']=q.work_date.isin(YU_DAYS)|pd.to_datetime(q.work_date).dt.dayofyear.mod(7).eq(0)
    print('known axes',len(q),q.groupby(['validation',q.account_fe.eq(-1)]).size().to_dict(),flush=True)
    q[['rid','dist','bx','by','dz','file','seq','work_date','account_fe','validation']].to_parquet(OUT/'_geometry.parquet',index=False)
    extract(q)

def extract(q):
    z=parallel(q,True)
    cols=['seq','loaded','clock']+COLS+['dv1','vz1','dv2','vz2','dv3','vz3']
    frames=pd.DataFrame(z,columns=cols)
    assert np.isfinite(z).all()
    frames.to_parquet(OUT/'_ticks.parquet',index=False)
    q[['seq','work_date','account_fe','validation']].to_parquet(OUT/'_index.parquet',index=False)
    print('done',len(frames),flush=True)

if __name__=='__main__':
    import sys
    import pandas as pd,numpy as np
    from concurrent.futures import ProcessPoolExecutor
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    if '--prepare' in sys.argv:prepare()
    if '--extract' in sys.argv:extract(pd.read_parquet(OUT/'_geometry.parquet'))

def train_tree(f):
    # One joint, piecewise-constant quantile model per leg for all three horizons.
    # Training targets use a Vz residual relative to the currently observed Vz.
    x=f[COLS].to_numpy(dtype='float32')
    y=f[['dv1','vz1','dv2','vz2','dv3','vz3']].to_numpy(dtype='float64')
    y[:,1::2]-=x[:,4,None]
    adj=y/np.array([1.,.6,1.7,1.,2.3,1.35])
    groups=f.groupby(['account_fe','day']).seq.transform('size').to_numpy()
    w=np.where(f.account_fe.values==-1,3.,1.)/np.sqrt(groups)
    w=w/w.mean()
    # Bin boundaries are from training states only.
    cuts=[np.unique(np.quantile(q,np.arange(1,81)/81)) for q in x.T]
    bins=[np.searchsorted(c,q,side='left').astype('uint8') for c,q in zip(cuts,x.T)]
    days=f.day.to_numpy()
    owners=f.account_fe.to_numpy()
    tree=[]
    def build(ix,level):
        node=len(tree);tree.append(None)
        weight=w[ix]
        scores=adj[ix]*weight[:,None]
        best=0.;split=None
        if level<11 and len(ix)>=600:
            total=scores.sum(axis=0)
            base=(total@total)/weight.sum()
            for j,code in enumerate(bins):
                b=code[ix]
                count=np.bincount(b).cumsum()
                allow=np.flatnonzero((count>=300)&(count<=len(ix)-300))
                if not len(allow):continue
                left=np.bincount(b,weights=weight).cumsum()[allow]
                vals=np.array([np.bincount(b,weights=r).cumsum()[allow] for r in scores.T])
                gain=(vals**2).sum(0)/left+((total[:,None]-vals)**2).sum(0)/(weight.sum()-left)-base
                i=int(np.argmax(gain))
                if gain[i]>best:
                    best=gain[i];split=(j,int(allow[i]))
        if split is not None and best>weight.sum()*.002:
            j,k=split
            mask=bins[j][ix]<=k
            a=build(ix[mask],level+1);b=build(ix[~mask],level+1)
            tree[node]=[j,float(cuts[j][k]),a,b]
        else:
            q=[]
            for real in y[ix].T:
                order=np.argsort(real)
                cw=weight[order].cumsum()
                q.extend(real[order[np.searchsorted(cw,cw[-1]*np.array([.1,.5,.9]))]])
            vals=np.round(q,5).reshape(3,6).tolist()
            a=x[ix]
            nday=len(np.unique(days[ix]));nowner=len(np.unique(owners[ix]))
            support=min(1.,nday/8)*min(1.,nowner/4)*min(1.,len(ix)/500)
            tree[node]=[-1,round(support,5),a.min(0).astype(float).tolist(),a.max(0).astype(float).tolist(),vals]
        return node
    build(np.arange(len(f)),0)
    print('fit',len(f),'nodes',len(tree),'yu_weight_share',w[owners==-1].sum()/w.sum(),flush=True)
    return tree

def fit():
    t=pd.read_parquet(OUT/'_ticks.parquet')
    q=pd.read_parquet(OUT/'_index.parquet')
    q['day']=pd.factorize(q.work_date)[0]
    z=t.merge(q,on='seq',validate='m:1')
    z['source']=np.where(z.account_fe.eq(-1),'A0068','national')
    assert not set(z.loc[z.validation,'day'])&set(z.loc[~z.validation,'day'])
    cnt=z.groupby(['source','validation','loaded']).agg(ticks=('seq','size'),flights=('seq','nunique'),days=('day','nunique'),accounts=('account_fe','nunique'))
    print(cnt,flush=True)
    cnt.to_csv(OUT/'population.csv')
    model={'description':'One-second cadence, loaded B to A. Vertical target stored as residual.', 'columns':COLS}
    for a,name in [(0,'E'),(1,'L')]:
        model[name]=train_tree(z[z.loaded.eq(a)&~z.validation])
    p=OUT/'policy.json'
    serial=json.dumps(model,separators=(',',':'),allow_nan=False)
    tmp=OUT/'policy.part'
    tmp.write_text(serial)
    tmp.replace(p)
    print('saved',len(serial),flush=True)
    return z

def evaluate(z):
    m=json.loads((OUT/'policy.json').read_text())
    rows=[]
    for (src,loaded),g in z[z.validation].groupby(['source','loaded']):
        x=g[['progress','dist','dz','speed','vup']].to_numpy()
        for h in (1,2,3):
            res=pd.DataFrame([reference(m,loaded,*state,horizon=h) for state in x])
            for key in ['dv','vz']:
                actual=g[key+str(h)].to_numpy()
                pred=res[key].to_numpy()
                err=abs(actual-pred)
                baseline=abs(actual-(0 if key=='dv' else x[:,4]))
                gain=pd.Series(baseline-err).groupby(g.day.to_numpy()).mean()
                rows.append(dict(source=src,loaded=int(loaded),horizon=h,measure=key,ticks=len(g),
                     days=len(gain),mae=err.mean(),persistence=baseline.mean(),day_balanced_gain=gain.mean(),
                     days_improved=int((gain>0).sum()),coverage=np.mean((actual>=res[key+'_lo'])&(actual<=res[key+'_hi'])),
                     support=np.mean(res.weight>0)))
            print('eval',src,loaded,h,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False,float_format='%.7f')

if __name__=='__main__' and '--fit' in sys.argv:
    evaluate(fit())
