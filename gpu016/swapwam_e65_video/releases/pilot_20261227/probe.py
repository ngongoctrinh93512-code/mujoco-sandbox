from pathlib import Path
import os
import pandas as pd,numpy as np,pyarrow.parquet as pq
from memory65 import Memory
os.chdir(Path(__file__).resolve().parent)
def main():
    q=pd.read_csv('../inputs/start.csv')
    l=pd.read_csv('../E64/routes/leg_support.csv').query("phase=='heavy'").merge(q,on='rid',validate='m:1').sort_values(['day','start_ts_ms','begin_i'])
    assert len(l)==671
    cols='rid t_s lat lon vxy rel_h_m f12_raw_agl_m f14_agl_src'.split()
    a=pq.read_table('../inputs/yu.parquet',columns=cols,filters=[('work_date','>=','2026-12-01')],use_threads=False).to_pandas(use_threads=False)
    parts=dict(tuple(a.groupby('rid',sort=False)))
    totals=[];chunks=[];tracks=[]
    for day,g in l.groupby('day'):
        print(day,len(g),flush=True)
        m=Memory()
        for order,r in enumerate(g.itertuples(),1):
            sl=parts[r.rid].iloc[r.begin_i:r.end_i+1]
            t,lat,lon,v,h,x,src=sl[cols[1:]].to_numpy(float).T
            assert min(np.diff(t))>0
            if order==1:lat0=lat[0];lon0=lon[0]
            xy=np.stack([(lon-lon0)*111320*np.cos(np.radians(lat0)),(lat-lat0)*111320],axis=1)
            moving=(src>=0)&(v>=2)
            ok=moving&(src==6)&(x>=.1)&(x<=59.3)&np.isfinite(h)&np.isfinite(xy).all(1)
            start=r.start_ts_ms*.001+t[0];stop=r.start_ts_ms*.001+t[-1]
            t,xy,h,x=t[ok],xy[ok],h[ok],x[ok]
            out=m.query(start,r.rid,xy,h)
            j=np.searchsorted(t,t-1.,side='right')-1
            lag=np.full(len(t),np.nan)
            if len(t):
                use=(j>=0)&(t-t[j]<=1.5)
                lag[use]=h[use]-h[j[use]]+x[j[use]]
            out['lag']=lag
            row=dict(day=day,order=order,rid=r.rid,lap=r.lap,moving=int(moving.sum()),radar=len(t))
            for k,y in out.items():row[k]=int(np.isfinite(y).sum())
            tracks.append(row)
            if len(t):
                chunks.append(pd.DataFrame(dict(day=day,order=order,rid=r.rid,**{k:y-x for k,y in out.items()})))
            m.finish(stop,r.rid,xy,h,x)
    p=pd.DataFrame(tracks);p.to_csv('support.csv',index=False)
    d=pd.concat(chunks,ignore_index=True)
    for day,g in d.groupby('day'):
        z=g[g.order>5];idx=p[(p.day==day)&(p.order>5)]
        assert len(z)==idx.radar.sum()
        for name,keys in [('own',list(out)),('matched',['last','three','five','lag']),('frozen',['first','last','five']),('sortie',['same','lag','five'])]:
            sub=z if name=='own' else z.dropna(subset=keys)
            for k in keys:
                w=sub.dropna(subset=[k]);err=w[k].to_numpy()
                totals.append(dict(day=day,group=name,model=k,segments=w.order.nunique(),flights=w.rid.nunique(),moving=idx.moving.sum(),valid=len(z),n=len(err),coverage=len(err)/len(z),mae=abs(err).mean(),p90=np.quantile(abs(err),.9),over5=(err>5).mean(),bias=err.mean(),leg_mae=w[k].abs().groupby(w.order).mean().mean()))
    s=pd.DataFrame(totals)
    s.to_csv('results.csv',index=False,float_format='%.7f')
    print(s.query("group=='own' or group=='matched'")[['day','group','model','valid','n','coverage','mae','p90','over5']].round(3).to_string(index=False))
if __name__=='__main__':main()
