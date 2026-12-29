from data import get,V4,ROOT,key
from pathlib import Path
import pandas as pd,numpy as np,rasterio
def sample(d,n):
    # Round robin across sites with distance, lap and mass strata inside each.
    d=d.copy()
    d['stratum']=d.groupby(['site',pd.cut(d.range_m,[0,150,300,500,np.inf]),pd.cut(d.laps,[0,3,5,99]),pd.cut(d.payload_per_lap_kg,[0,60,75,100])],observed=True).cumcount()
    d=d.sort_values(['stratum','code'])
    d['turn']=d.groupby('site').cumcount()
    return d.sort_values(['turn','code']).head(n)
def main():
    x=get()
    old=pd.read_csv(V4/'fleet/closed_results.csv')
    prev=pd.read_csv(ROOT.parent/'sample.csv')
    x=x[~x.record_id.isin(set(old.record_id)|set(prev.record_id))].copy()
    x=x[(x.range_m>=30)&(x.battery_start_pct>10)&x.payload_per_lap_kg.between(1,np.where(x.model=='T100',83.4,93.4))]
    x['raster']=''
    for f in sorted(Path('/data/bamboo_econ_20261103/dem').glob('Cop30_*.tif')):
        with rasterio.open(f) as ds:
            b=ds.bounds
            ok=True
            for p in ['base','far']:
                ok=ok&x[p+'_lon'].between(b.left+.003,b.right-.003)&x[p+'_lat'].between(b.bottom+.003,b.top-.003)
            x.loc[ok,'raster']=str(f)
    x=x[x.raster!='']
    out=[]
    for m,d in x.groupby('model'):
        sites=set(old.site)|set(prev.site_id)
        new=d[~d.site_id.isin(sites)]
        print(m,'eligible records/sites',len(d),d.site.nunique(),'excluding all past sites',len(new),new.site.nunique())
        main_pool=new if new.site.nunique()>=20 and len(new)>=300 else d
        hold=sample(main_pool,300)
        dev=sample(d[~d.site.isin(hold.site)],30)
        if len(dev)<30:
            # If all sites are needed, reserve three large sites up front for pipeline tests.
            devsites=d.groupby('site').size().nlargest(3).index
            dev=sample(d[d.site.isin(devsites)],30)
            hold=sample(main_pool[~main_pool.site.isin(devsites)],300)
        assert len(hold)==300 and len(dev)==30 and hold.site.nunique()>=20
        print('formal',hold.site.nunique(),'old site matches',hold.site_id.isin(sites).sum(),'pilot',dev.site.nunique())
        out.extend([dev.assign(stage='pilot'),hold.assign(stage='formal')])
    a=pd.concat(out)
    assert len(a)==660 and a.code.is_unique
    assert not set(a[a.stage=='pilot'].site)&set(a[a.stage=='formal'].site)
    fields='code model site account stage laps range_m dh_m payload_per_lap_kg wind_ms battery_start_pct base_lon base_lat far_lon far_lat raster'.split()
    a[fields].to_csv(ROOT/'private_jobs.csv',index=False)
    a[fields[:8]].to_csv(ROOT/'queue.csv',index=False)
if __name__=='__main__':main()
