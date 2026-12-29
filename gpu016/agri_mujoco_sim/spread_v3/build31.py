"""Build separate, full-rate, discontinuity-aware scene data. Never change V3 research tables."""
import os,json,math
from pathlib import Path
import numpy as np,pandas as pd,pyarrow.parquet as pq
from PIL import Image
from scipy.ndimage import binary_erosion
from shapely.geometry import LineString,Point
from rasterio.features import rasterize
from affine import Affine
from concurrent.futures import ProcessPoolExecutor
from step3b_build_real_scenes import wgs84_m_per_deg,DB,SCENES_DIR,OUT
DEST=SCENES_DIR.parent/'scenes31'
def runs(a):
    return np.flatnonzero(np.diff(np.r_[False,a,False])).reshape(-1,2)
def build(work):
    m,refs=work
    sid=m['scene_id']; base=SCENES_DIR/sid; d=DEST/sid;d.mkdir(parents=True,exist_ok=True)
    xmin,xmax,ymin,ymax=m['bounds_enu'];c=m['cell_m']
    g0=np.load(base/'grid.npz')
    bund=g0['bund_t040'];roads=g0['road']
    sx,sy=wgs84_m_per_deg(m['lat0'])
    geos=[];flights=[]
    for old in json.loads((base/'real_flights.json').read_text()):
        f=refs[old['fid']]
        cols='t_s lat lon local_x_m local_y_m radar_alt_m vxy spread_on spread_rate spread_valve disc_rpm hopper_g soc_pct swath_m mode'.split()
        g=pq.read_table(DB/f['parquet_shard'],filters=[('rid','=',f['rid'])],columns=cols,use_threads=False).to_pandas().sort_values('t_s')
        def val(k):return g[k].to_numpy(float)
        def anchored(gps,local):
            offset=np.nanmedian(gps-local)
            return np.where(np.isfinite(local+offset),local+offset,gps)
        x=anchored((val('lon')-m['lon0'])*sx,val('local_x_m'))
        y=anchored((val('lat')-m['lat0'])*sy,val('local_y_m'))
        t=val('t_s');t=t-t[0];on=val('spread_on')==1;w=val('swath_m')
        box=(x>=xmin)&(x<xmax)&(y>=ymin)&(y<ymax)&np.isfinite(t)
        good=w[np.isfinite(w)&(w>0)&on]
        width=float(np.median(good)) if len(good) else None
        rows=np.column_stack([t,x,y,val('radar_alt_m'),val('vxy'),on.astype(int),val('spread_rate'),val('spread_valve'),val('disc_rpm')/1000,val('hopper_g')/1000,val('soc_pct'),w,val('mode')])
        segments=[]
        for l,r in runs(box):
            cuts=np.where((np.abs(np.diff(t[l:r])-.1)>.005)|(np.hypot(np.diff(x[l:r]),np.diff(y[l:r]))>3.0))[0]+l+1
            for a,b in zip(np.r_[l,cuts],np.r_[cuts,r]):
                if not on[a:b].any():continue
                for i,j in runs(on[a:b]):
                    i+=a;j+=a
                    ww=w[i:j];ww=ww[np.isfinite(ww)&(ww>0)]
                    radius=(np.median(ww) if len(ww) else width or 6.4)*.5
                    pts=np.column_stack([x[i:j],y[i:j]])
                    geos.append((LineString(pts) if len(pts)>1 else Point(*pts[0])).buffer(radius))
                segments.append([[round(float(v),4) if np.isfinite(v) else None for v in row] for row in rows[a:b]])
        if not segments:continue
        n=sum(map(len,segments))
        flights.append(dict(fid=old['fid'],drone_type=old['drone_type'],mode=old['mode'],swath_m=width,work_date=old['work_date'],segments=segments,n_points=n))
    assert flights and geos
    cls=rasterize(geos,out_shape=bund.shape,transform=Affine(c,0,xmin,0,c,ymin),dtype='uint8')
    inside=cls.astype(bool);cls[inside&(bund==1)]=2;cls[inside&((bund==2)|np.isin(roads,[1,2]))]=3
    cls[inside&(bund==255)]=4
    np.savez_compressed(d/'grid.npz',scene_class=cls,in_field=inside.astype('uint8'))
    ov=np.zeros((*cls.shape,4),'uint8')
    ov[cls==2]=[255,82,66,200];ov[cls==3]=[255,168,42,190];ov[cls==4]=[92,96,107,190]
    Image.fromarray(ov[::-1]).save(d/'bund_overlay.png')
    ed=ov*0;ed[inside&~binary_erosion(inside)]=[164,255,201,210]
    Image.fromarray(ed[::-1]).save(d/'edge.png')
    m.pop('outer_polygon_xy',None)
    m.update(n_real_flights=len(flights),field_area_mu=round(inside.sum()*c*c/666.66667,2),**{k+'_share_pct':round(float((cls==i).sum()/inside.sum()*100),2) for i,k in enumerate(['crop','bund','road','unknown'],1)})
    (d/'meta.json').write_text(json.dumps(m,ensure_ascii=False))
    (d/'real_flights.json').write_text(json.dumps(flights,allow_nan=False,separators=(',',':')))
    return m,sum(f['n_points'] for f in flights),sum(len(f['segments']) for f in flights)
if __name__=='__main__':
    idx=pd.read_parquet(OUT/'jl1_matched_spread_flights.parquet').set_index('fid')
    jobs=[]
    for m in json.loads((SCENES_DIR/'index.json').read_text()):
        fids=[f['fid'] for f in json.loads((SCENES_DIR/m['scene_id']/'real_flights.json').read_text())]
        jobs.append((m,idx.loc[fids,['rid','parquet_shard']].to_dict('index')))
    out=[]
    with ProcessPoolExecutor(int(os.environ.get('N_WORKERS','10'))) as pool:
        for m,n,k in pool.map(build,jobs):
            out.append(m);print(m['scene_id'],m['n_real_flights'],n,k,m['field_area_mu'],m['unknown_share_pct'],flush=True)
    (DEST/'index.json').write_text(json.dumps(out,ensure_ascii=False))
