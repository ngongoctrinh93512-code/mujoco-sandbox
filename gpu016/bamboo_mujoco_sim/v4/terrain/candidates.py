"""Geometric candidate generator. A observations are confined to the scoring script."""
from pathlib import Path
import sys, json
import numpy as np, pandas as pd
import rasterio as rio
from rasterio.warp import reproject
from rasterio.features import rasterize
from rasterio.transform import from_origin
from pyproj import Transformer, Geod
from scipy.ndimage import distance_transform_edt, map_coordinates
import shapely
HERE=Path(__file__).resolve().parent
V3=HERE.parent.parent/'v3'
sys.path.insert(0,str(HERE.parent))
from src.terrain.fabdem_builder import build_scene_from_endpoints, DEFAULT_FABDEM_PATH
ROOTS=[Path('/data/bamboo_roads_'+s+'_20261125') for s in ('sc_cq','all_lifting')]
BAM=Path('/data/bamboo_econ_20261103/inputs/bamboo/bamboo_pingshan_10m.tif')
SITE='R4210033698'
R=800
epsg=32648
tr=lambda a,b:Transformer.from_crs(a,b,always_xy=True).transform
xy=tr(4326,epsg)
ll=tr(epsg,4326)
wm=tr(epsg,3857)
ut=tr(3857,epsg)
geod=Geod(ellps='WGS84')
M=np.pi*6378137
block=2*M*6/65536

def road_mask(x,y):
    # UTM grid, 1 m spacing. Read only each source block's central 6x6 core.
    m=R+40
    aff=from_origin(x-m,y+m,1,1)
    labels=np.zeros((2*m,2*m),np.uint8)
    seen=np.zeros_like(labels)
    xx,yy=wm(np.array([x-m,x+m,x-m,x+m]),np.array([y-m,y-m,y+m,y+m]))
    bx=np.floor((xx+M)/block).astype(int)
    by=np.floor((M-yy)/block).astype(int)
    geos=[]
    used=[]
    for i in range(bx.min(),bx.max()+1):
        for j in range(by.min(),by.max()+1):
            name=f'{i}_{j}'
            for root in ROOTS:
                v=root/'vectors'/(name+'.parquet')
                d=root/'predictions'/name
                if all(p.exists() for p in (v,d/'cloud_mask.tif',d/'roads_labels.tif')):break
            else:continue
            used.append(f'{root.name}/{name}')
            # Exclude unknown, nodata, and cloud pixels; use 3857 core bounds.
            with rio.open(d/'cloud_mask.tif') as c,rio.open(d/'roads_labels.tif') as l:
                assert c.transform==l.transform and l.shape==c.shape==(8192,8192)
                w=rio.windows.from_bounds(xx.min()-3,yy.min()-3,xx.max()+3,yy.max()+3,l.transform).round_offsets().round_lengths()
                w=w.intersection(rio.windows.Window(1024,1024,6144,6144))
                valid=((c.read(1,window=w)==0)&(l.read(1,window=w)!=255)).astype(np.uint8)
                # Missing imagery may have been represented by a black tile at inference.
                # Never interpret a label from a missing tile as evidence for or against a road.
                for tx in range(6):
                    for ty in range(6):
                        tile=root/'tiles'/f'{6*i+tx}_{6*j+ty}.webp'
                        if tile.exists() and tile.stat().st_size>200:continue
                        y0=int((ty+1)*1024-w.row_off)
                        x0=int((tx+1)*1024-w.col_off)
                        valid[max(0,y0):max(0,y0+1024),max(0,x0):max(0,x0+1024)]=0
                ok=reproject(valid,np.zeros_like(labels),src_transform=l.window_transform(w),src_crs=l.crs,dst_transform=aff,dst_crs=epsg)[0]
                seen|=ok
            g=pd.read_parquet(v)
            shape=shapely.from_wkb(g.wkb.to_numpy())
            ids=np.where(shapely.intersects(shape,shapely.box(xx.min(),yy.min(),xx.max(),yy.max())))[0]
            if len(ids):
                gs=shapely.transform(shape[ids],ut,interleaved=False)
                geos.extend(zip(gs,g['class'].to_numpy()[ids].tolist()))
    if geos:labels=rasterize(geos,out_shape=seen.shape,transform=aff,dtype='uint8')
    labels[seen==0]=0
    return labels,seen,used

def geo(x,y):
    # Symmetric 30 m differences each side. This is regional slope, not pad slope.
    x,y=np.broadcast_arrays(np.asarray(x),np.asarray(y))
    lo,la=ll(np.stack([x,x-30,x+30,x,x]),np.stack([y,y,y,y-30,y+30]))
    with rio.open(DEFAULT_FABDEM_PATH) as ds:
        c,r=(~ds.transform)*(lo,la)
        c0,r0=int(c.min())-2,int(r.min())-2
        w=rio.windows.Window(c0,r0,int(c.max())-c0+4,int(r.max())-r0+4)
        tile=ds.read(1,window=w,boundless=True,fill_value=np.nan).astype(float)
        z=map_coordinates(tile,[r-r0-.5,c-c0-.5],order=1,mode='constant',cval=np.nan)
    slope=np.degrees(np.arctan(np.hypot(z[1]-z[2],z[3]-z[4])/60.))
    with rio.open(BAM) as ds:
        c,r=(~ds.transform)*(lo[0],la[0])
        c0,r0=int(c.min())-2,int(r.min())-2
        w=rio.windows.Window(c0,r0,int(c.max())-c0+4,int(r.max())-r0+4)
        tile=ds.read(1,window=w,boundless=True,fill_value=255)
        bamboo=tile[(r-r0).astype(int),(c-c0).astype(int)]
    return z[0],slope,bamboo

def generate(lon,lat):
    x,y=xy(lon,lat)
    lab,seen,used=road_mask(x,y)
    m=lab.shape[0]//2
    dis=np.hypot(np.arange(-m,m)[:,None]+.5,np.arange(-m,m)+.5)
    inside=(dis>=60)&(dis<=R)
    coverage=seen[inside].mean()
    r,c=np.nonzero((lab>0)&inside)
    a=pd.DataFrame(dict(east_m=c-m+.5,north_m=m-r-.5,road_class=lab[r,c],
                        edge_px=distance_transform_edt(lab>0)[r,c],dist=dis[r,c]))
    if len(a):
        a['gx']=np.floor(a.east_m/25)
        a['gy']=np.floor(a.north_m/25)
        a['center_dist']=np.hypot(a.east_m-25*a.gx-12.5,a.north_m-25*a.gy-12.5)
        a=a.sort_values(['edge_px','center_dist','north_m','east_m'],ascending=[False,True,True,True]).drop_duplicates(['gx','gy','road_class']).reset_index(drop=True)
        ax=x+a.east_m.to_numpy();ay=y+a.north_m.to_numpy()
        a['base_lon'],a['base_lat']=ll(ax,ay)
        a['range_m']=geod.inv(a.base_lon.to_numpy(),a.base_lat.to_numpy(),np.full(len(a),lon),np.full(len(a),lat))[2]
        a=a[a.range_m.between(60,R)].copy()
        a['z_A_m'],a['slope_A_deg'],a['bamboo_A']=geo(x+a.east_m.to_numpy(),y+a.north_m.to_numpy())
        a['far_lon']=lon;a['far_lat']=lat
        z,s,b=geo([x],[y])
        a['dz_m']=z[0]-a.z_A_m
        a['bamboo_B']=b[0]
        a['slope_B_deg']=s[0]
        a['az_from_B_deg']=np.degrees(np.arctan2(a.east_m,a.north_m))%360
        a=a.drop(columns=['dist','gx','gy','center_dist']).reset_index(drop=True)
    return a,lab,seen,coverage,used

def probes(a,k=6):
    # Deterministic spatial design within road classes, no behavioral score or observed base.
    out=[]
    dmin=np.full(len(a),np.inf)
    for n in range(min(k,len(a))):
        m=(a.road_class.to_numpy()==1+n%2)&(dmin>0)
        if not np.any(m):m=dmin>0
        if not np.any(m):break
        j=np.argmax(np.where(m,dmin,-np.inf))
        out.append(j)
        dmin=np.minimum(dmin,np.hypot((a.east_m-a.iloc[j].east_m).to_numpy(),(a.north_m-a.iloc[j].north_m).to_numpy()))
    return out

def build():
    cols='record_id far_lon far_lat payload_per_lap_kg wind_ms'.split()
    b=pd.read_csv(V3/'validation_jobs.csv',usecols=cols).set_index('record_id').loc[SITE]
    a,lab,seen,coverage,used=generate(b.far_lon,b.far_lat)
    print('candidates',len(a),coverage,used,flush=True)
    idx=probes(a)
    assert len(idx)==6
    a['record_id']=''
    rows=[]
    for i,j in enumerate(idx):
        rid=f'C{i+1:04d}'
        a.at[j,'record_id']=rid
        r=a.iloc[j]
        sd=HERE/'scenes'/rid
        meta=build_scene_from_endpoints(r.base_lon,r.base_lat,b.far_lon,b.far_lat,rid,sd,pad_m=130,grid_step_m=5,s2_path=None)
        assert abs(meta['distance_m']-r.range_m)<.01
        a.at[j,'scene_dz_m']=meta['dz_m']
        rows.append([rid,r.base_lon,r.base_lat,b.far_lon,b.far_lat,r.range_m,b.payload_per_lap_kg,b.wind_ms])
    a.to_csv(HERE/'site_candidates.csv',index=False)
    print(a.iloc[idx].to_string(index=False))
    np.savez_compressed(HERE/'site_grid.npz',road=lab,seen=seen)
    (HERE/'site_source.json').write_text(json.dumps(dict(id=SITE,coverage=float(coverage),source=used),indent=2))
    pd.DataFrame(rows,columns='record_id base_lon base_lat far_lon far_lat range_m payload_per_lap_kg wind_ms'.split()).to_csv(HERE/'validation_jobs.csv',index=False)

if __name__=='__main__':build()
