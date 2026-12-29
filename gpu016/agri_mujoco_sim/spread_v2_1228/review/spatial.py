"""Join decoded telemetry to georeferenced labels. Run on Mac mirror with the supplemental data."""
import os,glob,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import pyarrow.parquet as pq
import rasterio
from functools import lru_cache
N=int(os.getenv('N_WORKERS','10'))
TOP=Path('../..')
DB=TOP/'统一轨迹面板_20261001'
MAP=next(TOP.glob('卫星瓦片总库_*/10_*/model_prediction'))
PANEL=DB/'01_统一主库/flight_panel.parquet'
SOURCES=[next(DB.glob(k+'/parquet_10hz')) for k in ('16服务器回传_20261219*','余晓韦全量10Hz补采*')]
WIDTH=2**26
pix=2*np.pi*6378137/WIDTH
blocks=json.load(open(MAP/'blocks.json'))
# The raster transform is authoritative. Avoid confusion between XYZ and TMS.
def build(args):
    i,b=args
    path=MAP/'predictions'/b['id']
    with rasterio.open(path/'valid_mask.tif') as ds:
        tr=ds.transform
        assert ds.crs.to_epsg()==3857 and ds.shape==(1536,1536) and abs(tr.a-pix)<1e-7 and abs(tr.e+pix)<1e-7
        x=round(tr.c/pix+WIDTH/2); y=round(WIDTH/2-tr.f/pix)
        valid=ds.read(1)==1
    values=np.zeros(valid.shape,'uint8')
    for j,t in enumerate(['040','050']):
        with rasterio.open(path/f'ridge_new_labels_t{t}.tif') as ds:
            assert ds.transform.almost_equals(tr)
            ar=ds.read(1)
            valid &= ar<=2
            values|=ar<<(2*j)
    values[~valid]=255
    mmap=np.memmap('cache/maps.dat',mode='r+',shape=(len(blocks),1536,1536),dtype='uint8')
    mmap[i]=values
    return [i,x,y,int(valid.sum())]
def openmaps():
    global lookup,mmap
    lookup={}
    for i,x,y,_ in json.load(open('cache/blocks.json')):
        assert x%1536==0 and y%1536==0
        lookup[(x//1536,y//1536)]=i
    assert len(lookup)==len(blocks)
    mmap=np.memmap('cache/maps.dat',mode='r',shape=(len(blocks),1536,1536),dtype='uint8')
    global lut,x0,y0
    xs,ys=zip(*lookup); x0=min(xs);y0=min(ys)
    lut=np.full((max(xs)-x0+1,max(ys)-y0+1),-1,dtype='int16')
    for (x,y),i in lookup.items():lut[x-x0,y-y0]=i
def sample(x,y):
    xx=np.floor(x).astype('int64'); yy=np.floor(y).astype('int64')
    u=xx//1536-x0; v=yy//1536-y0
    inside=(u>=0)&(u<lut.shape[0])&(v>=0)&(v<lut.shape[1])
    b=lut[u.clip(0,lut.shape[0]-1),v.clip(0,lut.shape[1]-1)]
    good=inside&(b>=0)
    a=np.full(x.shape,255,dtype='uint8')
    a[good]=mmap[b[good],yy[good]%1536,xx[good]%1536]
    return a
def get_shard(task):
    idx,path=task
    cols='rid t_s lat lon vx vy vxy spread_on swath_m mode spread_valve spread_rate radar_alt_m hopper_g'.split()
    g=pq.read_table(path,columns=cols,use_threads=False).to_pandas()
    rid=g.rid.to_numpy(); t=g.t_s.to_numpy(float)
    lon=g.lon.to_numpy(float); lat=g.lat.to_numpy(float)
    xyok=np.isfinite(lon+lat)&(abs(lat)<80)&(abs(lon)<180)
    lat=np.deg2rad(np.where(xyok,lat,0.)); lon=np.where(xyok,lon,0.)
    x=(lon/360+.5)*WIDTH; y=(.5-np.arcsinh(np.tan(lat))/(2*np.pi))*WIDTH
    c=sample(x,y)
    on=g.spread_on.to_numpy()==1
    audit=pd.DataFrame(dict(rid=rid,valid=c<255,valid_active=(c<255)&on,active=on,bund_on=on&((c&3)==1))).groupby('rid').sum()
    audit.to_parquet(f'cache/join{idx}.parquet')
    vx=g.vy.to_numpy(float);vy=g.vx.to_numpy(float);speed=g.vxy.to_numpy(float)
    k=np.arange(5,len(t)-10,5)
    k=k[(rid[k-5]==rid[k])&(rid[k]==rid[k+10])&(np.abs(t[k+10]-t[k]-1)<.01)&(np.abs(t[k+5]-t[k]-.5)<.01)&(np.abs(t[k]-t[k-5]-.5)<.01)&(speed[k]>.8)&(c[k]<255)&np.isfinite(vx[k]+vy[k]+speed[k-5])]
    if not len(k):return (idx,len(audit),0)
    xx=x[k]; yy=y[k]; scale=1./(pix*np.cos(lat[k]))
    dx=vx[k]*scale; dy=-vy[k]*scale
    acc=(speed[k]-speed[k-5])*2
    da=np.hypot(vx[k]-vx[k-5],vy[k]-vy[k-5])*2
    d=pd.DataFrame(dict(rid=rid[k],tick=np.rint(t[k]*10).astype(int),on=on[k],prev=on[k-5],next_on=on[k+5],later=on[k+10],
                        v=speed[k],acc=acc,turn=np.sqrt(np.maximum(0.,da**2-acc**2)),mode=g['mode'].to_numpy()[k],
                        cell=(xx//1024).astype('int64')*100000+(yy//1024).astype('int64')))
    for key,col in [('auger','spread_valve'),('rpm','spread_rate'),('agl','radar_alt_m'),('load','hopper_g'),('spacing','swath_m')]:
        d[key]=g[col].to_numpy()[k]
    d['elapsed']=np.minimum(200,k-np.maximum.accumulate(np.where(np.r_[True,(rid[1:]!=rid[:-1])|(on[1:]!=on[:-1])],np.arange(len(rid)),0))[k])
    # Five points spanning a 4 m wide transect; no future GPS or future map selection.
    for name,dt,off in [('here',0,0),('ahead',.8,0),('far',1.6,0),('shift',.8,25)]:
        ar=np.column_stack([sample(xx+dx*dt+dy*(j+off)/speed[k],yy+dy*dt-dx*(j+off)/speed[k]) for j in [-2,-1,0,1,2]])
        for q in [0,1]:
            labels=(ar>>(q*2))&3
            d[name+str(q)]=np.where((ar<255).all(1),(labels==1).sum(1),-1).astype('int8')
        d[name+'road']=np.where((ar<255).all(1),((ar&3)==2).sum(1),-1).astype('int8')
    d.to_parquet(f'cache/decisions{idx}.parquet',index=False)
    return idx,len(audit),len(d)
if __name__=='__main__':
    if not Path('cache/blocks.json').exists():
        np.memmap('cache/maps.dat',mode='w+',shape=(len(blocks),1536,1536),dtype='uint8')
        rows=[]
        with ProcessPoolExecutor(N) as pool:
            for row in pool.map(build,enumerate(blocks),chunksize=8):
                rows.append(row)
                if len(rows)%500==0: print('maps',len(rows),flush=True)
        json.dump(rows,open('cache/blocks.json','w'))
    openmaps()
    files=[f for db in SOURCES for f in sorted((db/'trajectories_spread').glob('*.parquet'))]
    with ProcessPoolExecutor(N,initializer=openmaps) as pool:
        for i,n,m in pool.map(get_shard,enumerate(files)):
            if i%5==0: print('shard',i,n,m,flush=True)
    print('complete',len(files))
