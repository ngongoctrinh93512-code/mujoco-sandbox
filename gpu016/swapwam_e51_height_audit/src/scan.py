import numpy as np,pandas as pd,pyarrow.parquet as pq, json,glob,zlib
from pathlib import Path
base=Path('/data/bamboo_mujoco_sim')
maps=base/'inputs/meta_chm_1m/meta_chm_pack'
db=Path('/data/dji_agras_db_20261219/tables')
ix=pd.read_parquet(db/'flights_index.parquet',columns=['rid','drone_type','op_bucket','parquet_shard','gps_cross_qc_pass','n_load_laps','rtk_fix_frac','f10_max_h_m','radar_alt_max_m','enu_max_h_m','gps_valid_frac','n_frames','owner_hash','duration_s'])
ix=ix[ix.op_bucket.eq('lift')].set_index('rid')
idx=pd.read_parquet(base/'zhushan_env/datasets/real_10hz_scenes20_index.parquet').set_index('rid')
import rasterio,io,tarfile,sys,time
from scipy.ndimage import map_coordinates
ts=time.time()
with rasterio.open('/data/bamboo_econ_20261103/haotian_site/rasters/FABDEM_pingshan.tif') as src:
 grid=src.read(1); inv=~src.transform
def dem(x,y):
 return map_coordinates(grid,[inv.e*y+inv.f-.5,inv.a*x+inv.c-.5],order=1,mode='constant',cval=np.nan)
patches={}
for f in sorted(maps.glob('A*_meta_chm*.json')):
 if not f.with_suffix('.bin.gz').is_file(): continue
 m=json.loads(f.read_text())
 a=np.frombuffer(zlib.decompress(f.with_suffix('.bin.gz').read_bytes()),np.uint8).reshape(m["nrows"],m["ncols"]).astype('f')
 a[a>100]=np.nan
 patches.setdefault(m['site_id'],[]).append((m,a))
assert len(patches)==20
def canopy(x,y):
 mx=6378137*np.radians(x);my=6378137*np.log(np.tan(np.pi/4+np.radians(y)*.5))
 out=np.full(x.size,np.nan,'f');hits=[]
 for s,pt in patches.items():
  n=0
  for m,a in pt:
   if mx.min()>m['merc_x_min']+a.shape[1]*m['scale_x'] or mx.max()<m['merc_x_min'] or my.min()>m['merc_y_max'] or my.max()<m['merc_y_max']-a.shape[0]*m['scale_y']:continue
   u=(mx-m['merc_x_min'])/m['scale_x'];v=(m['merc_y_max']-my)/m['scale_y']
   z=(u>=0)&(v>=0)&(u<=a.shape[1]-1)&(v<=a.shape[0]-1)
   if z.any():
    n+=z.sum()
    zz=z&~np.isfinite(out)
    out[zz]=map_coordinates(a,[v[zz],u[zz]],order=1,cval=np.nan)
  if n:hits.append((n,s))
 return out,max(hits)[1] if hits else ''
def add(name,buf):
 item=tarfile.TarInfo(name); item.size=len(buf);item.mode=0o600;archive.addfile(item,io.BytesIO(buf))
def log(*args):print(*args,file=sys.stderr,flush=True)
rows=[];seen=set();nframe=0;nf=0;cn=0
keys=['t_s','lon','lat','rel_h_m','radar_alt_m','vxy','vup','load_kg','rtk_code','mode']
files=sorted(db.glob('trajectories_lift/part*.parquet'))
assert len(files)==153 and len(ix)==83128 and ix.index.is_unique
# Put active study sites first, then scan every other shard
first=set(idx.loc[idx.site_id.isin(['A0058_S0002','A0058_S0024'])].parquet_shard)
files=sorted(files,key=lambda p: (str(p.relative_to(db)) not in first, str(p.relative_to(db)) not in set(idx.parquet_shard), p.name))
ix['uid']=np.arange(len(ix));ix['anon']=pd.factorize(ix.owner_hash)[0];mi=ix.to_dict('index'); eis=idx.site_id.to_dict()
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as archive:
 for n,f in enumerate(files):
  d=pq.ParquetFile(f).read(columns=['rid']+keys,use_threads=False).combine_chunks()
  ll=d['rid'].chunk(0).dictionary_encode();ii=ll.indices.to_numpy();rids=ll.dictionary.to_pylist()
  edges=np.r_[0,np.flatnonzero(np.diff(ii))+1,len(ii)];nframe+=len(ii)
  arr=[d[k].chunk(0).to_numpy() for k in keys]
  data=[];counts=[]
  for l,r in zip(edges[:-1],edges[1:]):
   rid=rids[ii[l]]; assert rid not in seen;seen.add(rid);q=mi[rid];assert q['n_frames']==r-l
   t,x,y,h,ra,v,up,kg,rtk,mode=(k[l:r] for k in arr)
   hh=h[np.isfinite(h)];dt=np.diff(t)
   rec=[q['uid'],q['anon'],q['drone_type'],eis.get(rid,''),int(q['gps_cross_qc_pass']==True),q['rtk_fix_frac'],r-l,int(q['n_load_laps'] or 0) if pd.notna(q['n_load_laps']) else 0,len(hh),float(hh.max()) if len(hh) else np.nan,int((hh>30).sum()),q['f10_max_h_m'],float(dt.max()) if len(dt) else 0.,int((dt<=0).sum())]
   rows.append(rec)
   good=(x>103.7998)&(x<104.5801)&(y>28.3198)&(y<28.9707)
   if good.sum()<10:continue
   xx=x.astype('d');yy=y.astype('d');z=dem(xx,yy);chm,site=canopy(xx[good],yy[good]);ch=np.full(x.size,np.nan,'f');ch[good]=chm
   if np.isfinite(ch).any():cn+=1
   nf+=1
   counts.append([q['uid'],len(t),site])
   data.append(np.stack([t,x,y,h,ra,v,up,kg,rtk,mode,z,ch],axis=1).astype('f'))
  if counts:
   b=io.BytesIO();np.savez(b,info=np.asarray(counts),a=np.concatenate(data))
   add(f.stem+'.npz',b.getvalue())
  if n%5==0 or n<4:log(n+1,f.stem,len(rows),nframe,nf,cn,round(time.time()-ts,2))
 assert seen==set(ix.index) and nframe==ix.n_frames.sum()
 table=pd.DataFrame(rows,columns=['id','account','model','indexed','gps','fix','frames','laps','hn','hmax','hgt30','f10','dtmax','back'])
 add('universe.csv',table.to_csv(index=False).encode())
 add('scan.json',json.dumps(dict(flights=len(rows),frames=int(nframe),shards=len(files),parts=len(patches),dem_subset=nf,chm_subset=cn)).encode())
log('COMPLETE',len(rows),nframe,nf,cn,round(time.time()-ts,1))
