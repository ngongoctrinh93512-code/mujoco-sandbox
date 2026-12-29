import json,hashlib,gzip,time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
R=Path(__file__).resolve().parent
SRC=Path('/Users/hangyu/Desktop/龙行2024/化肥项目/统一轨迹面板_20261001')
N=2**18
def main():
 start=time.time();sets={};sources=[];counts={}
 panel_path=SRC/'01_统一主库/flight_panel.parquet';panel=pq.read_table(panel_path,columns=['record_id','dataset_origin','operation_family']).to_pandas();panel=panel[panel.operation_family=='spreading'];assert panel.record_id.is_unique;selected=panel.groupby('dataset_origin').size().to_dict();sources.append(dict(path=str(panel_path),sha256=hashlib.sha256(panel_path.read_bytes()).hexdigest(),filter='operation_family == spreading'))
 for group,files,cols in [('nanping',['南平轨迹索引.parquet','南平新增轨迹索引.parquet'],['lon_min','lon_max','lat_min','lat_max']),('jiangxi',['江西建库/record_geometry_summary.parquet'],['min_lon','max_lon','min_lat','max_lat'])]:
  chunks=[];ids=set(panel.loc[panel.dataset_origin==group+'_collection','record_id'])
  for name in files:
   p=SRC/name;df=pq.read_table(p,columns=['record_id']+cols).to_pandas();df=df[df.record_id.isin(ids)];a=df[cols].to_numpy(dtype=float);valid=np.isfinite(a).all(1)&(a[:,0]>=-180)&(a[:,1]<=180)&(a[:,2]>-85)&(a[:,3]<85)&(a[:,0]<=a[:,1])&(a[:,2]<=a[:,3]);chunks.append(a[valid]);sources.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),rows=len(a),valid=int(valid.sum())))
  a=np.concatenate(chunks);counts[group]=len(a);x=np.floor((a[:,:2]+180)/360*N).astype('int64');y=np.floor((1-np.arcsinh(np.tan(np.deg2rad(a[:,2:])))/np.pi)/2*N).astype('int64');boxes=np.unique(np.stack([x[:,0],x[:,1],y[:,1],y[:,0]],axis=1),axis=0)
  keys=set()
  for i,(x0,x1,y0,y1) in enumerate(boxes):
   assert (x1-x0+1)*(y1-y0+1)<=4096,'unexpected giant bounding box'
   for xx in range(int(x0),int(x1)+1):keys.update(xx*N+yy for yy in range(int(y0),int(y1)+1))
   if (i+1)%100000==0:print(group,'boxes',i+1,len(boxes),'unique tiles',len(keys),flush=True)
  sets[group]=keys;print(group,'records',counts[group],'tiles',len(keys),flush=True)
 allkeys=sorted(sets['nanping']|sets['jiangxi']);coords=[[int(k//N),int(k%N)] for k in allkeys];bits=[int(k in sets['nanping'])+2*int(k in sets['jiangxi']) for k in allkeys]
 payload=json.dumps(coords,separators=(',',':')).encode();plan=dict(zoom=18,layer='2025_87ef',layer_id='87ef1846fbacfb91a8f45eff68115cd7',boundary_rule='union of per-flight WGS84 bounding boxes, inclusive intersecting z18 XYZ tiles, no extra buffer',scope='Only platform spreading Nanping-origin and Jiangxi-origin trajectories, including cross-province work; not administrative full-province coverage',records=counts,total_records=sum(counts.values()),operation_family="spreading",selected_records=selected,unresolved_missing_geometry=len(panel)-sum(counts.values()),tile_count=len(coords),per_origin_tiles={k:len(v) for k,v in sets.items()},overlap_tiles=len(sets['nanping']&sets['jiangxi']),coords_sha256=hashlib.sha256(payload).hexdigest(),coords=coords,origin_bits=bits,sources=sources,created_at=time.strftime('%Y-%m-%d %H:%M:%S'),seconds=time.time()-start)
 (R/'manifest.json').write_text(json.dumps(plan,ensure_ascii=False,separators=(',',':')))
 with gzip.open(R/'manifest.json.gz','wb') as f:f.write((R/'manifest.json').read_bytes())
 summary={k:v for k,v in plan.items() if k not in ['coords','origin_bits']};summary['conservative_quota_days']=int(np.ceil(len(coords)/(2*29900)))
 (R/'manifest_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
