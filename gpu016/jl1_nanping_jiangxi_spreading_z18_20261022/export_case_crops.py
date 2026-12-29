import json,sys,hashlib
from pathlib import Path
import numpy as np
import rasterio
from PIL import Image
R=Path('/data/jl1_nanping_jiangxi_spreading_z18_20261022');D=R/'case_visuals_20261023';D.mkdir(exist_ok=True)
sys.path.insert(0,str(R))
from inference_core import read_block,HALO,CORE
manifest=json.loads((R/'manifest.json').read_text());bits={tuple(c):v for c,v in zip(manifest['coords'],manifest['origin_bits'])};allowed=set(bits)
blocks={b['id']:b for b in json.loads((R/'blocks.json').read_text())}
chosen=[('N01','36094_18529'),('N02','36084_18322'),('N03','36132_18388'),('J01','35986_18160'),('J02','35997_18108'),('J03','36020_18114')];rows=[]
for case,bid in chosen:
 b=blocks[bid]
 with rasterio.open(R/'predictions'/bid/'valid_mask.tif') as src:valid=src.read(1)==1;tf=src.transform
 with rasterio.open(R/'predictions'/bid/'landcover_labels.tif') as src:lc=src.read(1)
 best=None
 for size in [512,384,256]:
  candidates=[]
  for y in range(0,CORE-size+1,64):
   for x in range(0,CORE-size+1,64):
    v=valid[y:y+size,x:x+size]
    if v.all():candidates.append((int((lc[y:y+size,x:x+size]==3).sum()),x,y))
  if candidates:
   score,x,y=max(candidates);best=(size,x,y,score/(size*size));break
 if best is None:raise ValueError(bid)
 size,x,y,frac=best;rgb,_=read_block(R,b,allowed);rgb=rgb[HALO:HALO+CORE,HALO:HALO+CORE];crop=rgb[y:y+size,x:x+size]
 p=D/(case+'_source.png');Image.fromarray(crop).save(p)
 left,top=tf*(x,y);right,bottom=tf*(x+size,y+size)
 rows.append(dict(case=case,block=bid,origin='nanping' if case[0]=='N' else 'jiangxi',x=x,y=y,size=size,bounds=[left,bottom,right,top],source_file=p.name,source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),selection='visually selected agricultural blocks; within each block maximize predicted crop pixels among wholly valid windows; diagnostic cases, not accuracy sample',selection_predicted_crop_fraction=frac,source_layer='2025_87ef',zoom=18))
 print(case,bid,size,frac,flush=True)
(D/'case_manifest.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
