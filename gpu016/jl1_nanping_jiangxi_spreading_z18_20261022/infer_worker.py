"""One persistent GPU worker, three pinned model families, atomic per-block outputs."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
from PIL import Image
import rasterio
from inference_core import CORE,HALO,read_block,transform_for,ridge_labels,require_download
from download_core import atomic_json
import frozen_road_pipeline as road
R=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_ridges(cfg):
    import torch
    from transformers import SegformerConfig,SegformerForSemanticSegmentation
    models={}
    for key,classes in [('ridge_old',2),('ridge_new',3)]:
        p=Path(cfg[key]['path']);assert sha(p)==cfg[key]['sha256']
        config=SegformerConfig.from_pretrained(cfg['ridge_config']);config.num_labels=classes
        config.id2label=dict(enumerate(['background','ridge','road'][:classes]));config.label2id={v:k for k,v in config.id2label.items()}
        model=SegformerForSemanticSegmentation(config)
        checkpoint=torch.load(p,map_location='cpu',weights_only=False)
        model.load_state_dict(checkpoint['model'],strict=True);models[key]=model.cuda().eval()
    return models

def infer_ridges(rgb,models,batch=8):
    import torch
    import torch.nn.functional as F
    size=(rgb.shape[1],rgb.shape[0]);scale=2
    a=np.asarray(Image.fromarray(rgb).resize((size[0]*scale,size[1]*scale),Image.Resampling.BICUBIC),dtype=np.float32)/255
    h,w=a.shape[:2];coordinates=[(y,x) for y in road.starts(h) for x in road.starts(w)]
    sums={k:np.zeros((m.config.num_labels,h,w),np.float32) for k,m in models.items()};count=np.zeros((h,w),np.uint16)
    mean=np.array([.485,.456,.406],np.float32);std=np.array([.229,.224,.225],np.float32)
    for start in range(0,len(coordinates),batch):
        items=coordinates[start:start+batch]
        a_batch=np.stack([((a[y:y+512,x:x+512]-mean)/std).transpose(2,0,1) for y,x in items])
        tensor=torch.from_numpy(a_batch).cuda()
        with torch.inference_mode():
            for name,model in models.items():
                with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(pixel_values=tensor).logits
                values=F.interpolate(logits.float(),size=(512,512),mode='bilinear',align_corners=False).cpu().numpy()
                for (y,x),z in zip(items,values):sums[name][:,y:y+512,x:x+512]+=z
        for y,x in items:count[y:y+512,x:x+512]+=1
    assert count.min()>0
    output={}
    for name,z in sums.items():
        z/=count;z-=z.max(0);p=np.exp(z);p/=p.sum(0)
        output[name]=np.stack([np.asarray(Image.fromarray(v).resize(size,Image.Resampling.BILINEAR)) for v in p[1:]])
        assert np.isfinite(output[name]).all()
    return output

def write_tif(path,array,block,nodata,contract):
    temporary=path.with_suffix('.part.tif')
    with rasterio.open(temporary,'w',driver='GTiff',height=CORE,width=CORE,count=1,dtype=array.dtype,
                       crs='EPSG:3857',transform=transform_for(block),nodata=nodata,compress='deflate',
                       tiled=True,blockxsize=256,blockysize=256,predictor=2) as ds:
        ds.write(array,1);ds.update_tags(contract_sha256=contract,layer='2025_87ef',native_zoom='18')
    temporary.replace(path)
    return dict(file=path.name,bytes=path.stat().st_size,sha256=sha(path),nodata=nodata,dtype=str(array.dtype))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=8);ap.add_argument('--pilot',action='store_true');a=ap.parse_args()
    plan=json.loads((R/'manifest.json').read_text());cfg=json.loads((R/'inference_config.json').read_text())
    locked=json.loads((R/'inference_contract.json').read_text())
    assert sha(R/'inference_config.json')==locked['config_sha256']
    assert sha(R/'blocks.json')==locked['blocks_sha256'] and plan['coords_sha256']==locked['coords_sha256']
    for name,expected in locked['code_sha256'].items():assert sha(R/name)==expected
    assert sha(cfg['backbone'])==cfg['backbone_sha256']
    contract=locked['contract_sha256']
    if a.pilot:
        pilot=json.loads((R/'pilot_manifest.json').read_text());require_download(pilot,pilot['verification'])
        blocks=pilot['blocks'];allowed=set(map(tuple,pilot['coords']));destination=R/'pilot_outputs'
    else:
        require_download(plan,json.loads((R/'completion_summary.json').read_text()))
        blocks=json.loads((R/'blocks.json').read_text())[a.shard::a.shards];allowed=set(map(tuple,plan['coords']));destination=R/'predictions'
    destination.mkdir(exist_ok=True)
    road_parts=road.load_models(Path(cfg['landcover_release']),Path(cfg['runtime_scripts']),Path(cfg['backbone']),'cuda')
    assert road_parts[-1]['model_id']==cfg['landcover_model_id']
    assert road_parts[-1]['files']==cfg['landcover_files']
    models=load_ridges(cfg);started=time.time();completed=0
    for block in blocks:
        out=destination/block['id'];out.mkdir(exist_ok=True);marker=out/'complete.json'
        if marker.exists():
            previous=json.loads(marker.read_text())
            if previous['contract_sha256']!=contract:raise RuntimeError('Existing output has different model contract')
            if all((out/p['file']).is_file() and (out/p['file']).stat().st_size==p['bytes'] and sha(out/p['file'])==p['sha256'] for p in previous['outputs']):
                completed+=1;continue
        rgb,valid=read_block(R,block,allowed);crop=np.s_[HALO:HALO+CORE,HALO:HALO+CORE];valid_core=valid[crop]
        assert int(valid_core.sum())==len(block['coords'])*256*256
        predicted=road.infer_chunk(rgb,4,road_parts)
        ridge=infer_ridges(rgb,models)
        outputs={}
        for key in ['landcover','roads','cloud_mask']:
            data=predicted[key][crop].copy();nodata=0 if key=='landcover' else 255
            if key=='landcover':data+=1
            data[~valid_core]=nodata;outputs[key+'_labels' if key in ['landcover','roads'] else key]=(data,nodata)
        cp=predicted['cloud_probability'][crop].astype(np.uint16);cp[~valid_core]=65535;outputs['cloud_probability_0_255']=(cp,65535)
        for name,prob in ridge.items():
            p=prob[:,HALO:HALO+CORE,HALO:HALO+CORE]
            for channel,label in enumerate(['ridge','road'][:len(p)]):
                data=np.rint(p[channel]*10000).clip(0,10000).astype(np.uint16);data[~valid_core]=65535
                outputs[f'{name}_{label}_probability_0_10000']=(data,65535)
            outputs[name+'_labels_t050']=(ridge_labels(p,valid_core,.5),255)
            if name=='ridge_new':outputs[name+'_labels_t040']=(ridge_labels(p,valid_core,.4),255)
        outputs['valid_mask']=(valid_core.astype(np.uint8),0)
        records=[write_tif(out/(key+'.tif'),value,block,nodata,contract) for key,(value,nodata) in outputs.items()]
        if a.pilot:Image.fromarray(rgb[crop]).save(out/'source.jpg',quality=92)
        state=dict(status='block_verified',block=block,valid_pixels=int(valid_core.sum()),contract_sha256=contract,outputs=records,completed_at=time.strftime('%Y-%m-%d %H:%M:%S'))
        atomic_json(marker,state);completed+=1
        progress=dict(stage='inference',shard=a.shard,total_blocks=len(blocks),completed_blocks=completed,elapsed_seconds=round(time.time()-started,1),last_block=block['id'])
        atomic_json(destination/f'progress_{a.shard}.json',progress);print(json.dumps(progress),flush=True)
    atomic_json(destination/f'shard_{a.shard}_complete.json',dict(status='complete',shard=a.shard,shards=a.shards,blocks=len(blocks),contract_sha256=contract,elapsed_seconds=time.time()-started))

if __name__=='__main__':main()
