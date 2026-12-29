"""Pin actual server dependencies and create two fully verified pilot submanifests."""
import hashlib,json
from pathlib import Path
from inference_core import CORE_TILES
from download_core import inspect_bytes,atomic_json
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    cfg=json.loads((R/'inference_config.json').read_text())
    cfg['runtime_scripts']='/data/forest_benchmark_20260924/scripts'
    cfg['backbone']='/data/sam3_lora/dinov3/model.safetensors'
    assert Path(cfg['backbone']).is_file()
    cfg['backbone_sha256']=sha(cfg['backbone'])
    assert Path(cfg['runtime_scripts']).is_dir()
    for key in ['ridge_old','ridge_new']:assert sha(cfg[key]['path'])==cfg[key]['sha256']
    release=Path(cfg['landcover_release']);m=json.loads((release/'model.json').read_text())
    assert m['model_id']==cfg['landcover_model_id'] and m['files']==cfg['landcover_files']
    for path,expected in m['files'].items():assert sha(release/path)==expected
    atomic_json(R/'inference_config.json',cfg)
    plan=json.loads((R/'manifest.json').read_text());blocks=json.loads((R/'blocks.json').read_text())
    code={name:sha(R/name) for name in ['infer_worker.py','inference_core.py','frozen_road_pipeline.py','download_core.py']}
    contract=dict(config_sha256=sha(R/'inference_config.json'),coords_sha256=plan['coords_sha256'],blocks_sha256=sha(R/'blocks.json'),code_sha256=code)
    contract['contract_sha256']=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest();atomic_json(R/'inference_contract.json',contract)
    bits=dict(zip(map(tuple,plan['coords']),plan['origin_bits']));allowed=set(bits)
    candidates=[];selected=[];used=set()
    for group_bit in [1,2]:
        for b in sorted(blocks,key=lambda b:-len(b['coords'])):
            if not any(bits[tuple(c)]&group_bit for c in b['coords']):continue
            halo={(x,y) for x in range(b['x']-1,b['x']+CORE_TILES+1) for y in range(b['y']-1,b['y']+CORE_TILES+1)}&allowed
            if not all((R/'tiles'/str(x)/f'{y}.tile').is_file() for x,y in halo):continue
            selected.append(b);used|=halo;break
        else:raise RuntimeError(f'No complete pilot block for origin {group_bit}')
    for x,y in sorted(used):
        ok,reason,_=inspect_bytes((R/'tiles'/str(x)/f'{y}.tile').read_bytes())
        if not ok:raise RuntimeError(f'Pilot invalid tile: {x},{y}: {reason}')
    coords=sorted(map(list,used));digest=hashlib.sha256(json.dumps(coords,separators=(',',':')).encode()).hexdigest()
    pilot=dict(coords=coords,tile_count=len(coords),coords_sha256=digest,blocks=selected,verification=dict(status='download_verified',coords_sha256=digest,verified_tiles=len(coords)))
    atomic_json(R/'pilot_manifest.json',pilot)
    print(json.dumps(dict(contract=contract['contract_sha256'],blocks=len(blocks),pilot_blocks=[b['id'] for b in selected],pilot_tiles=len(coords)),indent=2),flush=True)
if __name__=='__main__':main()
