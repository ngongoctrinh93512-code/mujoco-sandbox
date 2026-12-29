"""Read only training-prefix videos; do not encode recorded future frames."""
import torch,numpy as np,json,hashlib
from collections import defaultdict
from pathlib import Path
from train_eval_stage1_v26_v3 import UnseenObstacleWAM,EGO_IDX
D=Path('cmdp_forecast')
ROOT=Path('/wam/data/full_545_v26')
@torch.inference_mode()
def main():
    assert torch.cuda.device_count()==1
    with np.load(D/'training.npz') as t:idx=t['idx'];ego=t['ego'];act=t['act']
    with (ROOT/'full_v26_windows.jsonl').open() as f:
        meta=sorted([x for x in map(json.loads,f) if x['split']=='train'],key=lambda z:z['wid'])
    assert len(meta)==34466 and len(idx)==11520
    grouped=defaultdict(list)
    for i,u in enumerate(idx):
        z=meta[u]
        assert z['work_date']<'2026-12-01' and np.allclose(np.array(z['state20'])[EGO_IDX],ego[i])
        grouped[z['rid']].append((i,z['wid']))
    assert len(grouped)==438
    device='cuda:0'
    model=UnseenObstacleWAM(arm='M1_WAM_Full17f',device=device)
    p=Path('/wam/out/stage2_545_ladder/seed_2601/M1_WAM_Full17f/state.pt')
    model.load_state_dict(torch.load(p,map_location='cpu',weights_only=False)['state_dict'],strict=True)
    model.eval();out=np.full((len(idx),256),np.nan,np.float32)
    for n,(rid,matches) in enumerate(grouped.items(),1):
        data=torch.load(ROOT/'latents_5t'/(rid+'.pt'),map_location='cpu',weights_only=False)
        mapwid={v:i for i,v in enumerate(data['wids'])}
        ix=[i for i,wid in matches];j=[mapwid[wid] for i,wid in matches]
        h=data['hist17_lat'][j];r=data['rgb1_lat'][j]
        _,y=model.predict_future(r.to(device),h.to(device),True,torch.from_numpy(ego[ix]).to(device),torch.from_numpy(act[ix]).to(device))
        out[ix]=y.float().cpu().numpy()
        if n%30==0 or n==1:print(n,len(grouped),flush=True)
    assert np.isfinite(out).all()
    np.savez_compressed(D/'m1_training.npz',m1=out,idx=idx,sha=hashlib.sha256(p.read_bytes()).hexdigest())
    print('DONE',out.shape,flush=True)
if __name__=='__main__':main()
