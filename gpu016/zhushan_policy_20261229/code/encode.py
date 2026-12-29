"""Independent forward passes on new, pose-matched videos. No rewards mounted."""
from pathlib import Path
import hashlib,json,sys,time
import torch,numpy as np
from score_stage2_18clips_gpu import load_clip_latents
from train_true_expert_bc_p0 import GaussianExpertBCPolicy,extract_visual_features_144d
from train_eval_stage1_v26_v3 import EGO_IDX,UnseenObstacleWAM
from train_f49_dual_physics_stage2b import PureFutureSlingRiskHead
from wam_dit5b_v26 import Wan5BWorldActionModel,DEFAULT_WAN5B_DIR
from vae_encode_v26 import CleanWanVAE
from collections import defaultdict
torch.manual_seed(2926)
assert torch.cuda.device_count()==1
dev='cuda:0'
R=Path('/wam/out')
def read(p):return torch.load(p,map_location='cpu',weights_only=False)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
@torch.no_grad()
def main():
    sites=sys.argv[1:]
    vae=CleanWanVAE(device=dev,dtype=torch.bfloat16)
    bc=GaussianExpertBCPolicy()
    bc.load_state_dict(read(R/'true_expert_bc_p0/pi_bc_expert.pt')['state_dict'])
    bc=bc.to(dev).eval()
    results={};inp={}
    for site in sites:
        folder=Path('render')/site
        assert (folder/'done').read_text().strip()=='2/1,17'
        req=json.loads((folder/'req.json').read_text())
        h,r,n=load_clip_latents(vae,str(folder/'view.mp4'))
        assert n==17
        ego=torch.tensor([req['state20'][j] for j in EGO_IDX],device=dev,dtype=torch.float32)[None]
        act=torch.tensor(req['acts'],device=dev,dtype=torch.float32)
        assert act.shape==(7,16,7) and torch.isfinite(act).all()
        feat=extract_visual_features_144d(r,h).to(dev)
        bcmd=bc.decode_physical_action(bc(ego,feat)[0])
        results[site]=dict(video=digest(folder/'view.mp4'),request=digest(folder/'req.json'),
                bc={k:float(v[0]) for k,v in bcmd.items()})
        inp[site]=(h.to(dev),r.to(dev),ego.expand(7,-1),act)
    del vae
    torch.cuda.empty_cache()
    for name in ['M1_WAM_Full17f','M3_RGB1f','dit5b']:
        if name=='dit5b':
            file=R/'dit5b_545full/wam_dit5b_lora.pt'
            ck=read(file)
            m=Wan5BWorldActionModel(model_dir=Path(DEFAULT_WAN5B_DIR),device=dev,dtype=torch.bfloat16,
                lora_r=int(ck['lora_r']),lora_alpha=float(ck['lora_alpha']),include_ffn_lora=ck.get('include_ffn_lora',False),
                grad_checkpoint=False,ode_steps_eval=2)
            m.load_trainable_state_dict(ck['trainable_state_dict'])
            sh=PureFutureSlingRiskHead(future_dim=256,hidden=128).to(dev).eval()
            sh.load_state_dict(ck['sling_head_state_dict'])
        else:
            file=R/'stage2_545_ladder/seed_2601'/name/'state.pt'
            m=UnseenObstacleWAM(arm=name,device=dev)
            m.load_state_dict(read(file)['state_dict'],strict=True)
        m.eval()
        sha=digest(file)
        for si,site in enumerate(sites):
            h,r,ego,act=inp[site]
            for mode in (['normal','mask','single'] if name=='dit5b' else ['normal']):
                torch.cuda.synchronize(); t=time.perf_counter()
                x1,x5=(r,h) if mode!='mask' else (torch.zeros_like(r),torch.zeros_like(h))
                _,y=m.predict_future(x1.expand(7,-1,-1,-1,-1),x5.expand(7,-1,-1,-1,-1),
                    mode!='single' and name!='M3_RGB1f',ego,act)
                ro=m.risk_head(y)
                score=m.ret_head(ro['fused_fut']).reshape(-1)
                a={'H':(ro['risk3'][:,1]*10).tolist(),'q':score.tolist(),'sha':sha}
                if name=='dit5b':
                    sl=sh(y)
                    a.update(T=sl['tension_viol_logit'].sigmoid().reshape(-1).tolist(),S=sl['swing_viol_logit'].sigmoid().reshape(-1).tolist())
                torch.cuda.synchronize()
                a['seconds']=time.perf_counter()-t
                assert len(a['H'])==len(a['q'])==7
                results[site][name+('' if mode=='normal' else '_'+mode)]=a
            print(name,site,'forward pass complete',flush=True)
        del m
        torch.cuda.empty_cache()
    for site,d in results.items():
        p=Path('encoder')/(site+'.json')
        p.write_text(json.dumps(d,allow_nan=False))
if __name__=='__main__':main()
