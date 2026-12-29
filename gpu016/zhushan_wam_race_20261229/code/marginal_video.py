"""Extract strictly future-only video embeddings. One real forward per site, candidate and condition."""
import sys,numpy as np,torch,json,hashlib,time
from pathlib import Path
from vae_encode_v26 import CleanWanVAE
from score_stage2_18clips_gpu import load_clip_latents
from train_eval_stage1_v26_v3 import EGO_IDX,UnseenObstacleWAM
from wam_dit5b_v26 import Wan5BWorldActionModel,DEFAULT_WAN5B_DIR
from train_f49_dual_physics_stage2b import PureFutureSlingRiskHead
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
@torch.no_grad()
def main():
    assert torch.cuda.device_count()==1
    torch.manual_seed(2919)
    root=Path('/wam/out')
    E=Path('encoder')
    nameview=sys.argv[1];part=int(sys.argv[2])
    folder=Path('render') if nameview=='center' else Path('panorama',nameview)
    sites=sorted(p.name for p in folder.glob('A????_S????'))
    assert len(sites)==20
    plans=json.load(open('code/marginal_menu.json'))
    subset=sorted(plans)[part::2]
    req=json.load(open(E/f'marginal_requests_{nameview}.json'))
    dev='cuda:0'
    vae=CleanWanVAE(device=dev,dtype=torch.bfloat16)
    inputs={}
    for s in sorted(req):
        h,r,n=load_clip_latents(vae,str(folder/s/'view.mp4'))
        assert n==17
        e=torch.tensor([req[s]['state20'][j] for j in EGO_IDX],dtype=torch.float32,device=dev)[None]
        actions=torch.tensor(req[s]['acts'],device=dev)
        inputs[s]=h.to(dev),r.to(dev),e.expand(len(actions),-1),actions
    del vae
    torch.cuda.empty_cache()
    for mode in ['M3_RGB1f','M1_WAM_Full17f','5B']:
        if mode=='5B':
            p=root/'dit5b_545full/wam_dit5b_lora.pt';ck=load(p)
            m=Wan5BWorldActionModel(model_dir=Path(DEFAULT_WAN5B_DIR),device=dev,dtype=torch.bfloat16,
                lora_r=int(ck['lora_r']),lora_alpha=float(ck['lora_alpha']),include_ffn_lora=ck.get('include_ffn_lora',False),
                grad_checkpoint=False,ode_steps_eval=2)
            m.load_trainable_state_dict(ck['trainable_state_dict'])
            sh=PureFutureSlingRiskHead(future_dim=256,hidden=128).to(dev).eval()
            sh.load_state_dict(ck['sling_head_state_dict'])
        else:
            p=root/'stage2_545_ladder/seed_2601'/mode/'state.pt'
            m=UnseenObstacleWAM(arm=mode,device=dev)
            m.load_state_dict(load(p)['state_dict'],strict=True)
        m.eval()
        sha=hashlib.sha256(p.read_bytes()).hexdigest()
        for treatment in (['full','single','zero','swap'] if mode=='5B' else ['full']):
            name=f'marginal_{nameview}_{part}_{mode}_{treatment}'
            if (E/(name+'.npz')).exists():continue
            results={}
            for s in subset:
                j=sites.index(s)
                h,r,e,a=inputs[s]
                if treatment=='swap':h,r=inputs[sorted(req)[(j+7)%len(req)]][:2]
                if treatment=='zero':h=h*0;r=r*0
                all_e,all_a=e,a
                vals=[]
                for pos in range(0,len(all_a),8):
                    e=all_e[pos:pos+8];a=all_a[pos:pos+8]
                    _,y=m.predict_future(r.expand(len(a),-1,-1,-1,-1),h.expand(len(a),-1,-1,-1,-1),
                        treatment!='single' and mode!='M3_RGB1f',e,a)
                    risk=m.risk_head(y)
                    q=m.ret_head(risk['fused_fut']).reshape(-1,1)
                    out=torch.cat([y,risk['obs16'],risk['risk3'],q],1)
                    if mode=='5B':
                        sling=sh(y)
                        out=torch.cat([out,sling['tension_viol_logit'].sigmoid().reshape(-1,1),sling['swing_viol_logit'].sigmoid().reshape(-1,1)],1)
                    assert torch.isfinite(out).all()
                    vals.append(out.cpu().float().numpy())
                results[s]=np.concatenate(vals)
                assert len(results[s])==len(plans[s])
                print(name,s,len(results[s]),flush=True)
            tmp=E/(name+'.partial.npz')
            np.savez_compressed(tmp,**results,sha=sha,menu=hashlib.sha256(Path('code/marginal_menu.json').read_bytes()).hexdigest())
            tmp.replace(E/(name+'.npz'))
            print(name,'verified',len(results),flush=True)
        del m
        torch.cuda.empty_cache()
if __name__=='__main__':main()
