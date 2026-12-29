"""Re-evaluate the original temporal holdout, changing ONLY how plans are supplied."""
from encode import *
from train_eval_stage2_full import load_stage2_data
from train_eval_stage1_v26_v3 import build_obs_pairs
import csv
@torch.no_grad()
def main():
    t=time.monotonic()
    tr,va,_=load_stage2_data(Path('/wam/data/full_545_v26'))
    assert len(tr['wid'])==34466 and len(va['wid'])==7422
    assert not set(tr['date'])&set(va['date']) and not set(tr['rid'])&set(va['rid'])
    I=torch.linspace(0,len(va['wid'])-1,1600,dtype=torch.float64).round().long()
    assert np.array_equal(I.numpy(),np.linspace(0,7421,1600).round().astype(int))
    print('loaded',time.monotonic()-t,flush=True)
    tE=tr['ego'];vE=va['ego'][I]
    def knn(x,y):
        scale=x.std(0).clamp(min=.001)
        return torch.cat([torch.cdist(part/scale,x/scale).topk(32,largest=False).indices for part in y.split(128)])
    near=knn(tE,vE)
    past=tr['act16'][near].mean(1)
    real=va['act16'][I]
    joint=knn(torch.cat([tE,tr['act16'].flatten(1)],1),torch.cat([vE,real.flatten(1)],1))
    out={'flight':np.unique([va['rid'][int(i)] for i in I],return_inverse=True)[1].tolist(),
        'day':np.unique([va['date'][int(i)] for i in I],return_inverse=True)[1].tolist(),
        'loaded':vE[:,2].tolist(),'H':va['max_obs'][I].tolist(),'u':va['obs_safe_u'][I].tolist(),
        'KnnE':tr['max_obs'][near].mean(1).tolist(),'KnnEA':tr['max_obs'][joint].mean(1).tolist(),
        'KnnA':tr['max_obs'][knn(tr['act16'].flatten(1),real.flatten(1))].mean(1).tolist(),
        'pairs':build_obs_pairs(dict(max_obs=va['max_obs'][I]),1600,5.,2601).tolist()}
    del tr
    ck=read(R/'dit5b_545full/wam_dit5b_lora.pt')
    m=Wan5BWorldActionModel(model_dir=Path(DEFAULT_WAN5B_DIR),device=dev,dtype=torch.bfloat16,
                lora_r=int(ck['lora_r']),lora_alpha=float(ck['lora_alpha']),include_ffn_lora=ck.get('include_ffn_lora',False),
                grad_checkpoint=False,ode_steps_eval=2)
    m.load_trainable_state_dict(ck['trainable_state_dict']);m.eval()
    path=Path('encoder/forecast.json')
    for mode in ['realized','estimated','last','zero']:
        h=[];q=[]
        for j,ids in enumerate(I.split(32)):
            batch=slice(j*32,(j+1)*32)
            act=real[batch] if mode=='realized' else past[batch]
            x1,x5=va['rgb1'][ids].to(dev),va['hist5'][ids].to(dev)
            if mode=='zero':
                x1=x1*0;x5=x5*0
            _,yf=m.predict_future(x1,x5,mode!='last',vE[batch].to(dev),act.to(dev),n_steps=2)
            p=m.risk_head(yf)
            h.extend((p['risk3'][:,1]*10.).float().tolist())
            q.extend(m.ret_head(p['fused_fut']).reshape(-1).float().tolist())
            if j%10==0:print(mode,j,round(time.monotonic()-t),flush=True)
        out[mode]=dict(H=h,q=q)
        path.write_text(json.dumps(out,allow_nan=False))
        print(mode,np.mean(abs(np.array(h)-out['H'])),flush=True)
if __name__=='__main__':main()
