"""Parallel 5B future encoder. Only previous/current-frame latents and historical intents enter."""
from world import *
from train_eval_stage2_full import load_stage2_data
@torch.no_grad()
def extract():
    shard,total=map(int,sys.argv[1:3]);t=time.monotonic()
    assert torch.cuda.device_count()==1
    p=Path('encoder')
    I=np.load(p/'remaining_inputs.npz')
    use=I['use']
    chunk=np.array_split(np.arange(len(use)),total)[shard]
    tr,va,_=load_stage2_data(Path('/wam/data/full_545_v26'))
    idx=torch.from_numpy(use[chunk])
    def gather(k):return torch.cat((tr[k],va[k]))[idx]
    Y=gather('max_obs').numpy()
    assert np.allclose(I['y'][chunk],Y)
    rid=tr['wid']+va['wid']
    assert np.array_equal([int(rid[j].split('_f')[-1]) for j in idx],I['time'][chunk])
    act=torch.from_numpy(I['actions'][chunk])
    ego=gather('ego')
    h,r=gather('hist5'),gather('rgb1')
    del tr,va
    dev='cuda:0'
    ck=load('/wam/out/dit5b_545full/wam_dit5b_lora.pt')
    m=Wan5BWorldActionModel(model_dir=Path(DEFAULT_WAN5B_DIR),device=dev,dtype=torch.bfloat16,
            lora_r=int(ck['lora_r']),lora_alpha=float(ck['lora_alpha']),include_ffn_lora=ck.get('include_ffn_lora',False),
            grad_checkpoint=False,ode_steps_eval=2)
    m.load_trainable_state_dict(ck['trainable_state_dict']);m.eval()
    print('loaded',shard,len(chunk),round(time.monotonic()-t),flush=True)
    X=[]
    for k,j in enumerate(torch.arange(len(idx)).split(32)):
        _,latent=m.predict_future(r[j].to(dev),h[j].to(dev),True,ego[j].to(dev),act[j].to(dev))
        risk=m.risk_head(latent);q=m.ret_head(risk['fused_fut'])
        x=torch.cat([latent,risk['obs16']*10.,risk['risk3']*10.,q[:,None]],dim=1)
        assert torch.isfinite(x).all()
        X.append(x.float().cpu().numpy())
        if k%15==0:print(k,len(chunk),round(time.monotonic()-t),flush=True)
    avg=torch.nn.functional.avg_pool2d(h.float().flatten(1,2),kernel_size=(4,4)).flatten(1)
    # keep everything on host for fitting. Export only predictions.
    np.savez(p/f'remain_{shard}.npz',x=np.vstack(X),i=chunk,ego=ego.numpy(),h=avg.half().numpy())
    print('done',shard,len(chunk),round(time.monotonic()-t),flush=True)
if __name__=='__main__':extract()
