"""Read stripped VAE features and apply all nine saved heads to the 20 synthetic clips."""
from prefix import *
@torch.no_grad()
def main():
    vae=CleanWanVAE(device=dev,dtype=torch.bfloat16)
    out={}
    for p in sorted(Path('render').glob('A*')):
        req=json.load(open(p/'req.json'))
        h,r,n=load_clip_latents(vae,str(p/'view.mp4'))
        assert n==17
        scale={}
        for name,x in [('ego',torch.tensor([req['state20'][j] for j in EGO_IDX])[None]),('hist5',h),('rgb1',r)]:
            mu,sd=read('encoder/norm_'+name+'.pt')
            if name!='ego':x=F.avg_pool2d(x.float().flatten(1,2),kernel_size=(4,4)).flatten(1)
            scale[name]=((x.cpu().float()-mu)/sd).clamp(-6,6)
        results={}
        for name in scale:
            v=None if name=='ego' else scale[name]
            m=Head(0 if v is None else v.shape[1]).eval()
            for seed in [2601,2602,2603]:
                k=name+'_'+str(seed)
                m.load_state_dict(read('encoder/head_'+k+'.pt'))
                results[k]=float(m(scale['ego'],v).item())
        out[p.name]=results
    Path('encoder/transfer_pred.json').write_text(json.dumps(out,allow_nan=False))
    print('transfer',len(out),flush=True)
if __name__=='__main__':main()
