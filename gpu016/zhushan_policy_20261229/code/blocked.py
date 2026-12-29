"""Date split x spatially buffered trajectories vs equal-size random thinning."""
from prefix import *
from pathlib import Path
def splits(routes):
    tr,va=routes['tr'],routes['val']
    for j,p in [(0,30),(0,70),(1,30)]:
        cut=np.percentile(va[:,j],p)
        f=(tr[:,12+j*2]>cut+15 if p<50 else tr[:,13+j*2]<cut-15)
        g=(va[:,13+j*2]<cut if p<50 else va[:,12+j*2]>cut)
        yield ('xy'[j]+str(p)),np.where(f)[0],np.where(g)[0]
def main():
    tr,va,_=load_stage2_data(Path('/wam/data/full_545_v26'))
    routes=np.load('encoder/local_routes.npz')
    for key,d in [('tr',tr),('val',va)]:
        assert np.allclose(routes[key][:,7],d['max_obs'].numpy(),atol=1.e-5)
        assert np.array_equal(routes[key][:,11],[int(w.split('_f')[-1]) for w in d['wid']])
    X={}
    for k in ['ego','rgb1','hist5']:
        u=torch.cat([tr[k],va[k]],dim=0).to(dev).float()
        X[k]=F.avg_pool2d(u.flatten(1,2),kernel_size=(4,4)).flatten(1) if k!='ego' else u
    result={}
    for fold,keep,test in splits(routes):
        result[fold]={'test':test.tolist(),'ntrain':len(keep)}
        for how in ('blocked','random'):
            for seed in [2601,2602,2603]:
                train_idx=keep if how=='blocked' else np.sort(np.random.default_rng(seed).choice(len(tr['wid']),len(keep),replace=False))
                N=len(train_idx);idx=np.r_[train_idx,len(tr['wid'])+test]
                y=tr['max_obs'][train_idx].float().to(dev)
                arr={}
                for k,x in X.items():
                    u=x[idx]
                    arr[k]=((u-u[:N].mean(0))/u[:N].std(0).clamp(min=.01)).clamp(-6,6)
                for name in ('ego','rgb1','hist5'):
                    v=arr[name] if name!='ego' else None
                    torch.manual_seed(seed)
                    m=Head(v.shape[1] if v is not None else 0).to(dev)
                    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
                    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=32)
                    for epoch in range(32):
                        for rows in torch.randperm(N,device=dev).split(512):
                            pred=m(arr['ego'][rows],v[rows] if v is not None else None)
                            opt.zero_grad(set_to_none=True)
                            F.smooth_l1_loss(pred,y[rows],beta=1.).backward();opt.step()
                        sched.step()
                    tag=how+'_'+str(seed)+'_'+name
                    m.eval()
                    with torch.no_grad():
                        result[fold][tag]=m(arr['ego'][N:],v[N:] if v is not None else None).float().tolist()
                a=routes['tr'][train_idx,:7].copy()
                b=routes['val'][test,:7].copy()
                a[:,6]*=20;b[:,6]*=20
                ds,k=torch.cdist(torch.tensor(b,dtype=torch.float64),torch.tensor(a,dtype=torch.float64)).topk(8,largest=False)
                result[fold][how+'_'+str(seed)+'_track']=np.median(routes['tr'][train_idx,7][k.numpy()],1).tolist()
                print(fold,how,seed,N,len(test),flush=True)
        Path('encoder/blocked.json').write_text(json.dumps(result,allow_nan=False))
if __name__=='__main__':main()
