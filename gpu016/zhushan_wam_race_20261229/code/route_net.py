"""Retrieve and reweight evidence for the next eight seconds, without ground-truth future actions."""
from pathlib import Path
import numpy as np,torch,sys,time,json,os
from torch import nn
from torch.nn import functional as fn
E=Path('encoder');n=34466
VARIANTS=['track','prefix','future','joint']
class Net(nn.Module):
    def __init__(self,d,c,v,f):
        super().__init__()
        self.rel=nn.Sequential(nn.Linear(c,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,4))
        self.base=nn.Sequential(nn.Linear(d,128),nn.SiLU(),nn.Dropout(.12),nn.Linear(128,64),nn.SiLU())
        self.qry=nn.Linear(64,4)
        self.video=nn.Sequential(nn.Linear(v,192),nn.LayerNorm(192),nn.SiLU(),nn.Dropout(.28),nn.Linear(192,48),nn.SiLU()) if v else None
        self.wam=nn.Sequential(nn.Linear(f,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.2),nn.Linear(96,48),nn.SiLU()) if f else None
        self.out=nn.Sequential(nn.Linear(64+int(v>0)*48+int(f>0)*48+8,96),nn.SiLU(),nn.Linear(96,3))
    def forward(self,x,g,y,anchor,v,f):
        h=self.base(x)
        logits=self.rel(g)+self.qry(h)[:,None,:]*g[:,:,7:8]
        a=logits.softmax(dim=1)
        m=(a*y[:,:,None]).sum(1)
        sd=((a*(y[:,:,None]-m[:,None,:]).square()).sum(1)+.01).sqrt()
        u=[h,m*.4,sd*.25]
        if self.video is not None:u.append(self.video(v))
        if self.wam is not None:u.append(self.wam(f))
        r=self.out(torch.cat(u,1))
        pred=anchor+m.mean(1)+r[:,0]
        return pred,fn.softplus(r[:,1])+.12,anchor+m.mean(1)+r[:,2]
def fetch():
    a,b=[np.load(E/f'{s}_inputs.npz') for s in ('temporal','remaining')]
    ref=np.load(E/'neighbor.npz');idx=ref['order'];ix=ref['ix']
    def merge(k):return np.concatenate((a[k],b[k]))[idx]
    supplies=[np.load(E/f'{suffix}_{j}.npz') for suffix,t in [('date',5),('remain',4)] for j in range(t)]
    def read(k):return np.concatenate([o[k] for o in supplies])[idx].astype('f')
    assert np.array_equal(merge('use'),np.arange(n+7422))
    assert ix.max()<n and not (merge('day')[ix]==merge('day')[:,None]).any()
    assert np.array_equal(np.concatenate([z['i'] for z in supplies]),np.r_[np.arange(18942),np.arange(22946)])
    y=merge('y');mem=merge('memory');A=merge('actions')
    labels=y[:n][ix];anchor=mem[:,14]
    assert np.allclose(anchor,np.median(labels[:,:8],1),atol=1e-5)
    delta=labels-anchor[:,None]
    g=ref['g'];v=read('h');f=read('x');ego=read('ego')
    motion=g[:,0,-4:]
    assert f.shape==(n+7422,276) and ego.shape==(n+7422,14)
    # No y from the evaluation partition is returned.
    return g,delta,anchor,mem,A,motion,v,f,ego,ix,y[:n]
def distance(x,ix):
    # Relative similarity to each historical observation
    result=[]
    for t in range(0,len(x),512):
        d=x[ix[t:t+512]]-x[t:t+512,None]
        result.append(np.sqrt(np.mean(d*d,-1)))
    return np.concatenate(result)
def prepare(mode,source):
    g,dy,anchor,mem,A,motion,v,f,ego,ix,y=source
    norm={}
    def scale(x,k):
        mean=x[:n].reshape(-1,x.shape[-1]).mean(0)
        sd=x[:n].reshape(-1,x.shape[-1]).std(0).clip(.01)
        norm[k]=(torch.tensor(mean),torch.tensor(sd))
        return ((x-mean)/sd).clip(-6,6).astype('f')
    xs=[mem,ego,motion,A.mean(1),A[:,0],A[:,-1],A.std(1)]
    G=[g,dy[...,None],abs(dy[...,None])]
    if mode in ('joint','prefix'):
        v=scale(v,'v')
        G.append(distance(v,ix)[...,None])
    else:v=v[:,:0]
    if mode in ('joint','future'):
        obs=f[:,256:272];risk=f[:,272:]
        xs+=[risk,obs[:,::2],(risk[:,1]-anchor)[:,None],obs.max(1,keepdims=True)-anchor[:,None]]
        G.extend([(dy+anchor[:,None]-risk[:,1:2])[...,None],(risk[ix,1]-risk[:,1:2])[...,None]])
        f=scale(f,'f')
        G.append(distance(f,ix)[...,None])
    else:f=f[:,:0]
    X=scale(np.column_stack(xs),'x');G=scale(np.concatenate(G,-1),'g')
    return (X,G,dy,anchor,v,f),y,norm
def train(mode):
    t=time.monotonic()
    inputs,y,norm=prepare(mode,fetch())
    dims=[inputs[k].shape[-1] for k in (0,1,4,5)]
    print(mode,'features',dims,round(time.monotonic()-t),flush=True)
    dev='cuda:0'
    assert torch.cuda.device_count()==1
    data=[torch.tensor(x,dtype=torch.float32,device=dev) for x in inputs]
    target=torch.tensor(y,device=dev)
    assert len(target)==n and all(len(x)==n+7422 for x in data)
    preds={}
    for seed in [2601,2602,2603]:
        torch.manual_seed(seed)
        model=Net(*dims).to(dev)
        opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.02)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,32)
        for epoch in range(32):
            for j in torch.randperm(n,device=dev).split(512):
                pred,s,high=model(*(x[j] for x in data))
                e=target[j]-pred;r=target[j]-high
                loss=(fn.smooth_l1_loss(pred,target[j],beta=.55)+
                     .07*(e.abs()/s+s.log()).mean()+.2*torch.maximum(.9*r,-.1*r).mean())
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.0);opt.step()
            sched.step()
            if epoch in (0,7,15,23,31):print(mode,seed,epoch,float(loss.detach()),round(time.monotonic()-t),flush=True)
        model.eval()
        with torch.no_grad():
            res=torch.stack(model(*(x[n:] for x in data)),dim=-1).cpu().numpy()
        assert np.isfinite(res).all()
        preds['s'+str(seed)]=res
        torch.save(dict(dims=dims,state=model.cpu().state_dict(),norm=norm,mode=mode,seed=seed),
             E/f'net_{mode}_{seed}.pt')
    np.savez_compressed(E/f'pred_{mode}.npz',**preds)
    print('complete',mode,round(time.monotonic()-t),flush=True)
if __name__=='__main__':train(sys.argv[1])

