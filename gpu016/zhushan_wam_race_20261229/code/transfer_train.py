"""Small offline contextual policy. Direct policy gradient with full counterfactual feedback.
One decision per battery. No bootstrapping across batteries. No labels from target sites.
"""
import torch,numpy as np,sys,time,json
from pathlib import Path
from torch import nn
from torch.nn import functional as F
E=Path('encoder')
def load_features(mode):
    p=np.load(E/'transfer.npz');tr=p['tr'];arm=p['arm'];labels=p['labels']
    def z(x):
        rows=x[tr].reshape(-1,x.shape[-1])
        return ((x-rows.mean(0))/rows.std(0).clip(1.e-4)).clip(-3,3)
    x=z(p['x'])
    a=(arm-[35,9.5,77])/[6,1,5]
    v=z(p[mode]) if mode!='sensors' else np.zeros((20,7,1))
    def design(s,w):
        return [np.c_[x[s],w],np.tile(a,(len(s),1,1)),v[s]]
    train=design(np.repeat(tr,6),np.tile(p['w'],(len(tr),1)))
    query=design(p['who'],p['q'])
    reward,safe,coll=np.moveaxis(labels.transpose(0,2,1,3).reshape(-1,7,3),-1,0)
    util=(reward-120*(1.-safe)-300*coll)/150.
    return train,query,util,safe,coll
class Actor(nn.Module):
    def __init__(self,s,v):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(s,32),nn.Tanh())
        self.v=nn.Sequential(nn.Dropout(.3),nn.Linear(v,24),nn.LayerNorm(24),nn.Tanh())
        self.net=nn.Sequential(nn.Linear(32+24+3,48),nn.SiLU(),nn.Linear(48,4))
    def forward(self,x,a,v):
        h=self.state(x)
        vis=self.v(v)
        r=self.net(torch.cat([h[:,None].expand(-1,7,-1),a,vis],-1))
        # prior discourages potentially low clearance, retaining all actions
        prior=-.55*F.relu(-a[:,:,0])+.12*a[:,:,2]
        return r[:,:,0]+prior,r[:,:,1],r[:,:,2:]
def main():
    torch.set_num_threads(1);dev='cuda:0' if torch.cuda.is_available() else 'cpu'
    modes=['5B_full','sensors','M1_WAM_Full17f_full','M3_RGB1f_full','5B_zero','5B_swap','5B_single']
    t=time.time();out={}
    for mode in modes:
        tr,te,util,safe,coll=load_features(mode)
        def T(x):return torch.tensor(x,device=dev,dtype=torch.float32)
        train=list(map(T,tr));query=list(map(T,te));target=T(util)
        event=T(np.stack([1.-safe,coll],2));base=target.mean(1,keepdim=True)
        probs=[];weights=[];record=[]
        for seed in [2601,2602,2603,2604,2605]:
            torch.manual_seed(seed)
            model=Actor(tr[0].shape[-1],tr[2].shape[-1]).to(dev)
            opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.03)
            hist=[]
            for step in range(160):
                logit,value,logrisk=model(*train)
                lp=F.log_softmax(logit,1);prob=lp.exp()
                reward=(prob*(target-base)).sum(1).mean()
                entropy=-(prob*lp).sum(1).mean()
                loss=-reward-.07*entropy+.5*F.smooth_l1_loss(value,target)+.6*F.binary_cross_entropy_with_logits(logrisk,event)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step in (0,39,79,119,159):hist.append([step,float(reward.detach()),float(loss.detach())])
            model.eval()
            with torch.no_grad():probs.append(model(*query)[0].softmax(1).cpu().numpy())
            weights.append(model.cpu().state_dict());record.append(hist)
        p=np.mean(probs,0);assert p.shape==(30,7) and np.isfinite(p).all()
        out[mode]=dict(actions=p.argmax(1).tolist(),probabilities=p.tolist(),train=record)
        torch.save(weights,E/f'actor_{mode}.pt')
        print(mode,dev,round(time.time()-t),np.bincount(p.argmax(1),minlength=7),flush=True)
    (E/'actors.json').write_text(json.dumps(out,allow_nan=False))
if __name__=='__main__':main()

