"""No action tokens. Direct regression from the recorded prefix, at fixed epochs/seeds."""
from encode import *
from train_eval_stage2_full import load_stage2_data
from torch import nn
from torch.nn import functional as F
def inputs(tr,va):
    res={}
    for key in ('ego','hist5','rgb1'):
        X=torch.cat([tr[key],va[key]],dim=0).to(dev).float()
        if key!='ego':
            # 48 channels at 5 or 1 latent times. Compress every spatial map to 2 x 4.
            X=F.avg_pool2d(X.flatten(1,2),kernel_size=(4,4)).flatten(1)
        mu=X[:len(tr['wid'])].mean(0)
        sd=X[:len(tr['wid'])].std(0).clamp(min=.01)
        res[key]=((X-mu)/sd).clamp(-6,6)
        print(key,tr[key].shape,res[key].shape,flush=True)
        torch.save((mu.cpu(),sd.cpu()),'encoder/norm_'+key+'.pt')
    return res
class Head(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.sensor=nn.Sequential(nn.Linear(14,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        if n:self.video=nn.Sequential(nn.Linear(n,192),nn.LayerNorm(192),nn.SiLU(),nn.Dropout(.25),
                            nn.Linear(192,64),nn.SiLU())
        self.reg=nn.Sequential(nn.Linear(128 if n else 64,96),nn.SiLU(),nn.Linear(96,1))
    def forward(self,s,v):
        h=self.sensor(s)
        return self.reg(h if v is None else torch.cat([h,self.video(v)],dim=1)).flatten()
def main():
    tr,va,_=load_stage2_data(Path('/wam/data/full_545_v26'))
    X=inputs(tr,va)
    N=len(tr['wid']); y=tr['max_obs'].float().to(dev)
    I=np.linspace(0,len(va['wid'])-1,1600).round().astype(int)
    result={'H':va['max_obs'].tolist(),'flight':np.unique(va['rid'],return_inverse=True)[1].tolist(),
        'day':np.unique(va['date'],return_inverse=True)[1].tolist(),'loaded':va['ego'][:,2].tolist()}
    assert N==34466 and len(va['wid'])==7422
    for name in ('ego','rgb1','hist5'):
        v=X[name] if name!='ego' else None
        for seed in [2601,2602,2603]:
            torch.manual_seed(seed)
            m=Head(v.shape[1] if v is not None else 0).to(dev)
            opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=32)
            for epoch in range(32):
                for rows in torch.randperm(N,device=dev).split(512):
                    pred=m(X['ego'][rows],v[rows] if v is not None else None)
                    loss=F.smooth_l1_loss(pred,y[rows],beta=1.)
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                sched.step()
            tag=name+'_'+str(seed)
            m.eval()
            with torch.no_grad():
                result[tag]=m(X['ego'][N:],v[N:] if v is not None else None).float().tolist()
            torch.save(m.cpu().state_dict(),'encoder/head_'+tag+'.pt')
            print('trained',tag,sum(p.numel() for p in m.parameters()),flush=True)
    Path('encoder/prefix.json').write_text(json.dumps(result,allow_nan=False))
if __name__=='__main__':main()
