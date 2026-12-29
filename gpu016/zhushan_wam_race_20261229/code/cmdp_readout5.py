"""Offline CPU-only export of existing small decoder layers. Checkpoint hashes
must match the exact two deployed backbones. No data or fitting is used."""
from pathlib import Path
import numpy as np,os,json,hashlib
from cmdp_vision_server import DIGEST
def decode(y,d,kind):
    from scipy.special import ndtr
    y=np.atleast_2d(y)
    def layer(index,what):
        return d[f'{kind}.{index}.{what}']
    x=(y-y.mean(1,keepdims=True))/np.sqrt(y.var(1,keepdims=True)+1e-5)
    x=x*layer(0,'weight')+layer(0,'bias')
    h=x@layer(1,'weight').T+layer(1,'bias')
    return (h*ndtr(h))@layer(3,'weight').T+layer(3,'bias')
def export():
    import torch
    assert os.getenv('CUDA_VISIBLE_DEVICES')==''
    root=Path('/wam/out')
    for name,h in DIGEST.items():
        big=name=='5B_full'
        p=root/('dit5b_545full/wam_dit5b_lora.pt' if big else 'stage2_545_ladder/seed_2601/M1_WAM_Full17f/state.pt')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h
        ck=torch.load(p,map_location='cpu',weights_only=False)
        sd=ck['trainable_state_dict' if big else 'state_dict']
        layers={}
        for kind,n in [('obs16_dec',16),('risk_dec',3)]:
            prefix='risk_head.'+kind+'.'
            model=torch.nn.Sequential(torch.nn.LayerNorm(256),torch.nn.Linear(256,128),torch.nn.GELU(),torch.nn.Linear(128,n))
            state={k[len(prefix):]:v for k,v in sd.items() if k.startswith(prefix)}
            model.load_state_dict(state,strict=True)
            layers.update({kind+'.'+k:v.float().numpy() for k,v in state.items()})
            x=np.random.default_rng(502).normal(size=(14,256)).astype(np.float32)
            layers[kind+'_x']=x
            layers[kind+'_expected']=model(torch.from_numpy(x)).detach().numpy()
        np.savez_compressed(Path('cmdp_readout5')/(name+'.npz'),sha=h,**layers)
        print(name,'ok',flush=True)
if __name__=='__main__':export()
