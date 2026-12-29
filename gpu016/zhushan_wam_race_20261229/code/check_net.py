"""CPU-only integrity check. Rebuild all features and all test outputs, without updating weights."""
from route_net import *
import hashlib
def verify():
    torch.set_num_threads(3)
    source=fetch()
    b={}
    for mode in VARIANTS:
        inputs,y,norm=prepare(mode,source)
        preds=np.load(E/f'pred_{mode}.npz')
        for seed in [2601,2602,2603]:
            path=E/f'net_{mode}_{seed}.pt'
            ck=torch.load(path,map_location='cpu',weights_only=True)
            assert ck['seed']==seed and ck['mode']==mode
            for k,params in norm.items():
                for a,r in zip(params,ck['norm'][k]):torch.testing.assert_close(a,r)
            m=Net(*ck['dims']).eval();m.load_state_dict(ck['state'])
            with torch.no_grad():z=torch.stack(m(*[torch.Tensor(x[n:]) for x in inputs]),dim=-1).numpy()
            err=abs(z-preds['s'+str(seed)])
            assert np.max(err)<.001,(mode,seed,np.max(err))
            b[path.name]=dict(maxabs=float(np.max(err)),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            print(path.name,np.max(err),flush=True)
    (E/'cpu_verify.json').write_text(json.dumps(b))
if __name__=='__main__':verify()

