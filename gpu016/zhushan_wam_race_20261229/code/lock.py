"""Fit all policies without reading raw/ or changing the physical model."""
from fit_world import *
import hashlib,sys
K=list(range(6))
MODES=['5B_full','sensors','M3_RGB1f_full','M1_WAM_Full17f_full','5B_single','5B_zero','5B_swap']
def configs():
    return list(itertools.product([1.,4.],[.1,1.,4.],[.10,.55],[.4,.85],[3.5,4.5],[.6,1.5]))
def best_policy(mode):
    out=cv(mode,configs())
    def score(key):
        a,_=metrics(out[key])
        return a[0]+a[1]*2-a[2]*6
    chosen=max(out,key=score)
    return chosen,metrics(out[chosen]),[dict(config=list(k),metric=metrics(v)) for k,v in out.items()]
def apply_policy(mode,key):
    v,lam,rho,blend,margin,risk=key
    idx=np.arange(len(new_conditions()))
    s=np.array([j for j,b,w in new_conditions()])
    W=[w for j,b,w in new_conditions()]
    pred=predict(scene_kernel(mode,vs=v),K,W,lam=lam,rho=rho)
    sel,sc=control(pred,K,blend=blend,margin=margin,risk=risk)
    return sel[s,idx].tolist(),pred[s,:,idx],sc[s,:,idx]
def lock():
    F.mkdir(exist_ok=True)
    cond=new_conditions();js=[j for j,b,w in cond]
    r=dict(primary='5B_full',scope=SIX,all_sites=S,menu=M[:7].tolist(),keys=[(S[j],b,w) for j,b,w in cond],
        objective='equal battery Scheme A CNY/h, no additional failures or physical collisions',actions={},params={},cv={})
    fc={};cs={}
    for m in MODES:
        key,cv_m,cs[m]=best_policy(m)
        r['params'][m]=key;r['cv'][m]=cv_m
        r['actions'][m],fc[m],_=apply_policy(m,key)
        print(m,key,cv_m)
    for m in MODES[1:]:
        tag=m+'_paired'
        r['actions'][tag],fc[tag],_=apply_policy(m,r['params']['5B_full'])
    y=Y[...,0]
    for tag,scores in [('Mean',y.mean(2)),('LCB',y.mean(2)-.5*y.std(2)),('Maximin',y.min(2)),('Median',np.median(y,axis=2))]:
        r['actions'][tag]=scores.argmax(1)[js].tolist()
    fc['Mean']=Y.mean(2)[js]
    for tag,arr in fc.items():
        assert arr.shape==(72,7,len(TAGS)) and np.isfinite(arr).all()
    for m,a in r['actions'].items():
        assert len(a)==72 and min(a)>=0 and max(a)<=6
        print(m,sum(np.array(a)!=r['actions']['5B_full']))
    np.savez_compressed(F/'forecasts.npz',**fc)
    (F/'validation.json').write_text(json.dumps(cs))
    inputs=sorted(list(Path('encoder').glob('*full.npz'))+list(Path('encoder').glob('5B_*.npz'))+list(R.glob('*.json'))+list(Path('code').glob('*.py')))
    r['sha256']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs}
    (F/'locked.json').write_text(json.dumps(r,indent=1))
if __name__=='__main__':lock()

