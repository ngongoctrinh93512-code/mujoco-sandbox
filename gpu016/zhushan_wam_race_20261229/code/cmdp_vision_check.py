"""Read-only, no response labels or held-out camera clips. Host-side API check."""
import time,json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cmdp_vision as cv

def main():
    status=cv.status()
    assert all(s['ok'] and not s['missing'] for s in status.values()),status
    assert len(set(s['digest'] for s in status.values()))==1
    # Identical onboard test vectors across workers, no environment ground truth.
    k=('A0009_S0026','out',0)
    e=np.array([.96,0,0,0,.4,1,1,.8,0,0,0,.05,0,0],dtype='<f4')
    a=np.zeros((16,7),dtype='<f4')
    a[:,2]=1.;a[:,4]=1.;a[:,6]=np.arange(1,17)/16.
    vals=np.concatenate([e,a.ravel()]).astype('<f4')
    reports=[]
    for m in cv.MODES:
        def single(g):
            t=time.monotonic()
            v=cv._send((m,[k],vals[None],[g]))
            return v[0],time.monotonic()-t
        with ThreadPoolExecutor(max_workers=len(cv.CARDS)) as pool:
            rows=list(pool.map(single,cv.CARDS))
        y=np.stack([s[0] for s in rows])
        assert np.isfinite(y).all() and y.shape==(len(cv.CARDS),256) and y.std()>0
        t=time.monotonic()
        y0=cv.query(m,*k,e,a)
        one=time.monotonic()-t
        actions=np.repeat(a[None],24,axis=0)
        actions[:, :, 2]+=np.linspace(0,.1,24)[:,None]
        t=time.monotonic()
        z=cv.query_batch(m,*k,e,actions)
        many=time.monotonic()-t
        assert z.shape==(24,256) and np.isfinite(z).all()
        r=dict(mode=m,cards=list(cv.CARDS),single_s=[s[1] for s in rows],repeat_s=one,
               batch24_s=many,across_cards_max_abs=float(abs(y-y0).max()),
               batch_vs_single_max_abs=float(abs(z[0]-y0).max()),action_l2=float(np.linalg.norm(z[0]-z[-1])))
        assert r['action_l2']>0.
        print(json.dumps(r),flush=True)
        reports.append(r)
    return dict(checks=reports,clips=next(iter(status.values()))['clips'],digest=next(iter(status.values()))['digest'])

if __name__=='__main__':
    print(json.dumps(main()),flush=True)
