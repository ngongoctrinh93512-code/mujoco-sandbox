"""Construct historical route memory from earlier training flights only.
Training rows have no neighbors on their own date. Validation neighbors are strictly pre-December.
No future trajectory values or identity fields are features. Raw positions stay on this host."""
from pathlib import Path
import numpy as np, json, os
from scipy.spatial import cKDTree
from collections import defaultdict
root=Path(os.environ['BASE'])/'data/full_545_v26'
E=Path('encoder')
xy=np.load(E/'local_routes.npz')
a=defaultdict(list)
for line in open(root/'full_v26_windows.jsonl'):
    w=json.loads(line);a[w['split']].append((w['wid'],w['work_date'],w['rid'],w['t0_idx'],w['action_tok'] if w['split']=='train' else None))
tr=sorted(a['train']);va=sorted(a['val'])
meta=tr+va
n=len(tr)
assert n==34466 and len(va)==7422
r=np.vstack([xy['tr'],xy['val']])
assert np.array_equal(r[:,11],[m[3] for m in meta])
labels=json.load(open(root/'full_v26_obs_targets.json'))
assert np.max(abs(r[:,7]-np.array([labels[m[0]]['max_obs_m'] for m in meta])))<1.e-5
day=np.unique([m[1] for m in meta],return_inverse=True)[1]
rid=np.unique([m[2] for m in meta],return_inverse=True)[1]
assert day[n:].min()>day[:n].max()
tact=np.array([m[4] for m in tr],dtype=np.float32)
P=r[:,:7].copy()
P[:,6]*=20
out=np.empty((len(P),16,7),np.float32)
X=np.empty((len(P),33),np.float32)
for d in np.unique(day):
    keep=np.flatnonzero(day[:n]!=d)
    ids=np.flatnonzero(day==d)
    dis,idx=cKDTree(P[keep]).query(P[ids],k=32)
    ix=keep[idx]
    assert not (rid[ix]==rid[ids,None]).any()
    wt=1/(1.+dis[:,:16])**2
    wt/=wt.sum(1,keepdims=True)
    out[ids]=np.einsum('bn,bnxy->bxy',wt,tact[ix[:,:16]])
    ys=r[ix,7]
    F=[dis[:,0],dis[:,7],dis[:,-1],ys[:,0],(ys[:,:16]*wt).sum(1)]
    for k in [3,8,16,32]:
        y=ys[:,:k]
        F.extend([y.mean(1),y.std(1),np.median(y,1),np.min(y,1),np.max(y,1),np.percentile(y,25,1),np.percentile(y,75,1)])
    X[ids]=np.column_stack(F)
    print('partition',d,len(ids),len(keep),flush=True)
# Stratified tensor order independent of targets.
sel=np.sort(np.random.default_rng(7619).choice(n,11520,replace=False))
use=np.r_[sel,np.arange(n,len(P))]
assert np.isfinite(out).all()
np.savez(E/'temporal_inputs.npz',use=use,actions=out[use],memory=X[use],day=day[use],group=rid[use],
    time=r[use,11].astype(int),y=r[use,7].astype(np.float32))
print('completed',len(use),flush=True)
