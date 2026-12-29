"""Index relative motion neighborhoods. All labels in features come from OTHER training dates."""
from pathlib import Path
from scipy.spatial import cKDTree
import numpy as np
p=Path('encoder')
a,b=[np.load(p/f'{s}_inputs.npz') for s in ('temporal','remaining')]
idx=np.argsort(np.r_[a['use'],b['use']])
assert np.array_equal(np.r_[a['use'],b['use']][idx],np.arange(41888))
def array(k):return np.concatenate((a[k],b[k]))[idx]
D=array('day');Y=array('y');F=array('group')
r=np.load(p/'local_routes.npz')
R=np.vstack([r['tr'],r['val']])[:,:7].copy();R[:,6]*=20.
I=[];G=[];n=34466
for d in np.unique(D):
    keep=np.flatnonzero(D[:n]!=d)
    ids=np.flatnonzero(D==d)
    dist,m=cKDTree(R[keep]).query(R[ids],k=32)
    jj=keep[m]
    assert not (F[jj]==F[ids,None]).any() and np.max(jj)<n
    I.append((ids,jj))
ix=np.empty((len(R),32),np.int32)
for s,j in I:ix[s]=j
assert (D[ix]!=D[:,None]).all()
delta=R[ix]-R[:,None,:]
out=[delta,np.log1p(np.linalg.norm(delta,axis=2,keepdims=True))]
# relative displacement along/across present trajectory at two time scales
for l,r in [(0,2),(2,4),(4,6)]:
    x=delta[...,l:r];v=R[:,None,4:6];v=v/np.maximum(.1,np.linalg.norm(v,axis=-1,keepdims=True))
    out.extend([(x*v).sum(-1,keepdims=True),(x*v[...,::-1]*[1,-1]).sum(-1,keepdims=True)])
out.append(np.broadcast_to(R[:,None,2:6],(len(R),32,4)))
g=np.concatenate(out,axis=-1).astype('f')
assert np.allclose(array('memory')[:,14],np.median(Y[ix[:,:8]],axis=1),atol=1.e-5)
assert np.isfinite(g).all() and D[n:].min()>D[:n].max()
np.savez(p/'neighbor.npz',ix=ix,g=g,order=idx)
print('OK',ix.shape,g.shape, np.unique(F[:n]).size,np.unique(F[n:]).size)

