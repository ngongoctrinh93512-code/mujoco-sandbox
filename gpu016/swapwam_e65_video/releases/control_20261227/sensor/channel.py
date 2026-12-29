"""Moving phase only. State 0=prior available, 1=prior missing, 2=entry."""
import numpy as np
from dataclasses import dataclass
H=np.array([10.,30.,50.,70.,90.,110.,130.,150.,170.])
V=np.array([6.,10.])
Z=np.array([-1.,1.])
N=(len(H)+1)*(len(V)+1)*(len(Z)+1)
def key(height,vxy,vup):
    return (np.searchsorted(H,height)*3+np.searchsorted(Z,vup))*3+np.searchsorted(V,vxy)
def stats(state,cell,miss):
    idx=state*N+cell
    return np.stack([np.bincount(idx,minlength=3*N),np.bincount(idx,weights=miss,minlength=3*N)]).reshape(2,3,N)
def prior(counts,markov):
    n,y=counts.copy()
    if not markov:n,y=n.sum(0,keepdims=True),y.sum(0,keepdims=True)
    global_p=(y.sum(1,keepdims=True)+.5)/(n.sum(1,keepdims=True)+1)
    sums=lambda a:a.reshape(len(a),-1,3).sum(2)
    coarse=(sums(y)+20*global_p)/(sums(n)+20)
    fine=(y+15*coarse.repeat(3,axis=1))/(n+15)
    return np.broadcast_to(fine,(3,N)).copy()
def recent(frozen,past):
    if not past:return frozen
    n,y=np.sum(past[-3:],axis=0)
    return (y+8*frozen)/(n+8)
@dataclass
class MovingChannel:
    """Consume a uniform draw at a native measurement opportunity, not every simulator tick."""
    p:np.ndarray
    state:int=2
    def sample(self,rel_h_m,vxy,vup,draw):
        if not np.isfinite([rel_h_m,vxy,vup,draw]).all() or vxy<2 or not 0<=draw<1:raise ValueError('invalid moving observation')
        self.state=int(draw < self.p[self.state,key(rel_h_m,vxy,vup)])
        return self.state==0
    def reset(self):
        self.state=2
