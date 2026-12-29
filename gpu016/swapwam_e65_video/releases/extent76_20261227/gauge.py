"""Causal readout only. The physical energy ledger is never changed."""
from math import expm1,isfinite
class Gauge:
 def __init__(self,initial,tau,threshold,alpha):
    if not (0<=initial<=100 and tau in (1,3,8,15,30) and threshold in (0,6,10) and 0<=alpha<=3):raise ValueError("invalid spec")
    self.start=initial*18+2.4*max(0,initial-55)
    self.wh=self.t=self.offset=self.used=0.
    self.tau=tau;self.threshold=threshold;self.alpha=alpha
 def update(self,t,wh):
    if not (isfinite(t) and isfinite(wh) and t>self.t and wh>=self.wh):raise ValueError("clock or ledger")
    dt=t-self.t
    target=max(0.,3.6*(wh-self.wh)/dt-self.threshold)*self.alpha
    self.offset+=-expm1(-dt/self.tau)*(target-self.offset)
    self.used=max(self.used,wh+self.offset)
    self.t=t;self.wh=wh
    e=self.start-self.used
    return max(0.,e/18 if e<990 else 55+(e-990)/20.4)
