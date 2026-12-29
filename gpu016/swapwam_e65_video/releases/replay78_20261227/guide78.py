"""Causal guide for a single matched load. Reads only past history, clock and observed position."""
from clock20 import Clock20
import math
def clip(x,a,b):return min(b,max(a,x))
ARMS=('base','raw','speed','sync')
class Guide:
    def __init__(self,arm,donor,completed):
        if arm not in ARMS:raise ValueError(arm)
        self.arm=arm
        self.clock=Clock20(donor,completed=completed)
        self.saved=tuple(tuple(row) for row in donor) if donor is not None and completed else ()
        self.times=tuple(row[0] for row in self.saved)
        self.origin=None;self.start=None;self.gate=None;self.last=None;self.obs=[];self.refs=[]
        self.ref=None;self.cancelled=False;self.since=0.
    def observe(self,t,pos,vel):
        if self.cancelled:return
        if self.start is None:
            self.start=t;self.origin=tuple(pos)
        rel=round(t-self.start,6)
        xyz=tuple(float(x-y) for x,y in zip(pos,self.origin))
        self.obs.append([rel,*xyz,*map(float,vel)])
        self.ref=None
        if rel<1.9:return
        stamp=round(rel-1.9,6)
        now=self.clock.observe(stamp,*xyz)
        if not now.available:return
        if self.gate is None:self.gate=rel
        self.since=rel-self.gate
        # Same donor. For raw compare using elapsed time from sustained-load confirmation.
        if self.arm=='raw':
            from bisect import bisect_left
            def reference(horizon):
                s=stamp+horizon
                k=bisect_left(self.times,s)
                if k==len(self.times):return None
                a,b=self.saved[max(0,k-1)],self.saved[k]
                f=(s-a[0])/(b[0]-a[0]) if k else 0.
                return [x+f*(y-x) for x,y in zip(a[1:],b[1:])]
            f1=reference(.5);f2=reference(1.2)
        else:
            h=self.clock.preview(.5);b=self.clock.preview(1.2)
            if not (h.available and b.available):return
            f1=[h.x,h.y,h.z,h.vxy];f2=[b.x,b.y,b.z,b.vxy]
        if f1 is None or f2 is None:return
        self.ref=(f1[3],self.origin[1]+f2[1],self.origin[2]+f1[2])
        self.refs.append([rel,now.source_t if self.arm!='raw' else stamp,*self.ref])
    def cancel(self):
        self.cancelled=True;self.ref=None;self.clock.cancel()
    def correct(self,target,nominal,cap,coefficient,rem):
        if self.ref is None or self.arm=='base':return nominal
        v,y,z=self.ref
        w=min(clip(self.since/1.5,0.,1.),clip((rem-55.)/30.,0.,1.))
        if w<=0:return nominal
        if self.arm!='speed':
            target[1]+=w*clip(y-target[1],-4.,4.)
            target[2]+=w*clip(z-target[2],0.,6.)
        return (1.-w)*nominal+w*clip(v,4.,cap)*coefficient
