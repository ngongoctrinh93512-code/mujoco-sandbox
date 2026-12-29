"""Observable route memory. Distances are radial measurements. No future endpoints, terrain or task progress."""
import math
import numpy as np
class Corridor:
    def __init__(self,line,*,adjust_heavy=False):
        if line not in ('short','long'):raise ValueError('bad line')
        self.adjust_heavy=adjust_heavy
        self.line=line
        self.gates=(20,40,50,60,70,80,90,100) if line=='short' else (20,80,110,140,170,200,230,260)
        self.bank={};self.kind=None;self.t=-math.inf
    def begin(self,direction):
        if self.kind is not None or direction not in ('heavy','light'):raise ValueError('invalid start')
        self.kind=direction;self.samples=[];self.prev=None
    def feed(self,t,x,y,z,speed):
        if self.kind is None or not all(math.isfinite(v) for v in (t,x,y,z,speed)) or speed<0 or t<=self.t:raise ValueError('measurement')
        self.t=t
        self.last_point=(x,y,z,speed)
        if self.prev is None:self.origin=x,y,z
        a,b,h=self.origin
        d=math.hypot(x-a,y-b);p=z-h
        while len(self.samples)<len(self.gates) and d>=self.gates[len(self.samples)]:
            d0,p0,v0=self.prev
            g=self.gates[len(self.samples)]
            if not d0<g<=d:raise RuntimeError('crossing')
            w=(g-d0)/(d-d0)
            self.samples.append((p0+w*(p-p0),v0+w*(speed-v0)))
        self.prev=d,p,speed
    def begin_at_boundary(self,direction):
        self.begin(direction)
        x,y,h,v=self.last_point
        self.origin=x,y,h
        self.prev=0.,0.,v
    def reference(self,correct=None):
        if correct is None:correct=self.adjust_heavy
        if not self.kind:raise ValueError('inactive')
        q=self.bank.get(self.kind)
        if q is None:return None
        r=q[1:].copy()
        if correct and self.kind=='heavy' and self.samples:
            r[:,0]+=self.samples[0][0]-q[0,0]
        return r
    def close(self,success):
        if type(success)!=bool or self.kind is None:raise ValueError('invalid finish')
        if success and len(self.samples)==len(self.gates):
            self.bank[self.kind]=np.array(self.samples,float)
        self.kind=None
    def observation(self):
        a=self.reference()
        return dict(valid=a is not None,adjusted=self.adjust_heavy and a is not None and bool(self.samples) and self.kind=='heavy',
            radius=np.array(self.gates[1:],np.float32),profile=np.zeros((7,2),np.float32) if a is None else a.astype(np.float32))
class RoutePanel:
    """Simulation adapter, from public load transitions only. One instance per mission and corridor."""
    def __init__(self,line,*,adjust_heavy=False):
        self.buf=Corridor(line,adjust_heavy=adjust_heavy);self.pack=-1;self.last=None;self.clock=-math.inf
    def observe(self,obs):
        t,_,p=map(float,obs['clocks'])
        x,y,z,vx,vy,_,_,_,loaded=map(float,obs['instruments'][:9])
        if not p.is_integer() or loaded not in (0.,1.) or not math.isfinite(t) or t<=self.clock:raise ValueError('clock or load')
        self.clock=t
        if p!=self.pack:
            if p!=self.pack+1:raise ValueError('pack')
            if self.buf.kind:self.buf.close(False)
            self.pack=p;self.last=None
        if loaded!=self.last:
            if self.buf.kind:
                self.buf.feed(t,x,y,z,math.hypot(vx,vy))
                self.buf.close(True)
                self.buf.begin_at_boundary('heavy' if loaded else 'light')
                self.last=loaded
                return self.buf.observation()
            if loaded:self.buf.begin('heavy')
            self.last=loaded
        if self.buf.kind:
            self.buf.feed(t,x,y,z,math.hypot(vx,vy))
            return self.buf.observation()
        return None

