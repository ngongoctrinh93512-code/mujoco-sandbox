"""Online advisory in display points. No future state, mission ID or outcome as input."""
from pathlib import Path
from collections import deque
import math,numpy as np
def feature(soc,load,ds,r,vr,v,up):
    return [soc/12.,3.*load,ds/3.,r/45.,vr/5.,v/6.,up/3.]
class Sensors:
    def __init__(self):
        self.h=deque(maxlen=21)
    def read(self,soc,x,y,v,up,loaded):
        if not (all(math.isfinite(z) for z in (soc,x,y,v,up)) and 0<=soc<=100 and v>=0 and loaded in (0,1)):raise ValueError('bad measurement')
        if not self.h:self.origin=x,y
        r=math.hypot(x-self.origin[0],y-self.origin[1])
        self.h.append((soc,r))
        ds=max(0.,self.h[0][0]-soc)
        k=min(4,len(self.h)-1)
        vr=(r-self.h[-1-k][1])/max(k,1)
        return feature(soc,float(loaded),ds,r,vr,v,up)
def stats(d,y):
    # donor rows ordered by anonymous ID. Break ties consistently.
    a=np.argsort(d,axis=1,kind='stable')[:,:15]
    w=np.take_along_axis(y,a,axis=1)
    return np.quantile(w,[.5,.8],axis=1).T
class Library:
    def __init__(self,line,folder=None):
        if line not in ('short','long'):raise ValueError('line')
        path=Path(folder or Path(__file__).resolve().parent)/(line+'.npz')
        with np.load(path,allow_pickle=False) as z:
            self.x=z['x'];self.y=z['y'];self.idx=z['idx']
        assert self.x.shape==(len(self.y),7) and np.isfinite(self.x).all() and np.isfinite(self.y).all()
        assert len(self.idx)>=15 and self.idx[0]==0 and self.idx[-1]<len(self.x) and all(np.diff(self.idx)>0)
    def predict(self,x,dim=7):
        # Exact nearest row within each flight. Equal distance picks the earliest second.
        v=np.asarray(x,float).reshape(-1,7)
        if not np.isfinite(v).all() or dim not in (3,7):raise ValueError('feature')
        out=[]
        for start in range(0,len(v),32):
            k=v[start:start+32]
            d=(k[:,None,0]-self.x[:,0])**2
            for j in range(1,dim):d+=(k[:,None,j]-self.x[:,j])**2
            idx=np.stack([i+d[:,i:m].argmin(axis=1) for i,m in zip(self.idx,[*self.idx[1:],len(self.x)])],axis=1)
            out.append(stats(np.take_along_axis(d,idx,axis=1),self.y[idx]))
        return np.vstack(out)
class Advisory:
    """Feed only policy-visible instruments from the same pack at 1 Hz. Reset on a swap."""
    def __init__(self,lib):
        self.lib=lib;self.sensors=Sensors();self.k=0
    def update(self,second,instruments):
        a=np.asarray(instruments,dtype=float)
        if second!=self.k or a.shape!=(20,):raise ValueError('expected consecutive seconds, 20 instruments')
        x,y,z,vx,vy,up,soc,kg,loaded=a[:9]
        row=self.sensors.read(soc,x,y,math.hypot(vx,vy),up,loaded)
        self.k+=1
        mid,high=self.lib.predict(row)[0]
        return dict(central=soc-mid,lower=soc-high,watch=bool(soc-high<20.))


class Persistent:
    """Exploratory annunciation, never used to alter aircraft actions."""
    def __init__(self):
        self.state=False
        self.window=deque(maxlen=5)
    def update(self,remaining):
        if not math.isfinite(remaining):raise ValueError('invalid forecast')
        self.window.append(remaining<20.)
        if sum(self.window)>=3:self.state=True
        elif not any(self.window):self.state=False
        return self.state

class Panel:
    """Opt-in logging adapter. Never returns actions or a reward. Use one instance per episode."""
    def __init__(self,lib):
        self.lib=lib;self.pack=-1
    def observe(self,obs):
        _,t,p=map(float,obs['clocks'])
        if not math.isfinite(t) or t<0 or not p.is_integer():raise ValueError('clock')
        if int(p)!=self.pack:
            if p!=self.pack+1 or t>.26:raise ValueError('missing initial observation')
            self.pack=int(p);self.model=Advisory(self.lib);self.alarm=Persistent()
            self.latest=None;self.t=-1.
        if t+1.e-6<self.t:raise ValueError('clock decreased')
        if t-self.model.k>.26:raise ValueError('missed tick')
        if t+1.e-6>=self.model.k:
            r=self.model.update(self.model.k,obs['instruments'])
            self.latest=dict(r,stable=self.alarm.update(r['central']),tick=self.model.k-1,at=t,pack=self.pack)
        self.t=t
        return dict(self.latest)
