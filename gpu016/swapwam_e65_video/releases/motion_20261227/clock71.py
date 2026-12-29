"""Opt-in observation wrapper. Preserve real frames on short steps. No interpolation, no environment state reads."""
from collections import deque
import numpy as np
from gymnasium import spaces
from fair71 import Probe
class Window:
    def __init__(self):self.clear()
    def clear(self):
        self.buf=deque(maxlen=17);self.pack=None
    def append(self,pack,t,frame):
        if not np.isfinite(t) or t<0:raise ValueError('clock')
        if self.pack!=pack:self.clear()
        if self.buf:
            dt=t-self.buf[-1][0]
            if dt<0:raise ValueError('backward clock')
            if dt>.275:self.clear()
            elif dt==0:self.buf.pop()
        self.buf.append((t,frame.copy()));self.pack=pack
        while self.buf and t-self.buf[0][0]>4.025:self.buf.popleft()
    def fill(self,mode,obs):
        rgb=np.zeros_like(obs['rgb']);m=np.zeros(17,np.int8);ages=np.zeros(17,np.float32)
        if mode in ('sequence','latest'):
            if not self.buf:raise ValueError('no frames')
            last,frame=self.buf[-1]
            for k,(t,f) in enumerate(self.buf,-len(self.buf)):
                rgb[k]=f if mode=='sequence' else frame
                ages[k]=last-t if mode=='sequence' else 0.
                m[k]=1
        elif mode not in ('off','no_render'):raise ValueError('view')
        return dict(obs,rgb=rgb,frame_mask=m,frame_age=ages)
class TimedProbe(Probe):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.window=Window()
        self.observation_space.spaces['frame_age']=spaces.Box(0.,4.025,shape=(17,),dtype=np.float32)
    def convert(self,o):
        if self.view in ('sequence','latest'):
            assert o['frame_mask'][-1]
            self.window.append(int(o['clocks'][2]),float(o['clocks'][1]),o['rgb'][-1])
        return self.window.fill(self.view,o)
    def reset(self,*,seed=None,options=None):
        from target import digest
        self.window.clear()
        o,i=super().reset(seed=seed,options=options)
        o=self.convert(o)
        self.match.update(video_history='variable_dt_v1')
        self.start=digest(o)
        return o,i
    def step(self,action):
        o,r,d,tr,info=super().step(action)
        return self.convert(o),r,d,tr,info
def test():
    w=Window()
    for t in [0,.25,.50,.55,.8]:w.append(0,t,np.array([t]))
    assert len(w.buf)==5
    w.append(0,.8,np.array([1.]));assert len(w.buf)==5
    w.append(0,1.2,np.array([2.]));assert len(w.buf)==1
    w.append(1,0.,np.array([0.]));assert len(w.buf)==1 and w.pack==1
    w.append(1,.25,np.array([3.]))
    try:w.append(1,.1,np.array([0.]))
    except ValueError:return
    raise AssertionError('clock')
if __name__=='__main__':test();print('clock tests passed')

