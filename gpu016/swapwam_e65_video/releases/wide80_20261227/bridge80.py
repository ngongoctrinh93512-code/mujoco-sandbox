"""Development Gym wrapper for the clean research branch. Freeze the physics first."""
import numpy as np
from collections import deque
import gymnasium as gym
from gymnasium import spaces
from camera79 import Sight,SIDE
from run79 import Shift79
class Recent(Sight):
    def __init__(self):
        super().__init__()
        self.frames=deque(maxlen=3)
    def observe(self,t,pos,rgb,name):
        super().observe(t,pos,rgb,name)
        self.frames.append((float(t),rgb.copy(),name))

class Visual80(gym.Wrapper):
    # Rendered measurements only, once the simulator exposes them. No scene handles in observation.
    def __init__(self,case,*,kg=None):
        super().__init__(Shift79(case,'tags',kg))
        from camera79 import __file__ as source
        from pathlib import Path
        if 'opt.sitegroup[:]=0' not in Path(source).read_text():raise RuntimeError('requires clean renderer')
        entries=dict(self.env.observation_space.spaces)
        for k in ('rgb','frame_age','frame_mask'):entries.pop(k)
        entries.update(tag_rgb=spaces.Box(0,255,(3,2*SIDE,2*SIDE,3),np.uint8),tag_mask=spaces.MultiBinary(3),
                       tag_age=spaces.Box(0.,1.25,(3,),np.float32),tag_kind=spaces.MultiDiscrete([3]*3),
                       fixes=spaces.Box(-np.inf,np.inf,(2,6),np.float32))
        self.observation_space=spaces.Dict(entries)
    def reset(self,*,seed=None,options=None):
        o,i=self.env.reset(seed=seed,options=options)
        assert not any(v.log for v in self.env.optic.sights.values())
        self.env.optic.sights={k:Recent() for k in 'BA'}
        return self.convert(o),i
    def step(self,action):
        o,r,d,tr,i=self.env.step(action)
        return self.convert(o),r,d,tr,i
    def convert(self,o):
        x={k:v for k,v in o.items() if k not in ('rgb','frame_age','frame_mask')}
        clock=float(o['clocks'][1])
        pic=np.zeros((3,2*SIDE,2*SIDE,3),np.uint8);mask=np.zeros(3,np.int8);age=np.zeros(3,np.float32)
        ids=np.zeros(3,np.int64);fix=np.zeros((2,6),np.float32);frames=[]
        for row,k in enumerate('BA'):
            sight=self.env.optic.sights[k]
            frames.extend(sight.frames)
            fix[row,0]=len(sight.log)
            if sight.lock is not None:
                # Rebase image-derived altitude to the same historical datum as the aircraft.
                a=clock-sight.log[-1][0]
                assert a>=-2.e-5
                fix[row,1:]=[1.,max(0.,a),*sight.lock[:2],sight.lock[2]-self.env.za]
        for j,(stamp,frame,name) in enumerate(sorted(frames,key=lambda f:f[0],reverse=True)[:3],1):
            a=clock-stamp
            if a>1.25:break
            assert a>=-2.e-5
            start=SIDE//2 if name=='B' else 0
            assert frame.shape==(2*SIDE-2*start,2*SIDE-2*start,3)
            pic[-j,start:2*SIDE-start,start:2*SIDE-start]=frame;mask[-j]=1;age[-j]=max(0.,a);ids[-j]=1 if name=='B' else 2
        return dict(x,tag_rgb=pic,tag_mask=mask,tag_age=age,tag_kind=ids,fixes=fix)

