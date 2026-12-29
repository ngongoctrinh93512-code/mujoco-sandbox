"""Judged option actions in a one-order POMDP. Only observations and rewards are public."""
from collections import deque
import copy,numpy as np
import gymnasium as gym
from gymnasium import spaces
from shift77 import Shift77
from plant import PHASES
from target import digest
CHOICES=tuple((side,speed,flag) for side in ('minus','plus') for speed in (3.,4.5,6.) for flag in (False,True))
class Options(gym.Env):
 def __init__(self,*,where,kg,rope,view='sequence'):
    if view not in ('sequence','latest','off'):raise ValueError('view')
    self.view=view
    self.plant=Shift77(where=where,kg=kg,rope=rope,controller='minus',pace=4.5,shaping=False)
    self.buf=deque(maxlen=17)
    d=copy.deepcopy(self.plant.observation_space.spaces)
    self.action_space=spaces.Discrete(13+len(CHOICES))
    d.update(mask=spaces.MultiBinary(int(self.action_space.n)),rope_m=spaces.Box(0.,30.,(1,),np.float32),search_action=spaces.Discrete(13))
    self.observation_space=spaces.Dict(d)
 def _observe(self,o):
    e=self.plant;ins=o['instruments'];leg=o['phase']==PHASES.index('CRUISE_TO_B') and o['mask'][0]
    distance=np.hypot(ins[0]-ins[11],ins[1])
    self.gate=bool(not self.choice and leg and distance<=24.)
    if not self.choice and leg:assert not e.e.survey.log
    m=np.zeros(self.action_space.n,np.int8);m[:13]=o['mask']
    if self.gate:
        m[:13]=0;m[13:]=1
    elif self.choice and leg:
        m[:13]=0;m[0]=1
    o=dict(o,mask=m,rope_m=np.array([e.rope77],np.float32),search_action=self.choice)
    # All arms run the same two simulated cameras. Blank or repeat only after rendering.
    if leg and distance<=75.:
        pair=e.e.render_dual_fpv(128,128)
        t=float(o['clocks'][1])
        self.buf.append((t,np.concatenate([pair['forward_fpv'],pair['nadir_belly']],axis=1)))
        if self.view!='off':
            for i,(ts,im) in enumerate(self.buf,-len(self.buf)):
                o['rgb'][i]=im if self.view=='sequence' else self.buf[-1][1]
                o['frame_mask'][i]=1
                o['frame_age'][i]=t-ts if self.view=='sequence' else 0.
    else:self.buf.clear()
    self._mask=m.copy()
    self.obs_hash=digest(o);self.obs_soc=float(ins[6])
    return o
 def reset(self,*,seed=None,options=None):
    super().reset(seed=seed)
    self.choice=0;self.gate=False;self.buf.clear();self.total=0.
    self.actions=[];self.original=[];self.closed=False
    o,i=self.plant.reset(seed=seed,options=options);assert not i
    return self._observe(o),{}
 def step(self,a):
    if self.closed or not self.action_space.contains(a) or not self._mask[int(a)]:raise ValueError('masked or terminal')
    e=self.plant;a=int(a);cmd=a
    if self.gate:
        self.choice=a-12
        side,pace,flag=CHOICES[self.choice-1]
        x=e.e
        assert not x.survey.log and not x.survey.lock
        if side=='plus':x.survey.plan[:,1]=2*x.survey.prev[1]-x.survey.plan[:,1]
        x.pace75=pace;x.shaping77=flag;x.scene75['rule']=side
        e.match.update(controller=side,pace=pace,shaping=flag,option77=a,view77=self.view)
        cmd=0
    o,r,d,tr,i=e.step(cmd)
    assert not tr and not i
    self.total+=r;self.actions.append(a);self.original.append([len(self.original),self.obs_hash,cmd,self.obs_soc])
    self.closed=d
    if d:assert abs(self.total-e.total73)<1e-8
    return self._observe(o),r,d,False,{}
 def audit(self):
    if not self.closed:raise RuntimeError('unfinished')
    e=self.plant
    a=e.audit();a['log']=self.original
    q=e.report75(a)
    return dict(task=a,score=q,chosen=self.choice,commands=self.actions,net=self.total)
 def close(self):self.plant.close()
