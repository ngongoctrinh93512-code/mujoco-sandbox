"""A single known-line order in a private simulator. Learner sees observations only."""
from copy import deepcopy
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from run78 import Shift78,Guide
from shift73 import Shift73
from feedback78 import Follower
from echo_stream import EchoStream
from target import digest
from clock20 import Clock20
NAMES=('base','raw','speed','sync','feedback')
class EchoTask(Shift78):
    def __init__(self,case,history,kg,view):
        self.arm='base';self.hist=history;self.k78=kg
        Shift73.__init__(self,case,orders=1,view=view)
    def _spawn(self):
        super()._spawn()
        self.echo=EchoStream()
        sensor=self.e._sense
        read=sensor.read
        def observe(env,t,h):
            old=sensor.epoch
            read(env,t,h)
            if sensor.epoch!=old:
                z=None if sensor.z is None else sensor.z-self.za
                self.echo.push(t,*sensor.xy,z,sensor.range)
        sensor.read=observe
class Choice78(gym.Env):
    """One choice after the load has moved 10 m. All subsequent flight is automatic."""
    def __init__(self,case,*,history=None,completed=False,kg=None,view='no_render'):
        if kg is None or not 5.<=kg<=93.4:raise ValueError('external order')
        self.history=None
        if completed and history is not None:
            data=tuple(tuple(x) for x in history)
            if Clock20(data,completed=True).preview().status=='waiting':self.history=data
        self.task=EchoTask(case,self.history,kg,view)
        self.action_space=spaces.Discrete(6)
        fields=deepcopy(self.task.observation_space.spaces)
        box=lambda n:spaces.Box(-1.e6,1.e6,shape=n,dtype=np.float32)
        fields.update(mask=spaces.MultiBinary(6),choice=spaces.Discrete(6),echo=box((2,8)),
            guide=box((4,6)),load_motion=box((5,)))
        self.observation_space=spaces.Dict(fields)
    def observe(self,o):
        g=self.task.guide;e=self.task.echo
        echo=np.zeros((2,8),np.float32);motion=np.zeros(5,np.float32);guide=np.zeros((4,6),np.float32)
        if e.poses:
            for i in (1,2):
                r=e.predict(i);echo[i-1]=[r['surface'] is not None,r['surface'] or 0.,r['source']=='local',r['source']=='hold',r['n'],r['spread'] or 0.,r['stable'],r['pose_ready']]
        if g.obs and not g.cancelled:
            rel,x,y,z,*_=g.obs[-1]
            motion[:]=[1,rel,x,y,z]
            if self.history and rel>=1.9:
                # Prior-only preview around its 20 m crossing, then move with the aligned clock.
                row=self.history
                base=next(a[0] for a in row if np.hypot(a[1],a[2])>=20.)
                dt=0. if g.gate is None else rel-g.gate
                for i,lead in enumerate((0.,.5,1.2,3.)):
                    j=round((base+dt+lead)*10)
                    if j<len(row):guide[i]=[1,*row[j]]
        mask=np.zeros(6,np.int8)
        if not self.done:
            if self.choice==0 and motion[0] and motion[1]>=1.9 and np.hypot(*motion[2:4])>=10.:
                mask[1]=1
                if guide[:,0].all() and g.gate is None:mask[2:]=1
            else:mask[0]=1
        self.mask=mask.copy()
        obs=dict(o,echo=echo,guide=guide,mask=mask,load_motion=motion,choice=self.choice)
        self.last=digest(obs);self.inner=digest(o);self.soc=float(o['instruments'][6]);self.land=bool(o['mask'][12])
        return obs
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);self.done=False;self.choice=0;self.commands=[];self.log=[]
        o,i=self.task.reset(seed=seed,options=options);assert not i
        return self.observe(o),{}
    def step(self,act):
        if self.done or not self.action_space.contains(act) or not self.mask[int(act)]:raise ValueError('invalid or masked action')
        t=self.task;act=int(act)
        if act:
            self.choice=act
            prev=t.guide
            if act!=1:
                assert not prev.refs and prev.gate is None
                g=Follower(self.history,True) if act==5 else Guide(NAMES[act-1],self.history,True)
                for row in prev.obs:g.observe(prev.start+row[0],np.array(prev.origin)+row[1:4],row[4:])
                assert not g.refs
                t.guide=t.e.g78=g
        a=12 if self.land else 0
        self.commands.append([act,self.last]);self.log.append([len(self.log),self.inner,a,self.soc])
        o,r,self.done,tr,i=t.step(a)
        assert not tr and not i
        return self.observe(o),r,self.done,False,{}
    def audit(self):
        if not self.done:raise RuntimeError('not finished')
        a=self.task.audit();a['log']=self.log
        return dict(commands=self.commands,chosen=self.choice,task=a,score=self.task.report73(a),available=bool(self.history))
    def close(self):self.task.close()
