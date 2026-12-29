"""Causal finite order benchmark. The observation dictionary is the sole policy input."""
from plant import Shift, P, space, ACTIONS, PHASES
import json,numpy as np
LINES=json.loads((P/'lines.json').read_text())
POOL=json.loads((P/'pool.json').read_text())
class Mission(Shift):
    def __init__(self,case,orders=4,known=False,camera=True,ridge=False,swap_seconds=60.,weight=.25,limit=250.):
        if type(orders)!=int or not 1<=orders<=8 or case not in LINES:raise ValueError('case or task length')
        self.line=LINES[case]
        super().__init__(case,orders=orders,known=known,camera=camera,ridge=ridge,swap_seconds=swap_seconds,weight=weight,limit=limit,home='B' if self.line=='short' else 'A')
        self.observation_space.spaces['history']=space((5,6))
        self.observation_space.spaces['clocks']=space((3,))
    def reset(self,*,seed=None,options=None):
        if options:raise ValueError('no hidden episode options')
        self.history=np.zeros((5,6),np.float32)
        self.leg_weight=0.
        return super().reset(seed=seed,options=options)
    def _spawn(self):
        super()._spawn()
        self.baseline=(self.book.seconds,self.e._soc_pct)
    def _planned_loads(self):
        rng=np.random.default_rng(np.random.SeedSequence([self.seed0,6227]))
        return rng.choice(POOL[self.line],size=self.orders,replace=False).tolist()
    def mask(self):
        ok=super().mask()
        if ok[1]:
            v,y,z=self.e._edit
            ok[1:7]=[v>-2,v<2,y<4,y>-4,z<6,z>0]
        return ok
    def observation(self):
        o=super().observation()
        o['history']=self.history.copy()
        o['clocks']=np.array([self.book.seconds,self.e._t_s,self.book.swaps],np.float32)
        return o
    def step(self,action):
        if self.pending and self.mask()[8] and action in (8,9):
            self.baseline=(self.book.seconds,self.e._soc_pct)
        o,r,done,tr,info=super().step(action)
        if o['instruments'][8]:self.leg_weight=float(o['instruments'][7])
        if self.pending:
            assert self.leg_weight>0 and not done
            t,s=self.baseline
            self.history[:-1]=self.history[1:].copy()
            self.history[-1]=[1,self.leg_weight,self.book.seconds-t,s-self.e._soc_pct,self.e._soc_pct,self.book.swaps]
            self.leg_weight=0.
            o['history']=self.history.copy()
        return o,r,done,tr,info

