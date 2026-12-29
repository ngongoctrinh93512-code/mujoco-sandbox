"""Trusted offline research only. Keep these records outside the policy process."""
from mission import Mission
from perception import transform
from local_motion import Motion
import hashlib,json
import numpy as np

def digest(obs):
    g=hashlib.sha256()
    for k,v in sorted(obs.items()):
        a=np.asarray(v)
        g.update(repr((k,a.shape,str(a.dtype))).encode());g.update(a.tobytes())
    return g.hexdigest()

class Task(Mission):
    """Episode = fixed list of orders, through grounded return. Never pass this instance to act()."""
    def __init__(self,case,orders=4,known=False,view='sequence',event_order=0,rise=5.,swap_seconds=60.,limit=250.,weight=.25):
        if view not in ('sequence','latest','off','no_render'):raise ValueError('view')
        if type(event_order)!=int or not 0<=event_order<=orders:raise ValueError('event_order')
        if not 3.<=rise<=26.:raise ValueError('rise')
        self.event_order=event_order;self.rise=rise;self.view=view
        super().__init__(case,orders,known,view!='no_render',False,swap_seconds,weight,limit)
    def reset(self,*,seed=None,options=None):
        self.attempts=[];self.ret=0.;self.horizon=0;self.updates=0;self.alerts=[]
        o,info=super().reset(seed=seed,options=options)
        self.initial=self.book.cost();self.start=digest(o)
        self.match=dict(case=self.case,orders=self.orders,seed=int(self.seed0),kg=list(self._loads),known=self.known,
           initial_soc=self.start_soc,view=self.view,swap_seconds=self.swap_seconds,limit=self.limit,weight=self.weight,
           event_order=self.event_order,rise=self.rise,wind=0.)
        return o,info
    def _spawn(self):
        super()._spawn()
        ordinal=self.event_order-self.book.delivered
        if ordinal>0:
            # New battery, same external job list. Never index by wall time or number of swap decisions.
            self.e.local=Motion(ordinal,self.rise)
            self.attempts.append(self.e.local)
    def observation(self):
        o=super().observation()
        return o if self.view=='no_render' else transform(o,self.view)
    def step(self,action):
        o,r,done,tr,info=super().step(action)
        self.ret+=r
        if 1<=action<=6:self.updates+=1
        self.horizon+=1
        assert not tr and np.isfinite(self.ret)
        if done:
            b=self.book
            assert abs(self.initial-self.ret-b.cost())<1e-7
            assert b.delivered==len(self.receipts) and abs(sum(self._loads[:b.delivered])-b.kg)<1.e-5
            assert len(self.landings)==b.swaps+int(bool(info['finished']))
            assert all(s[1]<=1.5 and s[2]<=.25 and s[3]==2 and s[4]>=100 for s in self.landings)
            assert all(z[1]<=2.5 and z[2]<=.5 and z[3] and z[4] and z[5]>=100 for z in self.receipts)
            assert sum(x.mode=='done' for x in self.attempts)<=1
            if self.event_order and b.delivered>=self.event_order:assert sum(x.mode=='done' for x in self.attempts)==1
            assert not o['mask'].any()
        return o,r,done,tr,info
    def audit(self):
        if not self.finished:raise RuntimeError('unfinished')
        return dict(spec=self.match,initial_hash=self.start,steps=self.horizon,return_sum=self.ret,
            metrics=self.book.metrics(),updates=self.updates,attempts=[m.log for m in self.attempts if m.log],
            receipts=self.receipts,landings=self.landings,records=self.records)

