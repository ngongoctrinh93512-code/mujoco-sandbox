"""Offline known-route adapter. Legacy metrics retained judge-side for integrity only."""
from clock71 import TimedProbe
from objective71 import Ledger,Prices,check,potential
from contract import audit
class Shift73(TimedProbe):
    def __init__(self,case,*,orders=3,view='no_render'):
        super().__init__(case,orders=orders,known=True,view=view)
    def reset(self,*,seed=None,options=None):
        self.prices=Prices(.5,.5,0.)
        self.ledger73=Ledger(self.orders,self.prices);self.total73=0.
        obs,info=super().reset(seed=seed,options=options)
        self.match.update(score73='reserve_receipt_time_energy_v1',manual_input=False)
        check(not info and self.match['physics']=='E73-rate')
        return obs,{}
    def step(self,action):
        o,_,done,tr,info=super().step(action)
        check(not tr and not info)
        m=self.book.metrics()
        m['finished']=bool(done and not m['failure'] and m['delivered']==self.orders and len(self.landings)==m['swaps']+1)
        r=self.ledger73.advance(int(action),m,bool(done))
        self.total73+=r
        if done:
            q=potential(m,0,self.prices)
            check(abs(sum(q.values())-self.total73)<1e-7 and self.ledger73.closed)
        return o,r,done,tr,{}
    def report73(self,a):
        audit(a)
        check(self.ledger73.closed and self.finished and self.match==a['spec'])
        m=a['metrics'];q=potential(m,0,self.prices)
        check(abs(sum(q.values())-self.total73)<1.e-7)
        cmds=[r[2] for r in a['log']]
        check(self.ledger73.edits==[sum(v in (k,k+1) for v in cmds) for k in (1,3,5)])
        return dict(components=q,undiscounted_return=self.total73,edits=self.ledger73.edits,resets=self.ledger73.resets,saves=self.ledger73.saves,manual_sim=0,manual_real=None)

