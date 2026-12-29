"""Opt-in shadow ledger for isolated controlled episodes. Shadow values are judge-only and never added to rewards."""
from clock71 import TimedProbe
from objective71 import Ledger,check,summarize
from contract import audit
class ShadowProbe(TimedProbe):
    def reset(self,*,seed=None,options=None):
        self.judge=Ledger(self.orders);self.shadow_sum=0.
        return super().reset(seed=seed,options=options)
    def step(self,action):
        o,r,done,tr,info=super().step(action)
        m=self.book.metrics()
        # The legacy book reports item-count completion at the final receipt before touchdown.
        # Require actual termination and physical landing evidence in the shadow account.
        m['finished']=bool(done and not m['failure'] and m['delivered']==self.orders and len(self.landings)==m['swaps']+1)
        self.shadow_sum+=self.judge.advance(int(action),m,bool(done))
        return o,r,done,tr,info
    def shadow(self,report):
        check(self.finished and self.judge.closed)
        v=summarize(report,audit)
        check(abs(self.shadow_sum-v['shadow'])<1e-8)
        check(self.judge.edits==[v['commands_speed'],v['commands_lateral'],v['commands_vertical']])
        return v
if __name__=='__main__':
    from benchmark70 import trace
    from fair71 import choose
    import sys,json
    rule=sys.argv[1];e=ShadowProbe('R7875193180',orders=1,view='no_render')
    try:
        r=trace(e,lambda o:choose(o,rule),4298);r['arm']=rule
        print(json.dumps(e.shadow(r),sort_keys=True))
    finally:e.close()

