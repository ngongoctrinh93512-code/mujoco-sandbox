"""Opt-in post-hoc bounded mode. Original Choice78 remains available for direct comparison."""
from choice78 import Choice78
from bounded78 import Bounded
import numpy as np
class LimitedChoice(Choice78):
    def step(self,act):
        if self.done or not self.action_space.contains(act) or not self.mask[int(act)]:
            raise ValueError('masked or terminal')
        if int(act)!=5:return super().step(act)
        t=self.task;prev=t.guide
        assert not prev.refs and prev.gate is None and self.choice==0 and self.history
        g=Bounded(self.history,True)
        for row in prev.obs:g.observe(prev.start+row[0],np.array(prev.origin)+row[1:4],row[4:])
        assert not g.refs
        self.choice=5;t.guide=t.e.g78=g
        assert not self.land
        self.commands.append([5,self.last]);self.log.append([len(self.log),self.inner,0,self.soc])
        o,reward,self.done,tr,info=t.step(0)
        assert not tr and not info
        return self.observe(o),reward,self.done,False,{}
    def audit(self):
        out=super().audit()
        out['variant']='bounded78'
        return out
