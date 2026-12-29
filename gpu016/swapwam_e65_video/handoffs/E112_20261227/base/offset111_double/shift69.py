"""Research only. Reward and observations are the only policy-facing outputs."""
from target import Task
from contract import potential,audit,require
class Shift69(Task):
    def reset(self,*,seed=None,options=None):
        obs,info=super().reset(seed=seed,options=options)
        self._scores=potential(self.book.metrics(),self.updates)
        self._net=0.
        require(sum(self._scores.values())==0.,'reset')
        return obs,{}
    def step(self,action):
        obs,_,done,tr,_=super().step(action)
        new=potential(self.book.metrics(),self.updates)
        r=sum(new.values())-sum(self._scores.values())
        self._net+=r
        self._scores=new
        if done:self.audit()
        return obs,r,done,tr,{}
    def audit(self):
        result=super().audit()
        result['legacy_return']=result.pop('return_sum')
        result['utility']=dict(self._scores)
        result['net_reward']=self._net
        audit(result)
        return result

