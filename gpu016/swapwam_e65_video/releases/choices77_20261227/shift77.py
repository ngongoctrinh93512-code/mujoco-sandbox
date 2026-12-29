"""Trusted workload construction. Only the step observation goes to the policy."""
from shift75 import Shift75
from mission import POOL
class Shift77(Shift75):
    def __init__(self,*,where,controller,pace,rope,kg,shaping,view='no_render'):
        if rope not in (12.,16.3) or kg not in POOL['long'] or type(shaping)!=bool:raise ValueError('invalid setup')
        self.rope77=rope;self.job77=kg;self.shaping77=shaping
        super().__init__(where=where,controller=controller,pace=pace,view=view)
    def _planned_loads(self):
        return [self.job77]
    def reset(self,*,seed=None,options=None):
        o,i=super().reset(seed=seed,options=options)
        assert self.e._config.sling_length_m==self.rope77 and self.k==self.job77
        self.match.update(modifier='E77-search',rope=self.rope77,shaping=self.shaping77)
        return o,i
