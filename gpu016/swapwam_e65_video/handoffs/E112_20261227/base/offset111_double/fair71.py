"""Long route physics probe. No training. Only the action function receives a policy observation."""
import os
os.environ['STAND']='1.9'
from shift69 import Shift69
from rules import act
from plant import PHASES
class Probe(Shift69):
    def __init__(self,case,*,orders=5,known=True,view='no_render'):
        super().__init__(case,orders=orders,known=known,view=view,event_order=0)
        if self.near or known is not True:raise ValueError('known long only')
    def reset(self,*,seed=None,options=None):
        self.requests=[]
        o,i=super().reset(seed=seed,options=options)
        self.match.update(physics='E73-rate',workload='E66 exogenous',camera_mode=self.view)
        return o,i
    def _commands(self):
        super()._commands()
        if self._key()==1 and self.sortie%2==0:
            self.requests.append([self.book.swaps,self.e._lap_idx,self.e._t_s,self.e._edit[0],self.e._v_cruise_active])
def choose(obs,method):
    if method not in ('follow','faster','slower','fixed','keep'):raise ValueError(method)
    if obs['phase']==PHASES.index('CLIMB_CRUISE_TO_A') and obs['mask'][0]:
        if method=='faster' and obs['mask'][2]:return 2
        if method=='slower' and obs['mask'][1]:return 1
    return act(obs, method if method in ('keep','fixed') else 'adaptive')

