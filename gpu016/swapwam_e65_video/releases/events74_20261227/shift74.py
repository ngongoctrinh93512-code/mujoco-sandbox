"""Offline stress testing of known routes. No privileged event feature passed in step or reset."""
from shift73 import Shift73
from repeat import ReSeat
import copy
def inject(quantity,ordinal,kind,delivered):
    if type(ordinal)!=int or not 1<=ordinal<=quantity or kind not in ('none','rest','lift') or type(delivered)!=int or not 0<=delivered<quantity:raise ValueError('invalid stress specification')
    return ReSeat(max(1,ordinal-delivered),kind if ordinal>delivered else 'none',11.,4.5,3.75)
class Shift74(Shift73):
    def __init__(self,case,*,orders=3,view='no_render',ordinal=1,kind='none'):
        inject(orders,ordinal,kind,0)
        self.ordinal=ordinal;self.kind74=kind
        super().__init__(case,orders=orders,view=view)
    def inject74(self):
        a=inject(self.orders,self.ordinal,self.kind74,self.book.delivered)
        self.disturbances.append(a)
        return a
    def reset(self,*,seed=None,options=None):
        self.disturbances=[]
        o,i=super().reset(seed=seed,options=options)
        self.match.update(modifier='E74-support-v1',disturbance=self.kind74,ordinal=self.ordinal)
        return o,i
    def report74(self,a):
        v=self.report73(a)
        history=[x.events for x in self.disturbances if x.events]
        if len(history)>1:raise ValueError('event repeated')
        if self.kind74=='none':assert not history
        elif self.book.delivered>=self.ordinal:
            assert len(history)==1
            r=history[0]
            assert r[-1][0]=='done' and r[1][7]>=100
            assert all(j[8]==r[0][8] for j in r)
        return dict(**v,events=copy.deepcopy(history))

