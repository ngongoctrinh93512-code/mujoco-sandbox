"""Finite shift cost, lower is better. No credit for partial flight or return omission."""
from dataclasses import dataclass
import math
@dataclass
class Account:
    orders:int
    seconds:float=0.
    wh:float=0.
    delivered:int=0
    kg:float=0.
    swaps:int=0
    interventions:int=0
    low:int=0
    failure:str=''
    weight:float=.25
    def __post_init__(self):
        if not (isinstance(self.orders,int) and 1<=self.orders<=100 and math.isfinite(self.weight) and self.weight>=0):raise ValueError("invalid workload or weight")
    def use(self,seconds,wh):
        if not all(math.isfinite(x) and x>=0 for x in [seconds,wh]):raise ValueError("invalid increment")
        self.seconds+=seconds;self.wh+=wh
    def drop(self,kg):
        if not (math.isfinite(kg) and kg>0 and self.delivered<self.orders and not self.failure):raise ValueError("delivery")
        self.delivered+=1;self.kg+=kg
    def cost(self):
        # A bounded monotonic resource cost preserves the priority of constraints and completion.
        smooth=self.seconds+self.weight*self.wh+2.*self.interventions
        scale=180.*self.orders
        return ((self.orders+1)**2*int(bool(self.failure))+(self.orders+1)*(self.orders-self.delivered)+self.low+smooth/(scale+smooth))
    def metrics(self):
        return {**vars(self),'cost':self.cost(),'kg_hour':3600*self.kg/self.seconds if self.seconds else 0.,
                'wh_per_kg':self.wh/self.kg if self.kg else None,'finished':not self.failure and self.delivered==self.orders}

