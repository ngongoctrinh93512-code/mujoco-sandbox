"""Offline estimates for completed simulations. Standard library only. Seconds throughout.

Call begin() at the start of every scheduled flight, including failures. It locks a
history snapshot, without seeing real results or simulation outputs of this flight.
Apply the snapshot to the planned simulation after it is available. Only register
fully paired and completed replays via complete(). Route and simulator versions
are independent scopes. No action, force, energy or battery fields.
"""
from __future__ import annotations
from dataclasses import dataclass
from statistics import median
from math import isfinite

def positive(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and isfinite(x) and x>=0

@dataclass(frozen=True)
class Leg:
    out5:float
    release:float
    def __post_init__(self):
        if not (positive(self.out5) and positive(self.release) and self.out5>=self.release):
            raise ValueError('invalid simulated timing')

@dataclass(frozen=True)
class Forecast:
    out5:tuple
    sum5:float
    total_proxy:float
    clipped:int

@dataclass(frozen=True)
class Snapshot:
    scope:str
    seq:int
    launch:float
    orders:int
    contributors:tuple
    latest:float|None
    delta:float
    def estimate(self,legs,sim_seconds):
        legs=tuple(legs)
        if (len(legs)!=self.orders or not all(isinstance(x,Leg) for x in legs)
            or not positive(sim_seconds) or sum(x.out5 for x in legs)>sim_seconds+1e-6):
            raise ValueError('incomplete plan or invalid duration')
        adjusted=[max(x.release,x.out5+self.delta) for x in legs[:-1]]
        clipped=sum(x.out5+self.delta<x.release for x in legs[:-1])
        adjusted.append(legs[-1].out5)
        return Forecast(tuple(adjusted),sum(adjusted),
                        sim_seconds+sum(y-x.out5 for x,y in zip(legs,adjusted)),clipped)

class Calibrator:
    def __init__(self, scope, freeze_after=None):
        if not isinstance(scope,str) or not scope or (freeze_after is not None and
                (type(freeze_after)!=int or freeze_after<0)):
            raise ValueError('invalid scope or split')
        self.scope=scope
        self.cut=freeze_after
        self.fixed=None
        self.starts={}
        self.history={}
        self.clock=float('-inf')

    def begin(self,seq,launch,orders):
        if (type(seq)!=int or seq!=len(self.starts)+1 or type(orders)!=int or orders<1
                or not positive(launch) or launch<=self.clock):
            raise ValueError('out-of-order launch, missing manifest or time')
        self.clock=launch
        self.starts[seq]=(launch,orders)
        pool=tuple(sorted(k for k,(_,v) in self.history.items() if v is not None))
        if self.cut is not None and seq>self.cut:
            if self.fixed is None:self.fixed=pool
            pool=self.fixed
        return Snapshot(self.scope,seq,launch,orders,pool,
            max((self.history[k][0] for k in pool),default=None),
            median(self.history[k][1] for k in pool) if pool else 0.)

    def complete(self,seq,real_seconds,sim_seconds,available_at,legs,actual,*,completed):
        """available_at is when both records and their verified exit labels are available.
        Only paired entire plans are valid. Do not supply aborted runs or align by truncation.
        """
        if (completed is not True or type(seq)!=int or seq not in self.starts or seq in self.history or
            not all(positive(x) for x in (real_seconds,sim_seconds,available_at))):
            raise ValueError('invalid or duplicate report')
        launch,n=self.starts[seq]
        actual=tuple(actual);legs=tuple(legs)
        if (available_at<self.clock or available_at<launch+max(real_seconds,sim_seconds)
            or len(actual)!=n or len(legs)!=n or not all(positive(x) for x in actual)
            or not all(isinstance(x,Leg) for x in legs) or sum(actual)>real_seconds+1e-6
            or sum(x.out5 for x in legs)>sim_seconds+1e-6):
            raise ValueError('late, premature, unmatched or inconsistent report')
        self.clock=available_at
        self.history[seq]=(available_at,median(a-x.out5 for a,x in zip(actual[:-1],legs[:-1])) if n>1 else None)
