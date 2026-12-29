"""Capacity-aware opt-in extension. Identity and service history stay outside policy observations."""
from dataclasses import dataclass
from statistics import median
from math import isfinite
from bridge81 import Visual81
@dataclass(frozen=True)
class Capacity:
    fraction:float=1.0
    source:str='nominal'
    count:int=0
    def __post_init__(self):
        if self.source not in ('nominal','scenario','capacity_test') or not .5<=self.fraction<=1.05:raise ValueError('capacity')
        if type(self.count)!=int or self.count<0 or (self.source=='capacity_test')!=(self.count>0):raise ValueError('count')
        if self.source=='nominal' and self.fraction!=1:raise ValueError('nominal')
    @classmethod
    def from_history(cls,pack,launch,records):
        """List of (pack key, measurement available time, measured usable Wh, reference usable Wh).
        Keys must represent a verified battery and units must be from comparable capacity tests.
        """
        if not pack or not str(pack).strip():return cls()
        if not isfinite(launch):raise ValueError('bad time')
        prev={}
        for key,ready,measured,ref in records:
            if key!=pack or not isfinite(ready) or ready>=launch:continue
            if ready in prev or not(0<ref and isfinite(ref) and .5<=measured/ref<=1.05):raise ValueError('invalid capacity test')
            prev[ready]=measured/ref
        used=sorted(prev)[-3:]
        return cls(median(prev[t] for t in used),'capacity_test',len(used)) if used else cls()
class Visual83(Visual81):
    """Single-sortie E81 dynamics. Capacity enters the propagation step before any energy is used."""
    def __init__(self,case,profile='base',*,kg=None,capacity=None):
        if capacity is not None and not isinstance(capacity,Capacity):raise TypeError('capacity')
        self.capacity=capacity or Capacity()
        super().__init__(case,profile,kg=kg)
    def reset(self,*,seed=None,options=None):
        o,i=super().reset(seed=seed,options=options)
        p=self.env.e._propulsion
        if p.energy_Wh!=0 or abs(self.env.e._t_s)>1e-7:raise RuntimeError('not a fresh mission')
        self.reference_kwh=float(p.nominal_kwh)
        if abs(self.reference_kwh-2.1525)>1e-5:raise RuntimeError('requires validated nominal pack')
        p.nominal_kwh=self.reference_kwh*self.capacity.fraction
        p.nominal_energy_Wh=p.nominal_kwh*1000
        p.laps_per_battery=p.estimate_laps_per_battery()
        return o,i
    def capacity_report(self):
        return dict(fraction=self.capacity.fraction,source=self.capacity.source,measurements=self.capacity.count,
                    nominal_kwh=self.reference_kwh,applied_kwh=self.env.e._propulsion.nominal_kwh)
