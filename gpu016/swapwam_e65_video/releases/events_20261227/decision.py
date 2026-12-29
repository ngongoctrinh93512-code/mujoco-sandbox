"""Real-time evidence to decision-point adapter; no vehicle command or delivery credit."""
from dataclasses import dataclass
from observer import Observer
import math
@dataclass(frozen=True)
class Point:
    time:float
    soc:float
    trip:int
    confirmed:float
    extra_count:int
    extra_seconds:float
class Decisions:
    def __init__(self,drop,pickup,home_side):
        if home_side not in ('A','B'):raise ValueError('unknown home side')
        self.observer=Observer(drop,pickup)
        self.return_first=home_side=='B'
        self.wait=None;self.n=0;self.uncertain=False
        self.count=0;self.seconds=0.
    def step(self,t,x,y,load,soc):
        if not (math.isfinite(soc) and 0<=soc<=100):raise ValueError('display SOC')
        event=self.observer.step(t,x,y,load);point=None
        if event:
            if event.label=='transfer':
                if self.wait is not None:self.uncertain=True
                self.n+=1;self.wait=event.confirmed
            elif event.label.endswith('_local'):
                self.count+=1;self.seconds+=event.released-event.start
            else:self.uncertain=True
        if self.wait is not None and not self.uncertain and not self.observer.pending and (not self.return_first or math.hypot(x,y)<=15.):
            point=Point(t,soc,self.n,self.wait,self.count,self.seconds)
            self.wait=None
        return event,point

