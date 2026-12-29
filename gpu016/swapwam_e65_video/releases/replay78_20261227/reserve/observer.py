"""Streaming instrumentation. No use of ground truth or motion after the current packet."""
import math
from dataclasses import dataclass
@dataclass(frozen=True)
class Event:
    label:str
    start:float
    released:float
    confirmed:float
    p0:float
    p1:float
    minimum:float
    maximum:float
    high_count:int
    peak:float

class Observer:
    def __init__(self,drop,pickup):
        self.x,self.y=map(float,pickup)
        dx,dy=float(drop[0])-self.x,float(drop[1])-self.y
        n=dx*dx+dy*dy
        if not math.isfinite(n) or n<25.:raise ValueError('endpoints')
        self.ax=dx/n;self.ay=dy/n
        self.t=-math.inf;self.last=-math.inf
        self.reset_work()
    def reset_work(self):
        self.start=None;self.release=None;self.crossed=False;self.ready=False
        self.count=0;self.peak=0.;self.low=math.inf;self.high=-math.inf
    @property
    def pending(self):return self.start is not None
    def step(self,t,x,y,m):
        if not (math.isfinite(t) and t>self.t and math.isfinite(x) and math.isfinite(y)):raise ValueError('invalid clock or location')
        self.t=t;event=None
        if t-self.last>.5001 and self.pending:
            if self.ready:event=self.close('unknown')
            self.reset_work()
        if not math.isfinite(m):return event
        self.last=t
        p=(x-self.x)*self.ax+(y-self.y)*self.ay
        if not self.pending:
            if m<40.:return event
            self.start=t;self.p0=p
        if m<=32. or (self.release is not None and m<40.):
            if self.release is None:
                self.release=t;self.p1=p
            if t-self.release>=1.9999:
                if self.ready:
                    label='unknown'
                    if self.p0<=.25 and self.crossed and self.p1>=.75:label='transfer'
                    elif not self.crossed and self.high<.35 and self.p1<=.25:label='pickup_local'
                    elif not self.crossed and self.low>.65 and self.p1>=.75:label='drop_local'
                    event=self.close(label)
                self.reset_work()
        else:
            self.release=None
            if .35<=p<=.65 and m>=40.:self.crossed=True
            self.low=min(self.low,p);self.high=max(self.high,p)
            self.count+=int(m>=40.);self.peak=max(self.peak,m)
            if t-self.start>=1.8999 and self.count>=12:self.ready=True
        return event
    def close(self,label):
        return Event(label,self.start,self.release if self.release is not None else self.last,self.t,
            self.p0,self.p1 if self.release is not None else math.nan,self.low,self.high,self.count,self.peak)

