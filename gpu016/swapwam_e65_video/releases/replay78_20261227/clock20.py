"""Offline trajectory reference only. Pure standard library; no control, IO or prediction of delivery."""
from bisect import bisect_left
from dataclasses import dataclass
from math import hypot, isfinite
from typing import Optional

@dataclass(frozen=True)
class Reference:
    status: str
    t: Optional[float] = None
    source_t: Optional[float] = None
    x: Optional[float] = None
    y: Optional[float] = None
    z: Optional[float] = None
    vxy: Optional[float] = None

    @property
    def available(self):
        return self.status == 'ready'

class Clock20:
    """One instance per attempted loaded leg. Relative metres in a common ENU orientation.
    Donor rows are (seconds since high confirmation, x, y, z, horizontal speed).
    Positions are relative to that leg's first sustained-load candidate, not its confirmation.
    The caller must gate previous completed same-site segments and cancel on release/abort.
    """
    radius = 20.0
    max_gap = 0.25

    def __init__(self, donor=None, *, completed=False):
        self._stop = None
        self._t = self._trigger = None
        self._samples = ()
        if donor is None:
            self._stop = 'no_donor'
            return
        if not completed:
            self._stop = 'unconfirmed_donor'
            return
        try:
            samples = tuple(tuple(map(float, row)) for row in donor)
        except (ValueError, TypeError):
            self._stop = 'bad_donor'
            return
        if not samples:
            self._stop = 'no_donor'
            return
        if any(len(row)!=5 or not all(map(isfinite,row)) or row[4]<0 for row in samples):
            self._stop = 'bad_donor'
            return
        self._times = tuple(row[0] for row in samples)
        if abs(self._times[0])>1e-6 or any(not 0 < b-a <= self.max_gap+1e-8
                                          for a,b in zip(self._times,self._times[1:])):
            self._stop = 'donor_clock'
            return
        crossings = (t for t,x,y,_,_ in samples if hypot(x,y)>=self.radius)
        self._origin = next(crossings,None)
        if self._origin is None or self._origin<=0:
            self._stop='no_donor_crossing'
            return
        self._samples = samples

    def cancel(self):
        """Stop serving this attempt. A new attempt needs a new instance."""
        self._stop='cancelled'
        return Reference(self._stop)

    def observe(self,t,x,y,z):
        """Feed in timestamp order starting at t=0. Only horizontal distance arms the clock."""
        if self._stop:
            return Reference(self._stop)
        if not all(map(isfinite,(t,x,y,z))):
            self._stop='bad_observation'
        elif self._t is None:
            if abs(t)>1e-6 or hypot(x,y)>=self.radius:
                self._stop='missed_start'
        elif not 0<t-self._t<=self.max_gap+1e-8:
            self._stop='clock_gap'
        if self._stop:
            return Reference(self._stop)
        self._t=float(t)
        if self._trigger is None and hypot(x,y)>=self.radius:
            self._trigger=self._t
        ref=self.preview(0)
        if ref.status=='exhausted':
            self._stop='exhausted'
        return ref

    def preview(self,ahead=0):
        """Query only the known donor; a long preview does not disable shorter queries."""
        if self._stop:
            return Reference(self._stop)
        if not isfinite(ahead) or ahead<0:
            return Reference('bad_horizon')
        if self._trigger is None:
            return Reference('waiting')
        target=self._t+ahead
        source=self._origin+(self._t-self._trigger)+ahead
        if source>self._times[-1]+1e-8:
            return Reference('exhausted')
        i=bisect_left(self._times,source-1e-8)
        b=self._samples[i]
        if abs(source-b[0])<1e-7:
            values=b[1:]
        else:
            a=self._samples[i-1]
            w=(source-a[0])/(b[0]-a[0])
            values=tuple(x+w*(y-x) for x,y in zip(a[1:],b[1:]))
        return Reference('ready',target,source,*values)

if __name__=='__main__':
    # Synthetic example, no connection to an aircraft.
    history=[(i/10,i/2,0,0,5) for i in range(101)]
    rule=Clock20(history,completed=True)
    for i in range(51):
        ref=rule.observe(i/10,i*.4,0,0)
    print(ref)
    print(rule.preview(1.0))
