"""Resource adapter for simulated operations.
One-sided interlock uses the prior 0.5 s of 20 Hz tension and a *completed*
load measurement. Simulation contacts, true clearance and next load are private.
"""
import math,statistics
from collections import deque
from cmdp_reserve5 import Resource as V5
class Resource(V5):
    def __init__(self,*args):
        super().__init__(*args)
        self.recent=deque(maxlen=10)
        self.failed=False
    def observe(self,phase,t,tension):
        if phase=='SETTLE_RELEASE_A':
            self.recent.append((float(t),float(tension)))
        else:self.recent.clear()
    def settle(self,t,wh,soc,cmd,forecast,measured):
        t,wh,soc,cmd,measured=map(float,(t,wh,soc,cmd,measured))
        history=list(self.recent)
        self.recent.clear()
        valid=(not self.failed and len(history)==10 and math.isfinite(measured) and 0.<measured<=115.
            and all(math.isfinite(y) and y>=0. for _,y in history)
            and all(.049<=a[0]-b[0]<=.051 for a,b in zip(history[1:],history))
            and 0.<=t-history[-1][0]<=.051)
        fraction=statistics.median(y for _,y in history)/(9.80665*measured) if valid else None
        if not valid or fraction>=.60:
            self.failed=True
            return dict(action='swap_battery',payload_kg=cmd,reason='unconfirmed_unload',
                        credited_kg=self.kg,unload_ratio=fraction,measured_kg=measured,receipt=False)
        # V5 adds the commanded weight once. Correct the realized revenue
        # component alone; keep mass limits and the V5 reserve constraints.
        self.kg+=measured-cmd
        ans=super().plan(t,wh,soc,cmd,forecast)
        if ans.get('reason')=='invalid':
            self.kg-=measured-cmd
            self.failed=True
        ans.update(credited_kg=self.kg,unload_ratio=fraction,measured_kg=measured,receipt=not self.failed)
        return ans
