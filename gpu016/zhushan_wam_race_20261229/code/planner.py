"""Multi-lap planning with a conservative continuation gate. Only telemetry and forecasts enter."""
from itertools import product
import math
def choose(options,history,soc,lap):
    drops=[row['drop'] for row in history]
    last=history[-1]
    # Estimate a common route correction. Shrink single-lap noise towards the six-site-excluded model.
    offset=sum(r['drop']-r['expected'] for r in history)/(len(history)+1.5)
    offset=max(-2.,min(2.,offset))
    # For sharp swings or transient tension, forbid a heavier commanded load.
    upper=last['mass'] if last['swing']>=25 or last['peak_ratio']>1.55 else 86.
    if last['swing']>28 or last['peak_ratio']>1.7:
        upper=min(o['mass'] for o in options)
    allowed=[z for z in options if z['mass']<=upper]
    if not allowed:return None,None
    # End-of-battery revenue includes already flown work and one fixed battery exchange.
    # Backward recursion over the action sequences, with at most six total laps per battery.
    paid=sum(r['mass'] for r in history)
    elapsed=sum(r['seconds'] for r in history)
    def solve(budget,peak,depth,kg,seconds,cost,penalty):
        best=(-1.e10,None)
        if depth>0:
            net=(.1644816927584*kg-18.66-.00079362343*cost*19.7)*3600/(seconds+129.)-40.005398
            best=(net-penalty,None)
        if depth+lap>=6:return best
        for x in allowed:
            nominal=max(8.,x['drop']+offset)
            # Respect both the base controller and the new expected draw.
            if budget-max(peak*(1.14 if budget<=55 else 1.06),nominal+.8)<19:continue
            value,_=solve(budget-nominal,max(peak,nominal),depth+1,kg+x['mass'],seconds+x['time'],
                          cost+nominal,penalty+18*x['risk']+max(0.,x['swing']-22))
            if value>best[0]:best=(value,x)
        return best
    v,x=solve(soc,max(drops),0,paid,elapsed,97.-soc,0.)
    return x,v

