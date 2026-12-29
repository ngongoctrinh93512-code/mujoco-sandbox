"""Conditional cost to land now, after a confirmed putdown at the home pad.
No future signals, site key, absolute terrain, simulator state, or terminal labels.
Call budget with physical time (exclude accounting-only offsets).
"""
from pathlib import Path
from functools import lru_cache
import json, math

@lru_cache(maxsize=1)
def _load():
    model=json.loads(Path(__file__).with_name('budget.json').read_text())
    if model['version']!=1:raise ValueError('Unknown landing budget schema')
    return model

def observation(t,forecast,receipt):
    if receipt is not True or not forecast:return None
    try:
        c=forecast[-1]
        if not (c['loaded'] and c['approach'] and float(c['locked'])==1.):return None
        x=(float(t)-float(c['t']),float(c['remaining']),float(c['rad']),float(c['vz']),float(c['vxy']))
    except (KeyError,IndexError,TypeError,ValueError,OverflowError):
        return None
    if not all(math.isfinite(u) for u in x):return None
    age,left,rad,vz,vxy=x
    if not (0.<age<=35 and 0<=left<=8 and 0.<rad<=58.8 and vxy>=0):return None
    return x

def _estimate(x,legacy_wh,legacy_s,model):
    wh,sec=float(legacy_wh),float(legacy_s)
    if not (math.isfinite(wh) and math.isfinite(sec) and wh>0. and sec>0.):
        raise ValueError('Supply finite positive pre-existing reserve and landing time')
    # Each block is a distinct training seed, not a separate independent job per payload.
    # Require support from two groups inside the same box in all measured dimensions.
    if x is not None:
        widths=model['widths']
        votes=sum(any(all(abs(x[i]-u[i])<=widths[i] for i in range(5))
                      for u in group) for group in model['support'])
        if votes>=2:
            return float(model['wh']),float(model['seconds']),'landing7_confirmed'
    return max(wh,model['wh']),max(sec,model['seconds']),'landing7_fallback'

def budget(t,forecast,receipt,legacy_wh,legacy_s):
    """Return (Wh, seconds, source). Caller must preserve the unload interlock.
    For immediate stopping only. Future landing after another trip remains uncertain.
    """
    return _estimate(observation(t,forecast,receipt),legacy_wh,legacy_s,_load())
