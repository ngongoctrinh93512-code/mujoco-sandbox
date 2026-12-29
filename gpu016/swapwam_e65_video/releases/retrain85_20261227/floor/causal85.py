"""Forecast consumes completed donor suffixes and a current prefix only."""
from pathlib import Path
from dataclasses import dataclass
import sys,hashlib,json
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent;R=D.parents[1]
sys.path.insert(0,str(R/'E67'))
from decision import Decisions
FIT='2026-12-22';TEST='2026-12-25'
def U(s):return 18*s+2.4*np.maximum(s-55,0)
def soc(e):return np.maximum(0,np.where(e>=990,55+(e-990)/20.4,e/18))
def energy(a):
    # E76 V5 causal power replay. Missing load uses only prior readings; no trailing idle backfill.
    t,x,y,m,s,v,z=a.T
    ok=np.isfinite(m);past=np.maximum.accumulate(np.where(ok,np.arange(len(m)),0))
    u=np.maximum(0,np.where(ok[past],m[past],0.))
    T=(54.9+u)*9.81;den=2*1.15*4.15*1.02**2
    vh=np.sqrt(T/den);phi=np.sqrt(2*vh**4/(v*v+np.sqrt(v**4+4*vh**4)))/vh
    ind=1.21*T**1.5/np.sqrt(den)/1000*phi
    drag=np.where(u>=30,.56e-3,.42e-3)*1.02**1.5*(v*v+z*z)**1.5
    climb=np.where(z>=0,.55*T*z/1000,np.maximum(-.25*ind,.25*T*z/1000))
    p=.3+ind+.72*1.02**1.5+drag+climb
    p[~np.maximum.accumulate(np.hypot(v,z)>=.5)]=.35
    return np.r_[0.,np.cumsum(p[:-1]*np.diff(t)/3.6)]
@dataclass(frozen=True)
class Event:
    lap:int
    stage:str
    i:int
    t:float
    now:float
    model_wh:float
    real_wh:float
    s0:float
    start:int
    release:int
def traverse(a,pads):
    ledger=energy(a)
    observer=Decisions(*pads,'A')
    lap=0;left=False;far=False;linger=False
    for i,(t,x,y,m,s,v,z) in enumerate(a):
        ev,pt=observer.step(t,x,y,m,s)
        event=None
        if pt:
            lap=pt.trip;left=far=linger=False
            event='decision';start=round(ev.start*10);release=round(ev.released*10)
        elif lap and not left and np.hypot(x,y)>=60:
            event='depart';left=True
        elif left and not far and np.hypot(x,y)>=280:
            event='far';far=True
        elif far and not linger:
            o=observer.observer
            if o.pending and o.ready and t-o.start>=19.9999 and m>=40:
                h=round(o.start*10);q=a[h:i+1,3]
                if np.mean(q>=40)>=.70 and np.max(np.linalg.norm(a[h:i+1,1:3]-a[h,1:3],axis=1))<=25:
                    event='linger';linger=True
        if event:
            yield Event(lap,event,i,float(t),float(s),float(ledger[i]),float(U(a[0,4])-U(s)),float(a[0,4]),start,release)
@dataclass(frozen=True)
class Donor:
    key:str
    complete:float
    stage:str
    wh:float
    pp:float
    actual:float
def forecast(seen,bank,launch):
    # Endpoints, planned orders, total trajectory length and future observations are absent from this API.
    old=[d for d in bank if d.complete<launch and d.stage==seen.stage]
    if not old:return {}
    assert len({d.key for d in old})==len(old)
    tails=np.array([d.wh for d in old])
    actual=np.array([d.actual for d in old])
    remaining=U(seen.now)
    ratio=seen.real_wh/seen.model_wh
    values={'display':seen.now-np.array([d.pp for d in old]),
            'energy_history':soc(remaining-actual),
            'unanchored':soc(U(seen.s0)-seen.model_wh-tails),
            'anchor':soc(remaining-tails),
            'scaled':soc(remaining-ratio*tails),
            'floor':soc(remaining-np.maximum(actual,tails*max(1.,ratio)))}
    result={k:(len(y),float((y<20.-1e-8).mean()),float(np.mean(y))) for k,y in values.items()}
    worst=float(np.min(values['energy_history']))
    result['worst']=(len(old),int(worst<20-1e-8),worst)
    return result
def qualify(events):
    # Caller may only use this after the flight has ended; scoring or later training only.
    laps=[e.lap for e in events if e.stage=='decision']
    if not laps:return None
    outcome=laps[-1] if any(e.lap==laps[-1] and e.stage=='depart' for e in events) else laps[-1]-1
    return outcome or None
def finish(k,a,launch,events):
    g=qualify(events)
    if not g:return []
    total=energy(a)[-1]
    return [Donor(k,launch+a[-1,0],e.stage,float(total-e.model_wh),float(e.now-a[-1,4]),float(U(e.now)-U(a[-1,4]))) for e in events if e.lap==g]
