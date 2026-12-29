"""Streaming adapter over E67. Only past/current sensor packets accepted. No evaluation labels."""
from dataclasses import dataclass,asdict
from math import isfinite
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"E67"))
from decision import Decisions
@dataclass(frozen=True)
class Seen:
    route:str
    clock:str
    lap:int
    t:float
    soc:float
    hook:float
    loaded_pp:float
    loaded_s:float
    kg:float
    cycle_pp:float
    cycle_s:float
    rate:float

def stream(route,pads,packets):
    """Yields (packet offset,Seen). Calls never rewind. Counter steps require both count and weight increases."""
    d=Decisions(*pads,'B' if route=='short' else 'A');o=d.observer
    picked={};sent={};prior={};n=kg=0.;a=None
    for i,(t,x,y,q,s,c,w) in enumerate(packets):
        if i==0:t0,s0=t,s
        ev,pt=d.step(t,x,y,q,s);fire=[]
        if o.pending:
            if t==o.start:picked[t]=[s,0.,0,0.,0.]
            p=picked[o.start]
            if q>=40:
                p[1]+=q;p[2]+=1;p[3]=s;p[4]=t
            progress=(x-o.x)*o.ax+(y-o.y)*o.ay
            if o.ready and o.crossed and o.p0<=.25 and progress>=.75 and q>=40 and a!=o.start:
                a=o.start;fire.append(('near',d.n+1,a))
        if o.pending and o.start==a and q<=32 and ('near',a) in sent and ('release',a) not in sent:
            fire.append(('release',sent[('near',a)],a))
        if ev and ev.label=='transfer':
            a=ev.start;fire.append(('settled',d.n,a))
        if isfinite(c) and isfinite(w) and c>n and w>kg and a is not None:
            # Only the first paired positive tick at/after the approach is issued.
            if ('tick',a) not in sent:fire.append(('tick',sent[('near',a)] if ('near',a) in sent else d.n,a))
        if isfinite(c):n=c
        if isfinite(w):kg=w
        if pt: fire.append(('decision',pt.trip,a))
        for clock,lap,h in fire:
            if (clock,h) in sent:continue
            sent[clock,h]=lap
            init,total,N,last,lt=picked[h]
            pre_t,pre_s=prior.get(clock,(t0,s0));prior[clock]=(t,s)
            yield i,Seen(route,clock,lap,t,s,h,init-last,lt-h,total/max(N,1),pre_s-s,t-pre_t,(s0-s)/max(t-t0,.1))

def forecast(bank,seen,aim='attempt',remaining=None,model='stage'):
    """Pure function. bank is a frozen tuple of (flight_token,Seen,remaining,attempt_label,suffix_pp).
    remaining counts planned orders AFTER the transfer now in progress, required only for aim='plan'.
    aim='unknown' estimates observed stopping policy risk. aim='attempt' estimates one more attempt then stop."""
    assert model in ('static','instrument','stage') and aim in ('attempt','unknown','plan')
    assert (aim=='plan')==(remaining is not None)
    if remaining is not None: assert remaining>=0
    z=seen;best={}
    for token,x,k,g,y in bank:
        if (x.route,x.clock)!=(z.route,z.clock):continue
        if aim=='plan' and k!=remaining or aim=='attempt' and not g:continue
        # For the unknown horizon, use only donors with a corresponding lap.
        if aim=='unknown' and x.lap!=z.lap: continue
        v=0.
        if model!='static':
            v=((z.soc-x.soc)/8)**2 + ((z.lap-x.lap)/1.)**2
        if model=='stage':
            v+=((z.loaded_pp-x.loaded_pp)/3)**2 + ((z.loaded_s-x.loaded_s)/15)**2 + ((z.kg-x.kg)/15)**2
            if z.lap>1 and x.lap>1:
                v+=((z.cycle_pp-x.cycle_pp)/4)**2 + ((z.cycle_s-x.cycle_s)/25)**2
            v+=((z.rate-x.rate)/.03)**2
        if token not in best or v<best[token][0]:best[token]=(v,k,y)
    donors=sorted(best.values())
    if not donors:return dict(n=0,risk=None,loss=None,expected=None)
    if model!='static':
        donors=[d for d in donors if d[0]<=donors[min(11,len(donors)-1)][0]]
    n=len(donors)
    return dict(n=n,risk=sum(y>z.soc-20+1e-9 for v,k,y in donors)/n,loss=sum(y for v,k,y in donors)/n,
                expected=sum(k for v,k,y in donors)/n)


from statistics import median
def recent(bank,prefix,aim='attempt',remaining=None):
    """Simple same-clock adaptive comparison. Shift each donor's loss by difference in
    completed cycle consumption relative to the query; never references a later clock."""
    assert aim in ('attempt','unknown','plan') and (aim=='plan')==(remaining is not None)
    z=prefix[-1]
    assert all(x.route==z.route and x.clock==z.clock for x in prefix)
    assert all(a.t<b.t and a.lap<b.lap for a,b in zip(prefix,prefix[1:]))
    hist={};donors=[]
    for token,x,k,g,y in bank:
        if x.route!=z.route or x.clock!=z.clock:continue
        hist.setdefault(token,[]).append(x)
        if aim=='plan' and k!=remaining or aim=='attempt' and not g or aim=='unknown' and x.lap!=z.lap:continue
        donors.append((token,x,k,y))
    if not donors:return dict(n=0,risk=None,loss=None,expected=None)
    typical=median([x.cycle_pp for seq in hist.values() for x in seq if x.lap>1])
    def level(seq):
        use=[x.cycle_pp for a,x in zip(seq,seq[1:]) if x.lap==a.lap+1][-4:]
        return .25*use[-1]+.75*median(use) if use else typical
    assert len(set(d[0] for d in donors))==len(donors)
    now=level(prefix)
    pred=[y+(now-level([u for u in hist[token] if u.t<=x.t]))*(k if aim=='plan' else 1)
          for token,x,k,y in donors]
    n=len(pred)
    return dict(n=n,risk=sum(y>z.soc-20+1e-9 for y in pred)/n,loss=sum(pred)/n,expected=sum(k for _,_,k,_ in donors)/n)


def departure(packets,manifest=None,radius=60.):
    """Each decision arms once. Without a manifest every departure is reported.
    Input packets (time,local_dx,local_dy,SOC,decision_lap_or_None)."""
    from math import hypot
    armed=None
    for t,x,y,soc,lap in packets:
        if lap is not None:
            armed=lap if manifest is None or lap>=manifest else None
        if armed is not None and hypot(x,y)>=radius:
            yield armed,t,soc
            armed=None
