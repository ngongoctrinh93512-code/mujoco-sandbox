"""Shadow objective only. Keep agent messages apart from operator events. Never infer human takeovers from action IDs."""
from dataclasses import dataclass
from math import isfinite,isclose
def check(test):
    if not test:raise ValueError("invalid score evidence")
def bounded(x,r):
    check(isfinite(x) and x>=0 and isfinite(r) and r>0)
    return x/(x+r)
@dataclass(frozen=True)
class Prices:
    time:float=.4
    energy:float=.4
    human:float=.2
    def __post_init__(self):
        check(all(isfinite(x) and x>=0 for x in vars(self).values()) and isclose(sum(vars(self).values()),1.))
def potential(metrics,takeovers,prices=Prices()):
    """Only after simulator verification. No use of future actions, real film labels, or any outcome from the paired arm."""
    m=metrics;n=m['orders'];d=m['delivered'];low=m['low']
    check(all(type(x)==int for x in (n,d,low,m['swaps'],takeovers)) and 0<=d<=n and 1<=n<=8)
    check(0<=low<=n and 0<=m['swaps']<n and takeovers>=0)
    return dict(work=d,failed=-(n+1)**2*int(bool(m['failure'])),reserve=-(n+1)*low,
                time=-prices.time*bounded(m['seconds'],120*n),energy=-prices.energy*bounded(m['wh'],400*n),
                human=-prices.human*bounded(takeovers,n))
class Ledger:
    """Separate trusted operator channel. Do not pass operator-event write access to the acting policy."""
    def __init__(self,n,price=Prices()):
        check(type(n)==int and 1<=n<=8)
        self.n=n;self.previous=0.;self.closed=False;self.events=set();self.edits=[0,0,0];self.resets=0;self.saves=0
        self.price=price;self.last=[0.,0.,0,0,0]
    def advance(self,action,m,terminal,*,operator_event_id=None):
        check(not self.closed and type(action)==int and 0<=action<=12 and type(terminal)==bool)
        check(m['orders']==self.n and terminal==(m['finished'] or bool(m['failure'])))
        check(m['finished']==(m['delivered']==self.n and terminal and not m['failure']))
        current=[m[k] for k in ('seconds','wh','delivered','low','swaps')]
        check(all(isfinite(x) and x>=y for x,y in zip(current,self.last)))
        check(current[2]-self.last[2]<=1 and current[4]-self.last[4]<=1)
        if operator_event_id is not None:check(type(operator_event_id)==str and operator_event_id and operator_event_id not in self.events)
        q=sum(potential(m,len(self.events)+int(operator_event_id is not None),self.price).values())
        if operator_event_id is not None:self.events.add(operator_event_id)
        if 1<=action<=6:self.edits[(action-1)//2]+=1
        if action==7:self.resets+=1
        if action in (9,11):self.saves+=1
        delta=q-self.previous;self.previous=q;self.last=current;self.closed=terminal
        return delta
def summarize(a,audit):
    """Only the controlled, fully scripted diagnostic has a verified absence of a human input channel."""
    audit(a)
    check(a['spec']['physics']=='E70-damped' and a['spec']['workload']=='E66 exogenous')
    check(len(a['log'])==a['steps'])
    cmds=[v[2] for v in a['log']]
    m=a['metrics'];edits=[sum(v in (k,k+1) for v in cmds) for k in (1,3,5)]
    check(sum(edits)==a['updates'])
    land=[v[4] for v in a['records'] if v[1]=='land']
    q=sum(potential(m,0).values())
    check(abs(q-(a['net_reward']-a['utility']['operator']))<1e-6)
    return dict(case=a['spec']['case'],rule=a['arm'],signed=m['delivered'],low=m['low'],failed=not m['finished'],
        swaps=m['swaps'],seconds=m['seconds'],wh=m['wh'],lowest_landing=min(land) if land else None,
        commands_speed=edits[0],commands_lateral=edits[1],commands_vertical=edits[2],resets=cmds.count(7),saves=cmds.count(9)+cmds.count(11),
        manual_in_sim=0,manual_real=None,legacy=a['net_reward'],shadow=q)

