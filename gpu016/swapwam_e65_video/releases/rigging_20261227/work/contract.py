"""E69 constrained mission utility. No device counters or future sensor streams enter this API."""
from math import isfinite
from faircheck import verify,require,pair
def bounded(x,reference):
    require(isfinite(x) and x>=0 and reference>0,'invalid resource')
    return x/(x+reference)
def potential(m,edits):
    n=m['orders'];d=m['delivered'];low=m['low']
    require(type(n)==int and 1<=n<=8 and type(d)==int and 0<=d<=n,'workload')
    for z in (low,m['swaps'],m['interventions'],edits):
        require(type(z)==int and z>=0,'counts')
    require(low<=n and m['swaps']<n,'reserve')
    # Additive differences telescope only for the finite-horizon, undiscounted task.
    return dict(signed=d, reserve=-(n+1)*low, failure=-((n+1)**2)*int(bool(m['failure'])),
        time=-.40*bounded(m['seconds'],120*n), energy=-.40*bounded(m['wh'],400*n),
        operator=-.20*bounded(m['interventions']+edits,n))
def audit(a):
    m=verify(a);s=a['spec'];events=a['records']
    require(events and events[0][1]=='launch' and events[0][0]==0 and events[0][-1]==0,'start')
    mode='ground';launches=0;lands=0;signed=0;lap=1;clock=0.;last=None
    for e in events:
        stamp,kind,pack,ordinal,soc,*xyz,wh=e
        require(all(isfinite(v) for v in (stamp,soc,*xyz,wh)) and len(xyz)==3,'event')
        require(0<=stamp<=m['seconds']+.001 and 0<=wh<=m['wh']+.001 and 0<=soc<=100,'bounds')
        if kind=='launch':
            require(mode=='ground' and pack==launches and ordinal==1,'launch')
            if last is not None:
                require(abs(stamp-last[0]-s['swap_seconds'])<.001 and abs(wh-last[-1])<.001,'swap')
            launches+=1;clock=stamp;lap=1;mode='ready'
        else:
            require(mode!='ground' and pack==launches-1,'battery')
            require(soc<=last[4]+1e-6,'battery increase')
            if kind=='hook':
                require(mode in ('ready','released','signed') and ordinal==lap+(mode=='signed'),'order')
                lap=ordinal;mode='loaded'
            elif kind=='release':
                require(mode=='loaded' and ordinal==lap,'release')
                mode='released'
            elif kind=='receipt':
                require(mode=='released' and ordinal==lap and stamp>last[0],'handoff')
                evidence=a['receipts'][signed]
                require(abs(evidence[0]+clock-stamp)<.001 and min(evidence[1:3])>=0,'drop time or pose')
                signed+=1;mode='signed'
            elif kind=='land':
                require(mode=='signed' and ordinal==lap,'landing')
                evidence=a['landings'][lands]
                require(abs(evidence[0]+clock-stamp)<.001 and min(evidence[1:3])>=0,'landing time or pose')
                lands+=1;mode='ground'
            else:raise ValueError('unknown event')
        last=e
    require(launches==m['swaps']+1 and signed==m['delivered'],'count')
    require(m['finished']==(mode=='ground' and signed==m['orders'] and not m['failure']),'return')
    require(m['finished'] or m['failure'],'unresolved')
    v=potential(m,a['updates'])
    if 'utility' in a:
        require(a['utility'].keys()==v.keys() and all(abs(x-a['utility'][k])<1e-6 for k,x in v.items()),'utility vector')
        require(abs(a['net_reward']-sum(v.values()))<1e-6,'reward sum')
    return v
def compare(baseline,candidate):
    for a in (baseline,candidate):audit(a)
    return pair(baseline,candidate)

