"""Offline paired comparator. Energy and time are separate end points. Never optimize from this file."""
import math
def require(ok,why):
    if not ok:raise ValueError(why)
def verify(a):
    m=a['metrics'];s=a['spec'];n=s['orders'];k=m['delivered']
    require(type(k)==int and 0<=k<=n==len(s['kg'])==m['orders'],'orders')
    require(all(math.isfinite(x) and 5<=x<=93.4 for x in s['kg']),'manifest')
    require(all(math.isfinite(m[t]) and m[t]>=0 for t in ('seconds','wh','kg','low','interventions','swaps')),'finite')
    require(len(a['receipts'])==k and abs(m['kg']-sum(s['kg'][:k]))<1e-5,'mass or receipts')
    require(all(x[1]<=2.5 and x[2]<=.5 and x[3] and x[4] and x[5]>=100 for x in a['receipts']),'drop')
    require(bool(m['finished'])==(k==n and not m['failure']),'completion')
    require(len(a['landings'])==m['swaps']+int(m['finished']),'return')
    require(all(x[1]<=1.5 and x[2]<=.25 and x[3]==2 and x[4]>=100 for x in a['landings']),'skids')
    events=a['records'];land=[x for x in events if x[1]=='land']
    require(sum(x[1]=='receipt' for x in events)==k and len(land)==len(a['landings']),'event count')
    require(all(x[0]<=y[0] and x[-1]<=y[-1]+1e-7 for x,y in zip(events,events[1:])),'monotonicity')
    if m['finished']:
        require(events[-1][1]=='land' and abs(events[-1][0]-m['seconds'])<.001 and abs(events[-1][-1]-m['wh'])<.001,'terminal')
        require(m['low']==sum(x[4]<20 for x in land),'reserve')
    z=a['attempts']
    if s['event_order'] and k>=s['event_order']:
        require(len(z)==1 and [v['s'] for v in z[0]]==['up','hold','down','slack','release','done'],'missing retry')
        require(z[0][-1]['stable']>=100 and not z[0][-1]['loaded'] and z[0][0]['delivered']==z[0][-1]['delivered'],'false credit')
    if not s['event_order']:require(not z,'unplanned event')
    return m
def pair(ref,trial):
    r=verify(ref);t=verify(trial)
    require(ref['spec']==trial['spec'] and ref['initial_hash']==trial['initial_hash'],'unmatched initial task or view')
    if not (r['finished'] and t['finished']):
        return dict(status='both_failed' if r['finished']==t['finished'] else 'recovered' if t['finished'] else 'new_failure')
    d={k:t[k]-r[k] for k in ('seconds','wh','low','swaps','interventions')}
    d['updates']=trial['updates']-ref['updates']
    if t['low'] or r['low']:status='reserve_review'
    elif d['interventions']>0 or d['updates']>0 or d['swaps']>0:status='workload_review'
    elif d['wh']>1e-6 or d['seconds']>1.e-6:status='tradeoff_or_worse'
    elif d['wh']<-1e-6 or d['seconds']<-1.e-6:status='pareto_candidate'
    else:status='tie'
    return dict(status=status,**d)

