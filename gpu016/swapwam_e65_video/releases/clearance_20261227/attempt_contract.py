"""Closed one-pack task. Only the simulator's signed delivery and landing evidence enters the scorer."""
from math import isfinite
from copy import deepcopy
def require(ok):
    if not ok:raise ValueError('invalid attempt ledger')
def settle(order_kg,a):
    m=a['metrics'];n=len(order_kg);d=m['delivered'];ev=a['records']
    require(n==m['orders'] and 1<=n<=8 and m['swaps']==0 and all(isfinite(x) and x>0 for x in order_kg))
    require(type(d)==int and d==len(a['receipts']) and d in (n-1,n))
    require(abs(m['kg']-sum(order_kg[:d]))<1e-5)
    require(len(a['landing'])<=1)
    landed=bool(a['landing']);complete=d==n and landed
    require(m['finished']==complete and m['failure']==('' if complete else 'attempt_returned' if landed else 'touchdown_timeout'))
    expected=[('launch',1)]
    for j in range(1,n+1):
        expected.extend([('hook',j),('release',j)])
        if j<=d:expected.append(('receipt',j))
    if landed:expected.append(('land',n))
    require([(e[1],e[3]) for e in ev]==expected)
    t0=-1;w0=0;b0=100
    for t,kind,pack,j,soc,wh in ev:
        require(pack==0 and 0<=t<=m['seconds']+.001 and t>t0 and 0<=soc<=b0 and w0<=wh<=m['wh']+.001)
        if kind=='launch':require(t==wh==0)
        if kind=='receipt':
            sec,r,v,contact,free,k=a['receipts'][j-1]
            require(abs(sec-t)<.001 and 0<=r<=2.5 and 0<=v<=.5 and contact and free and k>=100)
        if kind=='land':
            sec,r,v,hits,k,z=a['landing'][0]
            require(abs(sec-t)<.001 and 0<=r<=1.5 and 0<=v<=.25 and hits==2 and k>=100)
            require(abs(t-m['seconds'])<.001 and abs(wh-m['wh'])<.001 and abs(soc-a['end'])<1e-6)
        t0,w0,b0=t,wh,soc
    require(isfinite(m['seconds']) and isfinite(m['wh']) and 0<=a['end']<=b0+.00001)
    if d<n:
        require(a['stages']==['up','hold','down','slack','release','done'] and a['return_path']==['climb_empty','fly_empty','done'])
        require(a['stable']>=100 and a['off'] and abs(a['attempt_kg']-order_kg[-1])<1e-5)
    else:require(not a['stages'])
    return dict(signed=d,landed=landed,complete=complete,low=a['end']<20,
        comparable=bool(complete and a['end']>=20 and not m['low']),seconds=m['seconds'],wh=m['wh'])
def verify_cases(cases):
    assert len(cases)==7
    for k,v in cases.items():
        r=settle(v['manifest'],v)
        if k!='dispatch/base':
            assert v['manifest']==cases['dispatch/extra']['manifest']
            assert v['records'][:7]==cases['dispatch/base']['records'][:7]
        if k not in ('dispatch/base','dispatch/extra'):assert not r['comparable'] and r['signed']==2
    base=cases['recover/delay']
    for mutate in (lambda a:a['records'].insert(-1,a['records'][6]),lambda a:a['metrics'].update(finished=True),
                   lambda a:a['metrics'].update(kg=257.18),lambda a:a['metrics'].update(wh=10),
                   lambda a:a['landing'][0].__setitem__(3,1),lambda a:a.update(off=False),
                   lambda a:a.update(stable=99),lambda a:a['receipts'][0].__setitem__(4,False),
                   lambda a:a['records'].pop(-2),lambda a:a.update(end=80)):
        row=deepcopy(base);mutate(row)
        try:settle(base['manifest'],row)
        except ValueError:continue
        raise AssertionError('accepted corrupted event')

