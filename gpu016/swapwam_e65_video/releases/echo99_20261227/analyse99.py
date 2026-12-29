"""Causal lagged predictions and a diagnostic decomposition. Uses no raw locations."""
import csv,numpy as np
def read(path):return list(csv.DictReader(open(path)))
def save(path,rows):
    with open(path,'w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def number(x):return float(x) if x else float('nan')
data=[{k:(v if k in ('key','case') else number(v)) for k,v in r.items()} for r in read('events99.csv')]
bykey={r['key']:r for r in data}
tags=['central','wide','past']
def pred(cut,source):
    assert source['finished']<cut
    h={k:source[k] for k in ['body','dem']};h['lead']=cut-source['finished']
    for tag in tags:
        h[tag]=source[tag] if np.isfinite(source[tag]) else source['dem']
        h[tag+'_obs']=int(np.isfinite(source[tag]))
    return h
pairs=[];decomp=[]
for r in read('match99.csv'):
    i=r['case'];actual=bykey[r['event']];source=bykey[r['source']]
    assert actual['case']==i and source['case']!=i
    q=dict(case=i,group=r['group'],ok=int(r['ok']),source=r['source'],**pred(actual['begin'],source))
    q['actual']=actual['body']
    pairs.append(q)
    if not q['ok']:continue
    for k in tags:
        b=actual[k]
        if not np.isfinite(b):continue
        p=float(r['scene']);s=float(r['sim']);h=q['actual']
        e=dict(case=i,group=r['group'],window=k,sim=s,observed=h,scene=p,echo=b,bias=s-h,vertical=s-p,map_to_echo=p-b,echo_to_body=b-h,Berr=actual[k+'Berr'],Aerr=actual[k+'Aerr'],Bsd=actual[k+'Bsd'],Asd=actual[k+'Asd'])
        assert abs(e['bias']-e['vertical']-e['map_to_echo']-e['echo_to_body'])<1.e-8
        decomp.append(e)
save('prediction99.csv',pairs);save('balance99.csv',decomp)
for group in ('early','late','both'):
    selected=[r for r in decomp if r['window']=='central' and (group=='both' or r['group']==group)]
    print(group,len(selected),*[k+'='+str(round(np.mean([r[k] for r in selected]).item(),2)) for k in ('bias','vertical','map_to_echo','echo_to_body','Berr','Aerr')])
# Prior-day fixed: median correction to the available map from earlier flights.
# Rolling: expanding same-day estimates only from fully closed flights before each launch.
def correction(day,history,source):
    # A median within each flight, then across flights.
    per={}
    for r in history:
        z=r[source]-r['dem']
        if np.isfinite(z):per.setdefault(r['case'],[]).append(z)
    return np.median([np.median(v) for v in per.values()])
cross=[]
for j,k in [(7,8),(22,25)]:
    prior=[r for r in data if r['day']==j]
    tests=[r for r in data if r['day']==k]
    seen=set()
    for t in tests:
        if t['case'] in seen:continue
        seen.add(t['case'])
        past=[r for r in tests if r['finished']<t['begin']]
        assert max(r['finished'] for r in prior+past)<t['begin']
        reference=max(prior+past,key=lambda r:(r['finished'],r['seq']))
        q=dict(day=k,case=t['case'],source=reference['key'],actual=t['body'],dem=reference['dem'],last_body=reference['body'],last_echo=pred(t['begin'],reference)['central'])
        q['last_echo_obs']=pred(t['begin'],reference)['central_obs']
        for tag in ['central','body']:
            for method,h in [('fixed',prior),('online',past if len({r['case'] for r in past if np.isfinite(r[tag])})>=3 else prior)]:
                q[method+'_'+tag]=reference['dem']+correction(k,h,tag)
        cross.append(q)
save('days99.csv',cross)
results=[]
def report(label,rows,cols):
    n=len(rows);base=np.array([abs(r['dem']-r['actual']) for r in rows])
    for key in ['dem']+cols:
        z=np.array([r[key]-r['actual'] for r in rows])
        err=np.abs(z);v=err-base;rng=np.random.default_rng(99)
        j=(rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3)).reshape(20000,-1)[:,:n]%n
        a,b=np.quantile(v[j].mean(1),[.025,.975])
        results.append(dict(group=label,method=key,n=n,available=sum(r.get(key+'_obs',1) for r in rows),bias=z.mean(),mae=err.mean(),p90=np.quantile(err,.9),delta=v.mean(),lo=a,hi=b,better=sum(v< -1.e-6),worse=sum(v>1.e-6)))
        print(label,key,n,'bias MAE p90 delta interval',*[round(float(t),2) for t in (z.mean(),err.mean(),np.quantile(err,.9),v.mean(),a,b)])
for group in ['all','early','late','complete']:
    sel=[r for r in pairs if group=='all' or group==r['group'] or (group=='complete' and r['ok'])]
    report(group,sel,['body']+tags)
for day in (8,25):
    sel=[r for r in cross if r['day']==day]
    report('day'+str(day),sel,['fixed_central','online_central','fixed_body','online_body','last_body','last_echo'])
save('scores99.csv',results)
