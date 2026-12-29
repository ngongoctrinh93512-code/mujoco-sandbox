"""Recompute both terrain-corridor diagnostics and historical lookup metrics without pandas."""
import csv,os,numpy as np
from pathlib import Path
from collections import defaultdict
def read(p):return list(csv.DictReader(open(p)))
def save(p,rows):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def group(rows,*keys):
    d=defaultdict(list)
    for r in rows:d[tuple(r[k] for k in keys)].append(r)
    return d
def avg(rows,key):
    v=[float(r[key]) for r in rows if r.get(key,'')!='']
    return np.mean(v) if v else None
def paired(z):
    n=len(z)
    if not n:return {}
    j=(np.random.default_rng(102).integers(n,size=(10000,(n+2)//3,1))+np.arange(3)).reshape(10000,-1)[:,:n]%n
    return dict(n=n,delta=z.mean(),lo=np.quantile(z[j].mean(1),.025),hi=np.quantile(z[j].mean(1),.975),better=int(sum(z< -1.e-6)),worse=int(sum(z>1.e-6)))
E101=Path(os.environ.get('E101','../E101'))
E99=Path(os.environ.get('E99','../E99'))
events={r['case']:r for r in read(E99/'events99.csv')}
chron=read('chronology102.csv');assert len(chron)==len(set(r['case'] for r in chron))==96
for r in chron:
    i=r['case'];d=int(r['day']);k=7 if d==8 else 22
    t=float(events[i]['begin'])
    earlier=[u for u,e in events.items() if int(e['day']) in (k,d) and float(e['finished'])<t]
    earlier.sort(key=lambda u:-float(events[u]['finished']))
    assert earlier[:5]==r['past5'].split() and earlier[0]==r['last'] and abs(t-float(events[earlier[0]]['finished'])-float(r['lead']))<1.e-5
    assert int(r['fixed'])==sum(int(events[u]['day'])==k for u in earlier)
    assert i not in earlier
print('chronological checks',len(chron))
raw=read(E101/'sections101.csv')
assert len(raw)==48*2*7*2
res=[]
for label in ['all','early','late']:
    bins=group([r for r in raw if label=='all' or r['group']==label],'cut','phase','left')
    for (cut,phase,left),frames in bins.items():
        g=[r for r in frames if int(r['n'])>=3]
        v=np.array([float(r['new_abs'])-float(r['old_abs']) for r in g])
        row=dict(group=label,cut=cut,phase=phase,left=left,raw=sum(int(r['total']) for r in frames),observed=sum(int(r['n']) for r in frames),old=avg(g,'old_abs'),new=avg(g,'new_abs'),**paired(v))
        res.append(row)
save('corridor_summary101.csv',res)
table=read('legs102.csv');assert len(set(r['key'] for r in table))==339
assert len(set((r['key'],r['phase'],r['region'],r['limit']) for r in table))==len(table)
keys='map fixed fixed5 last five opposite east30'.split()
rows=[];tests=[];flights=[]
for (day,lim,phase,region),cases in group(table,'day','limit','phase','region').items():
    g=[r for r in cases if int(r['n'])>=3]
    valid=sum(int(r['n']) for r in g)
    total=sum(int(r['total']) for r in cases)
    for r in g:
        assert all(0<=float(r[k+'_hit'])<=int(r['n']) for k in keys)
    groups=group(g,'case')
    by=[]
    for (i,),flight in groups.items():
        row=dict(case=i,day=day,limit=lim,phase=phase,region=region,legs=len(flight))
        for k in keys:
            for measure in ('abs','mean','p90','shared'):
                name=k+'_'+measure
                row[name]=avg(flight,name)
        by.append(row);flights.append(row)
    tag=dict(day=day,limit=lim,phase=phase,region=region)
    for k in keys:
        row=dict(**tag,method=k,flights=len(by),legs=len(g),possible_legs=len(cases),observed=valid,total=total,hit=int(sum(float(r[k+'_hit']) for r in g)),over5=int(sum(float(r[k+'_over5']) for r in g)))
        for measure in ('abs','mean','p90','shared'):
            row[measure]=avg([r for r in by if r[k+'_'+measure]!=None],k+'_'+measure)
        rows.append(row)
    for base in ['map','fixed','fixed5','last','opposite','east30']:
        for measure in (['abs','mean','shared'] if base in ['map','last','opposite'] else ['abs','mean']):
            v=np.array([r['five_'+measure]-r[base+'_'+measure] for r in by if r[base+'_'+measure]!=None and r['five_'+measure]!=None])
            tests.append(dict(**tag,reference=base,measure=measure,**paired(v)))
save('memory_summary102.csv',rows);save('gains102.csv',tests);save('flights102.csv',flights)
print('summary',len(rows),'contrasts',len(tests),'flights x groups',len(flights))
