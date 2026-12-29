"""Descriptive retrospective strata. Rebound observations never supplied to controller."""
import csv,os
from pathlib import Path
import numpy as np
def read(p):return list(csv.DictReader(open(p)))
e89=Path(os.getenv('E89','../E89'))
ref={r['case']:r for r in read(e89/'events89.csv') if r['leg']=='1'}
rows=read('all91.csv')
result=[]
for phase in ['all','early','late']:
 for label in ['True','False']:
    g=[r for r in rows if r['finished']=='True' and ref[r['case']]['rebound']==label and (phase=='all' or (phase=='late')==(r['late']=='True'))]
    pairs={r['case'] for r in g if r['arm']=='keep'} & {r['case'] for r in g if r['arm']=='joint'}
    if not pairs:continue
    for arm in ['keep','joint']:
        u=[r for r in g if r['arm']==arm and r['case'] in pairs]
        v=dict(phase=phase,rebound=label,arm=arm,n=len(pairs))
        for k in ['z_mae','kg_mae','v_mae','vz_mae','mean100','wh']:
            v[k]=np.mean([float(r[k]) for r in u])
        result.append(v)
        print(phase,label,arm,v['n'],round(v['z_mae'],3),round(v['kg_mae'],3))
with open('strata91.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
for a in rows:
    if a['finished']!='True':continue
    assert int(a['ticks'])>=75
q=[]
for end in ('full','short'):
    p={r['case'] for r in rows if r['arm']=='joint' and r['finished']=='True' and (int(r['ticks'])==80)==(end=='full')}
    for arm in ['keep','joint']:
        u=[r for r in rows if r['arm']==arm and r['case'] in p]
        q.append(dict(end=end,arm=arm,n=len(u),**{k:np.mean([float(r[k]) for r in u]) for k in ('z_mae','kg_mae','mean100','wh')}))
with open('cutoff91.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(q[0]));w.writeheader();w.writerows(q)
