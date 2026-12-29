import csv,numpy as np
from pathlib import Path
import os
def table(p):return list(csv.DictReader(open(p)))
root=Path('base/handoff')
points={(r['flight'],int(r['lap'])):r for r in table(root/'points.csv') if r['geometry']=='axis' and r['gate']=='20' and r['route']=='long'}
data=[];cols='vpre vlate height v seconds pp seconds55 pp55'.split()
def add(k,i,x,y):
    data.append(dict(group=k,flight=i,**{key:float(x[key])-float(y[key]) for key in cols}))
for r in table(root/'pairs.csv'):
    if r['route']!='long' or r['exposure']!='vlate':continue
    i=r['flight'];j=int(r['lap'])
    x=points[i,j];y=points[i,j-1]
    if float(x['vlate'])<float(y['vlate']):x,y=y,x
    assert float(x['vlate'])>float(y['vlate']) and abs(float(x['height']))<200
    assert abs(float(x['seconds'])-float(y['seconds'])-float(r['seconds']))<1e-5
    add('real'+r['day'],i,x,y)
    if x['mode55']==y['mode55']=='4.0000000':add('mode4_'+r['day'],i,x,y)
d={(r['case'],r['arm']):r for r in table('cases95.csv') if r['group']=='late'}
p={(r['case'],r['arm']):r for h in ['14','16'] for r in table('base/probe95'+h+'.csv')}
assert len(d)==len(p)==72 and set(p)==set(d)
for k,r in p.items():assert d[k]['phys']==r['phys']
for i in sorted(set(k[0] for k in p)):
    add('E91',i,p[i,'p11'],p[i,'joint'])
    add('E95',i,p[i,'pace11'],p[i,'pace00'])
result=[]
for k in sorted(set(z['group'] for z in data)):
    group=[z for z in data if z['group']==k]
    unit=sorted(set(r['flight'] for r in group))
    for col in cols:
        vals=np.array([[v[col] for v in group if v['flight']==i] for i in unit],dtype=object)
        a=np.array([[sum(v),len(v)] for v in vals],float)
        g=np.random.default_rng(950).integers(len(a),size=(20000,len(a)))
        numer,denom=a[g].sum(1).T;b=numer/denom
        result.append(dict(group=k,n=len(group),flights=len(unit),key=col,mean=a[:,0].sum()/len(group),lo=np.quantile(b,.025),hi=np.quantile(b,.975),positive=sum(z[col]>1e-6 for z in group),negative=sum(z[col]<-1e-6 for z in group)))
    print(k,len(group),len(unit),[(r['key'],round(r['mean'],3),r['positive']) for r in result if r['group']==k])
with open('speed95.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
