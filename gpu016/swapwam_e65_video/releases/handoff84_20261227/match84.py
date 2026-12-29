import csv,json
from pathlib import Path
import numpy as np
truth={q['case']:q for q in csv.DictReader(open('truth81.csv'))}
old={};new={}
for stage in ('legacy','forward','guard84','repair84'):
    for host in ('14','16'):
        for row in json.load(open('base/gates'+host+'.json')):
            if row['version']!=stage:continue
            k=row['case'],row['arm']
            if stage in ('legacy','forward'):old[k]=row
            new[k]=row
rows=[]
for (i,k),x in old.items():
    y=new[i,k];g=truth[i]
    r=dict(case=i,arm=k,version=y['version'],before=x['detected'],after=y['detected'])
    for f in ('t60','t20','t5'):
        r[f]=float(g[f]);r[f+'_old']=x.get(f);r[f+'_new']=y.get(f)
    rows.append(r)
with open('gates.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(len(rows),sum(r['before']==1 for r in rows),sum(r['after']==1 for r in rows))
for arm in ('keep','fast','bend','back','all','edited'):
    sub=[r for r in rows if r['before']==r['after']==1 and (arm=='all' or r['arm']==arm or arm=='edited' and r['t20_old']!=r['t20_new'])]
    if not sub:continue
    print(arm,len(sub),[[round(np.mean([abs(r[f]-r[f+'_'+tag]) for r in sub]),3) for tag in ['old','new']] for f in ('t60','t20','t5')])
for r in rows:
    if r['case'].startswith('R575'):print(r)
