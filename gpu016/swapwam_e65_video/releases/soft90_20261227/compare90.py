from pathlib import Path
import os,json,csv,hashlib
import numpy as np
def read(name):return list(csv.DictReader(open(name)))
rows=read('base/audit9014.csv')+read('base/audit9016.csv')
assert len(rows)==72
d={(a['case'],a['arm']):a for a in rows};assert len(d)==72
ids=sorted({r['case'] for r in rows});assert len(ids)==18
for q in rows:
    h={'keep':Path(os.getenv('E85','../E85'))/'base/control','basehi88':Path(os.getenv('E88','../E88'))/'base/stress88runs'}.get(q['arm'],Path('base/soft90runs'))
    p=h/(q['case']+'_'+q['arm']+'.json')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==q['sha']
    if q['finished']=='True':
        assert q['receipt']==q['valid']==q['landed']=='True' and float(q['last2s_max_kg'])<32 and int(q['contact_ticks'])==151 and float(q['dwell'])>=8.8
    else:assert q['receipt']=='False'
res=[]
for old,new in [('keep','soft90'),('basehi88','high90')]:
    for key in ['peak_support_ratio','mean100','mean20','ms_gt10','wh','seconds','impact','final_peak_kg','final_min_support','low_s','score']:
        group=[i for i in ids if all(d[i,arm][key]!='' and (key not in ('wh','seconds') or d[i,arm]['finished']=='True') for arm in [old,new])]
        v=lambda a:np.array([float(d[i,a][key]) for i in group])
        a,b=v(old),v(new);delta=b-a
        samples=np.random.default_rng(90).choice(delta,(20000,len(group))).mean(axis=1)
        r=dict(base=old,edit=new,key=key,n=len(group),old=a.mean(),new=b.mean(),maxold=max(a),maxnew=max(b),mean=delta.mean(),lower=np.quantile(samples,.025),upper=np.quantile(samples,.975),lower_count=sum(delta< -1e-6),higher_count=sum(delta>1e-6))
        print(old,key,len(group),*[round(float(r[k]),3)for k in ('old','new','maxold','maxnew','mean','lower','upper','lower_count','higher_count')]);res.append(r)
for f,z in [('all90.csv',rows),('summary90.csv',res)]:
    with open(f,'w') as h:
        w=csv.DictWriter(h,fieldnames=list(z[0]));w.writeheader();w.writerows(z)
print('failed',[(r['case'],r['arm'],r['error'])for r in rows if r['finished']!='True'])
