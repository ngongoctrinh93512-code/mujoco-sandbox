"""Paired fixed-trajectory sensitivity only. Read frozen E81 summaries without importing a live engine."""
from pathlib import Path
import sys,csv,json,statistics as st
d=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
r=[x for n in [14,16] for x in json.loads((d/f'base{n}.json').read_text())]
assert len(r)==len({x['case'] for x in r})==48
with (d/'truth81.csv').open() as f:t={x['case']:float(x['pp']) for x in csv.DictReader(f)}
rows=[]
for x in sorted(r,key=lambda x:x['case']):
    i=x['case'];m=x['metrics']
    assert m['finished']==(i in t)
    if not m['finished']:continue
    h=x['checks']['0.00_0'];a,b=h['start'],h['end']
    assert x['events'][0][0]<=a[0]<b[0]<x['unlink'][0]
    assert all(q[2:4]==[1,1] for q in x['events'] if q[0]<=b[0])
    q=m['kg'];k=.48*(max(q-80.,0.)/14.)**1.6
    pp=a[1]-b[1];wh=b[2]-a[2]
    assert abs(wh/20.4-pp)<1e-5 and pp>0
    assert x['events'][0][4]-(x['events'][0][4]-b[1])*(1+k)>55
    rows.append(dict(case=i,kg=q,real_pp=t[i],base_pp=pp,extra_fraction=k,extra_wh=wh*k,base_error=pp-t[i],sensitivity_error=pp*(1+k)-t[i]))
assert len(rows)==len(t)==46
with (out/'paired82.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader()
    w.writerows({k:round(v,6) if isinstance(v,float) else v for k,v in a.items()} for a in rows)
stats={}
for name,group in [('all',rows),('above80',[x for x in rows if x['kg']>80]),('other',[x for x in rows if x['kg']<=80])]:
    z=dict(n=len(group),extra_wh=round(st.mean(x['extra_wh'] for x in group),5))
    for col in ('base_error','sensitivity_error'):
        y=[x[col] for x in group];z[col]=dict(mean=round(st.mean(y),5),mae=round(st.mean(map(abs,y)),5),positive=sum(v>0 for v in y))
    z['worse']=sum(abs(x['sensitivity_error'])>abs(x['base_error']) for x in group)
    stats[name]=z
print(stats)
(out/'stats82.json').write_text(json.dumps(stats,indent=2)+'\n')
