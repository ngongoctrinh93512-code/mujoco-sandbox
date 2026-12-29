import pandas as pd,json
from pathlib import Path
a=pd.read_csv('../E73/event_windows.csv')
f=pd.read_csv('../E73/flights.csv').query("arm=='rate'")
d=a[(a.when=='before_tick')&(a.region=='drop')&(a.seconds>=7)]
s=d[d.day=='2026-12-22']
test=d[d.day=='2026-12-25'].merge(f,on='rid',validate='1:1')
assert len(s)==6 and len(test)==4
print(test[['rid','order','over100','seconds_x']])
p=s[['seconds','dz','prior_gap']].median().values.tolist()
assert p==[11.,4.5,3.75]
jobs=json.loads(Path('jobs.json').read_text())
out={}
for n,r in zip('abc',test[~test.over100].itertuples()):
    x=jobs[n+'prior']
    assert x[:3]==[r.rid,r.orders,r.order]
    out[n+'median']=x[:4]+p
s.to_csv('median/source.csv',index=False)
Path('median/jobs.json').write_text(json.dumps(out,indent=1))
