"""Read the measured contact signal across all stored loaded phases, even before settle."""
import sys,json,csv,numpy as np,hashlib
from pathlib import Path
host=sys.argv[1];rows=[]
for n in (103,105,106,107,108,109,110):
    for a in json.load(open('audit%d%s.json'%(n,host))):
        if not a['success']:continue
        p=Path('runs'+str(n))/a['path'];x=np.load(p.with_suffix('.npz'))['rows']
        assert hashlib.sha256(x.tobytes()).hexdigest()==a['phys']
        t=x[(x[:,24]==1)&(x[:,20]>0)]
        u=t[t[:,1]>=3];r=u[0]
        assert abs(abs(r[13])-a['impact'])<1e-7
        h=x[x[:,1]>=3][0,0];w=x[x[:,1]==4][0,0]
        rows.append(dict(case=a['case'],n=n,stage=int(r[1]),vz=r[13],body_vz=r[7],delay=r[0]-h,before_descent=w-r[0],cruise_touch=int(sum(t[:,1]==2)),peak=a['peak'],first_kg=r[22]/9.81,impact=a['impact'],during_wait=int(sum(t[:,1]==3))))
with open('touch111_'+host+'.csv','w',newline='') as f:
    out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
print(host,len(rows))
