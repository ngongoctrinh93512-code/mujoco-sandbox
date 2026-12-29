from pathlib import Path
import csv,json,numpy as np,sys,hashlib
from joint91 import roster
host=sys.argv[1];rows=[]
for i,_ in roster(int(host)):
    if i not in ('R2196200444','R2736796899','R2685526252'):continue
    for n,a in [(110,'pace'),(111,'wait')]:
        p=Path('runs'+str(n))/(i+'_'+a+'.npz');x=np.load(p)['rows'];q=json.load(open(p.with_suffix('.json')))
        y=x[(x[:,1]>=3)&(x[:,24]==1)]
        first=np.flatnonzero(y[:,20]>0)[0];w=np.flatnonzero(y[:,1]==4)[0]
        assert 0<first<len(y)-3 and y[0,1]==3
        for j in sorted(set(range(0,min(2001,len(y)),10))|{first,w}):
            r=y[j]
            rows.append(dict(case=i,arm=a,sec=r[0]-y[0,0],stage=int(r[1]),contact=int(r[20]>0),onset=int(j==first),descend=int(j==w),center_ground=r[14],center_pad=r[15],speed_z=r[13],body_vz=r[7],swing=r[23],radius=np.linalg.norm(r[8:10]-np.array(q['world']['A'][:2])),support_kg=r[21]/9.81))
with open('examples111_'+host+'.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(host,len(rows))
