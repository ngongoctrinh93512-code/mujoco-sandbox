def intervals(x,hi,lo):
    # Same hysteresis and short-run handling as E65, with multiple trips.
    q=x[:,9]/9.81
    z=np.where(q>=hi,1,np.where(q<=lo,-1,0))
    def spans(b):
        edges=np.flatnonzero(np.diff(np.r_[0,b,0]))
        return zip(edges[::2],edges[1::2])
    for i,j in spans(z==0):z[i:j]=z[i-1] if i else -1
    for k in (-1,1):
        for i,j in spans(z==k):
            if j-i<20 and i and j<len(z):z[i:j]=-k
    return [(i,j) for i,j in spans(z==1) if j<len(x)]
import numpy as np,csv,json
from pathlib import Path
from audit75 import table
def interval_stats(x,i,j):
    return np.sum(np.linalg.norm(np.diff(x[i:j+1,1:3],axis=0),axis=1))
rows=[]
for r in csv.DictReader(open('search.csv')):
 if r['status']!='ok':continue
 p=Path(r['batch'])/'out'/r['name']
 x=np.load(str(p)+'.npz')['flight']
 iv=intervals(x,42.,32.)
 assert len(iv) in (3,4)
 a=iv[1][1];b,c=iv[2]
 z=x[[0,a,b,c,-1],:]; t=z[:,0]; pp=z[:,7]
 rows.append(dict(batch=r['batch'],name=r['name'],pass_screen=int(r['eligible']),segments=len(iv),second_drop=t[1],second_soc=pp[1],third_pick=t[2],third_soc=pp[2],empty=t[2]-t[1],empty_pp=pp[1]-pp[2],empty_xy=interval_stats(x,a,b),loaded=t[3]-t[2],loaded_pp=pp[2]-pp[3],tail=t[-1]-t[3],tail_pp=pp[3]-pp[-1],end=t[-1],soc=pp[-1]))
table('segments.csv',rows)
