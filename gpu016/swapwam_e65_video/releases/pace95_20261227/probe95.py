"""Use the same along-route 55-80% speed definition on each simulated flight."""
from pathlib import Path
import hashlib,json,sys,csv,numpy as np
from joint91 import roster
from timegate87 import Detector
host=sys.argv[1]
rows=[]
for i,late in roster(int(host)):
    if not late:continue
    for arm,folder in [('joint','combined91runs'),('p11','frozen93runs'),('pace00','runs95'),('pace11','runs95')]:
        p=Path(folder)/(i+'_'+arm+'.json')
        a=json.loads(p.read_bytes());x=np.load(p.with_suffix('.npz'))['rows']
        t=np.arange(int(np.ceil((x[0,0]-1e-7)*10)),int(np.floor((x[-1,0]+1e-7)*10))+1)/10
        st=x[np.searchsorted(x[:,0],t+1e-7,'right')-1];det=Detector();ev=[]
        for stamp,row in zip(t,st):ev.extend(det.step(round(stamp,4),*row[[2,3,4,7]],max(0.,row[22]/9.81)))
        q,=[r for r in ev if r['kind']=='transport']
        v=np.array(a['world']['B'])[:2]-a['world']['A'][:2];D=np.linalg.norm(v);ax=v/D
        prog=(a['records'][1][5:7]-st[:,2:4])@ax
        l,m,n,b=[int(np.flatnonzero((t>q['start'])&(prog>=threshold))[0]) for threshold in [.1*D,.55*D,.8*D,D-20]]
        j=np.where(t==q['end'])[0][0];assert l<m<n<b<j
        rows.append(dict(case=i,arm=arm,phys=hashlib.sha256(x.tobytes()).hexdigest(),vpre=.45*D*10/(m-l),vlate=.25*D*10/(n-m),height=st[b,4]-st[j,4],v=np.linalg.norm(st[b,5:7]),seconds=(j-b)/10,pp=st[b,18]-st[j,18],seconds55=(j-m)/10,pp55=st[m,18]-st[j,18]))
assert len(rows)==36
with open('probe95'+host+'.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(len(rows))
