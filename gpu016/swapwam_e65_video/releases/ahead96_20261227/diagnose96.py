"""Post-hoc saturation diagnostic on 10 Hz command log, within one saved step of reference state."""
from pathlib import Path
import csv,json,sys,hashlib
import numpy as np
host=sys.argv[1]
rows=[]
for f in sorted(Path('runs96').glob('*_lead00.json')):
    q=json.loads(f.read_bytes());t=np.array(q['trace96'])
    if not len(t):continue
    x=np.load(f.with_suffix('.npz'))['rows']
    i=np.searchsorted(x[:,0],t[:,0]+1.e-7,side='right')-1
    assert np.min(i)>=0 and np.max(t[:,0]-x[i,0])<.02001
    old=t[:,3];new=t[:,4];s=x[i,16];vz=x[i,17]
    meta=json.loads(Path('joint91/scenario',q['case']+'.json').read_bytes())
    dn=meta['params']['loaded']['down']
    def desired(z):
        dz=z-s
        return np.clip(np.where(np.abs(dz)<.25,2.2*dz,np.sign(dz)*np.sqrt(1.3*np.abs(dz))),-dn,meta['params']['loaded']['up'])
    a=desired(old);b=desired(new)
    cap=.65*.002
    ctrl=np.abs(np.clip(a-vz,-cap,cap)-np.clip(b-vz,-cap,cap))>1.e-8
    base=Path('combined91runs')/(q['case']+'_joint.npz')
    y=np.load(base)['rows']
    rows.append(dict(case=q['case'],n=len(i),unchanged=int(np.array_equal(x,y)),at_limit=sum(np.abs(vz+dn)<.01),desired_limit=sum(a<=-dn+1.e-7),changed_step=sum(ctrl),old_to_new=np.mean(old-new),down=dn,phys=hashlib.sha256(x.tobytes()).hexdigest()))
with open('saturation96'+host+'.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(len(rows),'identical',sum(r['unchanged'] for r in rows))
