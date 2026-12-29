from pathlib import Path
import json,hashlib,sys,numpy as np
from timegate87 import Detector
host=sys.argv[1];out=[]
for p in sorted(Path('combined91runs').glob('*_joint.json')):
    a=json.loads(p.read_bytes())
    if not a['metrics']['finished']:continue
    x=np.load(p.with_suffix('.npz'))['rows']
    t=np.arange(int(np.ceil((x[0,0]-1e-7)*10)),int(np.floor((x[-1,0]+1e-7)*10))+1)/10
    st=x[np.searchsorted(x[:,0],t+1e-7,'right')-1];det=Detector();ev=[]
    for stamp,row in zip(t,st):ev.extend(det.step(round(stamp,4),*row[[2,3,4,7]],max(0.,row[22]/9.81)))
    q,=[r for r in ev if r['kind']=='transport']
    v=np.array(a['world']['B'])[:2]-a['world']['A'][:2];D=np.linalg.norm(v);ax=v/D
    progress=(a['records'][1][5:7]-st[:,2:4])@ax
    i=np.where(t==q['start'])[0][0];j=np.where(t==q['end'])[0][0]
    z=np.c_[t-t[i],D-progress,st[:,4]-st[j,4],np.linalg.norm(st[:,5:7],axis=1),st[:,7]]
    out.append(dict(case=a['case'],phys=hashlib.sha256(x.tobytes()).hexdigest(),traj=z[i:j+1].round(6).tolist()))
Path('trace97'+host+'.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False))
print(host,len(out))
