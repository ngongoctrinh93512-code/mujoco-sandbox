from pathlib import Path
import json,hashlib,sys,numpy as np
from timegate87 import Detector
host=sys.argv[1];out=[]
for p in sorted(Path('runs109').glob('*.json')):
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
    record=dict(start_z=float(z[0,2]),case=a['case'],arm=a['arm'],phys=hashlib.sha256(x.tobytes()).hexdigest())
    for key,h,g in [('initial',None,260),('middle',260,140),('final',140,20),('close',60,20)]:
        l=0 if h is None else np.flatnonzero(z[:,1]<=h)[0]
        m=np.flatnonzero(z[:,1]<=g)[0];assert 0<=l<m<len(z)
        record[key+'_s']=float(z[m,0]-z[l,0])
        record[key+'_v']=float(z[l:m,3].mean())
        record[key+'_vz']=float((z[m,2]-z[l,2])/(z[m,0]-z[l,0]))
        record[key+'_z']=float(z[m,2])
    out.append(record)
if len(sys.argv)==2:
    records=json.load(open('audit109'+host+'.json'))
    assert len(records)==len(list(Path("runs109").glob("*.json"))) and len(out)==sum(r['success'] for r in records)
Path('kin109'+host+('_test' if len(sys.argv)>2 else '')+'.json').write_text(json.dumps(out,allow_nan=False))
print(host,len(out))
