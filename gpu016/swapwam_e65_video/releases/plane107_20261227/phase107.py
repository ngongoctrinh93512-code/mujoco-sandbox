"""Load aligned on the audited event. Never used as observation."""
from pathlib import Path
import numpy as np,json,sys,hashlib,csv
from timegate87 import Detector
host=sys.argv[1]
for num in sys.argv[2:]:
    path=Path('runs'+num)
    rows=[]
    for a in json.load(open('audit'+num+host+'.json')):
        if not a['success']:continue
        p=path/a['path'];assert a['sha']==hashlib.sha256(p.read_bytes()).hexdigest()
        x=np.load(p.with_suffix('.npz'))['rows']
        assert a['phys']==hashlib.sha256(x.tobytes()).hexdigest()
        q=json.load(open(p));i=a['case']
        t=np.arange(int(np.ceil((x[0,0]-1e-7)*10)),int(np.floor((x[-1,0]+1e-7)*10))+1)/10
        idx=np.searchsorted(x[:,0],t+1e-7,'right')-1
        assert min(idx)>=0 and (t-x[idx,0]).max()<.0201
        st=x[idx];det=Detector();ev=[]
        for stamp,row in zip(t,st):ev.extend(det.step(round(stamp,4),*row[[2,3,4,7]],max(0.,row[22]/9.81)))
        event,=[r for r in ev if r['kind']=='transport']
        b=np.where(t==event['start'])[0][0]
        axis=np.array(q['world']['A'])[:2]-q['world']['B'][:2];axis/=np.linalg.norm(axis)
        s=(st[:,2:4]-st[b,2:4])@axis
        for j in range(b,b+121):
            k=int(round(t[j]*10))//2
            val=None;phase=None
            if 'pings105' in q:
                z=q['pings105'][k];assert z[0]==k
                val=z[6] if z[4] else None
                phase=z[1]
            rows.append(dict(case=i,arm=a['arm'],tick=j-b,slot=k,hook_delay=t[b]-q['records'][1][0],s=s[j],z=st[j,4]-st[b,4],v=np.linalg.norm(st[j,5:7]),vz=st[j,7],kg=max(0.,st[j,22]/9.81),stage=int(st[j,1]),range_m=val,loaded=phase,clear=st[j,14],wh=st[j,19]-st[b,19],swing=st[j,23]))
    with open('trace'+num+'_'+host+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(host,num,len(rows)//121,flush=True)
