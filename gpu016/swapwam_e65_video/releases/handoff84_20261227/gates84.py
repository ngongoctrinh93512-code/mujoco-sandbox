from pathlib import Path
import numpy as np,json,sys
sys.path.insert(0,'run')
from detector import Detector
out=[]
for kind in ('legacy','forward','guard84','repair84'):
    for p in sorted(Path(kind).glob('*.json')):
        a=json.load(p.open())
        if a['metrics']['failure']:continue
        x=np.load(p.with_suffix('.npz'))['rows']
        t=np.arange(int(np.ceil((x[0,0]-1e-7)*10)),int(np.floor((x[-1,0]+1e-7)*10))+1)/10
        idx=np.searchsorted(x[:,0],t+1e-7,'right')-1
        assert min(idx)>=0 and (t-x[idx,0]).max()<.0201
        st=x[idx];det=Detector();ev=[]
        for stamp,row in zip(t,st):
            ev.extend(det.step(round(stamp,4),*row[[2,3,4,7]],max(0.,row[22]/9.81)))
        events=[e for e in ev if e['kind']=='transport']
        item=dict(case=a['case'],arm=a['arm'],version=kind,detected=len(events))
        if len(events)==1:
            q=events[0];v=np.array(a['world']['B'])[:2]-a['world']['A'][:2];D=np.linalg.norm(v)
            rem=D-(a['records'][1][5:7]-st[:,2:4])@(v/D)
            for length in (60,20,5):
                k=np.flatnonzero((t>q['start'])&(rem<=length))[0]
                item['t'+str(length)]=round(q['end']-t[k],4)
            item['low']=q['end']
        out.append(item)
Path('gates'+sys.argv[1]+'.json').write_text(json.dumps(out))
print('evaluated',len(out),sum(v['detected']==1 for v in out))
