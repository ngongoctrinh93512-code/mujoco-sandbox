"""Solver support over rolling physical time. Positive vertical impulse only above static weight."""
from pathlib import Path
import json,csv,sys
import numpy as np
def inspect(p):
    r=json.loads(p.read_text());x=np.load(p.with_suffix('.npz'))['rows']
    s=x[(x[:,1]>=3)&(x[:,24]==1)]
    assert np.allclose(np.diff(s[:,0]),.002,atol=1.e-7,rtol=0)
    force=s[:,21]/9.81/r['spec']['kg'][0]
    v=force.argmax();i=np.where(s[:,20]>0)[0][0]
    res=dict(case=r['case'],arm=r['arm'],peak=force[v],time_from_touch=(v-i)*.002,phase=int(s[v,1]),contact_n=int(s[v,20]),impact_vz=s[i,13],peak_vz=s[v,13],ms_gt5=int((force>5).sum()*2),ms_gt10=int((force>10).sum()*2),tension=s[v,22]/9.81)
    for ms in (10,20,50,100,200,300):
        n=ms//2
        f=np.convolve(force,np.ones(n)/n,'valid')
        res['maxavg_'+str(ms)]=f.max()
    res['dv100']=np.convolve(np.maximum(force-1,0),np.ones(50)*.002*9.81,'valid').max()
    return res
if __name__=='__main__':
    rows=[]
    for folder in sys.argv[2:]:
        for p in sorted(Path(folder).glob('*.json')):
            if folder=='control' and not p.name.endswith('_keep.json'):continue
            rows.append(inspect(p))
    with open('impulse'+sys.argv[1]+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(max(rows,key=lambda a:a['peak']))
