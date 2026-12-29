"""Read-only forensic reconstruction from 500 Hz samples, never imported in control."""
import sys,hashlib,csv,json
from pathlib import Path
import numpy as np
from bias87 import Bias
from seat87 import Settle
def audit(p):
    r=json.loads(p.read_text());x=np.load(p.with_suffix('.npz'))['rows']
    d=x[x[:,1]==4]
    if not len(d):return
    b=d[-151:]
    kg=r['spec']['kg'][0]
    q=d[d[:,20]>0]
    last=(d[-1,0]-q[0,0]) if len(q) else None
    result=dict(case=r['case'],arm=r['arm'],sha=hashlib.sha256(p.read_bytes()).hexdigest(),success=r['metrics']['finished'],desc=len(d)*.002,
       first_touch_s=float(q[0,0]) if len(q) else None,contact_to_transition=last,
       end_pad_m=b[:,15].mean(),end_terrain_m=b[:,14].mean(),end_tension_kg=b[:,22].mean()/9.81,
       end_support_ratio=b[:,21].mean()/kg/9.81,contact_ticks=int((b[:,20]>0).sum()),last_vz=b[:,7].mean(),forward_mass=b[:,29].mean())
    for kind,ctrl in [('lower',Settle()),('bias',Bias())]:
        for row in d:
            ctrl.step(row[0],row[26],row[7],row[22]/9.81,kg)
        result[kind+'_trigger']=int(ctrl.trim>0)
        result[kind+'_would_confirm']=int(any(v[6] for v in ctrl.log))
    return result
if __name__=='__main__':
    ls=[]
    for folder in sys.argv[2:]:
        for p in sorted(Path(folder).glob('*.json')):
            if folder=='control' and not p.name.endswith('_keep.json'):continue
            a=audit(p)
            if a is not None:ls.append(a)
    with open('contact87'+sys.argv[1]+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(ls[0]));w.writeheader();w.writerows(ls)
    print(len(ls),sum(r['bias_trigger'] for r in ls),[r['case'] for r in ls if not r['success']],flush=True)

