"""Secondary comparison declared while independent trajectories are running, prior to reading their results.
Estimate charge from the common sensor-only dynamics fit, while keeping each route/visual hazard plan unchanged.
"""
import numpy as np,json,hashlib
from pathlib import Path
from power_rule import revision
def separated(rows):
    cols=[0,1,2,3,4,5,6,7,9,8,12,19,20,21,22]
    d=np.load('transfer/physical.npz')['sensors']
    plan=[]
    for j,r in enumerate(rows):
        pp=[]
        for p in r['proposals']:
            pol=dict(p,base_drop=float(d[j,cols.index(p['initial']),0]),next_drop=float(d[j,13,0]))
            if pol['mode']=='sensors':assert pol==p
            pp.append(pol)
        plan.append(dict(site=r['site'],b=r['b'],proposals=pp))
    return dict(secondary='split/5B_full',source='transfer/physical.npz',design='same charge regression from sensors for every variant, route and hazard model unchanged',rows=plan,
        hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ('code/power.json','code/separate.py','transfer/physical.npz')})
if __name__=='__main__':
    f=Path('code/split.json')
    a=separated(json.load(open('code/power.json'))['rows'])
    if f.exists():assert json.load(open(f))==a
    else:f.write_text(json.dumps(a,allow_nan=False))

