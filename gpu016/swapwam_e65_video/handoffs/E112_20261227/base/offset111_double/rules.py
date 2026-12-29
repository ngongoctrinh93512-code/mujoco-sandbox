"""Simple baselines. No access to the simulator object."""
import numpy as np,json
from pathlib import Path
rules=json.loads(Path(__file__).with_name('rules.json').read_text())
def risk(o,method):
    assert method in ('fixed','adaptive')
    d=rules['short' if o['home'][0] else 'long']
    h=o['history'];w=h[(h[:,0]>0)&(h[:,5]==o['clocks'][2])]
    assert len(w)>0
    last=d['ref'] if len(w)==1 else w[-1,3]
    recent=d['ref'] if len(w)==1 else np.median(w[1:,3])
    loss=d['fixed'] if method=='fixed' else d['w']*last+(1.-d['w'])*recent+d['shift']
    err=np.asarray(d['errors'])[:,int(method=='adaptive')]
    return float((err+loss>float(o['instruments'][6])-20.+1.e-9).mean())
def act(o,method):
    assert method in ('keep','fixed','adaptive','save')
    mask=o['mask']
    if mask[12]:return 12
    if mask[0]:return 0
    assert mask[8]
    if method=='keep':return 8
    a=10 if risk(o,'adaptive' if method=='save' else method)>=1/6 else 8
    return a+int(method=='save' and mask[a+1])

