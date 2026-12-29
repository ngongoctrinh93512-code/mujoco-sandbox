"""Check that passively reading public instruments leaves the E71 rollout unchanged."""
from memory72 import RoutePanel
from shadow71 import ShadowProbe
from benchmark70 import trace
from fair71 import choose
from reserve72 import Library,Panel
from pathlib import Path
import json,sys
rule='faster';case='R7875193180'
panel=Panel(Library('short'))
e=ShadowProbe(case,orders=1,view='no_render')
rows=[];route=RoutePanel('short')
def act(o):
    route.observe(o)
    v=panel.observe(o)
    if v['tick']==len(rows):rows.append(v)
    return choose(o,rule)
try:
    r=trace(e,act,4298);r['arm']=rule
    u=e.shadow(r)
    ref=json.loads(Path('/data/swapwam_e65_video/releases/motion_20261227/shadow/faster.log').read_text().strip())
    for k in ref:
        if isinstance(ref[k],float):assert abs(u[k]-ref[k])<1.e-6
        else:assert u[k]==ref[k]
    assert len(rows)==109 and all(j['tick']==i and abs(i-j['at'])<=.26 for i,j in enumerate(rows))
    assert not any(j['stable'] for j in rows)
    assert 'heavy' in route.buf.bank
    print('PASS',len(rows),u['wh'],u['seconds'],u['signed'],u['shadow'])
finally:e.close()
