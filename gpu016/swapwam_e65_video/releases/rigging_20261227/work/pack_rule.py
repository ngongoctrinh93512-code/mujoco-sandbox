"""Frozen empirical rule; receives historical drops since latest pack only, no ground truth."""
import json,math,statistics
from pathlib import Path
PARAMS=json.loads(Path(__file__).with_name('pack_fit.json').read_text())
def reserve(route,soc,cycles):
    if not 0<=soc<=100 or any(not math.isfinite(z) for z in cycles):raise ValueError('inputs')
    m=PARAMS[route]
    a=cycles[-1] if cycles else m['ref']
    b=statistics.median(cycles[-4:]) if cycles else m['ref']
    loss=max(0.,m['w']*a+(1.-m['w'])*b+m['shift'])
    p=sum(loss+r>soc-20.+1e-9 for r in m['residual'])/len(m['residual'])
    return float(loss),float(p)
def action(o):
    m=o['mask']
    if m[12]:return 12
    if m[0]:return 0
    if not m[8]:raise ValueError('mask')
    rows=[row for row in o['history'] if row[0] and row[5]==o['clocks'][2]]
    if not rows:raise ValueError('missing history')
    _,p=reserve('short' if o['home'][0] else 'long',float(o['instruments'][6]),[float(r[3]) for r in rows[1:]])
    z=10 if p>=1/6 else 8
    if not m[z]:raise ValueError('blocked')
    return z

