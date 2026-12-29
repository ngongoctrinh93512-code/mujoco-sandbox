from fair71 import choose
from shift73 import Shift73
from benchmark70 import trace
from pathlib import Path
import sys,json,numpy as np
case,method,orders,seed,view=sys.argv[1:]
out=Path('runs')/('_'.join(sys.argv[1:])+'.json')
assert not out.exists()
env=Shift73(case,orders=int(orders),view=view)
i=0
def policy(o):
    global i
    i+=1
    if i%400==0:print('STEP',i,case,method,round(float(o['instruments'][6]),1),flush=True)
    return choose(o,method)
try:
    a=trace(env,policy,int(seed))
    a.update(arm=method,commands=env.requests,score73=env.report73(a))
    out.parent.mkdir(exist_ok=True)
    with out.open('x') as f:json.dump(a,f,allow_nan=False,default=lambda x:x.item())
    m=a['metrics']
    print('DONE',case,method,m['delivered'],m['failure'],m['low'],m['swaps'],m['interventions'],m['seconds'],m['wh'],flush=True)
finally:env.close()

