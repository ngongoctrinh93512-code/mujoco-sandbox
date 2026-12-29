"""Single fixed exogenous manifest, controls independent of hidden disturbance."""
from shift74 import Shift74,inject
from benchmark70 import trace
from fair71 import choose
from pathlib import Path
import json,sys
kind=sys.argv[1]
assert __debug__
for n in range(1,9):
    for k in range(1,n+1):
        for d in range(n):
            z=inject(n,k,'lift',d)
            assert (z.kind=='none')==(d>=k)
            if d<k:assert z.lap==k-d
e=Shift74('R0692838020',orders=1,ordinal=1,kind=kind)
try:
    a=trace(e,lambda o:choose(o,'follow'),4298)
    a['score74']=e.report74(a)
    with Path(kind+'.json').open('x') as f:json.dump(a,f,default=lambda x:x.item(),allow_nan=False)
    print('DONE',kind,a['metrics'],flush=True)
finally:e.close()
