from shift75 import Shift75
from benchmark70 import trace
from fair71 import choose
from pathlib import Path
import sys,json
assert __debug__
where,controller,pace=sys.argv[1:]
e=Shift75(where=where,controller=controller,pace=float(pace))
try:
    a=trace(e,lambda o:choose(o,'keep'),4298)
    a['score75']=e.report75(a)
    with Path('_'.join(sys.argv[1:])+'.json').open('x') as f:json.dump(a,f,default=lambda x:x.item(),allow_nan=False)
    print('DONE',where,controller,pace,a['metrics'],flush=True)
finally:e.close()
