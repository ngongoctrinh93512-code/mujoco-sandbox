"""Run a short, deterministic episode twice (single decision policy) through the full-step logger."""
from pathlib import Path
from benchmark70 import trace,evaluate
from shift69 import Shift69
from rules import act
def one(method):
    env=Shift69('R7875193180',orders=1,known=False,view='no_render')
    try:return trace(env,lambda observation:act(observation,method),42)
    finally:env.close()
a,b=one('adaptive'),one('fixed')
res=evaluate({'a':a['spec']},{'a':a},{'a':b})
print(len(a['log']),res,flush=True)
assert res['status']=={'tie':1} and res['paired']==1
b['log'][1][1]='0'*64
try:evaluate({'a':a['spec']},{'a':a},{'a':b})
except ValueError:print('full step audit passed')
else:raise AssertionError('prefix')

