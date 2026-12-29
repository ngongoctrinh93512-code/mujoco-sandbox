from threshold92 import *
from copy import deepcopy
assert len(predictions)==339 and len(flags)==1695
for r in data:
    test=deepcopy(r)
    stamp=round(10*r['delay'])+50
    for t in range(stamp+1,131):
        test['trace'][t][1:]=[1.e4,-500.,999.,80.]
    a0,z0=extract(r);a1,z1=extract(test)
    assert z0==z1 and a0['flag']==a1['flag'] and a1['target']==1
print('666 future perturbations verified')
for day in ('08','25'):
    for method in ('motion','both'):
        group=[r for r in flags if r['day']==day and r['method']==method]
        print(day,method)
        for first in (True,False):
            g=[r for r in group if (r['leg']==1)==first]
            print('first' if first else 'later',len(g),sum(r['target'] for r in g),sum(r['flag']*r['target'] for r in g),sum(r['flag']*(1-r['target']) for r in g))
