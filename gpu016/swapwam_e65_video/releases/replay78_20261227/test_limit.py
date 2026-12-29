from limited_choice import LimitedChoice
from pathlib import Path
import sys,json,os
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
k=sys.argv[1];kg=float(sys.argv[2])
prior=json.loads(Path('history',k+'.json').read_text())
e=LimitedChoice(k,history=prior,completed=True,kg=kg)
try:
    o,i=e.reset(seed=42);total=0.
    for j in range(1400):
        assert not i and e.observation_space.contains(o)
        if o['mask'][5]:
            assert not o['mask'][0]
            act=5
        else:act=0
        o,r,d,tr,i=e.step(act)
        total+=r
        if d:break
    result=e.audit();assert not o['mask'].any() and d and result['chosen']==5
    assert abs(total-result['score']['undiscounted_return'])<1.e-8
    with open(k+'_limited.json','x') as f:json.dump(result,f,default=lambda v:v.item(),allow_nan=False)
    print('checked',k,total,result['task']['metrics'],flush=True)
finally:e.close()
