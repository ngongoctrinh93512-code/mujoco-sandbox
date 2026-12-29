"""Small software-rendered smoke test, no training. Run with generated plant.py."""
import numpy as np
from target import Task,digest
from rules import act
from faircheck import pair,verify
from copy import deepcopy
from objective import Account
def bad(fn,*args):
    try:fn(*args)
    except (ValueError,RuntimeError):return
    raise AssertionError('accepted invalid input')
def run(mode):
    t=Task('R7875193180',view=mode,known=False,limit=5.,event_order=1)
    history=[];rgb=[];masks=[]
    try:
        o,info=t.reset(seed=42)
        bad(t.audit)
        bad(t.step,12)
        for i in range(40):
            assert t.observation_space.contains(o)
            history.append(digest({k:v for k,v in o.items() if k not in ('rgb','frame_mask')}))
            if i==16:
                m=o['frame_mask'].astype(bool)
                if mode=='sequence':assert m.all() and np.any(o['rgb'][0]!=o['rgb'][-1])
                if mode=='latest':assert m.all() and np.all(o['rgb']==o['rgb'][-1])
                if mode in ('off','no_render'):assert not m.any() and not o['rgb'].any()
                rgb=o['rgb'][-1].copy()
            o,r,done,tr,info=t.step(act(o,'fixed'))
            assert not tr
            if done:break
        a=t.audit()
        assert i>=16 and info['failure']=='timeout' and not o['mask'].any()
        assert pair(a,a)==dict(status='both_failed')
        bad(t.step,0)
        for k,v in [('kg',1.),('wh',np.nan),('finished',True),('delivered',1)]:
            b=deepcopy(a);b['metrics'][k]=v;bad(verify,b)
        return history,rgb,a
    finally:t.close()
if __name__=='__main__':
    assert __debug__
    for n in range(1,9):
        s=Account(n,seconds=1.e8,wh=1.e8,low=n)
        assert s.cost()<(n+1)**2
        assert Account(n,delivered=n,seconds=1.e8,wh=1.e8,low=n).cost()<Account(n,delivered=n-1).cost()
        assert Account(n,delivered=n,seconds=1.e8,wh=1.e8).cost()<Account(n,delivered=n,low=1).cost()
    a,x,q=run('sequence')
    for mode in ['latest','off','no_render']:
        b,y,p=run(mode)
        assert a==b and p['metrics']==q['metrics']
        if mode=='latest':assert np.array_equal(x,y)
        bad(pair,p,q)
    print('PASS chronology, video ablation, goal priority, timeout, spoof rejection, matched motion',len(a))
