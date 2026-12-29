"""Short CPU test against actual server physics and renderer. Does not train."""
import numpy as np
from pilot_env import Shift, ACTIONS
from limited import LocalHistory
def rejects(fn):
    try:fn()
    except (ValueError, RuntimeError):return
    raise AssertionError("expected error")
def probe():
    assert __debug__
    m=LocalHistory()
    rejects(lambda:m.video(1,1.1,np.zeros((128,256,3),np.uint8)))
    for t in range(1,7):m.finish(t,np.zeros((1,2)),np.array([20.]),np.array([10.]))
    rejects(lambda:m.read(6,np.zeros((1,2)),np.array([20.])))
    assert list(m.read(7,np.array([[0,0],[4,0]]),np.array([20.,20.]))[1])==[5,0]
    for known in (False,True):
        e=Shift('R7875193180',orders=2,known=known,camera=known,limit=1.)
        try:
            o,info=e.reset(seed=42)
            assert not info and e.observation_space.contains(o)
            assert o['frame_mask'].sum()==int(known)
            assert bool(o['rgb'].any())==known and not o['candidate'].any() and not o['memory'].any()
            assert bool(o['route'][:,:,0].any())==known and o['instruments'][7]==0
            rejects(lambda:e.step(ACTIONS.index('save_continue')))
            if not known:
                ref=o
                o,_=e.reset(seed=42)
                assert all(np.array_equal(o[k],ref[k]) for k in o)
            total=0.;init=e.book.cost()
            for _ in range(10):
                o,r,end,tr,info=e.step(0)
                total+=r
                assert not tr and e.observation_space.contains(o)
                if end:break
                assert not info
            assert end and info['failure']=='timeout' and not o['mask'].any() and not info['kg']
            assert abs(total-init+info['cost'])<1.e-8 and total<0
            rejects(lambda:e.step(0))
            print('PASS',known,'CPU, masks, memory, frames, terminal, reward',flush=True)
        finally:e.close()
if __name__=='__main__':probe()

