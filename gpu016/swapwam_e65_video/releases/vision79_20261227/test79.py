"""CPU checks for the research adapter; run inside an assembled clean directory."""
import numpy as np
from camera79 import Camera,Sight,detect
from bridge79 import Visual79
from run79 import Shift79
def test():
    case='R7792762426'
    h=Visual79(case)
    try:
        o,_=h.reset(seed=42)
        assert h.observation_space.contains(o) and o['tag_rgb'].sum()==o['fixes'].sum()==0
        env=h.env
        cam=env.optic.cam
        loc=env.world79['B'];pos=loc+[-1.4,-2.,24.]
        hidden=cam.sense(env.e,pos,env.world79,'')
        assert detect(hidden,pos,'B') is None
        rgb=cam.sense(env.e,pos,env.world79,'AB')
        assert detect(rgb,pos,'A') is None and np.linalg.norm(detect(rgb,pos,'B')-loc)<.3
        simple=Sight()
        for x in (0.,.25,2.,2.25):simple.observe(x,pos,rgb,'B')
        assert simple.lock is None
        simple.observe(2.5,pos,rgb,'B')
        assert np.linalg.norm(simple.lock-loc)<.3
        stale=Sight()
        for x in (0.,.25,.5):stale.observe(x,pos+[0.,4*x,0.],rgb,'B')
        assert stale.lock is None
        assert np.array_equal(rgb,cam.sense(env.e,pos,env.world79,'AB'))
        x,_=h.reset(seed=42)
        assert all(np.array_equal(x[k],o[k]) for k in x)
        assert not x['tag_mask'].any()
        try:h.step(12)
        except ValueError:pass
        else:raise AssertionError('masked action accepted')
    finally:h.close()
    print('clean RGB, tag identity, no tag, missing frames, inconsistent pose, reset, mask passed',flush=True)
if __name__=='__main__':test()
