"""Paired observation experiments. Keep the simulator, clocks and actions unchanged."""
import numpy as np
from gymnasium import ObservationWrapper
from mission import Mission
MODES=('sequence','latest','off')
def transform(o,mode):
    if mode not in MODES:raise ValueError('video mode')
    x=o['rgb'];m=o['frame_mask'].astype(bool)
    assert np.array_equal(m,np.arange(17)>=17-int(m.sum()))
    if mode=='sequence':return o
    z=np.zeros_like(x)
    if mode=='latest' and m.any():z[m]=x[-1]
    return {**o,'rgb':z,'frame_mask':np.zeros_like(o['frame_mask']) if mode=='off' else o['frame_mask'].copy()}
class Views(ObservationWrapper):
    def __init__(self,case,mode='sequence',**params):
        if mode not in MODES or 'camera' in params:raise ValueError('select video mode')
        self.mode=mode
        super().__init__(Mission(case,camera=True,**params))
    def observation(self,o):return transform(o,self.mode)
def test():
    z=Views('R7875193180',orders=4,known=False,limit=5.)
    try:
        obs,_=z.reset(seed=42)
        for step in range(17):
            a=transform(obs,'latest');b=transform(obs,'off')
            for view in (a,b,obs):assert z.observation_space.contains(view)
            for k in obs:
                if k not in ('rgb','frame_mask'):
                    assert np.array_equal(a[k],obs[k]) and np.array_equal(b[k],obs[k])
            assert not b['frame_mask'].any() and not b['rgb'].any()
            m=a['frame_mask'].astype(bool)
            assert m.sum()==step+1 and not a['rgb'][~m].any()
            assert (a['rgb'][m]==obs['rgb'][-1]).all()
            if step<16:obs,_,done,cut,_=z.step(0);assert not (done or cut)
        assert np.any(a['rgb']!=obs['rgb'])
        print('PASS causal sequence, single-frame repetition, off and nonvisual parity')
    finally:z.close()
if __name__=='__main__':test()
