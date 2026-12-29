from bridge80 import Visual80
from fair71 import choose
import numpy as np,sys,json
def go():
    env=Visual80("R2685526252")
    try:
        o,i=env.reset(seed=42);assert not i and not o['fixes'].any() and not o['tag_mask'].any()
        seen=set();r=0.;n=0
        while True:
            assert env.observation_space.contains(o)
            assert not set(o).intersection({'kg','world','spec','scene','case'})
            assert not o['instruments'][7] or o['instruments'][8]
            assert np.array_equal(o['tag_mask']>0,o['tag_kind']>0)
            if o['tag_mask'].any():
                assert o['tag_mask'][-1]
                seen.update(o['tag_kind'][o['tag_kind']>0].tolist())
            # Mutations of a caller's copy must not alter other frames or the next pose estimate.
            if o['tag_kind'][-1]==1:assert not o['tag_rgb'][-1,:160].any()
            act=choose(o,'keep')
            o['tag_rgb'].fill(0);o['fixes'].fill(-1)
            o,reward,d,tr,i=env.step(act)
            n+=1;r+=reward
            assert not tr and not i
            if d:break
        assert seen=={1,2} and env.observation_space.contains(o)
        assert o['fixes'][0,1]==1 and not o['tag_mask'].any()
        assert abs(r-env.env.total73)<1.e-7
        if len(sys.argv)>1:
            a=json.load(open(sys.argv[1]))
            assert n==a['steps'] and abs(r-a['score']['undiscounted_return'])<1e-7
        print('passed',n,r,o['fixes'].tolist(),flush=True)
    finally:env.close()
go()
