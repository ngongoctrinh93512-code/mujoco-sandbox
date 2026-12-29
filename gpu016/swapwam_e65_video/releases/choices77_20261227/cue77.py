"""Post-hoc simple visual comparator on the artificial marked-load fixture only."""
import numpy as np
def choose(o,arm):
    if not o['mask'][13]:return 12 if o['mask'][12] else 0
    if arm=='plus':return 21
    if arm=='minus':return 15
    if arm not in ('sequence','latest'):raise ValueError(arm)
    # A positive cue on the left in at least 3/17 images. Fall back to minus if unsure.
    rgb=o['rgb'][:,:,:128].astype(np.int16)
    r,g,b=rgb.transpose(3,0,1,2)
    count=((r-g>50)&(b-g>50)&(np.arange(128)<64)).sum(axis=(1,2))
    return 21 if np.sum((count>=8)&(o['frame_mask']==1))>=3 else 15
def run(i):
    from options77 import Options
    import json,os
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    arm=('sequence','latest','plus','minus')[i%4]
    where=('left','right')[i//4%2];rope=(16.3,12.)[i//8]
    view='off' if arm in ('plus','minus') else arm
    e=Options(where=where,view=view,kg=92.44,rope=rope)
    try:
        o,info=e.reset(seed=4298);hashes=[]
        for j in range(1500):
            assert e.observation_space.contains(o) and not info
            if o['mask'][13]:hashes.append(e.obs_hash)
            a=choose(o,arm)
            o,r,d,tr,info=e.step(a)
            assert not tr and not info
            if d:break
        assert d and len(hashes)==1
        z=e.audit()
        z.update(arm=arm,observation=hashes[0])
        with open(f'cue{i:02d}.json','x') as f:json.dump(z,f,default=lambda x:x.item(),allow_nan=False)
        m=z['task']['metrics']
        print('DONE',i,where,rope,arm,z['chosen']+12,m['failure'] or 'ok',round(m['seconds'],3),round(m['wh'],2),flush=True)
    finally:e.close()
if __name__=='__main__':
    import sys
    run(int(sys.argv[1]))
