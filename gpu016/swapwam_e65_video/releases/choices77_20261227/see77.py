"""Measure what is actually visible before the upper layer picks a search pattern."""
from options77 import Options,digest
import numpy as np,json,sys,os
from pathlib import Path
def redblue(img):
    r,g,b=img.astype(float).transpose(2,0,1)
    y,x=np.where((r-g>50)&(b-g>50))
    return [len(x),float(x.mean()),float(y.mean())] if len(x) else [0,None,None]
def run(i):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    side=('left','right')[i%2];rope=(16.3,12.)[(i//2)%2];dark=i>=4
    e=Options(where=side,view='sequence',kg=92.44,rope=rope)
    if dark:e.plant.rule75='dark'
    try:
        o,info=e.reset(seed=4298)
        seen=[]
        for j in range(400):
            assert e.observation_space.contains(o) and not info
            if o['frame_mask'][-1]:
                im=o['rgb'][-1]
                seen.append([j,*redblue(im[:,:128]),*redblue(im[:,128:])])
            if o['mask'][13]:break
            o,r,d,tr,info=e.step(12 if o['mask'][12] else 0)
            assert not d and not tr
        assert o['mask'][13] and o['frame_mask'].all()
        assert not e.plant.e.survey.log
        rec=dict(rope=rope,where=side,dark=dark,seen=seen,hash=e.obs_hash,blind=digest({k:v for k,v in o.items() if k!='rgb'}))
        np.save(str(i)+'.npy',o['rgb'])
        with open(str(i)+'.json','x') as f:json.dump(rec,f)
        print('DONE',i,seen[-1],max(row[1] for row in seen[-17:]),max(row[4] for row in seen[-17:]),flush=True)
    finally:e.close()
if __name__=='__main__':run(int(sys.argv[1]))
