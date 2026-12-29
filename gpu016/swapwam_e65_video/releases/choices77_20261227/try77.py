from options77 import Options,CHOICES
from pathlib import Path
import json,numpy as np,sys,os,hashlib
def test(where,view,command):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    e=Options(where=where,view=view,kg=92.44,rope=16.3)
    try:
        o,i=e.reset(seed=4298)
        assert not i and e.observation_space.contains(o)
        a=0;gate=None;frames=0
        for j in range(1500):
            assert e.observation_space.contains(o) and not i
            m=o['mask']
            if m[13]:
                assert gate is None and not m[:13].any() and m[13:].all() and o['search_action']==0
                try:e.step(0)
                except ValueError:pass
                else:raise AssertionError('mask')
                gate=j;a=command
                rgb=o['rgb'];fm=o['frame_mask'];ages=o['frame_age']
                if view=='off':assert not (rgb.any() or fm.any() or ages.any())
                else:
                    assert fm.all() and rgb.any()
                    if view=='sequence':assert np.all(np.diff(ages)<0) and not np.array_equal(rgb[0],rgb[-1])
                    if view=='latest':assert np.all(rgb==rgb[-1]) and not ages.any()
                record=dict(time=float(o['clocks'][1]),choice=a,index=j,last=hashlib.sha256(rgb[-1].tobytes()).hexdigest(),
                 first=hashlib.sha256(rgb[0].tobytes()).hexdigest(),age=ages.tolist(),hash=e.obs_hash)
            else:a=12 if m[12] else 0
            frames+=int(o['frame_mask'][-1])
            o,r,d,tr,i=e.step(a)
            assert not tr and not i
            if d:break
        assert gate and d and not o['mask'].any() and e.observation_space.contains(o)
        z=e.audit()
        assert sum(k>=13 for k in z['commands'])==1
        z.update(decision=record,valid_views=frames)
        with Path(f'{where}_{view}_{command}.json').open('x') as f:json.dump(z,f,default=lambda x:x.item(),allow_nan=False)
        print('DONE',where,view,command,gate,frames,z['task']['metrics'],flush=True)
    finally:e.close()
if __name__=='__main__':test(sys.argv[1],sys.argv[2],int(sys.argv[3]))
