from choice78 import Choice78
import numpy as np,sys,json,os
from pathlib import Path
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
def invalid(e,act):
    try:e.step(act)
    except ValueError:return
    raise AssertionError()
def trial(sel,view):
    case='R3389476488'
    h=json.loads(Path('history',case+'.json').read_text())
    e=Choice78(case,kg=81.47,history=h,completed=sel!=0,view=view)
    try:
        o,info=e.reset(seed=42)
        seen=0;total=0.;decision=None;local=hold=missing=0
        try:e.audit()
        except RuntimeError:pass
        else:raise AssertionError()
        o['mask'][3]=1;invalid(e,3);o['mask'][3]=0
        for j in range(1400):
            assert not info and e.observation_space.contains(o)
            seen+=int(o['frame_mask'][-1])
            v,_,l,k,*_=o['echo'][0]
            assert l+k==v
            local+=int(l);hold+=int(k);missing+=int(not v)
            if not sel:assert not o['guide'].any()
            if o['mask'][1]:
                assert decision is None and o['choice']==0 and o['load_motion'][0] and not o['mask'][0]
                invalid(e,0)
                if sel:assert o['mask'][1:].all() and o['guide'][:,0].all()
                else:assert not o['mask'][2:].any()
                if view=='sequence':assert o['frame_mask'].all() and o['rgb'].any() and not np.array_equal(o['rgb'][0],o['rgb'][-1])
                decision=dict(step=j,obs=e.last,motion=o['load_motion'].tolist(),prior=o['guide'].tolist(),echo=o['echo'].tolist())
                act=sel or 1
            else:act=0
            o,r,d,tr,info=e.step(act)
            total+=r
            if d:break
        assert d and not o['mask'].any() and e.observation_space.contains(o) and decision and local and hold
        invalid(e,0);a=e.audit()
        assert sum(c[0]>0 for c in a['commands'])==1 and abs(total-a['score']['undiscounted_return'])<1e-7
        a.update(decision=decision,frames=seen,echo=[local,hold,missing])
        with open(f'choice{sel}_{view}.json','x') as f:json.dump(a,f,default=lambda x:x.item(),allow_nan=False)
        print('PASS',sel,view,decision['obs'],seen,local,hold,missing,a['task']['metrics']['wh'],flush=True)
    finally:e.close()
if __name__=='__main__':trial(int(sys.argv[1]),sys.argv[2])
