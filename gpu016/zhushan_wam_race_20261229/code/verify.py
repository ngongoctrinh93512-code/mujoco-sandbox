"""Verify preregistered actions from training files, using no evaluation responses in fitting."""
from score import *
from extended_fit import load_pilot,compute
from lock import apply_policy
def verify():
    ck=get('encoder/cpu_verify.json');assert len(ck)==12
    for fn,z in ck.items():
        assert hashlib.sha256(Path('encoder',fn).read_bytes()).hexdigest()==z['sha256'] and z['maxabs']<.001
    lock=get('fit/locked.json')
    for k,h in lock['sha256'].items():assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==h,k
    ex=get('code/extension_locked.json')
    cond=[r for r in new_conditions() if S[r[0]] in SIX]
    p=load_pilot()
    for mode,key in lock['params'].items():
        a,v,sc=apply_policy(mode,key)
        assert a==lock['actions'][mode] and np.allclose(v,np.load(F/'forecasts.npz')[mode])
        b,u=compute(mode,key,cond,p)
        assert b==ex['actions'][mode] and np.allclose(u,np.load(F/'extended.npz')[mode])
    t=generate()
    expected=dict(old=96,common=504,follow=len(ex['jobs']),pilot=72)
    for k,v in expected.items():assert len(list(Path('raw',k).glob('*.json')))==v
    assert all((Path('raw/follow')/('%s_%d_%d.json'%tuple(j))).exists() for j in ex['jobs'])
    assert len({seed(*a) for a in keys})==72
    assert not set(seed(*a) for a in keys)&set(7291000+i*100+b for b in range(6) for i in range(20))
    print('PASS',len(t),'methods including oracle, 7-arm hindsight bound, duplicated controls')
    print('fresh evaluation batteries',480+504+len(ex['jobs']),'calibration batteries',912)
if __name__=='__main__':verify()

