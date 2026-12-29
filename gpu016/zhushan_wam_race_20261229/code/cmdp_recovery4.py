"""Development ablation only. Rebuild the locked v4 source in memory with
one conditional action mask change, and a second optional descent brake.
No test labels, site IDs or episode clocks enter either ablation.
"""
import hashlib,os,time,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
def controller(variant):
    src=Path('code/cmdp_policy4.py').read_bytes()
    assert hashlib.sha256(src).hexdigest()=='1dedb67ea9e8b5373987d35b79517eebf004c94759e3a7920d1e4bf6f33d7c92'
    s=src.decode()
    old='if loaded and (uncertain_drop and downhill>.15 or trav<25. or approach):hs=[lo]'
    new='''if loaded and (trav<25. or approach):hs=[lo]
        if uncertain_drop and not approach and trav>=25. and downhill>.15:
            hs=sorted(set(hs+[min(8.,top)]))'''
    assert s.count(old)==1
    if variant=='brake':
        # Stop increasing descent when close to target AGL and still losing
        # altitude faster than 1 m/s. Use radar only while it is locked.
        new+='''
            if lock and rad<cur+2. and vz < -1.:
                stop=min(8.,dh+min(1.,-vz*.4))
                hs=sorted({max(u,stop) for u in hs})'''
    else:assert variant=='expand'
    d={}
    exec(compile(s.replace(old,new),'<v4_recovery_'+variant+'>','exec'),d)
    return d['Controller']
def test(job):
    variant,site,mode=job
    import cmdp_joint4 as base
    base.Controller=controller(variant)
    base.OUT=Path('cmdp_recovery4')/variant
    base.OUT.mkdir(parents=True,exist_ok=True)
    return variant,base.execute((site,mode))
if __name__=='__main__':
    import cmdp_joint4 as base
    jobs=[(v,s,m) for s in reversed(base.SITES) for m in ('sensors','latent_mean') for v in ('expand','brake')]
    start=time.monotonic()
    with ProcessPoolExecutor(int(os.getenv('N_WORKERS','10'))) as p:
        for i,r in enumerate(as_completed([p.submit(test,j) for j in jobs])):
            print(i+1,len(jobs),r.result(),round(time.monotonic()-start,2),flush=True)
    print('DONE',flush=True)
