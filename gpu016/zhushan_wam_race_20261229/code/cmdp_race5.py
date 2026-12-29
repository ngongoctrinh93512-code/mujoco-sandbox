"""Four unchanged sites only. Single seed per site, common initial dispatch."""
import time,sys,json,hashlib,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import cmdp_vision as cv
OUT=Path('cmdp_race5')
def run(pair):
    g,jobs=pair
    if g is not None:cv.CARDS=(g,)
    import cmdp_joint4 as sim
    from cmdp_policy5 import Controller
    from cmdp_reserve5 import Resource
    sim.Resource=Resource
    sim.OUT=OUT
    sim.Controller=Controller
    for job in jobs:
        t=time.time()
        name=sim.execute(job)
        print('finished',g,name,round(time.time()-t,2),flush=True)
if __name__=='__main__':
    from cmdp_joint4 import SITES
    assert cv.CARDS==(13,14,15) and len(SITES)==4
    for row in (OUT/'lock.sha256').read_text().splitlines():
        h,path=row.split()
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
    if sys.argv[1]=='cpu':
        for s in SITES:
            f=s+'_static.json'
            # Frozen static control, byte-for-byte equality required.
            (OUT/f).write_bytes((Path('cmdp_joint4')/f).read_bytes())
        spec=[(None,[(s,m)]) for s in SITES for m in ('sensors','latent_mean')]
    else:
        assert sys.argv[1]=='gpu'
        t=time.time()
        while not all(row.get('ok') for row in cv.status().values()):
            if time.time()-t>230:raise RuntimeError('service startup')
            time.sleep(3)
        jobs=[(s,m) for m in ['5B_full','5B_entry','M1_WAM_Full17f_full'] for s in SITES]
        spec=[(13,[jobs[k] for k in (3,4,6,9)]),(14,[jobs[k] for k in (0,2,5,11)]),
              (15,[jobs[k] for k in (7,1,8,10)])]
        assert sorted(j for g,ls in spec for j in ls)==sorted(jobs)
    with ProcessPoolExecutor(min(int(os.getenv('N_WORKERS','10')),len(spec))) as pool:
        for result in as_completed([pool.submit(run,p) for p in spec]):result.result()
    print('DONE',flush=True)
