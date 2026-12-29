"""Four unchanged sites only. Single seed per site, common initial dispatch."""
import time,sys,json,hashlib,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import cmdp_vision as cv
OUT=Path('cmdp_race6')
def run(pair):
    g,jobs=pair
    if g is not None:cv.CARDS=(g,)
    import cmdp_sim6 as sim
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
        # Two clients per GPU. Pool matching live/entry work into the same
        # service. Time each entire request with queueing included.
        spec=[(13,[jobs[k] for k in (0,10)]),(13,[jobs[k] for k in (4,11)]),
              (14,[jobs[k] for k in (1,8)]),(14,[jobs[k] for k in (5,9)]),
              (15,[jobs[k] for k in (2,7)]),(15,[jobs[k] for k in (6,3)])]
        assert sorted(j for g,ls in spec for j in ls)==sorted(jobs)
    with ProcessPoolExecutor(min(int(os.getenv('N_WORKERS','10')),len(spec))) as pool:
        for result in as_completed([pool.submit(run,p) for p in spec]):result.result()
    print('DONE',flush=True)
