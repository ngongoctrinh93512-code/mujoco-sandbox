"""One GPU per active pilot. One seed per scene. Services are stopped by the shell trap."""
import os,time,sys
from concurrent.futures import ProcessPoolExecutor,as_completed
import cmdp_vision as cv
def run(pair):
    g,jobs=pair
    cv.CARDS=(g,)
    import cmdp_joint4 as sim
    for job in jobs:
        t=time.time()
        name=sim.execute(job)
        print('finished',g,name,round(time.time()-t,2),flush=True)
if __name__=='__main__':
    t=time.time()
    while not all(row.get('ok') for row in cv.status().values()):
        if time.time()-t>270:raise RuntimeError('service startup')
        time.sleep(3)
    from cmdp_joint4 import SITES
    assert cv.CARDS==(13,14,15)
    jobs=[]
    for j,m in enumerate(['5B_full','5B_entry','M1_WAM_Full17f_full']):
        for s in SITES:jobs.append((s,m))
    # Eight full-backbone calls grouped into 3/3/2, the last queue carries
    # one extra M1 job. Each method keeps its original immutable seed.
    spec=[(13,[jobs[k] for k in (3,4,6,9)]),(14,[jobs[k] for k in (0,2,5,11)]),
          (15,[jobs[k] for k in (1,7,8,10)])]
    assert sorted(j for g,ls in spec for j in ls)==sorted(jobs)
    with ProcessPoolExecutor(3) as pool:
        for result in as_completed([pool.submit(run,p) for p in spec]):result.result()
    print('DONE',flush=True)
