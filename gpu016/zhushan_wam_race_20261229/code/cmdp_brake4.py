"""Confirm selected brake variant only on the exposed failure route."""
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from cmdp_recovery4 import test
import cmdp_vision as vision
def work(job):
    card,m=job
    vision.CARDS=(card,)
    from cmdp_split import PILOT
    return test(('brake',PILOT,m))
if __name__=='__main__':
    assert vision.CARDS==(13,14,15)
    start=time.monotonic()
    while not all(r.get('ok') for r in vision.status().values()):
        if time.monotonic()-start>240:raise RuntimeError('startup')
        time.sleep(3)
    with ProcessPoolExecutor(3) as p:
        jobs=zip(vision.CARDS,['5B_full','5B_entry','M1_WAM_Full17f_full'])
        for f in as_completed([p.submit(work,j) for j in jobs]):
            print(f.result(),time.monotonic()-start,flush=True)
    print('DONE',flush=True)
