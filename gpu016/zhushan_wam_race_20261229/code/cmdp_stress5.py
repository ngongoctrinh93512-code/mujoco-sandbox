"""Resimulate three training failures using the frozen fifth controller.
An in-sample regression check only. Never count these in the four-site gate."""
import os,hashlib,time,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
D=Path('cmdp_stress5')
jobs=[('A0034_S0081',1),('A0034_S0081',2),('A0058_S0132',0)]
def task(job):
    import cmdp_dynamic5 as base
    from cmdp_policy5 import Controller
    from cmdp_reserve5 import Resource
    base.Controller=Controller; base.Resource=Resource; base.OUT=D
    return base.execute(job)
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    start=time.time()
    for fname in ['cmdp_dynamic5/lock.sha256','cmdp_race5/lock.sha256']:
        for row in Path(fname).read_text().splitlines():
            h,p=row.split()
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    with ProcessPoolExecutor(min(3,int(os.getenv('N_WORKERS','10')))) as p:
        for f in as_completed([p.submit(task,j) for j in jobs]):print(f.result(),round(time.time()-start,2))
    print('DONE')
