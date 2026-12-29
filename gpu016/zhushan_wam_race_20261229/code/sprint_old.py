"""Run each historical chain with a new, common, fully prespecified seed schedule."""
import heldout as h
from sprint_protocol import offset
from pathlib import Path
import os,time,concurrent.futures as cf
original=h.spec
def fresh(site,b):
    args=original(site,b)
    args['seed']+=offset(1)
    return args
def run(job):
    h.spec=fresh
    h.replay(job)
def main():
    raw=Path('raw/sprint16')
    (raw/'raw/heldout16').mkdir(parents=True,exist_ok=True)
    os.chdir(raw)
    jobs=[(s,p) for p in h.ALL_POLICIES for s in h.UNSEEN6]
    assert len(jobs)==96
    start=time.time()
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:
        for i,f in enumerate(cf.as_completed([pool.submit(run,j) for j in jobs]),1):
            f.result()
            if i%4==0 or i==1:print(i,len(jobs),round(time.time()-start),flush=True)
if __name__=='__main__':main()
