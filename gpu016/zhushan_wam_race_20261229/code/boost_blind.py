"""Blind bank of incumbent methods. Keep remote until the new policies have been frozen."""
import os,time,concurrent.futures as cf,json
from pathlib import Path
import sprint_sim as eng
import recheck
import heldout
from boost_protocol import offset
from hard_grid import HARD
from numpy.random import default_rng
oldspec=heldout.spec
def new_spec(s,b):
    r=oldspec(s,b)
    r['seed']+=offset(1)
    return r

def init():
    eng.offset=offset
    eng.ROOT=Path('raw/boost_reference')
    eng.plans=json.load(open('code/sprint_lock.json'))['rows']
    recheck.offset=offset
    heldout.spec=new_spec
def execute(job):
    typ,j=job
    if typ=='base':return eng.execute(j)
    path=os.getcwd()
    try:
        os.chdir('raw/boost_extra')
        if typ=='legacy':return heldout.replay(j)
        if typ=='recovery':return recheck.test(j)
        raise ValueError(typ)
    finally:os.chdir(path)

def main():
    init()
    for d in [eng.ROOT,Path('raw/boost_extra/raw/heldout16'),Path('raw/boost_extra/raw/recheck')]:d.mkdir(exist_ok=True,parents=True)
    legacy=[('legacy',(s,p)) for p in heldout.ALL_POLICIES for s in heldout.UNSEEN6]
    common=[('recovery',(s,b,0,rep)) for s in HARD[1:] for b in recheck.config['conditions'] for rep in (1,2,3)]
    base=[('base',(j,r,i)) for j,row in enumerate(eng.plans) for r in (1,2,3) for i in sorted({p['initial'] for p in row['policies'].values()})]
    assert (len(legacy),len(common),len(base))==(96,27,897)
    rng=default_rng(23556)
    rng.shuffle(base);rng.shuffle(legacy)
    base.sort(key=lambda job:-sum(p['initial']==job[1][2] and p['rule']!='static' for p in eng.plans[job[1][0]]['policies'].values()))
    jobs=legacy+base+common
    t=time.time();cap=int(os.environ.get('N_WORKERS',10))
    print('start',len(jobs),cap,flush=True)
    with cf.ProcessPoolExecutor(max_workers=cap,initializer=init) as pool:
        for i,f in enumerate(cf.as_completed([pool.submit(execute,j) for j in jobs]),1):
            f.result()
            if i%10==0 or i==1 or i==len(jobs):print(i,len(jobs),round(time.time()-t),flush=True)
if __name__=='__main__':main()
