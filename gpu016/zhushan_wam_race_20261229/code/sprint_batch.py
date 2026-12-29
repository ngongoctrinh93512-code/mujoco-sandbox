"""Run the frozen case list with a variable CPU allowance, independent of test outcomes."""
import sprint_sim as engine
from sprint_sim import *
def batch():
    engine.plans=json.load(open('code/sprint_lock.json'))['rows']
    ROOT.mkdir(exist_ok=True,parents=True)
    jobs=[(j,rep,i) for j,r in enumerate(engine.plans) for rep in range(1,REPS+1) for i in sorted({p['initial'] for p in r['policies'].values()})]
    assert len(jobs)==897 and len(set(jobs))==897
    np.random.default_rng(12875).shuffle(jobs)
    jobs.sort(key=lambda j:-sum(p['initial']==j[2] and p['rule']!='static' for p in engine.plans[j[0]]['policies'].values()))
    cap=int(os.getenv('N_WORKERS','10'))
    start=time.time();active=set();n=0
    print('locked',len(jobs),cap,flush=True)
    with cf.ProcessPoolExecutor(max_workers=cap) as pool:
        while active or n<len(jobs):
            old=max(0,96-len(list(Path('raw/sprint16/raw/heldout16').glob('*.json'))))
            budget=min(cap,max(1,106-min(72,old)))
            while len(active)<budget and n+len(active)<len(jobs):
                active.add(pool.submit(execute,jobs[n+len(active)]))
            done,active=cf.wait(active,return_when=cf.FIRST_COMPLETED)
            for f in done:
                f.result();n+=1
                if n%20==0 or n==1 or n==len(jobs):print(n,len(jobs),budget,round(time.time()-start),flush=True)
if __name__=='__main__':batch()
