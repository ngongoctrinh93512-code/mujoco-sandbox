"""New simulator labels, independent of the blind set. No modifications to controller or scene parameters."""
import sprint_sim as eng
from bank import *
from heldout import UNSEEN6
plan=json.load(open('code/boost_actions.json'))
def setup():
    eng.spec=case
    eng.offset=lambda rep:0
    eng.ROOT=Path('raw/boost_dev')
    for s,rows in plan.items():eng.H[s]=eng.H.get(s,[])[:8] if s in eng.H else []
    for s,rows in plan.items():
        eng.H[s]=(eng.H[s] or [rows[0]]*8)+rows

def dev(j):
    s,b,i=j
    r=eng.sim(s,b,0,i)
    assert r['requested']==plan[s][i-37] and r['seed']==7291000+100*ALL.index(s)+b

if __name__=='__main__':
    Path('raw/boost_dev').mkdir(exist_ok=True,parents=True)
    jobs=[(s,b,i) for s in plan for b in (0,3,4) for i in range(37,41)]
    assert len(jobs)==192
    np.random.default_rng(37752).shuffle(jobs)
    jobs.sort(key=lambda j:j[0] not in UNSEEN6)
    cap=int(os.environ.get('N_WORKERS',10));t=time.time()
    print('dev',len(jobs),cap,flush=True)
    with cf.ProcessPoolExecutor(max_workers=cap,initializer=setup) as pool:
        for i,f in enumerate(cf.as_completed([pool.submit(dev,j) for j in jobs]),1):
            f.result()
            if i%5==0 or i in (1,len(jobs)):print(i,len(jobs),round(time.time()-t),flush=True)
