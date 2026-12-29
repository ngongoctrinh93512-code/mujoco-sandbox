"""Report historical policy improvement separately. These outcomes may not enter the decision model."""
import boost_sim as engine
from sprint_protocol import offset
from bank import *
def run(j):
    s,b,r,i,k,d=j
    a=json.load(open(Path('raw/sprint')/f'{s}_{b}_{r}_{i}_0_0.json'))
    assert not (Path('raw/sprint')/f'{s}_{b}_{r}_{i}_{k}_{d}.json').exists()
    z=engine.sim(*j)
    assert a['seed']==z['seed'] and a['history'][:k]==z['history'][:k]
if __name__=='__main__':
    engine.ROOT=Path('raw/boost_fill')
    engine.offset=offset
    engine.REF=Path('raw/sprint')
    engine.ROOT.mkdir(exist_ok=True,parents=True)
    jobs=json.load(open('code/boost_fill.json'))
    assert len(jobs)==52
    t=time.time()
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:
        for n,f in enumerate(cf.as_completed([pool.submit(run,j) for j in jobs]),1):
            f.result()
            if n%5==0 or n in (1,len(jobs)):print(n,len(jobs),round(time.time()-t),flush=True)
