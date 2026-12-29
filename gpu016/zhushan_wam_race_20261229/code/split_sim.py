"""Fill missing independent counterfactuals after the common bank is complete."""
from power_sim import *
if __name__=='__main__':
    rows=json.load(open('code/split.json'))['rows']
    assert len(list(ROOT.glob('*_0_0.json')))==400
    jobs=set()
    for row in rows:
        s,b=row['site'],row['b']
        for rep in range(1,lock['reps']+1):
            for p in row['proposals']:
                i=p['initial']
                r=sim(s,b,rep,i)
                k,d=revision(p,r['history'])
                if k and not path(s,b,rep,i,k,d).is_file():jobs.add((s,b,rep,i,k,d))
    print('additional trajectories',len(jobs),flush=True)
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:
        fut={pool.submit(sim,*job):job for job in sorted(jobs)}
        for n,f in enumerate(cf.as_completed(fut),1):
            z=f.result();s,b,rep,i,k,d=fut[f]
            assert z['history'][:k]==sim(s,b,rep,i)['history'][:k]
            print('done',n,len(jobs),flush=True)
