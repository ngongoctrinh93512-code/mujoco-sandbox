"""Use newly idle CPU workers for the far end of the unstarted calibration queue only."""
from height_train_bank import *
def main():
    jobs=[(s,b,i) for s in plans for b in (0,3,4) for i in range(29,37)]
    np.random.default_rng(24119).shuffle(jobs)
    jobs.sort(key=lambda j:j[0] not in UNSEEN6)
    root=Path('raw/height_train')
    idx=max((i for i,j in enumerate(jobs) if (root/('%s_%d_%d.json'%j)).exists()),default=-1)
    n=min(72,len(jobs)-idx-1-80)
    if n<=0:return
    batch=jobs[-n:]
    print('Last completed index',idx,'tail count',n,flush=True)
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:
        for i,f in enumerate(cf.as_completed([pool.submit(run,j) for j in reversed(batch)]),1):
            f.result()
            if i%10==0 or i==n:print(i,n,flush=True)
if __name__=='__main__':main()
