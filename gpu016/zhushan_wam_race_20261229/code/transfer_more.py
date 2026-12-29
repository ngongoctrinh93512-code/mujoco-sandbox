"""Fill training lattice outside the six target sites. No target rewards in this script."""
from second import *
def main():
    assert sys.argv[1]=='source14'
    Path('raw/source14').mkdir(exist_ok=True)
    jobs=[(s,b,a) for b in [0,3,4] for a in [7,9,8,12,19,20,21,22] for s in ALL if s not in UNSEEN6]
    assert len(jobs)==336 and len(set(jobs))==336
    rng=np.random.default_rng(70978);rng.shuffle(jobs)
    t=time.time()
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('N_WORKERS',10))) as pool:
        for n,f in enumerate(cf.as_completed([pool.submit(do,j) for j in jobs]),1):
            f.result()
            if n==1 or n%8==0:print(n,len(jobs),round(time.time()-t),flush=True)
if __name__=='__main__':main()

