"""Use workers released by finished legacy chains for the distant end of the common queue."""
from race import *
def reverse_jobs():
    # Reserve head room for the 36 forward workers; skip all existing responses.
    jobs=[(s,b,i) for b in range(1,6) for i in range(7) for s in ALL if (s in UNSEEN6 or b<=3)]
    assert len(jobs)==504
    w=int(os.getenv('N_WORKERS',10))
    with cf.ProcessPoolExecutor(max_workers=w) as pool:
        for n in range(0,len(jobs),w):
            first=len(jobs)-n-w
            if first<108:break
            head=max([i for i,j in enumerate(jobs[:first]) if Path('raw/common/%s_%d_%d.json'%j).exists()]+[-1])
            if head+108>=first:break
            chunk=[j for j in jobs[first:first+w] if not Path('raw/common/%s_%d_%d.json'%j).exists()]
            list(pool.map(arm,chunk))
            print('tail',first,len(chunk),flush=True)
if __name__=='__main__':reverse_jobs()

