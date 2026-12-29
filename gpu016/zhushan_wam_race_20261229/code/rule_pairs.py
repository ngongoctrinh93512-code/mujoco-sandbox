"""Fill uncomputed non-neural rule contrasts at the same six fixed replications."""
from paired import *
def extra():
    d=json.load(open('code/confirm.json'))
    names=list(d['policies'])[:11]
    assert names[-4:]==['Mean','LCB','Maximin','MatchedLCB']
    want=set()
    for j,(s,b) in enumerate(d['keys']):
        choices={d['policies'][m][j] for m in names}
        if len(choices)>1:want.update((s,b,a,l) for a in choices for l in range(1,7))
    assert set(jobs())<=want and len(want)==414
    return sorted(want-set(jobs()),key=lambda j:(j[3],j[2],j[1],j[0]))
if __name__=='__main__':
    todo=extra();w=int(os.getenv('N_WORKERS',10));start=time.time()
    print('extend',len(todo),w,flush=True)
    with cf.ProcessPoolExecutor(max_workers=w) as pool:
        for n,f in enumerate(cf.as_completed([pool.submit(sim,j) for j in todo]),1):
            f.result()
            if n==1 or n%6==0:print(n,len(todo),round(time.time()-start),flush=True)

