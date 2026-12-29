from second import *
from fast_actions import FAST,IDS
from action_space_v26_coarse import MAX_LEGAL_LOADED_SPEED
assert max(x[2] for x in FAST)<=MAX_LEGAL_LOADED_SPEED
plans=json.load(open('code/height.json'))
def run(j):
    s,b,i=j
    dest=Path('raw/height_train')/('%s_%d_%d.json'%j)
    if dest.exists():return
    if len(bank.MENU)==7:bank.MENU.extend(EXTRA+NEW+FAST)
    bank.MENU[29:]=plans[s]
    r=bank.simulate(j)
    assert list(r['requested'])==plans[s][i-29]
    assert r['seed']==7291000+100*ALL.index(s)+b
    res={k:v for k,v in r.items() if k not in ['prof','pad','trace','wall_s','phases']}
    tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(res,allow_nan=False));tmp.replace(dest)
def main():
    Path('raw/height_train').mkdir(exist_ok=True,parents=True)
    jobs=[(s,b,i) for s in plans for b in (0,3,4) for i in range(29,37)]
    np.random.default_rng(24119).shuffle(jobs)
    jobs.sort(key=lambda j:j[0] not in UNSEEN6)
    w=int(os.getenv('N_WORKERS','10'));t=time.time()
    print('development episodes',len(jobs),'workers',w,flush=True)
    with cf.ProcessPoolExecutor(max_workers=w) as pool:
        for n,f in enumerate(cf.as_completed([pool.submit(run,j) for j in jobs]),1):
            f.result()
            if n%10==0 or n==1:print(n,len(jobs),round(time.time()-t),flush=True)
if __name__=='__main__':main()

