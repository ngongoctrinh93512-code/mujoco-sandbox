"""Extra interventions in the six-site simulator only, never modify the engine."""
from race import *
from extra import EXTRA
def task(job):
    s,b,i=job
    dst=Path('raw',sys.argv[1],f'{s}_{b}_{i}.json')
    if dst.exists():return
    if sys.argv[1]=='follow':bank.case=spec
    if len(bank.MENU)==7:bank.MENU.extend(EXTRA)
    r=bank.simulate(job)
    res={k:v for k,v in r.items() if k not in ['prof','pad','trace','wall_s','phases']}
    tmp=dst.with_suffix('.part');tmp.write_text(json.dumps(res,allow_nan=False));tmp.replace(dst)
if __name__=='__main__':
    mode=sys.argv[1];assert mode in ('pilot','follow')
    Path('raw',mode).mkdir(exist_ok=True)
    if mode=='pilot':
        jobs=[(s,b,i) for b in [0,3,4] for i in [7,9,8,12] for s in UNSEEN6]
    else:
        jobs=json.load(open('code/extension_locked.json'))['jobs']
    t=time.time();w=int(os.getenv('N_WORKERS',10));print(mode,len(jobs),w,flush=True)
    with cf.ProcessPoolExecutor(max_workers=w) as pool:
        for n,f in enumerate(cf.as_completed([pool.submit(task,j) for j in jobs]),1):
            f.result()
            if n==1 or n%4==0 or n==len(jobs): print(n,len(jobs),round(time.time()-t),flush=True)

