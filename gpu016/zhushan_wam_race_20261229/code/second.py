"""Second simulation cohort, precommit once and use fixed weather with independent draws."""
from race import *
from extra import EXTRA
NEW=[(31.,31.,12.5,k) for k in (74.,82.,86.)]+[(35.,35.,12.5,82.)]
def confirm(s,b):
    kw=spec(s,b)
    kw['seed']+=401000
    return kw
def do(j):
    s,b,i=j
    out=Path('raw',sys.argv[1],f'{s}_{b}_{i}.json')
    if out.exists():return
    if len(bank.MENU)==7:bank.MENU.extend(EXTRA+NEW)
    if sys.argv[1]=='confirm':bank.case=confirm
    r=bank.simulate(j)
    res={k:v for k,v in r.items() if k not in ['prof','pad','trace','wall_s','phases']}
    tmp=out.with_suffix('.part');tmp.write_text(json.dumps(res,allow_nan=False));tmp.replace(out)
def run():
    mode=sys.argv[1];assert mode in ('refine','confirm')
    Path('raw',mode).mkdir(exist_ok=True)
    if mode=='refine':jobs=[(s,b,i) for i in range(19,23) for b in [0,3,4] for s in UNSEEN6]
    else:jobs=json.load(open('code/confirm.json'))['jobs']
    w=int(os.getenv('N_WORKERS',10));t=time.time();print(mode,len(jobs),w,flush=True)
    with cf.ProcessPoolExecutor(max_workers=w) as pool:
        for n,f in enumerate(cf.as_completed([pool.submit(do,j) for j in jobs]),1):
            f.result()
            if n==1 or n%6==0 or n==len(jobs):print(n,len(jobs),round(time.time()-t),flush=True)
if __name__=='__main__':run()

