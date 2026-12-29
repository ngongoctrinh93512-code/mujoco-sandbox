"""Run only pre-selected policies on four new settings. No re-selection."""
from bank import *
import bank
spec=json.load(open('code/adapt_policy.json'))
P=spec['policies'];assert set(P)==set(TEST)
orig=case
def fresh_case(site,b):
    assert 6<=b<=9
    w,g,s,d=spec['cases'][b-6]
    a=orig(site,0)
    a.update(seed=a['seed']+b,wind_ms=w,gust_amp_ms=g,wind_dir_deg=d,bundle_mass_sigma_kg=s)
    return a
bank.case=fresh_case
root=Path('results/fresh')
def task(job):
    s,b,i=job
    dest=root/('%s_%s_%s.json'%job)
    if not dest.is_file():
        r=simulate(job)
        dest.with_suffix('.tmp').write_text(json.dumps(r,allow_nan=False))
        dest.with_suffix('.tmp').replace(dest)
    else:r=json.load(open(dest))
    assert (r['site'],r['b'],r['i'])==job and r['seed']==fresh_case(s,b)['seed'] and r['dt']==.002
    return {k:v for k,v in r.items() if k not in ['pad','trace','prof','wall_s','phases','d','start_residual']}
if __name__=='__main__':
    jobs=[(s,b,i) for b in spec['ids'] for s in TEST for i in sorted({P[s][k] for k in ['P0','P3','Mean','Robust']})]
    root.mkdir(parents=True,exist_ok=True)
    rows=[];start=time.time();print('scheduled',len(jobs),flush=True)
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:
        for n,f in enumerate(cf.as_completed([pool.submit(task,j) for j in jobs]),1):
            rows.append(f.result())
            if n%10==0 or n==len(jobs):print(n,len(jobs),round(time.time()-start),flush=True)
    Path('results/fresh.json').write_text(json.dumps(sorted(rows,key=lambda r:(r['site'],r['b'],r['i'])),allow_nan=False))
