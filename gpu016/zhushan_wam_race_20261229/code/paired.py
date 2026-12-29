"""Additional independent draws on all disagreement cells. Equal actions cancel exactly."""
from second import *
def jobs():
    d=json.load(open('code/confirm.json'))
    methods=['5B_full','sensors','M3_RGB1f_full','M1_WAM_Full17f_full','5B_single','5B_zero','5B_swap']
    todo=[]
    for j,(s,b) in enumerate(d['keys']):
        choices={d['policies'][m][j] for m in methods}
        if s in UNSEEN6:choices.add(d['policies']['LCB'][j])
        if len(choices)>1:
            todo.extend((s,b,a,l) for a in sorted(choices) for l in range(1,7))
    assert len(todo)==156
    return todo
def sim(job):
    s,b,i,draw=job
    def extra_spec(s,b):
        kw=confirm(s,b)
        kw['seed']+=draw*20000
        return kw
    dst=Path('raw/pairs/%s_%s_%s_%s.json'%job)
    if dst.exists():return
    bank.case=extra_spec
    if len(bank.MENU)==7:bank.MENU.extend(EXTRA+NEW)
    r=bank.simulate((s,b,i))
    res={k:v for k,v in r.items() if k not in ['prof','pad','trace','wall_s','phases']}
    tmp=dst.with_suffix('.part');tmp.write_text(json.dumps(res,allow_nan=False));tmp.replace(dst)
if __name__=='__main__':
    Path('raw/pairs').mkdir(exist_ok=True)
    todo=jobs();w=int(os.getenv('N_WORKERS',10));start=time.time()
    print('replicate',len(todo),w,flush=True)
    with cf.ProcessPoolExecutor(max_workers=w) as pool:
        for n,f in enumerate(cf.as_completed([pool.submit(sim,j) for j in todo]),1):
            f.result()
            if n==1 or n%6==0:print(n,len(todo),round(time.time()-start),flush=True)

