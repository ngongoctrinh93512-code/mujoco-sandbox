from source_pack import *
def gen():
    x=np.load(OUT/'full.npz')
    score=x['5B_full'][x['train'],13,:,276:278].mean(1).sum(1)
    q1,mid,q3=np.quantile(score,[.25,.5,.75])
    rows=load('code/terminal.json')
    for q in rows:
        for p in q['proposals']:
            r=sum(p['risk']) if p['risk'] is not None else mid
            p['base_margin']=float(np.clip(1.40+.10*(r-mid)/(q3-q1),1.28,1.55))
    return dict(primary='power/5B_full',reps=5,seeds_added=[4600000+i*10000 for i in range(1,6)],legacy_reps=[1],
        criterion='net per battery higher than all comparators; no fewer passes and no more contacts; report paired by site and draw',
        source_quartiles=[q1,mid,q3],rows=rows,
        sha={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in
         ('code/power_rule.py','code/reserve.py','code/terminal_rule.py','code/terminal.json','code/power_lock.py','code/fresh_old.py','code/power_sim.py','code/heldout.py','transfer/full.npz')})
if __name__=='__main__':
    p=gen();f=Path('code/power.json')
    if f.exists():assert p==load(f)
    else:f.write_text(json.dumps(p,allow_nan=False))
    print(p['primary'],p['reps'],p['source_quartiles'])

