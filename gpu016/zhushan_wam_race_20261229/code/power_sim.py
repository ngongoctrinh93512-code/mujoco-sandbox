"""Independent test of the locked power planner. Record decisions; identical controls share one deterministic response."""
from heldout import *
from reserve import action
from power_rule import revision
from terminal_rule import change
ROOT=Path('raw/power')
lock=json.load(open('code/power.json'))
queries=lock['rows']
def path(s,b,rep,i,trigger,delta):return ROOT/f'{s}_{b}_{rep}_{i}_{trigger}_{delta}.json'
def sim(s,b,rep,i,trigger=0,delta=0):
    dest=path(s,b,rep,i,trigger,delta)
    assert (not trigger and not delta) or (trigger>0 and delta in (-6,4))
    if dest.exists():return json.loads(dest.read_text())
    args=spec(s,b);seed=args['seed']+lock['seeds_added'][rep-1];args['seed']=seed
    env=make_zhushan_env_v26(eg.ZhushanSlingEnv,**args)
    env.reset(seed=seed)
    h,hm,v,kg=(MENU+EXTRA+NEW)[i]
    w,_=build_continuous_waypoints_from_policy(env,float(env.d_m),h,0.)
    pol=make_climb_energy_aware_policy(env,kg,v,hm,w,max(0.,h-30.),97.,19.)
    control=pol.step_control;decl=pol.plan_next_lap
    soc=97.;swing=0.;peak=0.;history=[];commands=[i];mass=kg;speeds=set()
    def step(o):
        nonlocal peak,swing
        r=control(o)
        if o['phase'] in ('DESCEND_HOOK_B','LIFT_OFF_B','CLIMB_CRUISE_TO_A'):env._v_cruise_active=v
        if o['phase']=='CLIMB_CRUISE_TO_A':
            peak=max(peak,float(o['tension_N']));swing=max(swing,float(o['swing_deg']))
            speeds.add(env._v_cruise_active)
        return r
    def plan(o):
        nonlocal soc,peak,swing,mass
        r=decl(o)
        level=float(o['soc_pct'])
        history.append(dict(soc=level,drop=soc-level,swing=swing,ratio=peak/(mass*9.80665),base=r['action']))
        soc=level;peak=0.;swing=0.
        if r['action']=='continue':
            if len(history)==trigger:
                assert i in (19,20,21,22) and mass==kg
                mass=kg+delta;commands.append([i,delta])
            else:
                mass=kg;commands.append(i)
            r['payload_kg']=mass
        return r
    pol.step_control=step;pol.plan_next_lap=plan
    raw=env.run_episode(pol,telemetry_hz=1.,seed=seed)
    assert not trigger or (commands.count([i,delta])==1 and commands[trigger]==[i,delta])
    assert not speeds or speeds=={v}
    out=dict(site=s,b=b,seed=seed,i=i,rep=rep,trigger=trigger,delta=delta,history=history,work=commands,dt=env._dt,**compute_accounting(raw))
    tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(out,allow_nan=False));tmp.replace(dest)
    return out
def execute(job):
    t,rep,i=job;r=queries[t];s,b=r['site'],r['b']
    base=sim(s,b,rep,i)
    hs=base['history']
    choices=set()
    for p in r['proposals']:
        if p['initial']!=i:continue
        choices.add(revision(p,hs))
        choices.add((action(p,hs),-6))
        choices.add((next((q for q in range(1,len(hs)+1) if change(p,hs[:q])),0),4))
    for k,d in sorted(choices):
        if k:
            z=sim(s,b,rep,i,k,d)
            assert z['history'][:k]==hs[:k]
def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for j,r in enumerate(queries):
        candidates=set(r['controls'].values())|{o['initial'] for o in r['proposals']}
        for rep in range(1,lock['reps']+1):
            jobs.extend((j,rep,i) for i in sorted(candidates))
    assert len(jobs)==400
    np.random.default_rng(310415).shuffle(jobs)
    jobs.sort(key=lambda j:j[2] not in (19,20,21,22))
    n=int(os.getenv('N_WORKERS','10'));start=time.time()
    print('initial simulated episodes',len(jobs),n,flush=True)
    with cf.ProcessPoolExecutor(max_workers=n) as pool:
        for i,f in enumerate(cf.as_completed([pool.submit(execute,j) for j in jobs]),1):
            f.result()
            if i%10==0 or i==1:print(i,len(jobs),round(time.time()-start),flush=True)
if __name__=='__main__':main()
