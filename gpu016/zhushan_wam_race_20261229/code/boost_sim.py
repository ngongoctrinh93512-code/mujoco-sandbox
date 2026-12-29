"""Independent test of the locked power planner. Record decisions; identical controls share one deterministic response."""
from heldout import *
from reserve import action
from power_rule import revision
from terminal_rule import change
from fast_actions import FAST
from boost_protocol import offset
from boost_policy import choose
ROOT=Path('raw/boost_trial')
REF=Path('raw/boost_reference')
H=json.load(open('code/height.json'))
for s,actions in json.load(open('code/boost_actions.json')).items():
    H[s]=H.get(s,[actions[0]]*8)+actions
def path(s,b,rep,i,trigger,delta):return ROOT/f'{s}_{b}_{rep}_{i}_{trigger}_{delta}.json'
def sim(s,b,rep,i,trigger=0,delta=0):
    dest=path(s,b,rep,i,trigger,delta)
    assert (not trigger and not delta) or (trigger>0 and delta in (-6,-4,2,4))
    prior=REF/dest.name
    if prior.exists():return json.loads(prior.read_text())
    if dest.exists():return json.loads(dest.read_text())
    args=spec(s,b);seed=args['seed']+offset(rep);args['seed']=seed
    env=make_zhushan_env_v26(eg.ZhushanSlingEnv,**args)
    env.reset(seed=seed)
    h,hm,v,kg=(MENU+EXTRA+NEW+FAST+H.get(s,[]))[i]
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
                assert 1<=i<=40 and mass==kg and 65.<=kg+delta<=90.
                mass=kg+delta;commands.append([i,delta])
            else:
                mass=kg;commands.append(i)
            r['payload_kg']=mass
        return r
    pol.step_control=step;pol.plan_next_lap=plan
    raw=env.run_episode(pol,telemetry_hz=1.,seed=seed)
    assert not trigger or (commands.count([i,delta])==1 and commands[trigger]==[i,delta])
    assert not speeds or speeds=={v}
    out=dict(site=s,b=b,seed=seed,i=i,rep=rep,trigger=trigger,delta=delta,requested=[h,hm,v,kg],speeds=sorted(speeds),history=history,work=commands,dt=env._dt,**compute_accounting(raw))
    tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(out,allow_nan=False));tmp.replace(dest)
    return out
def execute(job):
    j,rep,i=job
    row=plans[j];s,b=row['site'],row['b']
    a=sim(s,b,rep,i)
    trigger=set()
    for name,p in row['policies'].items():
        if p['initial']!=i or p['rule']!='boost':continue
        k,d=choose(p,a['history'])
        if k:trigger.add((k,d))
    for k,d in sorted(trigger):
        z=sim(s,b,rep,i,k,d)
        assert z['history'][:k]==a['history'][:k]
    return len(trigger)
def initialize():
    global plans
    lock=json.load(open('code/boost_lock.json'))
    for f,h in lock['sha'].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
    plans=lock['rows']
if __name__=='__main__':
    initialize()
    ROOT.mkdir(parents=True,exist_ok=True)
    jobs=[(j,rep,i) for j,row in enumerate(plans) for rep in (1,2,3)
        for i in sorted(set(p['initial'] for p in row['policies'].values()))]
    if '--unshared' in sys.argv:
        incumbents=json.load(open('code/sprint_lock.json'))['rows']
        reuse={(j,v['initial']) for j,row in enumerate(incumbents) for v in row['policies'].values()}
        jobs=[t for t in jobs if (t[0],t[2]) not in reuse]
    if '--shared' in sys.argv:
        incumbents=json.load(open('code/sprint_lock.json'))['rows']
        reuse={(j,v['initial']) for j,row in enumerate(incumbents) for v in row['policies'].values()}
        jobs=[t for t in jobs if (t[0],t[2]) in reuse]
        for j,rep,i in jobs:
            row=plans[j]
            assert (REF/path(row['site'],row['b'],rep,i,0,0).name).is_file()
    cap=int(os.getenv('N_WORKERS','10'))
    np.random.default_rng(516567).shuffle(jobs)
    jobs.sort(key=lambda x:(REF/path(plans[x[0]]['site'],plans[x[0]]['b'],x[1],x[2],0,0).name).exists())
    print('trial',len(jobs),cap,flush=True)
    t=time.time();branches=0
    with cf.ProcessPoolExecutor(max_workers=cap,initializer=initialize) as pool:
        for n,f in enumerate(cf.as_completed([pool.submit(execute,j) for j in jobs]),1):
            branches+=f.result()
            if n%10==0 or n in (1,len(jobs)):print(n,len(jobs),branches,round(time.time()-t),flush=True)
