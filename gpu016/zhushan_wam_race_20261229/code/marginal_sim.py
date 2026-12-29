"""Independent test of the locked power planner. Record decisions; identical controls share one deterministic response."""
from heldout import *
from reserve import action
from power_rule import revision
from terminal_rule import change
from fast_actions import FAST
from boost_protocol import offset
from marginal_policy import choose
ROOT=Path('raw/marginal')
PREVIOUS=Path('raw/boost_trial')
REF=Path('raw/boost_reference')
H=json.load(open('code/height.json'))
for s,actions in json.load(open('code/boost_actions.json')).items():
    H[s]=H.get(s,[actions[0]]*8)+actions
def path(s,b,rep,i,trigger,delta):return ROOT/f'{s}_{b}_{rep}_{i}_{trigger}_{delta}.json'
def sim(s,b,rep,i,trigger=0,delta=0):
    dest=path(s,b,rep,i,trigger,delta)
    assert (not trigger and not delta) or (trigger>0 and delta in (-6,4,8))
    prior=REF/dest.name
    if prior.exists():return json.loads(prior.read_text())
    if (PREVIOUS/dest.name).exists():return json.loads((PREVIOUS/dest.name).read_text())
    if dest.exists():return json.loads(dest.read_text())
    assert trigger>0 and delta!=0,('missing fixed reference',dest.name)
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
    events=[q for q in env._episode_events if q['type']=='OVERLOAD_PUTDOWN_ABORT']
    out=dict(retie_events=events,site=s,b=b,seed=seed,i=i,rep=rep,trigger=trigger,delta=delta,requested=[h,hm,v,kg],speeds=sorted(speeds),history=history,work=commands,dt=env._dt,**compute_accounting(raw))
    tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(out,allow_nan=False));tmp.replace(dest)
    return out
def run(job):
    s,b,rep,i,k,d=job
    base=sim(s,b,rep,i)
    z=sim(*job)
    assert base['history'][:k]==z['history'][:k] and z['seed']==base['seed']
def launch():
    lock=json.load(open('code/marginal_lock.json'))
    for f,h in lock['sha'].items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
    ROOT.mkdir(parents=True,exist_ok=True)
    needed=set()
    for row in lock['rows']:
        s,b=row['site'],row['b']
        for rep in (1,2,3):
            for p in row['policies'].values():
                i=p['initial']
                q=sim(s,b,rep,i)
                assert q['seed']==spec(s,b)['seed']+offset(rep)
                k,d=choose(p,q['history'])
                if not k:continue
                dest=path(s,b,rep,i,k,d)
                if not any((root/dest.name).is_file() for root in [PREVIOUS,REF]):
                    needed.add((s,b,rep,i,k,d))
    jobs=sorted(needed)
    n=int(os.getenv('N_WORKERS','10'));t=time.time()
    print('new simulated branches',len(jobs),'workers',n,flush=True)
    with cf.ProcessPoolExecutor(max_workers=n) as pool:
        for pos,f in enumerate(cf.as_completed([pool.submit(run,job) for job in jobs]),1):
            f.result()
            if pos%10==0 or pos in (1,len(jobs)):print(pos,len(jobs),round(time.time()-t),flush=True)
    assert {path(*job) for job in jobs}==set(ROOT.glob('*.json'))
    print('marginal complete',len(jobs),flush=True)
if __name__=='__main__':launch()
