"""Independent test of the locked power planner. Record decisions; identical controls share one deterministic response."""
from heldout import *
from reserve import action
from power_rule import revision
from terminal_rule import change
from fast_actions import FAST
from irl_policy_protocol import *
import recheck,heldout
from hard_grid import HARD
ROOT=TRIAL/'actions'
H=json.load(open('code/height.json'))
for s,actions in json.load(open('code/boost_actions.json')).items():
    H[s]=H.get(s,[actions[0]]*8)+actions
def path(s,b,rep,i,trigger,delta):return ROOT/f'{s}_{b}_{rep}_{i}_{trigger}_{delta}.json'
def sim(s,b,rep,i,trigger=0,delta=0):
    dest=path(s,b,rep,i,trigger,delta)
    assert (not trigger and not delta) or (trigger>0 and delta in (-6,-4,2,4,8))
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
def legacy_spec(s,b):
    args=spec(s,b)
    args['seed']+=offset(1)
    return args
def init(extra):
    global data
    data=rows(extra)
    recheck.offset=offset
    heldout.spec=legacy_spec
def execute(job):
    kind,j=job
    if kind=='base':
        n,r,i=j
        s,b,policies=data[n]
        base=sim(s,b,r,i)
        assert base['seed']==spec(s,b)['seed']+offset(r)
        branch={choose(p,base['history']) for p in policies.values() if p['initial']==i}-{(0,0)}
        for k,d in sorted(branch):
            z=sim(s,b,r,i,k,d)
            assert z['history'][:k]==base['history'][:k] and z['seed']==base['seed']
        return len(branch)
    wd=os.getcwd()
    try:
        os.chdir(TRIAL)
        if kind=='legacy':heldout.replay(j)
        elif kind=='common':recheck.test(j)
        else:raise ValueError(kind)
    finally:os.chdir(wd)
    return 0
def run():
    extra='--blind' not in sys.argv
    init(extra)
    for d in [ROOT,TRIAL/'raw/heldout16',TRIAL/'raw/recheck']:d.mkdir(parents=True,exist_ok=True)
    legacy=[('legacy',(s,p)) for p in heldout.ALL_POLICIES for s in heldout.UNSEEN6]
    common=[('common',(s,b,0,r)) for s in HARD[1:] for b in recheck.config['conditions'] for r in REPS]
    base=[('base',(j,r,i)) for j,(s,b,p) in enumerate(data) for r in REPS for i in sorted({a['initial'] for a in p.values()})]
    rng=np.random.default_rng(41527);rng.shuffle(base);rng.shuffle(legacy)
    base.sort(key=lambda q:-sum(x['initial']==q[1][2] and x['rule']!='static' for x in data[q[1][0]][2].values()))
    jobs=legacy+base+common
    t=time.time();cap=int(os.environ.get('N_WORKERS',10));branches=0
    print('includes IRL',extra,'legacy episodes',len(legacy)*5,'common',len(common),'actions',len(base),'workers',cap,flush=True)
    if '--count' in sys.argv:return
    with cf.ProcessPoolExecutor(max_workers=cap,initializer=init,initargs=(extra,)) as pool:
        for n,f in enumerate(cf.as_completed([pool.submit(execute,j) for j in jobs]),1):
            branches+=f.result()
            if n%20==0 or n in (1,len(jobs)):print(n,len(jobs),'branches',branches,'sec',round(time.time()-t),flush=True)
    print('DONE',len(jobs),branches,flush=True)
if __name__=='__main__':run()
