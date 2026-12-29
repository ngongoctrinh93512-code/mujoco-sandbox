"""Execute after the blind bank and policy freeze. Identical actions share a physical response."""
import irl_policy_sim as eng
from irl_policy_sim import *
import irl_policy_runtime as runtime

def stop_early(s,b,rep,i,trigger,delta):
    if not trigger or delta:return sim(s,b,rep,i,trigger,delta)
    dest=path(s,b,rep,i,trigger,0)
    if dest.exists():return json.loads(dest.read_text())
    base=sim(s,b,rep,i)
    assert base['history'][trigger-1]['base']=='continue'
    args=spec(s,b);seed=args['seed']+offset(rep);args['seed']=seed
    env=make_zhushan_env_v26(eg.ZhushanSlingEnv,**args)
    env.reset(seed=seed)
    h,hm,v,kg=(MENU+EXTRA+NEW+FAST+H.get(s,[]))[i]
    w,_=build_continuous_waypoints_from_policy(env,float(env.d_m),h,0.)
    pol=make_climb_energy_aware_policy(env,kg,v,hm,w,max(0.,h-30.),97.,19.)
    control=pol.step_control;decl=pol.plan_next_lap
    soc=97.;swing=0.;peak=0.;history=[];speeds=set()
    def step(o):
        nonlocal peak,swing
        r=control(o)
        if o['phase'] in ('DESCEND_HOOK_B','LIFT_OFF_B','CLIMB_CRUISE_TO_A'):env._v_cruise_active=v
        if o['phase']=='CLIMB_CRUISE_TO_A':
            peak=max(peak,float(o['tension_N']));swing=max(swing,float(o['swing_deg']))
            speeds.add(env._v_cruise_active)
        return r
    def plan(o):
        nonlocal soc,peak,swing
        r=decl(o)
        level=float(o['soc_pct'])
        history.append(dict(soc=level,drop=soc-level,swing=swing,ratio=peak/(kg*9.80665),base=r['action']))
        soc=level;peak=0.;swing=0.
        assert r['action']=='continue'
        r['payload_kg']=kg
        if len(history)==trigger:r['action']='swap_battery'
        return r
    pol.step_control=step;pol.plan_next_lap=plan
    raw=env.run_episode(pol,telemetry_hz=1.,seed=seed)
    assert history==base['history'][:trigger] and len(history)==trigger
    out=dict(site=s,b=b,seed=seed,i=i,rep=rep,trigger=trigger,delta=0,early_swap=True,
             requested=[h,hm,v,kg],speeds=sorted(speeds),history=history,work=[i]*trigger,dt=env._dt,**compute_accounting(raw))
    tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(out,allow_nan=False));tmp.replace(dest)
    return out

def execute_irl(job):
    row,r,i=job
    s,b,p=table[row]
    base=sim(s,b,r,i)
    assert base['seed']==spec(s,b)['seed']+offset(r)
    branches={runtime.choose(x,base['history']) for x in p.values() if x['initial']==i}-{(0,0)}
    for k,d in sorted(branches):
        z=stop_early(s,b,r,i,k,d)
        assert z['history'][:k]==base['history'][:k] and z['seed']==base['seed']
    return len(branches)
def init_irl():
    global table
    table=rows(True)
def after():
    init_irl()
    old=rows(False)
    seen={(j,x['initial']) for j,(_,_,p) in enumerate(old) for x in p.values()}
    jobs=[(j,r,i) for j,(s,b,p) in enumerate(table) for r in REPS for i in sorted(set(x['initial'] for x in p.values()))]
    kind='--novel' if '--novel' in sys.argv else '--reuse' if '--reuse' in sys.argv else 'all'
    if kind!='all':jobs=[t for t in jobs if ((t[0],t[2]) in seen)==(kind=='--reuse')]
    if kind!='--novel':
        assert len(list((TRIAL/'raw/heldout16').glob('*.json')))==96
        assert len(list((TRIAL/'raw/recheck').glob('*.json')))==27
        assert all(path(old[j][0],old[j][1],r,i,0,0).exists() for j,i in seen for r in REPS)
    np.random.default_rng(11297).shuffle(jobs)
    jobs.sort(key=lambda t:(t[0],t[2]) in seen)
    cap=int(os.environ.get('N_WORKERS','10'))
    print('IRL jobs',kind,len(jobs),'remaining launches',sum(not path(table[j][0],table[j][1],r,i,0,0).exists() for j,r,i in jobs),'workers',cap,flush=True)
    if '--count' in sys.argv:return
    t=time.time();branches=0
    with cf.ProcessPoolExecutor(max_workers=cap,initializer=init_irl) as pool:
        for n,f in enumerate(cf.as_completed([pool.submit(execute_irl,j) for j in jobs]),1):
            branches+=f.result()
            if n%20==0 or n in (1,len(jobs)):print(n,len(jobs),'branches',branches,'sec',round(time.time()-t),flush=True)
    print('DONE',len(jobs),branches,flush=True)
if __name__=='__main__':after()
