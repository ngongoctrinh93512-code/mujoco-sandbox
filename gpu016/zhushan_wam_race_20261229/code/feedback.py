"""Execute fixed receding-horizon decisions in the same simulator with identical seeds and no oracle."""
from heldout import *
from planner import choose
from pathlib import Path
import math
def test(plan):
    s,b,m,i=[plan[k] for k in ['site','b','mode','first']]
    dest=Path('raw/live_transfer')/f'{s}_{b}_{m}.json'
    if dest.exists():return
    args=spec(s,b);seed=args['seed']
    env=make_zhushan_env_v26(eg.ZhushanSlingEnv,**args)
    env.reset(seed=seed)
    active=next(x for x in plan['options'] if x['i']==i)
    h,hm,v,kg=(MENU+EXTRA+NEW)[i]
    assert h==plan['height'] and v==active['v'] and kg==active['mass']
    wp,_=build_continuous_waypoints_from_policy(env,float(env.d_m),h,0.)
    pol=make_climb_energy_aware_policy(env,kg,v,hm,wp,max(0.,h-30),97.,19.)
    step=pol.step_control;nextlap=pol.plan_next_lap
    last_time=0.;last_soc=97.;time_now=0.;sw=0.;ten=0.
    history=[];speeds=set();work=[i]
    def control(o):
        nonlocal sw,ten,time_now
        out=step(o);p=o['phase'];time_now=float(o['t_s'])
        if p in ('DESCEND_HOOK_B','LIFT_OFF_B','CLIMB_CRUISE_TO_A'):
            env._v_cruise_active=active['v']
        if p=='CLIMB_CRUISE_TO_A':
            sw=max(sw,float(o['swing_deg']));ten=max(ten,float(o['tension_N']))
            speeds.add(float(env._v_cruise_active))
        return out
    def decide(o):
        nonlocal active,last_soc,last_time,ten,sw
        # Do not submit hidden physics diagnostics to either planner.
        limited={k:v for k,v in o.items() if k not in ('last_lap_stats','scene_id')}
        # Preserve the unmodified V5 continuation inputs (measured previous battery cost and load).
        limited['last_lap_stats']={k:v for k,v in (o.get('last_lap_stats') or {}).items() if k=='lap_energy_wh'}
        p=nextlap(limited)
        soc=float(o['soc_pct'])
        trace=dict(i=active['i'],mass=active['mass'],drop=last_soc-soc,expected=active['drop'],soc=soc,
              seconds=time_now-last_time,swing=sw,peak_ratio=ten/(9.80665*active['mass']),base=p['action'])
        history.append(trace);last_soc=soc;last_time=time_now;sw=0.;ten=0.
        if p['action']=='continue':
            action,value=choose(plan['options'],history,soc,len(history))
            if action is None:
                p['action']='swap_battery'
            else:
                active=action
                p.update(payload_kg=action['mass'],v_cruise_ms=action['v'])
                work.append(action['i'])
        trace['selected']=active['i'] if p['action']=='continue' else -1
        return p
    pol.step_control=control;pol.plan_next_lap=decide
    raw=env.run_episode(pol,telemetry_hz=1.,seed=seed)
    assert speeds<={x['v'] for x in plan['options']}
    out=dict(site=s,b=b,mode=m,seed=seed,i=i,history=history,work=work,speeds=sorted(speeds),dt=env._dt,**compute_accounting(raw))
    tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(out,allow_nan=False));tmp.replace(dest)
if __name__=='__main__':
    Path('raw/live_transfer').mkdir(exist_ok=True)
    jobs=json.load(open('code/feedback_lock.json'))
    assert len(jobs)==len(set((r['site'],r['b'],r['mode']) for r in jobs))==210
    np.random.default_rng(308).shuffle(jobs)
    if len(sys.argv)>1:jobs=jobs[:int(sys.argv[1])]
    start=time.time();print('jobs',len(jobs),flush=True)
    with cf.ProcessPoolExecutor(max_workers=int(os.environ.get('N_WORKERS',10))) as pool:
        for i,f in enumerate(cf.as_completed([pool.submit(test,r) for r in jobs]),1):
            f.result()
            if i==1 or i%5==0:print(i,len(jobs),round(time.time()-start),flush=True)

