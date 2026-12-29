"""Sensitivity only. No timing, altitude cap or pass criterion is modified."""
from bank import *
from hard_grid import *
def test(job):
    s,b,i=job
    dest=Path('raw/boost_echo')/('%s_%d_%d.json'%job)
    if dest.exists():return
    kw=case(s,b);seed=kw['seed']
    env=make_zhushan_env_v26(eg.ZhushanSlingEnv,**kw)
    env.reset(seed=seed)
    h,hm,v,m,empty,stop=test_grid(s)[i]
    w,_=build_continuous_waypoints_from_policy(env,float(env.d_m),h,0.)
    pol=make_climb_energy_aware_policy(env,m,v,hm,w,max(0.,h-30.),97.,19.)
    ctrl=pol.step_control;plan=pol.plan_next_lap
    bias=[];events={};phases=[];lap=[];points=[];speeds=set()
    def step(o):
        r=ctrl(o);p=o['phase']
        if not bias:bias.append(float(o['uav_pos'][2]-env._pad_A_pos[2]-o['radar_obs_m']))
        if p=='LAND_A' and bias[0]<-1.:env.pad_echo_bias_m=(bias[0],0.)
        if p in ('DESCEND_HOOK_B','LIFT_OFF_B','CLIMB_CRUISE_TO_A'):env.set_live_params(v_cruise_ms=v)
        if p=='CRUISE_TO_B':env.set_live_params(v_cruise_ms=empty)
        if p in ('CLIMB_CRUISE_TO_A','CRUISE_TO_B'):speeds.add((p,float(env._v_cruise_active)))
        # Diagnostics recorded separately and never passed to the controls.
        if not phases or phases[-1][0]!=p:phases.append([p,float(o['t_s']),float(o['soc_pct'])])
        if not points or o['t_s']-points[-1][0]>=.99:
            points.append([round(float(o['t_s']),2),p,*[round(float(x),3) for x in o['uav_pos']],round(float(o['radar_obs_m']),3),int(o['radar_locked']),round(float(o['soc_pct']),2)])
        return r
    def decide(o):
        r=plan(o)
        base=r['action']
        if stop and base=='continue':r['action']='swap_battery'
        lap.append([base,r['action'],float(o['soc_pct'])])
        return r
    pol.step_control=step;pol.plan_next_lap=decide
    raw=env.run_episode(pol,telemetry_hz=1.,seed=seed)
    for e in env._episode_events:
        if e.get('severity')!='violation':continue
        k=(e['phase'],e['type'])
        if k not in events:events[k]=dict(first=e,last=e,n=0)
        events[k]['n']+=1;events[k]['last']=e
    out=dict(bias=bias[0],success=bool(raw["success"]),violation_types=raw["safety_violations"],site=s,b=b,i=i,seed=seed,dt=env._dt,requested=test_grid(s)[i],speeds=sorted(speeds),phases=phases,lap=lap,
             points=points,events=list(events.values()),**compute_accounting(raw))
    tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(out,allow_nan=False));tmp.replace(dest)
def main():
    Path('raw/boost_echo').mkdir(exist_ok=True)
    jobs=[(s,b,i) for s in HARD[:1] for b in [0,3,4] for i in range(len(test_grid(s)))]
    assert len(jobs)==9
    t=time.time()
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:
        for n,f in enumerate(cf.as_completed([pool.submit(test,j) for j in jobs]),1):
            f.result()
            if n%5==0 or n in (1,len(jobs)):print(n,len(jobs),round(time.time()-t),flush=True)
if __name__=='__main__':main()
