"""Paired height-only simulator intervention. Change the empty-leg clearance request and
coarse DEM profile together, restore both at B; keep load, speeds and safety gate unchanged.
"""
from bank import *
CANDIDATES={'A0055_S0021':[25.,25.,13.5,82.],'A0034_S0148':[28.,28.,13.5,72.],
  'A0061_S0057':[32.,32.,13.5,82.],'A0023_S0006':[40.21,38.71,9.,78.]}
def execute(job):
    s,b,lower=job
    f=Path('raw/altitude_split')/f'{s}_{b}_{lower}.json'
    if f.is_file():return
    kw=case(s,b);seed=kw['seed']
    env=make_zhushan_env_v26(eg.ZhushanSlingEnv,**kw)
    env.reset(seed=seed)
    h,hm,v,m=CANDIDATES[s]
    front=max(20.,h-lower)
    back,_=build_continuous_waypoints_from_policy(env,float(env.d_m),h,0.)
    out,_=build_continuous_waypoints_from_policy(env,float(env.d_m),front,0.)
    pol=make_climb_energy_aware_policy(env,m,v,hm,back,max(0.,h-30.),97.,19.)
    ctrl=pol.step_control;plan=pol.plan_next_lap
    track=[];changes=[];laps=[];prev=None
    def step(o):
        nonlocal prev
        r=ctrl(o);phase=o['phase']
        if phase in ('DESCEND_HOOK_B','LIFT_OFF_B','CLIMB_CRUISE_TO_A'):env._v_cruise_active=v
        if prev!=phase:
            if phase in ('TAKEOFF_A','RECLIMB_A','CRUISE_TO_B'):
                if lower:
                    env.set_live_params(h_margin_m=max(20.,hm-lower))
                    env._custom_waypoints_xyz=list(out)
            elif phase in ('DESCEND_HOOK_B','LIFT_OFF_B','CLIMB_CRUISE_TO_A'):
                if lower:
                    env.set_live_params(h_margin_m=hm)
                    env._custom_waypoints_xyz=list(back)
            prev=phase
            changes.append([phase,float(o['t_s']),float(o['soc_pct']),float(env._h_out_active),float(env._h_in_active)])
        if phase=='CLIMB_CRUISE_TO_A':
            assert abs(env._h_in_active-(hm+2))<1e-5 and env._v_cruise_active==v
        if phase=='CRUISE_TO_B':
            assert abs(env._h_out_active-max(20.,hm-lower))<1e-5 and env._v_cruise_active==13.7
        if phase in ('CRUISE_TO_B','CLIMB_CRUISE_TO_A') and (not track or o['t_s']-track[-1][0]>=.5-1e-6):
            track.append([round(float(o['t_s']),3),phase,round(float(o['uav_pos'][0]),3),round(float(o['uav_pos'][2]),3),
               round(float(o['radar_obs_m']),3),bool(o['radar_locked']),round(float(o['soc_pct']),3)])
        return r
    def decide(o):
        r=plan(o)
        laps.append([r['action'],float(o['soc_pct'])])
        return r
    pol.step_control=step;pol.plan_next_lap=decide
    raw=env.run_episode(pol,telemetry_hz=1.,seed=seed)
    assert not env.god_view_lookahead and env.pad_echo_bias_m is None
    events=[q for q in env._episode_events if q['severity']=='violation' or q['type']=='OVERLOAD_PUTDOWN_ABORT']
    a=dict(site=s,b=b,seed=seed,lower=lower,original=CANDIDATES[s],out_profile=front,out_margin=max(20.,hm-lower),
        loaded_profile=h,loaded_margin=hm+2,changes=changes,laps_log=laps,trace=track,dt=env._dt,events=events,**compute_accounting(raw))
    tmp=f.with_suffix('.part');tmp.write_text(json.dumps(a,allow_nan=False));tmp.replace(f)
if __name__=='__main__':
    Path('raw/altitude_split').mkdir(exist_ok=True)
    jobs=[(s,b,k) for s in CANDIDATES for b in (0,3,4) for k in (0,4,8) if not(s=='A0055_S0021' and k==8)]
    jobs.sort(key=lambda j:j[0]!='A0023_S0006')
    w=int(os.getenv('N_WORKERS','10'));t=time.time()
    print(len(jobs),w,flush=True)
    with cf.ProcessPoolExecutor(max_workers=w) as pool:
        for n,f in enumerate(cf.as_completed([pool.submit(execute,j) for j in jobs]),1):
            f.result();print(n,len(jobs),round(time.time()-t),flush=True)
