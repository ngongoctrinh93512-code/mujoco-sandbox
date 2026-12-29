"""Observe executed motion on training case 0. Stop before deciding to continue."""
from boost_sim import *
class Done(Exception):pass
def capture(job):
    s,i=job;dest=Path('raw/irl_cal')/f'{s}_{i}.json'
    if dest.is_file():return
    args=case(s,0);seed=args['seed']
    env=make_zhushan_env_v26(eg.ZhushanSlingEnv,**args)
    env.reset(seed=seed)
    h,hm,v,kg=(MENU+EXTRA+NEW+FAST+H.get(s,[]))[i]
    w,_=build_continuous_waypoints_from_policy(env,float(env.d_m),h,0.)
    pol=make_climb_energy_aware_policy(env,kg,v,hm,w,max(0.,h-30.),97.,19.)
    control=pol.step_control; track=[]
    def step(o):
        r=control(o);phase=o['phase']
        if phase in ('DESCEND_HOOK_B','LIFT_OFF_B','CLIMB_CRUISE_TO_A'):env._v_cruise_active=v
        if not track or o['t_s']-track[-1][0]>=.19999:
            track.append([round(float(q),4) for q in [o['t_s'],*o['uav_pos'],o['tension_N']/9.80665,o['soc_pct']]])
        return r
    def stop(*a,**kw):raise Done()
    pol.step_control=step;pol.plan_next_lap=stop
    try:env.run_episode(pol,telemetry_hz=1.,seed=seed)
    except Done:pass
    result=dict(site=s,i=i,seed=seed,h=h,hm=hm,v=v,kg=kg,track=track)
    tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(dest)
if __name__=='__main__':
    Path('raw/irl_cal').mkdir(parents=True,exist_ok=True)
    todo=json.load(open('code/irl_calibrate.json'));t=time.time()
    with cf.ProcessPoolExecutor(int(os.getenv('N_WORKERS','10'))) as ex:
        for k,f in enumerate(cf.as_completed([ex.submit(capture,j) for j in todo]),1):
            f.result()
            if k%20==0 or k==1 or k==len(todo):print(k,len(todo),round(time.time()-t,2),flush=True)
