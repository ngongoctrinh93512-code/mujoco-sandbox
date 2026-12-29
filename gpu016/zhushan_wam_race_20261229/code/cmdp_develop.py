"""Train-only records from three known sites. Never import or expose labels at inference."""
from bank import *
from canonical_io_v26 import action_to_tokens_16x7_canonical
from hz_policy import policy_context
from hz_actuator import apply
import math
SITES=['A0009_S0026','A0034_S0081','A0058_S0132']
DIR=Path('cmdp_dev')
GO='CRUISE_TO_B';BACK='CLIMB_CRUISE_TO_A'
def parameters(s,k):
    h,v,kg={'A0009_S0026':(31.,12.5,82.),'A0034_S0081':(35.,10.5,82.),'A0058_S0132':(36.,6.,78.)}[s]
    delta,vel,m=[(0,0,0),(2,-1,-4),(1,.5,3),(0,0,-2),(1,-.5,0),(2,0,2)][k]
    return h+delta,v+vel,kg+m
def sample(job):
    s,k=job
    f=DIR/f'{s}_{k}.json'
    if f.exists():return
    kw=case(s,[0,3,4,1,5,2][k]);kw['seed']+=74000000
    seed=kw['seed'];env=make_zhushan_env_v26(eg.ZhushanSlingEnv,**kw);env.reset(seed=seed)
    h,v,m=parameters(s,k)
    d=float(env.d_m)
    w,_=build_continuous_waypoints_from_policy(env,d,h,0.)
    pol=make_climb_energy_aware_policy(env,m,v,h,w,max(0.,h-30.),97.,19.)
    ctrl=pol.step_control;dec=pol.plan_next_lap
    state=[];legs=[];laps=[];times=[];ph=None
    def step(o):
        nonlocal ph
        r=ctrl(o);p=o['phase'];t=float(o['t_s'])
        if p in ('DESCEND_HOOK_B','LIFT_OFF_B',BACK):env._v_cruise_active=v
        if ph!=p:
            times.append([p,t]);ph=p
            if p in (GO,BACK):legs.append(dict(loaded=p==BACK,entry=t,samples=[]))
        if p in (GO,BACK):
            leg=legs[-1]
            z=leg['samples']
            if not z or t-z[-1][0]>=.099999:
                x,y,alt=map(float,o['uav_pos'])
                # Training labels are collected AFTER the frozen controller, never passed to it.
                dem=sample_coarse_30m_bare_dem(env,x,y)
                obstacle=env._ground_z(x,y)+env._effective_canopy_h(x,y)-dem
                z.append(list(map(float,[t,x,alt,o['soc_pct'],o['uav_vel'][2],np.linalg.norm(o['uav_vel'][:2]),
                    o['radar_obs_m'],o['radar_locked'],dem,o['uav_roll_rad'],o['uav_pitch_rad'],o['swing_deg'],
                    o['tension_N'],env._total_energy_wh,obstacle,o['power_kw']])))
        return r
    def nextlap(o):
        r=dec(o);laps.append([float(o['total_flight_s']),float(o['total_energy_Wh']),float(o['soc_pct']),r['action']])
        return r
    pol.step_control=step;pol.plan_next_lap=nextlap
    raw=env.run_episode(pol,telemetry_hz=1.,seed=seed)
    assert not env.god_view_lookahead and env.pad_echo_bias_m is None
    out=dict(site=s,k=k,seed=seed,d=d,h=h,v=v,m=m,legs=legs,decision=laps,phases=times,seconds=raw['total_flight_s'],
        wh=raw['total_energy_Wh'],n_tension=raw['n_tension_over_rated'],**compute_accounting(raw))
    tmp=f.with_suffix('.part');tmp.write_text(json.dumps(out,allow_nan=False));tmp.replace(f)
    env.close()
if __name__=='__main__':
    DIR.mkdir(exist_ok=True)
    t=time.time()
    jobs=[(s,k) for k in range(6) for s in SITES]
    with cf.ProcessPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as ex:
        for n,f in enumerate(cf.as_completed([ex.submit(sample,x) for x in jobs]),1):
            f.result();print(n,len(jobs),time.time()-t,flush=True)
    print('DONE',flush=True)
