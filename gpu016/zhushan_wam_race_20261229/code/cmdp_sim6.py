"""Development pilot, same four V5 sites and same one seed per site.
Truth is recorded into a separate trace after control and never passed to the policy."""
from bank import *
from cmdp_split import make_env
from cmdp_receipt6 import Resource
from cmdp_arrival6 import build
from cmdp_finance import turnover
import hz_actuator as act
from cmdp_joint4 import SITES,MODES
OUT=Path('cmdp_race6')
GO='CRUISE_TO_B';BACK='CLIMB_CRUISE_TO_A'
def execute(job):
    site,mode=job
    assert site in SITES and mode in MODES and mode!='static'
    arm='glide'
    Controller=build(arm,floor_limit="lead")
    file=OUT/f'{site}_{mode}.json'
    if file.exists():return file.name
    seed=9010201+list(SITES).index(site)
    kw=dict(site=site,seed=seed,start_soc_pct=97.,wind_ms=2.6,wind_dir_deg=45.,gust_amp_ms=.7,
        bundle_mass_sigma_kg=3.5,alt_limit_regime='empirical_t100s_2026_gen3',god_view_lookahead=False)
    env=make_env(**kw);env.reset(seed=seed)
    h,v,m=SITES[site];d=float(env.d_m);dz=float(env.dh_m)
    assert env.control_hz==20 and env._n_substeps==25 and env._config.sling_length_m==12.
    terrain=[(x,sample_coarse_30m_bare_dem(env,x,0.)) for x in np.linspace(0,d,51)]
    w,_=build_continuous_waypoints_from_policy(env,d,h,0.)
    # Keep the identical XY route. Reflect only onboard coarse geometry in the
    # descent profile; a distant nearest knot otherwise blocks the descent.
    descending=[(x,y,min(z,float(np.interp(x,*np.array(terrain).T))+h)) for x,y,z in w] if (arm!="original" or dz>120) and dz/d>.15 else w
    pol=make_climb_energy_aware_policy(env,m,v,h,w,max(0.,h-30.),97.,19.)
    ctrl=pol.step_control;decl=pol.plan_next_lap
    planner=Controller(site,mode,d,dz,h,v,terrain)
    resource=Resource(d,dz,v,h,m)
    entry_speed=2.5 if arm in ('launch','glide') and dz/d>.30 else v
    start=time.perf_counter()
    legs=[];ends=[];phases=[];fore=[];history=[];ramp=goal=phase=None
    ticks=0;loaded_ticks=0;mass=m
    releases=[]
    def step(o):
        nonlocal phase,ramp,goal,ticks,loaded_ticks
        ret=ctrl(o);p=o['phase'];t=float(o['t_s'])
        resource.observe(p,t,o["tension_N"])
        ticks+=1;loaded_ticks+=int(o['is_loaded'])
        changed=phase!=p
        if changed:
            phases.append([p,t])
            if phase in (GO,BACK) and planner:
                legs[-1]['exit']=t
                act.apply(env,phase==BACK,w,h,0.,v)
            phase=p
        if p in ('DESCEND_HOOK_B','LIFT_OFF_B',BACK):env._v_cruise_active=entry_speed
        if p not in (GO,BACK) or planner is None:return ret
        loaded=p==BACK
        if changed:
            legs.append(dict(loaded=loaded,entry=t,lap=int(o['lap']),ticks=0,commands=[],exit=None))
            history.clear();goal=(0.,entry_speed if loaded else 13.7);ramp=act.Ramp(*goal,.8)
        leg=legs[-1];leg['ticks']+=1
        x,y,alt=map(float,o['uav_pos'])
        due=leg['entry']+len(leg['commands'])
        row=[t,x,alt,o['soc_pct'],o['uav_vel'][2],np.linalg.norm(o['uav_vel'][:2]),o['radar_obs_m'],o['radar_locked'],
             sample_coarse_30m_bare_dem(env,x,y) if t+1e-7>=due else 0.,o['uav_roll_rad'],o['uav_pitch_rad'],
             o['swing_deg'],o['tension_N'],o['power_kw']]
        history.append(list(map(float,row)))
        if t+1.e-7>=due:
            assert abs(t-due)<.05001,(due,t)
            goal,log=planner.decide(history,loaded,mass,goal)
            ramp.target(t,*goal);log.update(clock=due,ticks=0)
            leg['commands'].append(log);fore.append(log)
        u=ramp.at(t);actual=act.apply(env,loaded,descending if loaded else w,h,*u)
        assert max(abs(a-b) for a,b in zip(actual,u))<1.e-5
        log=leg['commands'][-1];log['ticks']+=1;log['readback']=actual
        return ret
    def end(o):
        nonlocal mass
        # Isolated scoring, no downstream access to releases.
        tip,tilt,contact=env._compute_bundle_tip_clearance()
        releases.append(dict(t=o['total_flight_s'],kg=o['last_lap_stats']['payload_kg'],tip_m=tip,contact=contact))
        r=decl(o);t,wh,soc=map(float,(o['total_flight_s'],o['total_energy_Wh'],o['soc_pct']))
        base=r['action'];extra={}
        if planner:
            observed=list(resource.recent)
            extra=resource.settle(t,wh,soc,mass,fore,o['last_lap_stats']['payload_kg']);fore.clear()
            mass=extra['payload_kg'];r.update(action=extra['action'],payload_kg=mass)
        ends.append(dict(t=t,wh=wh,soc=soc,stock=base,tension_history=observed,plan=extra,chosen=r['action']))
        return r
    pol.step_control=step;pol.plan_next_lap=end
    raw=env.run_episode(pol,telemetry_hz=1.,seed=seed)
    assert not env.god_view_lookahead and env.pad_echo_bias_m is None
    a=compute_accounting(raw)
    finance={s:turnover(raw['total_payload_kg'],raw['total_flight_s'],raw['total_energy_Wh'],s) for s in ['primary','bottleneck','fast_charge','grid','b3']}
    out=dict(arm=arm,release=releases,entry_speed=entry_speed,conditions=kw,physics=SHA,site=site,mode=mode,initial=[h,v,m],seed=seed,d=d,dz=dz,legs=legs,decisions=ends,phases=phases,
        finance=finance,wh=raw['total_energy_Wh'],seconds=raw['total_flight_s'],kg=raw['total_payload_kg'],soc=raw['final_soc_pct'] if 'final_soc_pct' in raw else raw['end_soc_pct'],
        clearance=raw['min_canopy_clearance_m'],swing=raw['loaded_max_swing_deg'],ticks=ticks,loaded_ticks=loaded_ticks,
        n_tension=raw['n_tension_over_rated'],control_hz=env.control_hz,dt=env._dt,substeps=env._n_substeps,
        success=bool(raw['success']),wall=time.perf_counter()-start,**a)
    tmp=file.with_suffix('.part')
    tmp.write_text(json.dumps(out,allow_nan=False))
    tmp.replace(file)
    env.close()
    return file.name
