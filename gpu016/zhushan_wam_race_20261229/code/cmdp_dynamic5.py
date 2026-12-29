"""Dynamic development demonstrations only. No evaluation sites or seeds.
Truth is recorded into a separate trace after control and never passed to the policy."""
from cmdp_states import ego14,canonical
from cmdp_recovery4 import controller
from bank import *
from cmdp_split import make_env,PILOT
Controller=controller("brake")
from cmdp_resource2 import Resource
from cmdp_finance import turnover
import hz_actuator as act
SITES={
'A0009_S0026':[(31,12.5,82),(30,11,76),(33,13,85),(31,12,81),(32,11.5,78),(32,12.5,84)],
'A0034_S0081':[(35,10.5,82),(32,10,72),(34,11,78),(35,10,80),(33,10,74),(34,11,77)],
'A0058_S0132':[(36,8,55),(33,9,72),(35,7.5,50),(36,8,54),(34,9,73),(36,7.5,51)]}
OUT=Path('cmdp_dynamic5')
GO='CRUISE_TO_B';BACK='CLIMB_CRUISE_TO_A'
def execute(job):
    site,k=job
    assert site in SITES and 0<=k<6
    mode='sensors'
    file=OUT/f'{site}_{k}.json'
    target=file.with_suffix('.npz')
    if file.exists() and target.exists():return file.name
    kw=case(site,[0,3,4,1,5,2][k]);kw['seed']+=84000000
    seed=kw['seed']
    stream=[];inputs=[]
    env=make_env(**kw);env.reset(seed=seed)
    h,v,m=map(float,SITES[site][k]);d=float(env.d_m);dz=float(env.dh_m)
    assert env.control_hz==20 and env._n_substeps==25 and env._config.sling_length_m==12.
    terrain=[(x,sample_coarse_30m_bare_dem(env,x,0.)) for x in np.linspace(0,d,51)]
    w,_=build_continuous_waypoints_from_policy(env,d,h,0.)
    # Keep the identical XY route. Reflect only onboard coarse geometry in the
    # descent profile; a distant nearest knot otherwise blocks the descent.
    descending=[(x,y,min(z,float(np.interp(x,*np.array(terrain).T))+h)) for x,y,z in w] if dz>120 and dz/d>.15 else w
    pol=make_climb_energy_aware_policy(env,m,v,h,w,max(0.,h-30.),97.,19.)
    ctrl=pol.step_control;decl=pol.plan_next_lap
    planner=None if mode=='static' else Controller(site,mode,d,dz,h,v,terrain)
    resource=Resource(d,dz,v,h,m)
    start=time.perf_counter()
    legs=[];ends=[];phases=[];fore=[];history=[];ramp=goal=phase=None
    ticks=0;loaded_ticks=0;mass=m
    def step(o):
        nonlocal phase,ramp,goal,ticks,loaded_ticks
        ret=ctrl(o);p=o['phase'];t=float(o['t_s'])
        ticks+=1;loaded_ticks+=int(o['is_loaded'])
        changed=phase!=p
        if changed:
            phases.append([p,t])
            if phase in (GO,BACK) and planner:
                legs[-1]['exit']=t
                act.apply(env,phase==BACK,w,h,0.,v)
            phase=p
        if p in ('DESCEND_HOOK_B','LIFT_OFF_B',BACK):env._v_cruise_active=v
        if p not in (GO,BACK) or planner is None:return ret
        loaded=p==BACK
        if changed:
            legs.append(dict(loaded=loaded,entry=t,lap=int(o['lap']),ticks=0,commands=[],exit=None))
            history.clear();goal=(0.,v if loaded else 13.7);ramp=act.Ramp(*goal,.8)
        leg=legs[-1];leg['ticks']+=1
        x,y,alt=map(float,o['uav_pos'])
        due=leg['entry']+len(leg['commands'])
        row=[t,x,alt,o['soc_pct'],o['uav_vel'][2],np.linalg.norm(o['uav_vel'][:2]),o['radar_obs_m'],o['radar_locked'],
             sample_coarse_30m_bare_dem(env,x,y) if t+1e-7>=due else 0.,o['uav_roll_rad'],o['uav_pitch_rad'],
             o['swing_deg'],o['tension_N'],o['power_kw']]
        history.append(list(map(float,row)))
        if t+1.e-7>=due:
            assert abs(t-due)<.05001,(due,t)
            e=ego14(history[-1],dict(mass=mass,loaded=loaded,rad0=history[max(0,len(history)-161)][6],
                ten_std=np.std([history[max(0,len(history)-1-j*10)][12] for j in range(5)])))
            previous=canonical(d,x,terrain,loaded,mass,h+goal[0],goal[1])
            goal,log=planner.decide(history,loaded,mass,goal)
            issued=canonical(d,x,terrain,loaded,mass,h+goal[0],goal[1])
            inputs.append((len(stream),t,e,previous,issued,log['bin'],len(legs),leg['lap'],row[-1]))
            ramp.target(t,*goal);log.update(clock=due,ticks=0)
            leg['commands'].append(log);fore.append(log)
        u=ramp.at(t);actual=act.apply(env,loaded,descending if loaded else w,h,*u)
        assert max(abs(a-b) for a,b in zip(actual,u))<1.e-5
        log=leg['commands'][-1];log['ticks']+=1;log['readback']=actual
        # Labels are isolated from planner and resource inputs.
        stream.append([t,len(legs),env._total_energy_wh,env._last_canopy_clearance_m,
            o['swing_deg'],o['tension_N'],env._ground_z(x,y)+env._effective_canopy_h(x,y)-sample_coarse_30m_bare_dem(env,x,y)])
        return ret
    def end(o):
        nonlocal mass
        r=decl(o);t,wh,soc=map(float,(o['total_flight_s'],o['total_energy_Wh'],o['soc_pct']))
        base=r['action'];extra={}
        if planner:
            extra=resource.plan(t,wh,soc,mass,fore);fore.clear()
            mass=extra['payload_kg'];r.update(action=extra['action'],payload_kg=mass)
        ends.append(dict(t=t,wh=wh,soc=soc,stock=base,plan=extra,chosen=r['action']))
        return r
    pol.step_control=step;pol.plan_next_lap=end
    raw=env.run_episode(pol,telemetry_hz=1.,seed=seed)
    assert not env.god_view_lookahead and env.pad_echo_bias_m is None
    a=compute_accounting(raw)
    finance={s:turnover(raw['total_payload_kg'],raw['total_flight_s'],raw['total_energy_Wh'],s) for s in ['primary','bottleneck','fast_charge','grid','b3']}
    out=dict(k=k,conditions=kw,physics=SHA,site=site,mode=mode,initial=[h,v,m],seed=seed,d=d,dz=dz,legs=legs,decisions=ends,phases=phases,
        finance=finance,wh=raw['total_energy_Wh'],seconds=raw['total_flight_s'],kg=raw['total_payload_kg'],soc=raw['final_soc_pct'] if 'final_soc_pct' in raw else raw['end_soc_pct'],
        clearance=raw['min_canopy_clearance_m'],swing=raw['loaded_max_swing_deg'],ticks=ticks,loaded_ticks=loaded_ticks,
        n_tension=raw['n_tension_over_rated'],control_hz=env.control_hz,dt=env._dt,substeps=env._n_substeps,
        success=bool(raw['success']),wall=time.perf_counter()-start,**a)
    samples=[]
    arr=np.asarray(stream,float)
    for i,t,e,pre,plan,b,leg,lap,power in inputs:
        if i+160>=len(arr) or arr[i+160,1]!=leg:continue
        assert abs(arr[i+160,0]-t-8)<1.e-5
        line=dict(site=site,group=seed,cal=k>=3,k=k,leg='back' if e[2] else 'out',bin_id=b,lap=lap,
            t=t,ego=e,act=plan,previous=pre,power_kw=power)
        vals=[]
        for horizon in [60,100,160]:
            a=arr[i+1:i+1+horizon]
            vals.append([a[-1,2]-arr[i,2],a[:,3].min(),*a[:,4:].max(0)])
        line.update(zip(('wh','clearance','swing','tension','canopy'),np.array(vals).T))
        samples.append(line)
    assert samples
    data={name:np.array([r[name] for r in samples]) for name in samples[0]}
    assert all(np.isfinite(v).all() for v in data.values() if v.dtype.kind=='f')
    np.savez_compressed(target,**data)
    tmp=file.with_suffix('.part');tmp.write_text(json.dumps(out,allow_nan=False));tmp.replace(file)
    env.close()
    return file.name,len(samples),out['laps'],out['success']
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    jobs=[(s,k) for k in (0,3,1,4,2,5) for s in reversed(SITES)]
    start=time.time()
    with cf.ProcessPoolExecutor(int(os.getenv('N_WORKERS','10'))) as pool:
        for i,r in enumerate(cf.as_completed([pool.submit(execute,j) for j in jobs])):
            print(i+1,len(jobs),r.result(),round(time.time()-start,1),flush=True)
    records=[dict(np.load(OUT/f'{s}_{k}.npz')) for s,k in sorted(jobs)]
    data={key:np.concatenate([r[key] for r in records]) for key in records[0]}
    assert len(set(data['group']))==18
    np.savez_compressed(OUT/'data.npz',**data)
    print('DONE',len(data['t']),flush=True)
