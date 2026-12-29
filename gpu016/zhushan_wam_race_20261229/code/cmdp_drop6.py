"""Replay archived development commands. Keep observed completed-lap
signals separate from the hidden outcome and from post-lap trajectory labels."""
from pathlib import Path
from bank import *
from cmdp_split import make_env
from cmdp_dynamic5 import GO,BACK,SITES
from hz_actuator import Ramp,apply
import traceback
D=Path('cmdp_drop6')
def job(pair):
    ref=json.loads(pair.read_text())
    site=ref['site'];mode=ref['mode'];dynamic=mode!='static'
    seed=ref['seed'];h,v,m=ref['initial']
    env=make_env(**ref['conditions']);env.reset(seed=seed)
    d=env.d_m;dz=env.dh_m
    w,_=build_continuous_waypoints_from_policy(env,d,h,0.)
    terrain=np.array([(x,sample_coarse_30m_bare_dem(env,x,0)) for x in np.linspace(0,d,51)]).T
    descent=[(x,y,min(z,float(np.interp(x,*terrain))+h)) for x,y,z in w] if dz>120 and dz/d>.15 else w
    policy=make_climb_energy_aware_policy(env,m,v,h,w,max(0.,h-30.),97.,19.)
    orig=policy.step_control;old=policy.plan_next_lap
    legs=iter(ref['legs']);ends=iter(ref['decisions'])
    phase=ramp=leg=prev=schedule=None
    n=0
    phases=[];records=[];last_stage=None;events=[]
    # Scoring only. The controller does not receive any of these fields.
    def audit(stage):
        tip,tilt,contact=env._compute_bundle_tip_clearance()
        pos,vel=env._get_body_pos_vel(env._bundle_body_id)
        pad=env._pad_A_pos
        events.append(dict(t=env._t_s,stage=stage,tip_m=tip,tilt=tilt,contact=contact,
            pad_delta_z=float(pos[2]-pad[2]),pad_delta_xy=float(np.linalg.norm(pos[:2]-pad[:2])),
            vz=float(vel[2]),tension_N=float(env._last_tension_N),locked=bool(env._last_radar_locked)))

    def step(o):
        nonlocal phase,ramp,n,leg,prev,schedule,last_stage
        ret=orig(o);p=o['phase'];t=float(o['t_s'])
        if p=='SETTLE_RELEASE_A':
            if last_stage!=env._settle_substage:
                last_stage=env._settle_substage
                audit(last_stage)
        else:last_stage=None
        if p in ('DESCEND_HOOK_B','LIFT_OFF_B',BACK):env._v_cruise_active=v
        loaded=p==BACK
        if phase!=p:
            if dynamic and phase in (GO,BACK):apply(env,phase==BACK,w,h,0.,v)
            phases.append(dict(phase=p,t=t,wh=float(env._total_energy_wh),soc=float(o['soc_pct'])))
            phase=p
            if dynamic and p in (GO,BACK):
                leg=next(legs);n=0;prev=(0.,v if loaded else 13.7);ramp=Ramp(*prev,.8)
                schedule=np.array([[c['dh'],c['v']] for c in leg['commands']])
                assert leg['entry']==t
        if not dynamic or p not in (GO,BACK):return ret
        path=descent if loaded else w
        if t+1.e-7>=leg['entry']+n:
            assert leg['commands'][n]['t']==t
            prev=tuple(schedule[n]);n+=1
            ramp.target(t,*prev)
        apply(env,loaded,path,h,*ramp.at(t))
        return ret
    def end(o):
        audit('credit')
        stats=o['last_lap_stats']
        assert stats and abs(o['payload_kg']-stats['payload_kg'])<1.e-6
        records.append(dict(t=o['total_flight_s'],wh=o['total_energy_Wh'],soc=o['soc_pct'],
            **{k:stats[k] for k in ['payload_kg','cmd_payload_kg','putdown_triggered','lap_energy_wh','lap_time_s',
               'loaded_max_swing_deg','max_tension_N','mean_loaded_tension_N','loaded_q_std_kg']}))
        a=old(o);r=next(ends)
        assert abs(o['total_energy_Wh']-r['wh'])<1.e-6
        if dynamic:a.update(action=r['chosen'],payload_kg=r['plan']['payload_kg'])
        return a
    policy.step_control=step;policy.plan_next_lap=end
    raw=env.run_episode(policy,telemetry_hz=1.,seed=seed)
    assert abs(raw['total_energy_Wh']-ref['wh'])<1.e-6
    assert abs(raw['total_payload_kg']-ref['kg'])<1.e-6
    assert abs(raw['total_flight_s']-ref['seconds'])<1.e-6
    assert len(records)==len(ref['decisions'])
    env.close()
    dest=D/pair.name
    tmp=dest.with_suffix('.part')
    tmp.write_text(json.dumps(dict(site=site,mode=mode,seed=seed,events=events,records=records,
        total_kg=raw['total_payload_kg'],energy=raw['total_energy_Wh'],seconds=raw['total_flight_s']),allow_nan=False))
    tmp.replace(dest)
    return pair.name,len(records),[round(e["tip_m"],2) for e in events if e["stage"]=="credit"]
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    jobs=sorted(Path("cmdp_race5").glob("*_*.json"))
    assert len(jobs)==24
    t=time.time()
    with cf.ProcessPoolExecutor(min(len(jobs),int(os.getenv('N_WORKERS','10')))) as pool:
        for i,q in enumerate(cf.as_completed([pool.submit(job,j) for j in jobs])):
            print(i+1,q.result(),round(time.time()-t,1),flush=True)
    print('DONE')
