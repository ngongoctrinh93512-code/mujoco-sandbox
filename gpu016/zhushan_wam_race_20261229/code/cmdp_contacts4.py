"""CPU replay of locked commands. Post-step truth is recorded for diagnosis only."""
from bank import *
from cmdp_split import make_env, PILOT
from collections import Counter
import hz_actuator as act
import csv

GO='CRUISE_TO_B'
BACK='CLIMB_CRUISE_TO_A'
OUT=Path('cmdp_contacts4')

def spans(items, typ, key):
    result=[]
    for e in items:
        if result and (result[-1]['lap'],result[-1]['phase'])==(e['lap'],e['phase']) and e['t_s']-result[-1]['last']<=.051:
            band=result[-1]
        else:
            band=dict(type=typ,lap=e['lap'],phase=e['phase'],first=e['t_s'],last=e['t_s'],ticks=0,worst=e)
            result.append(band)
        band['last']=e['t_s']
        band['ticks']+=1
        if key(e)<key(band['worst']): band['worst']=e
    return result

def replay(job):
    site,mode=job
    stem=site+'_'+mode
    saved=json.loads((Path('cmdp_joint4')/(stem+'.json')).read_text())
    assert saved['physics']==SHA and (site,mode)==(saved['site'],saved['mode'])
    h,v,m=saved['initial']
    seed=saved['seed']
    env=make_env(**saved['conditions'])
    env.reset(seed=seed)
    w,_=build_continuous_waypoints_from_policy(env,float(env.d_m),h,0.)
    d=env.d_m;dz=env.dh_m
    terrain=[(x,sample_coarse_30m_bare_dem(env,x,0.)) for x in np.linspace(0,d,51)]
    descending=[(x,y,min(z,float(np.interp(x,*np.array(terrain).T))+h)) for x,y,z in w] if dz>120 and dz/d>.15 else w
    pol=make_climb_energy_aware_policy(env,m,v,h,w,max(0.,h-30.),97.,19.)
    ctrl=pol.step_control
    decl=pol.plan_next_lap
    phase=ramp=command=None
    phases=[]
    k=-1
    n=i=lt=ct=ticks=loaded_ticks=0
    controlled=mode!='static'
    legs=saved['legs']
    def step(o):
        nonlocal phase,ramp,command,k,n,lt,ct,ticks,loaded_ticks
        ret=ctrl(o)
        p=o['phase']
        t=float(o['t_s'])
        ticks+=1
        loaded_ticks+=int(o['is_loaded'])
        changed=phase!=p
        if changed:
            phases.append([p,t])
            if phase in (GO,BACK) and controlled:
                assert legs[k]['exit']==t and legs[k]['ticks']==lt and n==len(legs[k]['commands'])
                act.apply(env,phase==BACK,w,h,0.,v)
            phase=p
            command=None
        if p in ('DESCEND_HOOK_B','LIFT_OFF_B',BACK): env._v_cruise_active=v
        if p not in (GO,BACK) or not controlled: return ret
        loaded=p==BACK
        if changed:
            k+=1
            n=lt=0
            ramp=act.Ramp(0.,v if loaded else 13.7,.8)
            assert (legs[k]['entry'],legs[k]['loaded'],legs[k]['lap'])==(t,loaded,int(o['lap']))
        lt+=1
        if t+1e-7>=legs[k]['entry']+n:
            command=legs[k]['commands'][n]
            assert command['t']==t and command['clock']==legs[k]['entry']+n
            n+=1
            ct=0
            ramp.target(t,command['dh'],command['v'])
        u=ramp.at(t)
        actual=act.apply(env,loaded,descending if loaded else w,h,*u)
        assert max(abs(a-b) for a,b in zip(actual,u))<1.e-5
        ct+=1
        assert ct<=command['ticks']
        if ct==command['ticks']: assert list(actual)==command['readback']
        return ret
    def end(o):
        nonlocal i
        r=decl(o)
        e=saved['decisions'][i]
        i+=1
        assert e['stock']==r['action']
        assert [e['t'],e['wh'],e['soc']]==list(map(float,(o['total_flight_s'],o['total_energy_Wh'],o['soc_pct'])))
        if controlled:r.update(action=e['chosen'],payload_kg=e['plan']['payload_kg'])
        return r
    trace=[]
    observe=env._update_canopy_safety_post_step
    def measurement(uav_pos_end,*args,**kwargs):
        res=observe(uav_pos_end,*args,**kwargs)
        if env._phase not in (GO,BACK) or env._last_canopy_h_m<=.5:return res
        ux,uy,uz=map(float,uav_pos_end)
        zg=env._ground_z(ux,uy)
        cu=uz-zg-env._effective_canopy_h(ux,uy)
        clr=env._last_canopy_clearance_m
        part='bundle' if env._is_loaded else 'uav' if cu==clr else 'hook'
        xyz={'bundle':env._data.xpos[env._bundle_body_id],'hook':env._data.site_xpos[env._hook_tip_id],'uav':uav_pos_end}[part]
        x,y,z=map(float,xyz)
        row=dict(t_s=float(env._t_s),lap=int(max(1,env._lap_idx)),phase=env._phase,part=part,x=x,y=y,z=z,clr=clr,chm=env._last_canopy_h_m,
                 uav_x=ux,uav_y=uy,uav_z=uz,uav_agl=uz-zg,uav_clr=cu,previous_radar=float(env._last_radar_obs_m),
                 previous_lock=bool(env._last_radar_locked),active_v=float(env._v_cruise_active))
        for field in ('t','dh','v','required','remaining','rad','locked','vz','vxy','approach'):
            row['cmd_'+field]=command[field] if command else None
        trace.append(row)
        return res
    env._update_canopy_safety_post_step=measurement
    pol.step_control=step
    pol.plan_next_lap=end
    raw=env.run_episode(pol,telemetry_hz=1.,seed=seed)
    results=dict(wh=raw['total_energy_Wh'],seconds=raw['total_flight_s'],kg=raw['total_payload_kg'],soc=raw['final_soc_pct'] if 'final_soc_pct' in raw else raw['end_soc_pct'],
        clearance=raw['min_canopy_clearance_m'],swing=raw['loaded_max_swing_deg'],ticks=ticks,loaded_ticks=loaded_ticks,
        n_tension=raw['n_tension_over_rated'],control_hz=env.control_hz,dt=env._dt,substeps=env._n_substeps,phases=phases,
        success=bool(raw['success']),**compute_accounting(raw))
    mismatch={q:[saved[q],u] for q,u in results.items() if saved[q]!=u}
    events=[e for e in env._episode_events if e['severity']=='violation']
    counts=Counter(e['type'] for e in events)
    minima={}
    for e in trace:
        key=str(e['lap'])+'_'+e['phase']
        if key not in minima or e['clr']<minima[key]['clr']: minima[key]=e
    key=lambda e:e['clr']
    below=spans([e for e in trace if e['clr']<3.],'below_3m',key)
    contact=spans([e for e in trace if e['clr']<=0.],'nonpositive',key)
    bands=[]
    for typ in sorted(counts):
        bands.extend(spans([e for e in events if e['type']==typ],typ,lambda e: e['value'] if typ=='CANOPY_COLLISION' else -e['value']))
    env.close()
    assert not mismatch,mismatch
    assert min(trace,key=key)['clr']==saved['clearance']
    assert k+1==len(legs) and i==len(saved['decisions']) and len(events)==saved['violations']
    out=dict(site=site,mode=mode,physics=SHA,exact=True,commands=sum(len(l['commands']) for l in legs),results=results,counts=counts,
             minima=minima,below=below,contact=contact,violations=bands)
    (OUT/(stem+'.json')).write_text(json.dumps(out,indent=2,allow_nan=False))
    with (OUT/(stem+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(trace[0]))
        writer.writeheader()
        writer.writerows(trace)
    return stem,counts,[(q,round(e['t_s'],2),e['part'],round(e['clr'],3)) for q,e in minima.items()]

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    jobs=[(PILOT,m) for m in ('5B_full','sensors')]
    with cf.ProcessPoolExecutor(min(len(jobs),int(os.getenv('N_WORKERS','10')))) as pool:
        for f in cf.as_completed([pool.submit(replay,j) for j in jobs]):
            print(f.result(),flush=True)
