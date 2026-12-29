"""CPU replay of locked commands. Post-step truth is recorded for diagnosis only."""
from bank import *
from cmdp_split import make_env, PILOT
from collections import Counter
import hz_actuator as act
import csv

GO='CRUISE_TO_B'
BACK='CLIMB_CRUISE_TO_A'
OUT=Path('cmdp_prediction')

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
    saved=json.loads((Path('cmdp_guard')/(stem+'.json')).read_text())
    assert saved['physics']==SHA and (site,mode)==(saved['site'],saved['mode'])
    h,v,m=saved['initial']
    seed=saved['seed']
    env=make_env(**saved['conditions'])
    env.reset(seed=seed)
    w,_=build_continuous_waypoints_from_policy(env,float(env.d_m),h,0.)
    from cmdp_states import canonical,ego14
    from cmdp_forecast import Forecast
    sensor=Forecast(mode='sensors')
    hist=[];review=[];intervals=[]
    d=float(env.d_m);dz=float(env.dh_m)
    terrain=[(a,sample_coarse_30m_bare_dem(env,a,0.)) for a in np.linspace(0,d,51)]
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
        if changed:
            hist.clear()
            intervals.append([])
        lt+=1
        x,y,z=map(float,o['uav_pos'])
        dem=sample_coarse_30m_bare_dem(env,x,y)
        row=list(map(float,[t,x,z,o['soc_pct'],o['uav_vel'][2],np.linalg.norm(o['uav_vel'][:2]),o['radar_obs_m'],o['radar_locked'],dem,o['uav_roll_rad'],o['uav_pitch_rad'],o['swing_deg'],o['tension_N'],o['power_kw']]))
        hist.append(row)
        # Labels never feed the frozen action replay.
        intervals[-1].append([t,env._ground_z(x,y)+env._effective_canopy_h(x,y)-dem,row[11],env._total_energy_wh])
        if t+1e-7>=legs[k]['entry']+n:
            command=legs[k]['commands'][n]
            assert command['t']==t and command['clock']==legs[k]['entry']+n
            ego=ego14(row,dict(mass=command['mass'],loaded=loaded,rad0=hist[max(0,len(hist)-161)][6],ten_std=np.std([hist[max(0,len(hist)-1-j*10)][12] for j in range(5)])))
            a=canonical(d,x,terrain,loaded,command['mass'],h+command['dh'],command['v'])
            mu,up=sensor.predict(None,ego,a,row[-1])
            review.append((k,len(hist)-1,command,mu,up))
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
    pol.step_control=step
    pol.plan_next_lap=end
    raw=env.run_episode(pol,telemetry_hz=1.,seed=seed)
    results=dict(wh=raw['total_energy_Wh'],seconds=raw['total_flight_s'],kg=raw['total_payload_kg'],soc=raw['final_soc_pct'] if 'final_soc_pct' in raw else raw['end_soc_pct'],
        clearance=raw['min_canopy_clearance_m'],swing=raw['loaded_max_swing_deg'],ticks=ticks,loaded_ticks=loaded_ticks,
        n_tension=raw['n_tension_over_rated'],control_hz=env.control_hz,dt=env._dt,substeps=env._n_substeps,phases=phases,
        success=bool(raw['success']),**compute_accounting(raw))
    mismatch={q:[saved[q],u] for q,u in results.items() if saved[q]!=u}
    assert not mismatch,mismatch
    env.close()
    checks=[]
    for k,index,c,mu,up in review:
        r=np.asarray(intervals[k])
        if index+160>=len(r):continue
        for j,sec in enumerate([3,5,8]):
            u=r[index+2:index+20*sec+1:2]
            assert abs(u[-1,0]-r[index,0]-sec)<.001
            for col,(label,value) in enumerate(zip(['canopy','swing','wh'],[u[:,1].max(),u[:,2].max(),u[-1,3]-r[index,3]])):
                checks.append(dict(site=site,t=c['t'],loaded=int(c['loaded']),s=sec,label=label,observed=value,
                    wam=c['mean'][j][col],wam_upper=c['upper'][j][col],sensors=mu[j,col],sensors_upper=up[j,col]))
    with (OUT/(site+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(checks[0]))
        writer.writeheader();writer.writerows(checks)
    return site,len(checks)
if __name__=='__main__':
    from cmdp_guard import SITES
    OUT.mkdir(exist_ok=True)
    with cf.ProcessPoolExecutor(4) as pool:
        for v in cf.as_completed([pool.submit(replay,(s,'5B_full')) for s in SITES]):print(v.result(),flush=True)
    print('DONE')
