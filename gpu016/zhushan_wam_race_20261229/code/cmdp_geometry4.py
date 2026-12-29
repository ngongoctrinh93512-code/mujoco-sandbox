"""Measure only development targets of the frozen simulator, never deployment features."""
from cmdp_develop import *
OUT=Path('cmdp_geometry4')
def label(job):
    s,k=job
    ref=json.loads((DIR/f'{s}_{k}.json').read_text())
    dest=OUT/f'{s}_{k}.npz'
    if dest.exists():return
    kw=case(s,[0,3,4,1,5,2][k]);kw['seed']+=74000000
    seed=kw['seed'];assert seed==ref['seed'] and s in SITES
    env=make_zhushan_env_v26(eg.ZhushanSlingEnv,**kw);env.reset(seed=seed)
    h,v,m=parameters(s,k);d=env.d_m
    w,_=build_continuous_waypoints_from_policy(env,d,h,0.)
    pol=make_climb_energy_aware_policy(env,m,v,h,w,max(0.,h-30.),97.,19.)
    ctrl=pol.step_control
    phase=None;legs=[]
    def step(o):
        nonlocal phase
        r=ctrl(o);p=o['phase'];t=float(o['t_s'])
        if p in ('DESCEND_HOOK_B','LIFT_OFF_B',BACK):env._v_cruise_active=v
        if p!=phase:
            phase=p
            if p in (GO,BACK):legs.append([])
        if p in (GO,BACK):
            # At observation time t, the preceding integrated control tick has completed.
            legs[-1].append([t,env._last_canopy_clearance_m,env._last_canopy_h_m,
                              float(o['swing_deg']),float(o['tension_N']),env._total_energy_wh])
        return r
    pol.step_control=step
    raw=env.run_episode(pol,telemetry_hz=1.,seed=seed)
    assert not env.god_view_lookahead and env.pad_echo_bias_m is None
    assert len(legs)==len(ref['legs']) and abs(raw['total_energy_Wh']-ref['wh'])<1.e-8
    assert compute_accounting(raw)['min_canopy_clr_m']==ref['min_canopy_clr_m']
    with np.load('cmdp_forecast/wh_dev.npz') as z:
        ids=np.flatnonzero(z['group']==seed);indices={round(z['t'][i],3):i for i in ids}
        labels=[];trace=[]
        for j,rows in enumerate(legs):
            a=np.array(rows)
            for i in range(0,len(rows),20):
                key=round(a[i,0],3)
                if key not in indices:continue
                r=indices.pop(key)
                assert i+160<len(rows) and int(z['lap'][r])==j//2
                assert abs(a[i+160,5]-a[i,5]-z['wh'][r,2])<1.e-5
                lab=[]
                for dur in (3,5,8):
                    q=a[i+1:i+1+dur*20]
                    minclr=q[:,1].min()
                    valid=q[:,2]>.5
                    lab.append([minclr,q[valid,1].min() if valid.any() else np.nan,
                        q[:,3].max(),q[:,4].max(),(q[:,1].argmin()+1)/20.])
                labels.append(lab);trace.append(r)
        assert not indices
    tmp=dest.with_suffix('.part.npz')
    np.savez_compressed(tmp,idx=np.array(trace),labels=np.array(labels),seed=seed)
    tmp.replace(dest);env.close()
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    t=time.time()
    jobs=[(s,k) for k in range(6) for s in SITES]
    with cf.ProcessPoolExecutor(int(os.getenv('N_WORKERS','10'))) as pool:
        for n,fut in enumerate(cf.as_completed([pool.submit(label,j) for j in jobs])):
            fut.result();print(n+1,len(jobs),time.time()-t,flush=True)
    print('DONE')

