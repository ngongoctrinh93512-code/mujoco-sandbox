"""Paired training rollouts. Only the outbound leg can receive a separate profile.
Use from the experiment root: N_WORKERS=10 python -Bu code/phase_sim.py
"""
from bank import *

DEST = Path('raw/phase_dev')
MENU_PATH = Path('code/phase_menu.json')
DEV_CASES = (0,3,4)
FRONT = ('TAKEOFF_A','RECLIMB_A','CRUISE_TO_B')
BACK = ('DESCEND_HOOK_B','LIFT_OFF_B','CLIMB_CRUISE_TO_A')


def rollout(s,a,b,row,kw,record=False):
    i,h_out,hm_out,h_back,hm_back,v_out,v_back,kg=row
    assert len(row)==8 and np.isfinite(row).all() and min(v_out,v_back,kg)>0
    if a==0:
        assert (h_out,hm_out,v_out)==(h_back,hm_back,13.7)
    seed=kw['seed']
    env=make_zhushan_env_v26(eg.ZhushanSlingEnv,**kw)
    env.reset(seed=seed)
    back,hb=build_continuous_waypoints_from_policy(env,float(env.d_m),h_back,0.)
    split=(h_out,hm_out)!=(h_back,hm_back)
    if split:
        front,hf=build_continuous_waypoints_from_policy(env,float(env.d_m),h_out,0.)
    else:
        front,hf=back,hb
    assert (hf,hb)==(h_out,h_back)
    # Keep the published landing gate and its climb buffer unchanged.
    pol=make_climb_energy_aware_policy(env,kg,v_back,hm_back,back,max(0.,h_back-30.),97.,19.)
    ctrl,decl=pol.step_control,pol.plan_next_lap
    soc=97.;swing=0.;peak=0.;history=[];commands=[i];track=[];changes=[]
    prev=None;speeds=set();front_speeds=set();n_out=0;n_back=0

    def step(o):
        nonlocal prev,peak,swing,n_out,n_back
        r=ctrl(o)
        phase=o['phase']
        if phase in BACK:
            env._v_cruise_active=v_back
        elif phase=='CRUISE_TO_B' and v_out!=13.7:
            # The upstream controller reasserts 13.7 at every step of this leg.
            env._v_cruise_active=v_out
        if phase!=prev:
            if split and phase in FRONT:
                env.set_live_params(h_margin_m=hm_out)
                env._custom_waypoints_xyz=list(front)
            elif split and phase in BACK:
                env.set_live_params(h_margin_m=hm_back)
                env._custom_waypoints_xyz=list(back)
            changes.append([phase,round(float(o['t_s']),5),float(o['soc_pct']),
                            float(env._h_out_active),float(env._h_in_active),float(env._v_cruise_active)])
            prev=phase
        if phase=='CRUISE_TO_B':
            assert abs(env._h_out_active-hm_out)<1e-5 and env._v_cruise_active==v_out
            assert env._custom_waypoints_xyz==front
            front_speeds.add(env._v_cruise_active)
            n_out+=1
        if phase=='CLIMB_CRUISE_TO_A':
            assert abs(env._h_in_active-(hm_back+2))<1e-5 and env._v_cruise_active==v_back
            assert env._custom_waypoints_xyz==back
            peak=max(peak,float(o['tension_N']));swing=max(swing,float(o['swing_deg']))
            speeds.add(env._v_cruise_active)
            n_back+=1
        if record and not history and (not track or o['t_s']-track[-1][0]>=.19999):
            track.append([round(float(q),4) for q in [o['t_s'],*o['uav_pos'],o['tension_N']/9.80665,o['soc_pct']]])
        return r

    def plan(o):
        nonlocal soc,swing,peak
        r=decl(o)
        level=float(o['soc_pct'])
        history.append(dict(soc=level,drop=soc-level,swing=swing,ratio=peak/(kg*9.80665),base=r['action']))
        soc=level;peak=0.;swing=0.
        if r['action']=='continue':
            commands.append(i)
            r['payload_kg']=kg
        return r

    pol.step_control=step;pol.plan_next_lap=plan
    raw=env.run_episode(pol,telemetry_hz=1.,seed=seed)
    assert not env.god_view_lookahead and env.pad_echo_bias_m is None
    assert not raw['n_laps_completed'] or (n_out>0 and n_back>0)
    assert bool(track)==bool(record)
    return dict(site=s,a=a,i=i,b=b,h_out=h_out,hm_out=hm_out,h_back=h_back,hm_back=hm_back,
                v_out=v_out,v_back=v_back,kg=kg,seed=seed,history=history,track=track,
                requested=[h_back,hm_back,v_back,kg],speeds=sorted(speeds),out_speeds=sorted(front_speeds),
                work=commands,dt=env._dt,changes=changes,cruise_steps=[n_out,n_back],
                success=bool(raw['success']),**compute_accounting(raw))


def execute(job):
    s,a,b,row=job
    assert b in DEV_CASES
    f=DEST/f'{s}_{a}_{b}.json'
    kw=case(s,b)
    if f.is_file():
        z=json.loads(f.read_text())
        assert (z['site'],z['a'],z['b'],z['seed'])==(s,a,b,kw['seed'])
        assert [z[k] for k in ['i','h_out','hm_out','h_back','hm_back','v_out','v_back','kg']]==row
        assert bool(z['track'])==(b==0)
    else:
        z=rollout(s,a,b,row,kw,record=b==0)
    # Where a previous training capture exists, check every first-lap sample.
    if a==0 and b==0:
        ref=Path('raw/irl_cal')/f"{s}_{z['i']}.json"
        if ref.is_file():
            old=json.loads(ref.read_text())
            assert old['seed']==z['seed'] and old['track']==z['track'],f
    if not f.exists():
        tmp=f.with_suffix('.part')
        tmp.write_text(json.dumps(z,allow_nan=False))
        tmp.replace(f)


def run():
    menu=json.loads(MENU_PATH.read_text())
    jobs=[(s,a,b,rows[a]) for s,rows in menu.items() for a in range(len(rows)) for b in DEV_CASES]
    assert jobs and all(s in ALL and len(rows)>0 for s,rows in menu.items())
    DEST.mkdir(parents=True,exist_ok=True)
    cap=int(os.environ.get('N_WORKERS','10'))
    np.random.default_rng(58107).shuffle(jobs)
    jobs.sort(key=lambda q:(q[2]!=0,q[1]!=0))
    t=time.time()
    print('phase_dev',len(jobs),'workers',cap,flush=True)
    with cf.ProcessPoolExecutor(max_workers=cap) as pool:
        futures={pool.submit(execute,j):j for j in jobs}
        for n,f in enumerate(cf.as_completed(futures),1):
            try:f.result()
            except Exception:
                print('failed',futures[f],flush=True)
                raise
            if n%10==0 or n in (1,len(jobs)):
                print(n,len(jobs),'seconds',round(time.time()-t),flush=True)
    print('DONE',len(jobs),flush=True)


if __name__=='__main__':
    run()
