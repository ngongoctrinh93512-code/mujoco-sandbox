"""CPU only. Fork an unchanged simulator at an observed pre-action training
state, then evaluate small alternative commands through the real 20 Hz step.
No forks or outcome access in deployment. One development wind seed per site."""
import os,json,time,traceback,sys
from pathlib import Path
import numpy as np
from cmdp_develop import SITES,GO,BACK,parameters,sample,case,make_zhushan_env_v26,eg,build_continuous_waypoints_from_policy,make_climb_energy_aware_policy
from hz_actuator import apply,Ramp
from cmdp_states import canonical
from bank import sample_coarse_30m_bare_dem,SHA
P=Path('cmdp_branch4')
def rollout(env,loaded,h,w,previous,cmd,phase,x0,t0):
    ramp=Ramp(*previous,.8)
    ramp.target(t0,*cmd)
    start=env._total_energy_wh
    zero=np.zeros(4,dtype=np.float32)
    clearance=500.;swing=ten=0.
    violations=env._n_violations;warnings=env._n_tension_over_rated
    out=[]
    for tick in range(100):
        if env._phase!=phase:break
        r=apply(env,loaded,w,h,*ramp.at(env._t_s))
        obs,_,done,cut,info=env.step(zero)
        if env._last_canopy_h_m>.5:clearance=min(clearance,float(env._last_canopy_clearance_m))
        swing=max(swing,float(obs[12]));ten=max(ten,float(obs[13]))
        if tick in (19,39,59,79,99) or done or cut or env._phase!=phase:
            out.append(dict(dt=env._t_s-t0,dx=(float(obs[0])-x0)*(-1 if loaded else 1),
             z=float(obs[2]),wh=env._total_energy_wh-start,sw=swing,ten=ten,clr=clearance,
             viol=env._n_violations-violations,warn=env._n_tension_over_rated-warnings))
        if done or cut:break
    return out
def run(s):
    ref=json.load(open('cmdp_dev/'+s+'_0.json'))
    h,v,m=parameters(s,0);seed=ref['seed']
    kw=case(s,0);kw['seed']+=74000000
    assert seed==kw['seed']
    env=make_zhushan_env_v26(eg.ZhushanSlingEnv,**kw);env.reset(seed=seed)
    assert env.backend!='reduced' and not env.god_view_lookahead and env.pad_echo_bias_m is None
    d=env.d_m;terrain=[(x,sample_coarse_30m_bare_dem(env,x,0)) for x in np.linspace(0,d,51)]
    w,_=build_continuous_waypoints_from_policy(env,d,h,0.)
    pol=make_climb_energy_aware_policy(env,m,v,h,w,max(0.,h-30.),97.,19.)
    orig=pol.step_control
    with np.load('cmdp_forecast/wh_dev.npz') as z:
        ix=np.flatnonzero(z['group']==seed);ts=z['t'];labels=z['wh'];assert not z['cal'][ix].any()
    # Uniform coverage, bounded work even if a rollout contains many laps.
    ix=ix[np.unique(np.linspace(0,len(ix)-1,min(len(ix),22),dtype=int))]
    selected={round(float(ts[i]),3):int(i) for i in ix}
    kids=set();n=0;start=time.time()
    def reap():
        pid,status=os.waitpid(-1,0);kids.remove(pid)
        if status:raise RuntimeError((pid,status))
    def step(o):
        nonlocal n
        ret=orig(o);phase=o['phase'];t=float(o['t_s'])
        if phase in ('DESCEND_HOOK_B','LIFT_OFF_B',BACK):env._v_cruise_active=v
        key=round(t,3)
        if key not in selected:return ret
        idx=selected.pop(key)
        assert phase in (GO,BACK) and not ret,(phase,str(ret))
        loaded=phase==BACK;b=v if loaded else 13.7
        x=float(o['uav_pos'][0]);n+=1
        moves=[(0.,0.),(-1.,0.),(1.,0.),(0.,-1.),(0.,1.) if b<12.71 else (-1.,-1.)]
        for j,(dh,dv) in enumerate(moves):
            f=P/f'{idx}_{j}.json'
            if f.is_file():continue
            while len(kids)>=int(os.getenv('BRANCHES_PER_SITE','2')):reap()
            pid=os.fork()
            if pid:kids.add(pid);continue
            try:
                cmd=(dh,b+dv)
                tokens=canonical(d,x,terrain,loaded,m,h+dh,b+dv)
                out=rollout(env,loaded,h,w,(0.,b),cmd,phase,x,t)
                err=abs(out[-1]['wh']-labels[idx,1]) if j==0 else None
                if j==0:assert err<.0001,(s,idx,err,labels[idx,1],out[-1])
                item=dict(site=s,seed=seed,idx=idx,move=j,dh=dh,dv=dv,t=t,loaded=loaded,d=d,x=x,h=h,b=b,m=m,
                          act=tokens.tolist(),trajectory=out,error=err,physics=SHA)
                tmp=f.with_suffix('.part');tmp.write_text(json.dumps(item,allow_nan=False));tmp.replace(f)
            except BaseException:
                traceback.print_exc();os._exit(1)
            os._exit(0)
        if n==1 or n%4==0:print(s,n,len(ix),round(time.time()-start),flush=True)
        return ret
    pol.step_control=step
    raw=env.run_episode(pol,telemetry_hz=1.,seed=seed)
    while kids:reap()
    assert not selected and abs(raw['total_energy_Wh']-ref['wh'])<1e-6
    env.close()
    print('PASS',s,n,flush=True)
if __name__=='__main__':
    P.mkdir(exist_ok=True)
    assert sys.argv[1] in SITES
    run(sys.argv[1])
