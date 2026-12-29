"""Development-only local interventions at dynamic pre-action states. Common
later commands recover toward the archived behavior plan within slew limits.
No use of the resulting branches outside offline training and auditing."""
from pathlib import Path
from bank import *
from cmdp_split import make_env
from cmdp_dynamic5 import GO,BACK,SITES
from hz_actuator import Ramp,apply
import traceback
D=Path('cmdp_branch6')
def future(env,phase,t,x,h,path,prev,first,schedule):
    energy=env._total_energy_wh
    zero=np.zeros(4,dtype=np.float32)
    v0=env._n_violations;w0=env._n_tension_over_rated
    loaded=phase==BACK
    sw=ten=0.;clr=1.e6
    ramp=Ramp(*prev,.8)
    cur=np.array(first,dtype=float)
    for tick in range(100):
        assert env._phase==phase
        if tick%20==0:
            if tick:cur+=np.clip(schedule[tick//20]-cur,-1.,1.)
            ramp.target(env._t_s,*cur)
        apply(env,loaded,path,h,*ramp.at(env._t_s))
        o,_,done,cut,info=env.step(zero)
        sw=max(sw,float(o[12]));ten=max(ten,float(o[13]));clr=min(clr,env._last_canopy_clearance_m)
        if done or cut or env._phase!=phase:break
    return dict(dt=env._t_s-t,dx=(float(o[0])-x)*(-1 if loaded else 1),wh=env._total_energy_wh-energy,
        sw=sw,ten=ten,clr=clr,viol=env._n_violations-v0,warn=env._n_tension_over_rated-w0)
def job(pair):
    site,k=pair
    assert k in range(6) and site in SITES
    ref=json.load(open(f'cmdp_dynamic5/{site}_{k}.json'))
    seed=ref['seed'];h,v,m=ref['initial']
    env=make_env(**ref['conditions']);env.reset(seed=seed)
    d=env.d_m;dz=env.dh_m
    w,_=build_continuous_waypoints_from_policy(env,d,h,0.)
    terrain=np.array([(x,sample_coarse_30m_bare_dem(env,x,0)) for x in np.linspace(0,d,51)]).T
    descent=[(x,y,min(z,float(np.interp(x,*terrain))+h)) for x,y,z in w] if dz>120 and dz/d>.15 else w
    with np.load('cmdp_dynamic5/data.npz') as z:
        ix=np.flatnonzero(z['group']==seed)
        assert len(ix)>0 and np.all(z['cal'][ix]==(k>=3))
        ix=ix[np.linspace(0,len(ix)-1,32,dtype=int)]
        selected={float(z['t'][i]):int(i) for i in ix}
        target=z['wh'][:,1]
    policy=make_climb_energy_aware_policy(env,m,v,h,w,max(0.,h-30.),97.,19.)
    orig=policy.step_control;old=policy.plan_next_lap
    legs=iter(ref['legs']);ends=iter(ref['decisions'])
    phase=ramp=leg=prev=schedule=None
    n=0;kids=set()
    def reap():
        pid,status=os.waitpid(-1,0)
        kids.remove(pid)
        if status:raise RuntimeError((pid,status))
    def step(o):
        nonlocal phase,ramp,n,leg,prev,schedule
        ret=orig(o);p=o['phase'];t=float(o['t_s'])
        if p in ('DESCEND_HOOK_B','LIFT_OFF_B',BACK):env._v_cruise_active=v
        loaded=p==BACK
        if phase!=p:
            if phase in (GO,BACK):apply(env,phase==BACK,w,h,0.,v)
            phase=p
            if p in (GO,BACK):
                leg=next(legs);n=0;prev=(0.,v if loaded else 13.7);ramp=Ramp(*prev,.8)
                schedule=np.array([[c['dh'],c['v']] for c in leg['commands']])
                assert leg['entry']==t
        if p not in (GO,BACK):return ret
        path=descent if loaded else w
        if t+1.e-7>=leg['entry']+n:
            assert leg['commands'][n]['t']==t
            if t in selected:
                idx=selected.pop(t)
                dest=D/f'{idx}.json'
                if not dest.exists():
                    while len(kids)>=int(os.environ.get('BRANCHES_PER_PACK','3')):reap()
                    pid=os.fork()
                    if pid:kids.add(pid)
                    else:
                        try:
                            assert not ret
                            items=[]
                            options=[tuple(schedule[n]),prev,(prev[0]-1,prev[1]),(prev[0]+1,prev[1]),
                                     (prev[0],max(3.,prev[1]-1)),(prev[0],min(13.7,prev[1]+1))]
                            for action in dict.fromkeys(options):
                                if not -9.00001<=action[0]<=8.00001:continue
                                # Nested fork so the parent state does not advance.
                                pipe,write=os.pipe();child=os.fork()
                                if not child:
                                    try:
                                        os.close(pipe)
                                        val=future(env,p,t,float(o['uav_pos'][0]),h,path,prev,action,schedule[n:n+5])
                                        os.write(write,json.dumps(val,allow_nan=False).encode());os._exit(0)
                                    except BaseException:
                                        traceback.print_exc();os._exit(1)
                                os.close(write);data=os.read(pipe,4096);os.close(pipe)
                                assert os.waitpid(child,0)[1]==0
                                items.append(dict(command=action,**json.loads(data)))
                            assert np.allclose(items[0]['command'],schedule[n])
                            assert abs(items[0]['wh']-target[idx])<1.e-4,(idx,items[0],target[idx])
                            value=dict(site=site,k=k,held=(k>=3),seed=seed,idx=idx,t=t,loaded=loaded,previous=prev,actions=items)
                            tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(value,allow_nan=False));tmp.replace(dest)
                        except BaseException:
                            traceback.print_exc();os._exit(1)
                        os._exit(0)
            prev=tuple(schedule[n]);n+=1
            ramp.target(t,*prev)
        apply(env,loaded,path,h,*ramp.at(t))
        return ret
    def end(o):
        a=old(o);r=next(ends)
        assert abs(o['total_energy_Wh']-r['wh'])<1.e-6
        a.update(action=r['chosen'],payload_kg=r['plan']['payload_kg'])
        return a
    policy.step_control=step;policy.plan_next_lap=end
    raw=env.run_episode(policy,telemetry_hz=1.,seed=seed)
    while kids:reap()
    assert not selected and abs(raw['total_energy_Wh']-ref['wh'])<1.e-6
    env.close()
    return pair,len(ix)
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    jobs=[(s,k) for k in range(6) for s in reversed(SITES)]
    t=time.time()
    with cf.ProcessPoolExecutor(min(len(jobs),int(os.getenv('N_WORKERS','10')))) as pool:
        for i,q in enumerate(cf.as_completed([pool.submit(job,j) for j in jobs])):
            print(i+1,q.result(),round(time.time()-t,1),flush=True)
    print('DONE')
