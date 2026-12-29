"""Within-lap speed and vertical command replanning at 1 Hz in simulation only."""
from bank import *
import hz_actuator as act
from hz_policy import policy_context,decide
import csv
UP=('TAKEOFF_A','RECLIMB_A','CRUISE_TO_B')
GO='CRUISE_TO_B'
RETURN='CLIMB_CRUISE_TO_A'
def read(p):return json.loads(Path(p).read_text())
def config(mode,with_human=True):
    return dict(mode=mode,table=read('hz_prior/table.json') if mode!='reflex' else None,
                human=read('hz_human/policy.json') if with_human else None)
class Pilot:
    def __init__(self,ctx,wps,environment,nominal):
        self.ctx=ctx;self.wps=wps;self.env=environment;self.nominal=nominal
        self.legs=[];self.phase=None
    def step(self,o):
        t=float(o['t_s']);phase=o['phase']
        change=phase!=self.phase
        if change:
            if self.phase in (GO,RETURN):self.legs[-1]['exit']=t
            self.phase=phase
        loaded=phase not in UP
        hm,v=self.nominal[loaded]
        if phase not in (GO,RETURN):
            if change:act.apply(self.env,loaded,self.wps[loaded],hm,0.,v)
            return
        if change:
            self.legs.append(dict(loaded=loaded,entry=t,lap=int(o['lap']),ticks=0,commands=[],exit=None))
            self.ramp=act.Ramp(0.,v,.80);self.goal=(0.,v);self.prev=None
        leg=self.legs[-1]
        leg['ticks']+=1
        due=leg['entry']+len(leg['commands'])
        if t+1.e-7>=due:
            assert abs(t-due)<.05001,(due,t)
            z=policy_context(o)
            self.goal,meta=decide(z,self.prev,self.goal,self.ctx,loaded)
            self.prev=z;self.ramp.target(t,*self.goal)
            leg['commands'].append(dict(**z,**meta,clock=due,held_ticks=0))
        u=self.ramp.at(t)
        actual=act.apply(self.env,loaded,self.wps[loaded],hm,*u)
        assert abs(u[0]-actual[0])<1.e-5 and abs(u[1]-actual[1])<1.e-5
        c=leg['commands'][-1];c['held_ticks']+=1
        c['read_dh'],c['read_v']=actual
        c['read_time']=t
def execute(job):
    site,a,b,mode,variant,kind=job
    file=Path('hz_run',kind,f'{site}_{a}_{b}_{mode}_{variant}.json')
    if file.is_file():return
    menu=read('code/phase_menu.json')[site]
    i,ho,mo,hb,mb,vo,vb,kg=menu[a]
    kw=case(site,b)
    if kind=='independent':kw['seed']+=51000000
    seed=kw['seed'];env=make_zhushan_env_v26(eg.ZhushanSlingEnv,**kw);env.reset(seed=seed)
    d=float(env.d_m)
    back,_=build_continuous_waypoints_from_policy(env,d,hb,0.)
    front,_=build_continuous_waypoints_from_policy(env,d,ho,0.)
    def profile(w):return [(x,z) for x,y,z in w]
    c=config(mode,variant=='field')
    with open('behavior/sites.csv') as f:attrs=next(x for x in csv.DictReader(f) if x['site']==site)
    ctx=dict(site=site,dist=d,dz=float(attrs['dz']),menu=menu,a=a,front=profile(front),back=profile(back),**c)
    pilot=Pilot(ctx,[front,back],env,[(mo,vo),(mb,vb)])
    pol=make_climb_energy_aware_policy(env,kg,vb,mb,back,max(0.,hb-30.),97.,19.)
    ctrl=pol.step_control;decl=pol.plan_next_lap
    end=[];start=time.time()
    def control(o):
        ret=ctrl(o)
        if variant=='static':
            if o['phase'] in ('DESCEND_HOOK_B','LIFT_OFF_B',RETURN):env._v_cruise_active=vb
            assert a==0
        else:pilot.step(o)
        return ret
    def nxt(o):
        r=decl(o);end.append([r['action'],float(o['soc_pct'])]);return r
    pol.step_control=control;pol.plan_next_lap=nxt
    result=env.run_episode(pol,telemetry_hz=1.,seed=seed)
    assert not env.god_view_lookahead and env.pad_echo_bias_m is None
    out=dict(site=site,i=i,a=a,b=b,seed=seed,mode=mode,variant=variant,control_hz=env.control_hz,dt=env._dt,
             substeps=env._n_substeps,success=bool(result['success']),laps_log=end,legs=pilot.legs,
             wall=round(time.time()-start,2),**compute_accounting(result))
    tmp=file.with_suffix('.part');tmp.write_text(json.dumps(out,allow_nan=False));tmp.replace(file)
    env.close()
    return file.name
def main():
    kind=sys.argv[1]
    assert kind in ('dev','independent','smoke')
    Path('hz_run',kind).mkdir(parents=True,exist_ok=True)
    sites=sorted(read('code/phase_menu.json'))
    if kind=='smoke':
        jobs=[(s,0,0,'reflex','raw',kind) for s in ['A0009_S0026','A0034_S0148']]
    elif kind=='dev':
        jobs=[(s,0,0,m,'field',kind) for s in sites for m in ('5B_full','sensors')]
    else:
        jobs=[(s,0,b,m,k,kind) for s in sites for b in (0,3,4) for m,k in [('5B_full','field'),('sensors','field'),('reflex','static'),('5B_full','raw')]]
    print('Starting',kind,len(jobs),flush=True);begin=time.time()
    with cf.ProcessPoolExecutor(int(os.getenv('N_WORKERS','10'))) as ex:
        for n,f in enumerate(cf.as_completed([ex.submit(execute,u) for u in jobs]),1):
            print(n,len(jobs),f.result(),round(time.time()-begin),flush=True)
    print('DONE',len(jobs),flush=True)
if __name__=='__main__':main()
