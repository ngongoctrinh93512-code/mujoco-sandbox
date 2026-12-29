"""Common new seed schedule. Reuse the original ordered five-battery chains and frozen observations."""
from bank import *
from second import EXTRA,NEW
import bank
import eval_p03_controlled_and_p1_tournament as tournament
from eval_p03_controlled_and_p1_tournament import UNSEEN6,SORTIE_STAGES,ALL_POLICIES,NEURAL_ARM_OF_POLICY
base=Path(os.environ['BASE'])
src=base/'out/ws3_unseen6_vision/ws3_unseen6_p0_2hz_scores.json'
scores=json.loads(src.read_text())
archive=base/'out/p0_p1_final/table3_p03_controlled_and_p1_tournament.json'
acts=json.loads(archive.read_text())['continuous_rl_actions_by_clip']
def spec(site,b):
    stage=SORTIE_STAGES[b-1]
    j=UNSEEN6.index(site) if site in UNSEEN6 else 10+ALL.index(site)
    return dict(site=site,seed=12739000+j*100+b*17,start_soc_pct=97.,wind_ms=2.6,
                wind_dir_deg=(45.,135.,225.,315.,90.)[(j+b-1)%5],gust_amp_ms=.7*stage['gust_scale'],
                bundle_mass_sigma_kg=stage['bundle_mass_sigma_kg'],
                alt_limit_regime='empirical_t100s_2026_gen3',god_view_lookahead=False,expected_sha256=SHA)
def replay(job):
    site,policy=job
    key=site+'_'+policy
    dest=Path('raw/heldout16')/(key+'.json')
    if dest.exists():return
    captured=[]
    def newenv(cls,**kw):
        b=len(captured)+1
        seed=spec(site,b)['seed']
        assert kw['wind_dir_deg']==spec(site,b)['wind_dir_deg'] and abs(kw['gust_amp_ms']*kw['gust_scale']-spec(site,b)['gust_amp_ms'])<1.e-6
        kw.update(seed=seed,regime='seen_site',pad_b_shift_xy_m=(0.,0.),pad_b_shift_z_m=0.)
        env=make_zhushan_env_v26(cls,**kw)
        reset=env.reset
        def reset_r(*a,**k):
            k['seed']=seed
            return reset(*a,**k)
        env.reset=reset_r
        setp=env.set_live_params; start=env.run_episode
        v=[None];motor=[];cmd=[]
        def setpp(*a,**k):
            o=setp(*a,**k)
            if k.get('v_cruise_ms') is not None:
                v[0]=float(env._v_cruise_active)
                cmd.append([round(v[0],4),round(float(env._h_out_active),4),round(float(env._cmd_payload_kg),3)])
            return o
        env.set_live_params=setpp
        def run(pol,**kwargs):
            orig=pol.step_control
            def step(o):
                ret=orig(o)
                if o['phase'] in ('DESCEND_HOOK_B','LIFT_OFF_B','CLIMB_CRUISE_TO_A') and v[0] is not None:
                    env._v_cruise_active=v[0]
                    if not motor or motor[-1]!=v[0]:motor.append(v[0])
                return ret
            pol.step_control=step
            kwargs['seed']=seed
            result=start(pol,**kwargs)
            captured.append(dict(seed=seed,commands=cmd,speed=motor,dt=env._dt,success=result['success'],
                violations_detail=result['safety_violations'],base_d=env.d_m,active_god=kw['god_view_lookahead']))
            return result
        env.run_episode=run
        return env
    task=dict(site=site,site_idx=UNSEEN6.index(site),policy=policy,
        clip_by_stage={int(c['sortie_idx']):c for c in scores['clips'] if c['site']==site},
        q90_val=float(scores['q90_from_val'].get(NEURAL_ARM_OF_POLICY.get(policy),0.)),cont_actions=acts.get(policy))
    tournament.make_zhushan_env_v26=newenv
    eps=tournament.run_one_chain(task)
    assert len(eps)==len(captured)==5
    for x,c in zip(eps,captured):
        x.update(c)
        x.pop('stage');x.pop('offline_qa_gt_corridor_max_obs_m')
    tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(eps,allow_nan=False));tmp.replace(dest)
def arm(job):
    site,b,i=job
    dest=Path('raw/heldout15')/('%s_%d_%d.json'%job)
    if dest.exists():return
    if len(bank.MENU)==7:bank.MENU.extend(EXTRA+NEW)
    bank.case=spec
    r=simulate(job)
    res={k:v for k,v in r.items() if k not in ['prof','pad','trace','wall_s','phases']}
    tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(res,allow_nan=False));tmp.replace(dest)
def main():
    for d in ('heldout16','heldout15'):Path('raw',d).mkdir(exist_ok=True)
    what=sys.argv[1]
    if what=='old':
        jobs=[(s,p) for p in ALL_POLICIES for s in UNSEEN6]
    else:
        jobs=[(s,b,i) for b in range(1,6) for i in [0,1,2,3,4,5,6,7,9,8,12,19,20,21,22] for s in UNSEEN6]
        np.random.default_rng(8205).shuffle(jobs)
        assert len(jobs)==450
    w=int(os.getenv('N_WORKERS',10))
    print(what,len(jobs),w,flush=True)
    t=time.time()
    with cf.ProcessPoolExecutor(max_workers=w) as pool:
        pending={pool.submit(replay if what=='old' else arm,j):j for j in jobs}
        for n,f in enumerate(cf.as_completed(pending),1):
            f.result()
            if n==1 or n%5==0 or n==len(jobs):print(n,len(jobs),round(time.time()-t),flush=True)
if __name__=='__main__':main()
