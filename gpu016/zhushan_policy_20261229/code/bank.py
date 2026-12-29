"""Matched battery counterfactuals. The simulator and all upstream assets remain read-only."""
import os,sys,json,hashlib,concurrent.futures as cf,time,argparse
from pathlib import Path
import numpy as np
from train_p1_rl_from_bc_wam import build_continuous_waypoints_from_policy
from eval_stage2_3080ti_closedloop import make_climb_energy_aware_policy,compute_accounting
import zhushan_env.env_gym as eg
from v26_env_bridge import make_zhushan_env_v26,SCENES_20_DIR
from action_space_v26_coarse import sample_coarse_30m_bare_dem
SHA="b6c56f1a5ce5234acc29b5e7bbd7f758a477178759ea45deb8767d4e1c50e4ab"
assert hashlib.sha256(Path(eg.__file__).read_bytes()).hexdigest()==SHA
DEV="A0048_S0035 A0034_S0148 A0048_S0015 A0058_S0019 A0061_S0057 A0009_S0026 A0055_S0021 A0060_S0030 A0023_S0006".split()
ALL=sorted(x.name for x in SCENES_20_DIR.glob("A????_S????") if x.is_dir())
TEST=sorted(set(ALL)-set(DEV))
assert len(TEST)==11 and len(DEV)==9
# height of DEM profile, requested hm, loaded velocity, mass.
MENU=[(40.21,38.71,9.,78.)]+[(h,h,s,k) for h in (29.,35.,40.) for s,k in [(8.5,72.),(10.5,82.)]]
def case(site,b):
    # wind, gust amplitude, load sigma, direction
    w,g,q,angle=[(2.6,.7,3.5,45),(2.6,1.26,7.,135),(2.6,.7,3.5,225),(2.6,1.26,7.,315),(3.6,1.40,7.,90),(2.,.5,3.,270)][b]
    return dict(site=site,seed=7291000+100*ALL.index(site)+b,start_soc_pct=97.,wind_ms=w,wind_dir_deg=angle,
            gust_amp_ms=g,bundle_mass_sigma_kg=q,alt_limit_regime='empirical_t100s_2026_gen3',god_view_lookahead=False,
            expected_sha256=SHA)
def simulate(job,calibrate=False):
    site,b,i=job
    spec=case(site,b)
    env=make_zhushan_env_v26(eg.ZhushanSlingEnv,**spec)
    seed=spec["seed"]
    env.reset(seed=seed)
    d=float(env.d_m)
    hh,hm,v,kg=MENU[i]
    wps,_=build_continuous_waypoints_from_policy(env,d,hh,0.)
    pol=make_climb_energy_aware_policy(env,kg,v,hm,wps,max(0,hh-30),97.,19.)
    step=pol.step_control
    tr=[]; speed_log=set(); phases=[]; pad=[]; t0=time.time()
    bias=[]
    def control(o):
        r=step(o); p=o['phase']
        if not phases:
            pad.extend(map(float,env._pad_B_pos))
            bias.append(float(o['uav_pos'][2]-env._pad_A_pos[2]-o['radar_obs_m']))
        if calibrate and p=='LAND_A' and bias[0]<-1.:
            env.pad_echo_bias_m=(bias[0],0.)
        if not phases or p!=phases[-1]: phases.append(p)
        # The upstream empty-leg override otherwise persists on loaded return.
        if p in ('DESCEND_HOOK_B','LIFT_OFF_B','CLIMB_CRUISE_TO_A'):
            env._v_cruise_active=v
        if p=='CLIMB_CRUISE_TO_A': speed_log.add(round(env._v_cruise_active,4))
        if (i==0 or i<0) and (not tr or o['t_s']>=tr[-1][0]+.19999):
            tr.append([round(o['t_s'],5),p,*map(float,o['uav_pos']),float(o['radar_obs_m']),int(o['radar_locked']),float(o['soc_pct']),float(o['swing_deg']),float(o['tension_N']),float(o['uav_yaw_rad'])])
        return r
    pol.step_control=control
    raw=env.run_episode(pol,telemetry_hz=1.,seed=seed)
    assert not speed_log or speed_log=={v}
    a=compute_accounting(raw)
    prof=[sample_coarse_30m_bare_dem(env,float(x),0.) for x in np.linspace(0,d,51)]
    return dict(start_residual=bias[0],site=site,b=b,i=i,seed=seed,requested=MENU[i],loaded_commands=sorted(speed_log),d=d,
        prof=prof if i==0 else [],dt=env._dt,pad=pad,wall_s=round(time.time()-t0,2),trace=tr,phases=phases,
        **a)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('split',choices=['dev','test','both','smoke'])
    ap.add_argument('--batteries',type=int,default=4)
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--actions',default='0123456')
    args=ap.parse_args()
    workers=int(os.getenv('N_WORKERS','10'))
    root=Path('results/bank');root.mkdir(parents=True,exist_ok=True)
    def dest(j):return root/('%s_%s_%s.json'%j)
    jobs=[(s,b,int(i)) for g in [DEV,TEST] if (args.split=='both' or (args.split=='dev')==(g==DEV)) for i in args.actions for b in range(args.start,args.batteries) for s in g]
    if args.split=='smoke': jobs=[(DEV[0],0,0)]
    jobs=[j for j in jobs if not dest(j).exists()]
    print('n=',len(jobs),'workers=',workers,'dev',DEV,'test',TEST,flush=True)
    start=time.time()
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        tasks={ex.submit(simulate,j):j for j in jobs}
        for n,f in enumerate(cf.as_completed(tasks),1):
            j=tasks[f]; d=f.result()
            tmp=dest(j).with_suffix('.part'); tmp.write_text(json.dumps(d,allow_nan=False));tmp.replace(dest(j))
            if n%10==0 or n==1 or n==len(jobs):print(n,len(jobs),'elapsed',round(time.time()-start,1),j,flush=True)
if __name__=='__main__':main()
