"""Freeze and collect E5 on the existing simulator. Run with -B in zhushan_env."""
import os,sys
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['GDAL_PAM_ENABLED']='NO'
import json,hashlib,time,fcntl
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
OUT=HERE/'out/e5'
sys.path.insert(0,str(HERE.parent/'flight'))
OFF=[0,-30,30]
SIM='23508ff68bcfb83675a01fd6cc273e5e5e480c626afc2f3d38b833233fef03cd'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def encode(r):return (json.dumps(r,sort_keys=True,separators=(',',':'),default=float,allow_nan=False)+'\n').encode()

def freeze():
    from zhushan_branch import EDGE_SOC
    root=HERE.parent
    sites=sorted(EDGE_SOC)
    assert len(sites)==19 and sha(Path('env_gym.py'))==SIM
    assert sha(OUT/'heads.json')=='cca768197e4df4b67a8db49417f546f0fac7bb8b469ee34f95c14ca0ee538664'
    h=json.loads((OUT/'heads.json').read_text())
    assert h['sites']==sites and h['offsets']==OFF
    sources=[HERE/'e5_design.md',HERE/'e5_run.py',HERE/'e5_sign.py',HERE/'e5_heads.py',
             OUT/'heads.json',root/'flight/zhushan_branch.py',root/'round2/e4/frozen.json',
             root/'gpu/out/state.npz',HERE/'out/flight/features.npz',Path('env_gym.py'),Path('policy_api.py')]
    initial=tuple(range(165320000,165320095))
    for d in (root/'results',root/'round2/e4',HERE/'out/flight'):
        for path in d.glob('*.jsonl'):
            assert not set(initial).intersection(json.loads(s).get('seed') for s in path.read_text().splitlines() if s.strip())
    jobs=[]
    for arm,reps,kg,laps in [('edge',4,72,1),('light',1,54,1),('full',1,72,1),
                             ('continue',1,72,2),('fresh2',1,72,1)]:
        for rep in range(reps):
            for i,s in enumerate(sites):
                pc=EDGE_SOC[s] if arm in ('edge','light') else 99.
                sd=initial[i+19*(4 if arm=='fresh2' else rep)]
                for a in OFF if arm in ('edge','light','full') else [0]:
                    jobs.append(dict(k=len(jobs),arm=arm,rep=rep,site=s,offset=a,seed=sd,
                                     initial_pct=pc,payload=kg,laps_requested=laps))
    assert len(jobs)==380 and len(set(j['seed'] for j in jobs))==95
    plan=dict(sites=sites,offsets=OFF,jobs=jobs,sha256={p.name:sha(p) for p in sources})
    path=OUT/'lock.json'
    if not path.exists():
        with path.open('xb') as fp:fp.write(encode(plan))
    assert path.read_bytes()==encode(plan)
    return plan,sha(path)

def perform(j):
    from zhushan_branch import Probe,ZhushanSlingEnv
    path=Path('scenes_20').resolve()/j['site']
    D=json.loads((path/'scene_meta.json').read_text())['distance_m']
    class Policy(Probe):
        def plan_next_lap(self,obs):
            if j['arm']!='continue':
                return super().plan_next_lap(obs)
            return dict(action='continue' if int(obs['lap_idx'])<2 else 'swap_battery',
                        payload_kg=float(j['payload']),waypoints_xyz=None)
    tic=time.monotonic()
    env=ZhushanSlingEnv(backend='mujoco',airframe='T100S',scene_dir=path,scene_id=j['site'],
            max_laps=j['laps_requested'],start_soc_pct=j['initial_pct'],wind_ms=2.,wind_dir_deg=90.,
            gust_amp_ms=.6,payload_kg=float(j['payload']),anti_swing=True,canopy_aware_clearance=True,
            strict_canopy_collision=True,terminate_on_canopy_collision=False,seed=j['seed'])
    try:
        ctrl=Policy(env,D,j['offset'])
        r=env.run_episode(ctrl,telemetry_hz=1.,seed=j['seed'])
        keys=['success','safety_passed','safety_violations','failure_reason','n_laps_completed',
              'total_payload_kg','total_flight_s','total_energy_Wh','end_soc_pct','cum_profit_yuan',
              'loaded_max_swing_deg','min_canopy_clearance_m','has_real_chm','n_violations','laps']
        assert r['has_real_chm'] and abs(env._model.opt.timestep-.002)<1e-9
        assert ctrl.inject is not None and ctrl.inject>5
        mid=min(ctrl.xy,key=lambda pt:abs(pt[0]-D/2)) if ctrl.xy else [None]*3
        rates={k:float(getattr(env,k)) for k in ['rev_yuan_per_ton','w_time_yuan_h','c_elec_yuan_kwh','c_swap_yuan','tau_swap_s']}
        rec=dict(**j,**{k:r[k] for k in keys},rates=rates,swap=bool(env._swap_performed),
                 mid_y=mid[1],start=getattr(ctrl,'start',None),inject=ctrl.inject,
                 dt=float(env._model.opt.timestep),elapsed=round(time.monotonic()-tic,3))
        rec['digest']=hashlib.sha256(encode(rec)).hexdigest()
        return rec
    finally:env.close()

def main():
    plan,stamp=freeze()
    jobs=plan['jobs']
    t=time.monotonic()
    with (OUT/'branches.jsonl').open('a+b') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fp.seek(0)
        count=0
        for row in fp:
            r=json.loads(row)
            sig=r.pop('digest')
            assert sig==hashlib.sha256(encode(r)).hexdigest() and all(r[k]==v for k,v in jobs[count].items())
            count+=1
        print('lock',stamp,'existing',count,'planned',len(jobs),flush=True)
        if count<len(jobs):
            with ProcessPoolExecutor(max_workers=32) as pool:
                for r in pool.map(perform,jobs[count:]):
                    assert r['k']==count
                    fp.write(encode(r));fp.flush();os.fsync(fp.fileno())
                    count+=1
                    if count%10==0:print('stored',count,'wall_s',round(time.monotonic()-t,1),flush=True)
    assert count==380 and freeze()[1]==stamp
    record=dict(locked=stamp,records=count,sha256=sha(OUT/'branches.jsonl'))
    seal=OUT/'sealed.json'
    if not seal.exists():
        with seal.open('xb') as fp:fp.write(encode(record))
    assert seal.read_bytes()==encode(record)
    print('sealed',record,flush=True)

if __name__=='__main__':main()
