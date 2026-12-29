"""Run from v4: python -m experiment.batch pilot|replay|candidates|sensitivity [workers]"""
from pathlib import Path
import sys,json,traceback,os,time,multiprocessing as mp
import numpy as np,pandas as pd
from src.run_sim import run_single_mujoco_route
from src.terrain import TerrainQuery
from src.data_eval.kml_track_utils import _rdp_simplify
from .policy import ContourRunner,Bare30Runner
V3=Path('../v3')
ROOT=Path('experiment')
SITE='R4210033698'
def proposals(tq):
    # Low-bend smooth corridor library. Retain the straight and four terrain-ranked alternatives,
    # two per side, without scoring site desirability or using the observed flight.
    span=tq.pad_B[0]
    u=np.linspace(0.,1.,101)
    x=u*span
    paths=[]
    for sign in [0,1,-1,2,-2]:
        options=[]
        for skew in [0.,-.35,.35]:
            for amp in ([0] if not sign else [.8,1.,1.2]):
                y=min(18.,.042*span)*sign*amp*np.sin(np.pi*u)*(1+skew*np.sin(2*np.pi*u))
                p=np.stack([x,y],axis=1)
                z=tq.get_elevation(x,y)
                s=np.linalg.norm(np.diff(p,axis=0),axis=1)
                grade=np.abs(np.diff(z))/s
                score=s.sum()+np.sum(s*np.maximum(grade-.32,0)**2)*3
                if paths and min(np.max(np.abs(old[:,1]-y)) for old in paths)<min(8.,.021*span):
                    continue
                options.append((score,p))
        paths.append(min(options,key=lambda k:k[0])[1])
    return paths
def one(job):
    r,tag,pol,seed,mod=job
    rid=r['record_id']
    folder=ROOT/'runs'/tag;folder.mkdir(exist_ok=True,parents=True)
    dest=folder/(rid+'.json')
    if dest.exists():return tag,rid,'cached'
    try:
        cand=rid.startswith('C')
        sd=((Path('terrain') if cand else V3)/'scenes'/rid).resolve()
        tq=TerrainQuery(sd/'scene_meta.json')
        r=r.copy()
        if mod:r.update(mod)
        cfg=dict(legacy_v4=True,keep_telemetry=True,scene_dir=str(sd),dt=.002,telemetry_hz=10,cruise_speed_ms=12.5,seed=seed,control_mode='anti_swing')
        if pol:
            assert 'runner_cls' in Path('src/run_sim.py').read_text()
            cfg.update(runner_cls=ContourRunner,max_time_s=max(350,160+2*r['range_m']/4.))
        if pol==2:
            cfg.update(runner_cls=Bare30Runner,max_time_s=1200.)
        if tag.startswith(('first','bare30')):
            arr=np.load(Path('forecast/routes')/(rid+'.npz'))['routes'][int(tag[-1])]
        elif tag.startswith('road'):
            p=proposals(tq)[int(tag[-1])];arr=[p,p[::-1]]
        else:arr=None
        if arr is not None:
            for k,a in zip(['waypoints_to_B','waypoints_to_A'],arr):
                assert np.isfinite(a).all() and a[:,1].max()<tq.y_max and a[:,1].min()>tq.y_min
                r[k]=_rdp_simplify(a,tol_m=.55).tolist()
        start=time.time()
        out=run_single_mujoco_route(r,cfg)
        tel=out.pop('telemetry')
        assert tel
        out.update(tag=tag,seed=seed,policy=['original','contour','bare30'][pol],kg=r['payload_per_lap_kg'],wind=r['wind_ms'],wall=time.time()-start,steps=len(tel),waypoints=[r.get('waypoints_to_B'),r.get('waypoints_to_A')])
        np.savez_compressed(dest.with_suffix('.npz'),**{k:np.asarray([p[k] for p in tel]) for k in tel[0]})
        tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(out,allow_nan=False));tmp.replace(dest)
        return tag,rid,out['failure_reason'] or 'ok',round(out['wall'],1)
    except Exception:
        dest.with_suffix('.err').write_text(traceback.format_exc())
        return tag,rid,'error'
def tasks(mode):
    r=pd.read_csv(V3/'validation_jobs.csv').set_index('record_id',drop=False)
    ids=pd.read_csv(V3/'confirm_ids.csv').record_id.tolist()
    sample=[SITE]+ids
    if mode in ('candidates','road30'):
        r=pd.read_csv('terrain/validation_jobs.csv').set_index('record_id',drop=False)
        sample=list(r.index)
    for rid in sample:
        row=r.loc[rid].to_dict(); seed=int(rid[1:])%2147483647
        if mode=='pilot' and rid in sample[:5]:
            yield row,'contour',True,seed,None
            if rid==SITE:yield row,'regression',False,seed,None
        if mode=='replay' and (Path('forecast/routes')/(rid+'.npz')).exists():
            yield row,'first0',False,seed,None
        if mode=='bare' and (Path('forecast/routes')/(rid+'.npz')).exists():
            yield row,'bare30_0',2,seed,None
        if mode=='bare_set' and (Path('forecast/routes')/(rid+'.npz')).exists():
            for i in range(1,5):yield row,'bare30_'+str(i),2,seed,None
        if mode=='road30':
            for i in range(5):yield row,'road30_'+str(i),2,2062550051,None
        if mode=='height':
            yield row,'contour',True,seed,None
        if mode=='candidates':
            for i in range(5):yield row,'road'+str(i),True,2062550051,None
        if mode=='set' and (Path('forecast/routes')/(rid+'.npz')).exists():
            for i in range(1,5):yield row,'first'+str(i),False,seed,None
        if mode=='sensitivity' and rid==SITE:
            for m in (40,70,95):
                for w in (1,4,7):
                    yield row,f'm{m}w{w}',True,seed,dict(payload_per_lap_kg=m,wind_ms=w)
if __name__=='__main__':
    jobs=list(tasks(sys.argv[1]))
    print('queue',len(jobs),flush=True)
    assert jobs
    with mp.Pool(int(sys.argv[2])) as pool:
        for i,a in enumerate(pool.imap_unordered(one,jobs)):print(i+1,*a,flush=True)
