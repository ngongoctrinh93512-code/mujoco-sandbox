"""Paired control and energy scenarios on a fixed, first-return-derived horizontal route.
No target time/battery ingested. The first outbound/return pair is an initialization,
so four-cycle totals are conditional reconstruction, never an unseen entire sortie."""
from .batch import V3,ROOT,SITE,run_single_mujoco_route,_rdp_simplify,ContourRunner,Bare30Runner
import numpy as np,pandas as pd, json,multiprocessing as mp
from pathlib import Path
from src.control.mission_fsm import MissionRunner
class LowTarget(ContourRunner):
    target_agl=25.
class HighTarget(Bare30Runner):
    target_agl=34.
def simulate(args):
    name,cls,count,wind,angle=args
    row=pd.read_csv(V3/'validation_jobs.csv').set_index('record_id',drop=False).loc[SITE].to_dict()
    p=np.load(Path('forecast/routes')/(SITE+'.npz'))['routes'][0]
    for k,a in zip(['waypoints_to_B','waypoints_to_A'],p):
        row[k]=_rdp_simplify(a,tol_m=.55).tolist()
    cfg=dict(legacy_v4=True,keep_telemetry=True,scene_dir=str((V3/'scenes'/SITE).resolve()),dt=.002,telemetry_hz=10,cruise_speed_ms=12.5,
             runner_cls=cls,mission_laps=count,seed=2062550051,control_mode='anti_swing',wind_dir_deg=angle,wind_speed_ms=wind,max_time_s=410.*count)
    f=ROOT/'joint'/name
    if f.with_suffix('.json').exists():return name,'cached'
    r=run_single_mujoco_route(row,cfg);tel=r.pop('telemetry')
    r.update(case=name,controller=cls.__name__,wind_ms=wind if wind is not None else row['wind_ms'],angle=angle,
             peak_agl=max(t['agl'] for t in tel),pp=r['total_energy_Wh']/21.525)
    np.savez_compressed(f.with_suffix('.npz'),**{k:np.array([t[k] for t in tel]) for k in ['phase','t','lap','uav_pos','loaded','agl','energy_Wh','bundle_pos','hook']})
    f.with_suffix('.json').write_text(json.dumps(r,allow_nan=False))
    return name,r['failure_reason'],r['cycle_time_s'],r['pp'],r['peak_agl']
if __name__=='__main__':
    (ROOT/'joint').mkdir(exist_ok=True)
    jobs=[(cls.__name__+'_'+str(n),cls,n,None,90.) for n in [4,1] for cls in [MissionRunner,Bare30Runner,LowTarget,ContourRunner,HighTarget]]
    jobs += [('wind'+str(a),LowTarget,1,4.,a) for a in [0,90,180,270]]
    with mp.Pool(len(jobs)) as pool:
        for a in pool.imap_unordered(simulate,jobs):print(*a,flush=True)
