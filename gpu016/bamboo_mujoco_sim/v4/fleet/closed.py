"""Endpoint-only tests. Replay N and fixed four/five are distinct experiments."""
import json, traceback, time, os, multiprocessing as mp
from pathlib import Path
import pandas as pd
from src.run_sim import run_single_mujoco_route
from continuous.battery import audit

def tasks():
    jobs=pd.read_csv('../v3/validation_jobs.csv').set_index('record_id')
    truth=pd.read_csv('../v3/truth.csv').set_index('record_id').loc[jobs.index,['model','platform_laps']]
    base=pd.read_csv('continuous/tasks.csv').set_index('record_id')
    b=audit(jobs.index)
    extra=truth[(truth.model=='T100')&(b.battery_reason=='valid')&~truth.index.isin(base.index)]
    d={}
    for i in list(base.index)+list(extra.index):
        start=float(b.loc[i,'battery_start_pct'])
        r=dict(record_id=i,model=truth.loc[i,'model'],**jobs.loc[i].to_dict())
        n=int(truth.loc[i,'platform_laps'])
        assert n>0
        opt=dict(ignore_kml_waypoints=True, keep_telemetry=False,scene_dir=str(Path('../v3/scenes',i).resolve()),
                 cruise_speed_ms=12.5,seed=int(i[1:])%2147483647,telemetry_hz=5,
                 start_pct=start if 10<start<=100 else 100.)
        for k in ([4,5,n] if i=='R4210033698' else [n]):
            d[i,k]=(r,dict(opt,mission_laps=k))
    return sorted(d.values(),key=lambda x:-x[1]['mission_laps']*(80+x[0]['range_m']/5))

def run(pair):
    r,o=pair
    p=Path('fleet/runs')/(r['record_id']+'_'+str(o['mission_laps']))
    start=time.time()
    try:
        z=run_single_mujoco_route(r,o)
        z.pop('sim_xy',None)
        p.with_suffix('.json').write_text(json.dumps(z,allow_nan=False))
        return p.name,z['dynamics_complete'],z['dynamics_failure'],round(time.time()-start,1)
    except Exception:
        p.with_suffix('.err').write_text(traceback.format_exc())
        return p.name,'error'

if __name__=='__main__':
    items=tasks()
    Path('fleet/runs').mkdir(exist_ok=False)
    print(len(items),flush=True)
    with mp.Pool(int(os.getenv('WORKERS','76'))) as pool:
        for j,out in enumerate(pool.imap_unordered(run,items)):
            print(j+1,*out,flush=True)
