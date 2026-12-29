"""Same endpoints, conditions and planned 70kg, no observed count, time or total cargo."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import pandas as pd
from src.run_sim import run_single_mujoco_route

def run(pair):
    model,n=pair
    rid='R4210033698'
    x=pd.read_csv('../v3/validation_jobs.csv',usecols=['record_id','wind_ms','range_m']).set_index('record_id').loc[rid]
    r=dict(record_id=rid,model=model,payload_per_lap_kg=70.,wind_ms=x.wind_ms,range_m=x.range_m)
    cfg=dict(mission_laps=n,ignore_kml_waypoints=True,scene_dir=str(Path('../v3/scenes',rid).resolve()),
             start_pct=98.,reserve_pct=10.,cruise_speed_ms=12.5,seed=int(rid[1:])%2147483647,telemetry_hz=5)
    z=run_single_mujoco_route(r,cfg)
    z.pop('sim_xy',None)
    Path(f'fleet/same/{model}_{n}.json').write_text(json.dumps(z,allow_nan=False))
    return model,n,z['dynamics_complete'],z['total_energy_Wh'],z['end_pct_unclipped']
if __name__=='__main__':
    Path('fleet/same').mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as p:
        for row in p.map(run,[(m,n) for m in ['T100','T100S'] for n in [4,5]]):
            print(row,flush=True)
