"""Run from v4 on gpu016. Only coordinates, task, payload and meteorology enter simulations."""
import sys, json, multiprocessing as mp, time, traceback
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.run_sim import run_single_mujoco_route
v3 = Path('../v3').resolve()
out = Path('continuous/runs')
def job(item):
    start = time.time()
    r, laps, tag = item
    rid = r['record_id']
    path = out / (tag+rid)
    if path.with_suffix('.json').exists():
        return (path.name, 'cached')
    try:
        opts = dict(legacy_v4=True,ignore_kml_waypoints=True, keep_telemetry=True, mission_laps=laps,
                    scene_dir=str(v3/'scenes'/rid), dt=.001 if tag=='fine_' else .002, telemetry_hz=10,
                    cruise_speed_ms=12.5, seed=int(rid[1:])%2147483647, control_mode='anti_swing')
        result = run_single_mujoco_route(r, opts)
        tel = result.pop('telemetry')
        np.savez_compressed(path.with_suffix('.npz'), **{k:np.asarray([row[k] for row in tel]) for k in tel[0]})
        result['wall_s'] = round(time.time()-start, 2)
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(result, allow_nan=False))
        tmp.replace(path.with_suffix('.json'))
        return (path.name, laps, result['failure_reason'] or 'ok', result['wall_s'])
    except Exception:
        path.with_suffix('.err').write_text(traceback.format_exc())
        return (path.name,'error')
def jobs():
    inputs = pd.read_csv(v3/'validation_jobs.csv').set_index('record_id')
    truth = pd.read_csv(v3/'truth.csv', usecols=['record_id','platform_laps','split']).set_index('record_id')
    subset = truth.query('split=="day" and platform_laps>0').copy()
    cohort = pd.read_csv(v3/'confirm_ids.csv').record_id.tolist()
    subset = pd.concat([subset,truth.loc[cohort]])
    subset.loc[cohort,"split"] = "confirm"
    subset.to_csv('continuous/tasks.csv')
    jobs = []
    for rid, row in subset.iterrows():
        r = dict(record_id=rid, **inputs.loc[rid].to_dict())
        assert row.platform_laps==int(row.platform_laps)>0
        jobs.append((r, int(row.platform_laps), ''))
        if rid=='R4210033698':
            jobs.insert(0,(r,1,'single_'))
    return jobs
if __name__=='__main__':
    out.mkdir(exist_ok=True)
    items = jobs()
    print('jobs:',len(items),flush=True)
    with mp.get_context('fork').Pool(53) as p:
        for i,status in enumerate(p.imap_unordered(job, items)):
            print(i+1,*status,flush=True)
