"""Run frozen V4.2 on prior V4.1 flight cases. No additional fitting."""
import os, json, csv, time, hashlib
from pathlib import Path
import multiprocessing as mp
from fleet.closed import tasks
from logstudy.v42.run import PARAM,Candidate,run_single_mujoco_route
F=Path('logstudy/energy')
R=F/'results';R.mkdir(exist_ok=True)
old={r['record_id']:r for r in csv.DictReader(open('fleet/closed_results.csv'))}
def run(pair):
    r,o=pair
    p=R/(r['record_id']+'.json')
    if p.exists():return 'existing'
    cfg=dict(o,runner_cls=Candidate)
    cfg.update({k:PARAM[r['model']][k] for k in ['cruise_clearance_m','hook_dwell_s','release_dwell_s']})
    try:
        z=run_single_mujoco_route(r,cfg)
        z.pop('sim_xy',None)
        p.with_suffix('.tmp').write_text(json.dumps(z,allow_nan=False))
        p.with_suffix('.tmp').replace(p)
        return 'ok' if z['dynamics_complete'] else 'incomplete'
    except Exception as e:
        return type(e).__name__
if __name__=='__main__':
    items=[(r,o) for r,o in tasks() if int(old[r['record_id']]['laps'])==o['mission_laps'] and old[r['record_id']]['obs_pp']!='' and old[r['record_id']]['mass_flag']=='False']
    print(len(items),flush=True)
    assert len(items)==70
    with mp.Pool(60) as pool:
        for n,result in enumerate(pool.imap_unordered(run,items)): print(n+1,result,flush=True)
