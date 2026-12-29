"""One-cycle endpoint sensitivity experiment on gpu016. Run from v4."""
from pathlib import Path
import json, traceback, multiprocessing as mp
import pandas as pd
from fleet.closed import tasks, run_single_mujoco_route
from experiment.policy import ContourRunner, Bare30Runner
class LowTarget(ContourRunner):
    target_agl=25.
class HighTarget(Bare30Runner):
    target_agl=34.
ROOT=Path('fleet/sensitivity')
RID='R4210033698'
SCENARIOS=dict(reference={},model100=dict(model='T100'),sling12=dict(sling_length_m=12.),sling15=dict(sling_length_m=15.),
        speed10=dict(cruise_speed_ms=10.),speed13p8=dict(cruise_speed_ms=13.8),
        hook10=dict(hook_dwell_s=15.5),release10=dict(release_dwell_s=14.5),
        wind4=dict(wind_speed_ms=4.),heavier10=dict(m_payload_kg=73.01),
        soft34=dict(runner_cls=ContourRunner),soft25=dict(runner_cls=LowTarget),
        slow34=dict(runner_cls=HighTarget),slow25=dict(runner_cls=Bare30Runner))
def run(job):
    r,c,k=job
    r=r.copy();c=c.copy()
    opt=SCENARIOS[k].copy()
    if 'model' in opt: r['model']=opt.pop('model')
    if 'wind_speed_ms' in opt: opt['gust_amp_ms']=min(2.,r['wind_ms']*.25)
    c.update(opt)
    c.update(keep_telemetry=True,mission_laps=1)
    try:
        z=run_single_mujoco_route(r,c)
        t=z.pop('telemetry')
        z.update(case=k,controller=c['runner_cls'].__name__ if 'runner_cls' in c else 'MissionRunner',
            peak_agl=max(a['agl'] for a in t),pp=z['total_energy_Wh']*100/z['airframe']['nominal_Wh'])
        (ROOT/(k+'.json')).write_text(json.dumps(z,allow_nan=False,indent=2))
        return k,z['dynamics_complete'],z['dynamics_failure'],z['cycle_time_s'],z['pp']
    except Exception:
        (ROOT/(k+'.err')).write_text(traceback.format_exc())
        return k,'error'
if __name__=='__main__':
    r,c=next((r,c) for r,c in tasks() if r['record_id']==RID)
    print(r,c,flush=True)
    with mp.Pool(14) as p:
        for out in p.imap_unordered(run,[(r,c,k) for k in SCENARIOS]): print(out,flush=True)
