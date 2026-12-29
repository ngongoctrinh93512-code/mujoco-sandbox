"""Run from V4 as module logstudy.v43.dynamics. Fixed V4.1 physics, no V4.2 fitted height or waits.
Use mean simulated nominal drain rate as a candidate for the hybrid. Never condition on measured duration.
"""
from pathlib import Path
import json, os, time, multiprocessing as mp, csv, hashlib, traceback, math
from src.terrain.fabdem_builder import build_scene_from_endpoints
from src.run_sim import run_single_mujoco_route
from .data import ROOT
R=ROOT/'dynamics';R.mkdir(exist_ok=True)
def one(a):
    code=a['code']; out=R/(code+'.json')
    if out.exists():return json.loads(out.read_text())['status']
    try:
        scene=R/code
        vals=[float(a[k]) for k in ['base_lon','base_lat','far_lon','far_lat']]
        meta=build_scene_from_endpoints(*vals,code,scene,pad_m=130,grid_step_m=5,fabdem_path=Path(a['raster']),s2_path=None)
        assert abs(meta['distance_m']-float(a['range_m']))<max(5,.05*float(a['range_m']))
        assert 0 < meta['z_span'] < 1500
        route=dict(record_id=code,model=a['model'],range_m=float(a['range_m']),wind_ms=float(a['wind_ms']),payload_per_lap_kg=float(a['payload_per_lap_kg']))
        cfg=dict(ignore_kml_waypoints=True,keep_telemetry=False,scene_dir=str(scene),mission_laps=int(a['laps']),
            cruise_speed_ms=12.5,seed=int(code[1:9],16)%2147483647,telemetry_hz=5,start_pct=float(a['battery_start_pct']))
        z=run_single_mujoco_route(route,cfg)
        z.pop('sim_xy',None)
        z['status']='complete' if z['dynamics_complete'] else 'incomplete'
        if z['dynamics_complete']:
            assert len(z['deliveries'])==cfg['mission_laps'] and z['phase_ledger'][-1]['phase']=='LAND_A'
            for k,total in [('energy_Wh','total_energy_Wh'),('duration_s','cycle_time_s')]:
                assert z[total]>0 and abs(sum(s[k] for s in z['phase_ledger'])-z[total])<1e-5
    except Exception as e:
        (R/(code+'.err')).write_text(traceback.format_exc())
        z={'status':'error_'+type(e).__name__}
    out.with_suffix('.tmp').write_text(json.dumps(z,allow_nan=False));out.with_suffix('.tmp').replace(out)
    return z['status']
if __name__=='__main__':
    from collections import Counter
    import fcntl
    lock=(ROOT/'batch.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=list(csv.DictReader(open(ROOT/'private_jobs.csv')))
    for stage in ['pilot','formal']:
        a=sorted([r for r in jobs if r['stage']==stage],key=lambda r:-int(r['laps'])*(80+float(r['range_m'])/5))
        assert len(a)==(60 if stage=='pilot' else 600)
        print('START',stage,len(a),flush=True)
        counter=Counter()
        with mp.Pool(min(len(a),80)) as pool:
            for i,result in enumerate(pool.imap_unordered(one,a)):
                counter[result]+=1
                print(stage,i+1,dict(counter),flush=True)
        if stage=='pilot' and any(k.startswith('error') for k in counter):raise RuntimeError('pilot structural errors')
    print('finished',flush=True)
