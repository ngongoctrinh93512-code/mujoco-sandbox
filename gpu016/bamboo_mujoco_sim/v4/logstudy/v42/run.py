"""Execute exactly one frozen candidate; no inspection of observed values during flight."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import os,json,csv,hashlib,time
from pathlib import Path
import numpy as np
from src.run_sim import run_single_mujoco_route
from src.control.mission_fsm import MissionRunner
from .calibrate import ROOT,OLD
PARAM=json.loads((ROOT/'params.json').read_text())

class Candidate(MissionRunner):
    def _advance_pos_vel(self,pos,vel,target_pos,max_speed_xy,acc,dec,vz_min,vz_max,az,*args,**kwargs):
        p=PARAM[self.config.aircraft]
        return super()._advance_pos_vel(pos,vel,target_pos,max_speed_xy,acc,dec,
                       max(vz_min,-p['down_cap']),min(vz_max,p['up_cap']),az,*args,**kwargs)

def job(row):
    code=row['code']; model=row['model']
    dest=ROOT/'runs'/code
    dest.mkdir(exist_ok=False)
    old=json.loads((OLD/'runs'/code/'engine.json').read_text())
    assert old['model']==model
    base=old['sim_config']
    scene=OLD/'scenes'/code
    span=json.loads((scene/'scene_meta.json').read_text())['distance_m']
    r=dict(record_id=code,model=model,payload_per_lap_kg=base['m_payload_kg'],wind_ms=base['wind_speed_ms'],range_m=span)
    p=PARAM[model]
    cfg=dict(keep_telemetry=True,ignore_kml_waypoints=True,scene_dir=str(scene),runner_cls=Candidate,
             mission_laps=old['requested_laps'])
    for k in ['start_pct','reserve_pct','telemetry_hz','cruise_speed_ms','seed','dt','max_time_s','sling_length_m','wind_dir_deg','gust_amp_ms']:
        cfg[k]=base[k]
    for k in ['cruise_clearance_m','hook_dwell_s','release_dwell_s']:
        cfg[k]=p[k]
    z=run_single_mujoco_route(r,cfg)
    tel=z.pop('telemetry')
    z.update(height_ref='dsm',surface='Copernicus DSM 30m',start_imputed=old['start_imputed'],candidate=p)
    keys=['t','phase','uav_pos','uav_vel','soc','energy_Wh','power_kW','lap','agl','loaded','swing_deg']
    if tel:
        np.savez_compressed(dest/'telemetry.npz',**{k:np.asarray([a[k] for a in tel]) for k in keys})
    (dest/'engine.json').write_text(json.dumps(z,allow_nan=False))
    return 'complete' if z['dynamics_complete'] else 'incomplete'

def main():
    os.chdir(ROOT)
    rows=list(csv.DictReader(open('split.csv')))
    assert len(rows)==24
    (ROOT/'runs').mkdir(exist_ok=False)
    files=['split.csv','params.json','calibrate.py','run.py']
    (ROOT/'freeze.sha256').write_text(''.join(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in files))
    with ProcessPoolExecutor(max_workers=24) as pool, open('queue.csv','w') as f:
        tasks={pool.submit(job,r):r for r in rows}
        out=csv.writer(f);out.writerow(['code','model','fold','status']);f.flush()
        for n,t in enumerate(as_completed(tasks),1):
            row=tasks[t]
            try: status=t.result()
            except Exception as e: status='error_'+type(e).__name__
            out.writerow([row['code'],row['model'],row['fold'],status]);f.flush()
            print(n,row['code'],row['model'],status,flush=True)
    print('done',flush=True)
if __name__=='__main__': main()
