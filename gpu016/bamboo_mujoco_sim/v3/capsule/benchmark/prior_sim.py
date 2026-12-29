import os,sys,traceback,json,hashlib,multiprocessing as mp
from pathlib import Path
import pandas as pd,numpy as np
from src.run_sim import run_single_mujoco_route,build_scene_from_endpoints,_verify_scene_raycast
fields='record_id base_lon base_lat far_lon far_lat range_m payload_per_lap_kg wind_ms'.split()
def one(job):
 r,tag=job
 assert set(r)==set(fields+['waypoints_to_B','waypoints_to_A'])
 rid=r['record_id']
 out=Path(tag);out.mkdir(exist_ok=True)
 dest=out/(rid+'.json')
 if dest.exists():return 'cached'
 try:
  sd=Path('../scenes').resolve()/rid
  if not (sd/'scene_meta.json').exists():
   build_scene_from_endpoints(r['base_lon'],r['base_lat'],r['far_lon'],r['far_lat'],rid,sd,pad_m=130,grid_step_m=5,s2_path=None)
  meta=json.loads((sd/'scene_meta.json').read_text())
  check=_verify_scene_raycast(sd,meta)
  cfg=dict(ignore_kml_waypoints=False,keep_telemetry=True,scene_dir=str(sd),dt=.001 if tag=='fine' else .002,telemetry_hz=10,cruise_speed_ms=12.5,seed=int(rid[1:])%2147483647,control_mode='baseline' if tag=='pid' else 'anti_swing')
  result=run_single_mujoco_route(r,cfg)
  tel=result.pop('telemetry')
  np.savez_compressed(out/(rid+'.npz'),**{k:np.asarray([p[k] for p in tel]) for k in tel[0]})
  result.update(ray=check,dt=cfg['dt'],seed=cfg['seed'],last=tel[-1]['phase'],n=len(tel))
  tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(dest)
  return result['failure_reason'] or 'ok'
 except Exception:
  (out/(rid+'.err')).write_text(traceback.format_exc())
  return 'error'
if __name__=='__main__':
 rows=pd.read_csv('../jobs.csv').to_dict('records')
 jobs=[(r,'main') for r in rows[int(sys.argv[1]):int(sys.argv[2])]]
 with mp.Pool(int(os.environ.get('WORKERS',80))) as pool:
  for i,s in enumerate(pool.imap_unordered(one,jobs)):
   print(i+1,s,flush=True)
   if i==9 and not list(Path('main').glob('*.json')) and len(list(Path('main').glob('*.err')))>=10:raise RuntimeError('batch preflight failed')
  if int(sys.argv[1])!=0: sys.exit(0)
  for i,s in enumerate(pool.imap_unordered(one,[(r,t) for r in rows[32:48] for t in ['fine','pid']])):print('paired',i+1,s,flush=True)
