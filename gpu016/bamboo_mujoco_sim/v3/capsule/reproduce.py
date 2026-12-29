"""Run from the extracted capsule. Inputs contain no trajectory waypoints."""
import json,os,tempfile,shutil
from pathlib import Path
import numpy as np
from src.run_sim import run_single_mujoco_route
from tracks import score,physical
root=Path(__file__).resolve().parent
os.chdir(root)
job=json.load(open('job.json'))
assert set(job)==set('record_id base_lon base_lat far_lon far_lat range_m payload_per_lap_kg wind_ms'.split())
with tempfile.TemporaryDirectory() as p:
 scene=Path(p)/'scene';shutil.copytree(root/'scene',scene)
 f=scene/'scene_meta.json';meta=json.loads(f.read_text())
 for k,v in list(meta.items()):
  if k.endswith('_path'):meta[k]=str(scene/Path(v).name)
 f.write_text(json.dumps(meta))
 cfg=dict(ignore_kml_waypoints=True,keep_telemetry=True,scene_dir=str(scene),dt=.002,telemetry_hz=10,cruise_speed_ms=12.5,seed=int(job['record_id'][1:])%2147483647,control_mode='anti_swing')
 result=run_single_mujoco_route(job,cfg)
frames=result.pop('telemetry')
np.savez_compressed('prediction.npz',**{k:np.asarray([p[k] for p in frames]) for k in frames[0]})
assert result['success'],result['failure_reason']
# Read real flight data exclusively after prediction.
result.update(score(physical('prediction.npz'),np.load('reference.npz')['legs']))
print(json.dumps(result,indent=2))
Path('prediction.json').write_text(json.dumps(result,indent=2))
