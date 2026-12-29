"""Single experiment with explicit inputs. Reuses frozen geometry, never fetches flight outcomes."""
from pathlib import Path
import argparse,json,numpy as np
from .batch import V3,ROOT,_rdp_simplify,run_single_mujoco_route,proposals,TerrainQuery
from .joint import LowTarget,HighTarget,Bare30Runner,ContourRunner,MissionRunner
from .score import gaps
import re
from contracts.airframes import profile
def setup(s):
    air=profile(s.get('model'))
    if 'battery_Wh' in s or 'usable_fraction' in s:
        raise ValueError('Use model and start_pct/reserve_pct in v4.1')
    if not 0 <= s['reserve_pct'] < s['start_pct'] <= 100:
        raise ValueError('Invalid charge budget')
    rid=s['site']
    if not re.fullmatch('[RC][0-9]+',rid):raise ValueError('site must be a local scene ID')
    sd=((Path('terrain') if rid.startswith('C') else V3)/'scenes'/rid).resolve()
    tq=TerrainQuery(sd/'scene_meta.json')
    if not (0<s['payload_kg'] and s['wind_ms']>=0 and 10<=s['sling_m']<=15):raise ValueError('invalid resource assumption')
    if type(s['laps'])!=int or s['laps']<1 or s['index'] not in range(5):raise ValueError('invalid lap count or route index')
    r=dict(record_id=rid,model=air.name,payload_per_lap_kg=s['payload_kg'],wind_ms=s['wind_ms'],range_m=tq.pad_B[0])
    method=s['route'];k=s['index']
    if method=='corridor':
        a=proposals(tq)[k];arr=[a,a[::-1]]
    elif method=='first':
        arr=np.load(Path('forecast/routes')/(rid+'.npz'))['routes'][k]
    elif method=='straight':arr=[]
    else:raise ValueError(method)
    for leg,a in zip(['waypoints_to_B','waypoints_to_A'],arr):
        if a[:,1].min()<tq.y_min or a[:,1].max()>tq.y_max:raise ValueError('route outside scene')
        r[leg]=_rdp_simplify(a,tol_m=.55).tolist()
    runners=dict(original=MissionRunner,contour=ContourRunner,bare30=Bare30Runner,low=LowTarget,high=HighTarget)
    cfg=dict(keep_telemetry=True,start_pct=s['start_pct'],reserve_pct=s['reserve_pct'],mission_laps=s['laps'],wind_dir_deg=s['wind_angle_deg'],sling_length_m=s['sling_m'],scene_dir=str(sd),
             runner_cls=runners[s['controller']],dt=.002,telemetry_hz=10,seed=s['seed'],cruise_speed_ms=12.5,max_time_s=1200*s['laps'])
    return tq,r,cfg
def main():
    p=argparse.ArgumentParser();p.add_argument('spec',type=Path);p.add_argument('dest',type=Path);p.add_argument('--check',action='store_true')
    a=p.parse_args();s=json.loads(a.spec.read_text());tq,r,cfg=setup(s)
    print(r['record_id'],r['range_m'],cfg['runner_cls'].__name__,s['route'],s['index'],s['laps'],flush=True)
    if a.check:return
    a.dest.mkdir(exist_ok=False,parents=True)
    z=run_single_mujoco_route(r,cfg)
    tel=z.pop('telemetry');t={k:np.asarray([p[k] for p in tel]) for k in tel[0]}
    np.savez_compressed(a.dest/'telemetry.npz',**t)
    wh=z['total_energy_Wh'];budget=z['battery_budget_Wh']
    audit=dict(inputs=s,complete=z['dynamics_complete'],reason=z['dynamics_failure'],elapsed_s=z['cycle_time_s'],Wh=wh,
               demand_pp=100*wh/z['airframe']['nominal_Wh'],airframe=z['airframe'],end_pct=z['end_pct_unclipped'],budget_Wh=budget,exceeded=wh>budget,peak_agl_m=float(t['agl'].max()),
               delivery_errors_m=[v['delivery_error_m'] for v in z['deliveries']],**gaps(tq,t))
    for name,obj in [('audit',audit),('engine',z)]:
        (a.dest/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False))
    print(audit)
if __name__=='__main__':main()
