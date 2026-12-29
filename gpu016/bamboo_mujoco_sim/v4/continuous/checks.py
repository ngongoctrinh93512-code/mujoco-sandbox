"""Fast invariant tests on the actual V3 scene, without rerunning all sorties."""
from pathlib import Path
import sys
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from src.run_sim import run_single_mujoco_route
from src.terrain.elevation import TerrainQuery
from src.physics.propulsion_battery import PropulsionBatteryModel
from src.control.antiswing import AntiSwingController
from contracts.schema import SimConfig
from battery import audit
import pandas as pd
import mujoco
rid='R4210033698'
scene=here.parents[1]/'v3/scenes'/rid
tq=TerrainQuery(scene/'scene_meta.json')
rng=np.random.default_rng(15)
x=rng.uniform(tq.x_min-50,tq.x_max+50,800)
y=rng.uniform(tq.y_min-50,tq.y_max+50,800)
for field in [tq.z_grid,tq._dz_dx,tq._dz_dy]:
    assert np.array_equal(tq._bilinear_sample(field,x,y),
                          np.array([tq._bilinear_sample(field,i,j) for i,j in zip(x,y)]))
print('Scalar bilinear matches vectorized output including clipped edges: 2,400 samples')
for bad in [0,-1,0.5,True]:
    try:run_single_mujoco_route(dict(record_id=rid),dict(legacy_v4=True,scene_dir=scene,mission_laps=bad))
    except ValueError as exc:assert 'mission_laps' in str(exc)
    else:raise AssertionError(bad)
print('Invalid mission lengths rejected')
anti=AntiSwingController(SimConfig())
anti.reset(np.array([0.,0.]))
anti.reset()
p,_,_=anti.shape_reference(np.array([460.,0.,14.]),np.zeros(3),np.zeros(3),.002,True)
assert np.allclose(p,[460.,0.,14.])
print('ZVD memory first loaded command initialized at the pickup')
class Meter(PropulsionBatteryModel):
    def _resolve_ids(self, model):return (0,1,2,3),1
body='<worldbody><body><freejoint name="x"/><geom type="sphere" size="1"/></body></worldbody>'
acts='<actuator>'+''.join('<motor joint="x"/>' for i in range(4))+'</actuator>'
m=mujoco.MjModel.from_xml_string('<mujoco>'+body+acts+'</mujoco>')
d=mujoco.MjData(m)
meter=Meter(SimConfig())
meter.energy_Wh=meter.usable_energy_Wh
state=meter.step_actuators_and_power(m,d,0,[0,0,0],.002)
assert state['usable_margin_Wh']<0 and np.isclose(state['soc'],.1,atol=1e-6)
print('SOC 10% at the 90% usable limit, excess labeled separately')
raw=audit(pd.read_csv(here/'tasks.csv').record_id)
assert raw.obs_pp.count()==62 and (raw.battery_reason=='invalid_sentinel').sum()==9
print(raw.battery_reason.value_counts().to_dict())
