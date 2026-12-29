from contracts.airframes import MODELS,profile
from contracts.schema import SimConfig
from src.physics.propulsion_battery import PropulsionBatteryModel
from experiment.scenario import setup
from src.run_sim import run_single_mujoco_route
from pathlib import Path
import math,json
s=json.loads(Path("experiment/example.json").read_text())
for m,air in MODELS.items():
    tq,r,cfg=setup(dict(s,model=m))
    assert r['model']==m and cfg['start_pct']==98 and cfg['reserve_pct']==10
    pb=PropulsionBatteryModel(SimConfig(aircraft=m,start_pct=98,reserve_pct=10))
    assert math.isclose(pb.soc,.98) and math.isclose(pb.usable_energy_Wh,1894.2)
    assert math.isclose(pb.compute_power_kW(149.9*9.81)*air.hover_min/.06,air.Wh)
    assert air.audit(90.,1.6)['over_reference_mass']==(m=='T100')
for v in [dict(s,model=None),dict(s,model='FC200'),dict(s,reserve_pct=100),dict(s,battery_Wh=1200),dict(s,sling_m=9)]:
    try: setup(v)
    except ValueError: continue
    raise AssertionError(v)
try: run_single_mujoco_route({'model':'T100'},{'model':'T100S'})
except ValueError: pass
else: raise AssertionError('inconsistent model')
print("OK profiles, hover equivalents, charge, load flags, selector, unsupported cases")

try: run_single_mujoco_route({}, {})
except ValueError: pass
else: raise AssertionError('missing model')
