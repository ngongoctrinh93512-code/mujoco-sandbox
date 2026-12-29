"""Static, self-contained dynamic diagnostic for sorties with one-to-one lap counts."""
from pathlib import Path
import pandas as pd,numpy as np
import json,sys
here=Path(__file__).resolve().parent
v3=here.parents[1]/'v3'
prefix='partial_' if '--partial' in sys.argv else ''
rows=pd.read_csv(here/(prefix+'missions.csv'))
trips=pd.read_csv(here/(prefix+'trips.csv'))
stages=pd.read_csv(here/(prefix+'phases.csv'))
rows=rows[rows.cte_m.notna()]
labels='TAKEOFF_A RECLIMB_A CRUISE_TO_B DESCEND_HOOK_B LIFT_OFF_B CLIMB_CRUISE_TO_A SETTLE_RELEASE_A LAND_A'.split()
cases=[]
for r in rows.itertuples():
    rid=r.record_id
    with np.load(v3/'refs'/(rid+'.npz')) as ref: obs=ref['legs']
    with np.load(here/'runs'/(rid+'.npz')) as sim:
        t=sim['t']; xy=sim['uav_pos'][:,:2]
        z=sim['agl']; e=sim['energy_Wh']; lap=sim['lap']
    q=dict(id=rid,span=r.span_m,group=r.split,obs_s=r.obs_s,pred_s=r.pred_s,obs_pp=r.obs_pp if np.isfinite(r.obs_pp) else None,
           pp=r.pred_pp,wh=r.pred_Wh,mass=r.payload_per_lap_kg,status=r.battery_status,items=[])
    for l in trips[trips.record_id==rid].itertuples():
        v=stages[(stages.record_id==rid)&(stages.lap==l.lap)]
        phases=[[labels.index(s.phase),round(s.start_s,3),round(s.end_s,3),round(s.energy_Wh,3)] for s in v.itertuples()]
        idx=np.flatnonzero(lap==l.lap)
        idx=np.unique(np.r_[idx[::4],idx[-1]])
        pos=np.column_stack([t,xy,z,e])[idx].round(2)
        item=dict(obs=obs[l.lap-1].round(2).tolist(),frames=pos.tolist(),phases=phases,
                  cte=l.cte_m,fr=l.frechet_m,s=l.lap_s,wh=l.energy_Wh)
        q['items'].append(item)
    cases.append(q)
assert cases
doc=(here/'replay.tpl').read_text().replace('/*DATA*/',json.dumps(cases,separators=(',',':'),allow_nan=False))
(here/(prefix+'replay.html')).write_text(doc)
print(len(cases),'cases',len(doc),'chars')
