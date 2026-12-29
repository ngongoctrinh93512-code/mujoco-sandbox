"""Bundle local-coordinate plots and audit tables, omitting private absolute locations."""
from .batch import SITE,V3,ROOT
from pathlib import Path
import numpy as np,pandas as pd,json,sys
sys.path.insert(0,str(Path('forecast').resolve()))
from evaluate_routes import paired
from tracks import arc
ref=np.load(V3/'refs'/(SITE+'.npz'))['legs']
traces={}; summary=[]
for f in sorted((ROOT/'joint').glob('*.json')):
    a=json.loads(f.read_text());t=np.load(f.with_suffix('.npz'))
    row={k:a[k] for k in ['case','controller','requested_laps','wind_ms','angle','dynamics_complete','battery_status','failure_reason','cycle_time_s','total_energy_Wh','pp','peak_agl']}
    if a['dynamics_complete'] and a['requested_laps']==4:
        scores=[]
        for lap in range(2,5):
            m=t['lap']==lap;p=t['uav_pos'][m,:2];j=np.flatnonzero(t['loaded'][m])[0]
            pred=np.stack([arc(p[:j+1]),arc(p[j:])])
            scores.append(paired([pred],ref[lap-1:lap])['cte'][0,0])
        row['later_cte']=np.median(scores)
    summary.append(row)
    if a['requested_laps']==1 and not f.stem.startswith('wind'):
        k=np.flatnonzero(t['loaded'])[0]
        traces[f.stem.split('_')[0]]=dict(t=t['t'][::4].round(2).tolist(),xy=t['uav_pos'][::4,:2].round(2).tolist(),h=t['agl'][::4].round(2).tolist(),wh=t['energy_Wh'][::4].round(2).tolist(),cut=int(k//4))
df=pd.DataFrame(summary);df.to_csv(ROOT/'joint.csv',index=False)
print(df[['case','dynamics_complete','cycle_time_s','pp','peak_agl','later_cte']].round(2).to_string(index=False))
road=pd.read_csv(ROOT/'roads.csv')
assert len(road)==60 and len(df)==14, 'wait for full batches before generating'
road['policy']=road.tag.str.startswith('road30').map({True:'bare30',False:'contour'})
r=[]
for z in road.itertuples():
    a=np.load(ROOT/'runs'/z.tag/(z.record_id+'.npz'))
    p=a['uav_pos'][::8,:2];x,y=p.T
    # Given the A->B local basis, recover a north-up map about B.
    E,N=z.east_m,z.north_m;d=np.hypot(E,N)
    pos=np.c_[E+(-E*x+N*y)/d,N+(-N*x-E*y)/d]
    r.append([z.record_id,z.policy,int(z.tag[-1]),pos.round(1).tolist(),round(z.duration_s,1),round(z.Wh),round(z.agl_max_m,1),
              round(z.hull_min_m,1) if np.isfinite(z.hull_min_m) else None,round(z.release_m,1) if np.isfinite(z.release_m) else None,
              z.reason if not z.completed else 'screen' if z.bare30_check else 'review',round(z.takeoff_Wh,1),round(z.landing_Wh,1)])
site=pd.read_csv('terrain/site_candidates.csv')
js=dict(ref=ref.round(2).tolist(),traces=traces,road=r,pads=site[['east_m','north_m','road_class']].values.tolist(),
        closed=json.loads((ROOT/'closed.json').read_text()),cases=json.loads(df.to_json(orient='records',double_precision=2)))
Path('index.html').write_text((ROOT/'page.tpl').read_text().replace('__DATA__',json.dumps(js,separators=(',',':'),allow_nan=False)))
