"""Contract tests on a synthetic mini-fixture and an optional archive. No validation claims."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import sys

import numpy as np
import pandas as pd
from score import score


def check(root):
    obs, engine, sim = (root/k for k in ('obs.csv','engine.json','telemetry.npz'))
    t=np.arange(21)/10
    np.savez(sim,t=t,uav_vel=np.c_[t,t*0,t*0+2],uav_pos=np.c_[t,t,2*t+100],
             agl=t+5,energy_Wh=t*5)
    data=dict(model='T100S', dynamics_complete=True, cycle_time_s=2.,
              airframe=dict(nominal_Wh=100.), total_energy_Wh=10.)
    engine.write_text(json.dumps(data))
    df=pd.DataFrame(dict(t_s=[1,2,2,3,4],height_m=[0,2,2,4,6],speed_ms=[0,1,1,2,3],
                         vz_ms=[2]*5,soc_pct=[98,93,93,88,83]))
    df.to_csv(obs,index=False)
    kw=dict(sim=sim,engine=engine,model='T100S',takeoff=1,landing=3)
    r,frame=score(obs,height_ref='takeoff',**kw)
    m=r['simulation']
    assert r['samples']==3 and r['repeated_times']==1
    assert m['duration_error_s']==m['soc_error_pp']==0
    for k in ('height_takeoff_m','speed_ms','vz_ms','used_pp'):
        assert m['errors'][k]['mae']==0 and m['errors'][k]['paired']==3
    r,_=score(obs,height_ref='radar_surface',**kw)
    assert r['simulation']['errors']['height_bare_ground_m']['paired']==0
    assert r['simulation']['errors']['height_takeoff_m']['paired']==0
    r,_=score(obs,**dict(kw,landing=4))
    assert r['simulation']['outside_or_in_sim_gap']==1 and r['simulation']['duration_error_s']==-1
    df.loc[2,'speed_ms']=3
    df.loc[3,'soc_pct']=-1
    df['height_m_valid']=[1,0,0,1,1]
    df.to_csv(obs,index=False)
    r,_=score(obs,**kw)
    assert r['conflicting_times']==1 and r['missing']['speed_ms']==1 and r['missing']['height_m']==1
    assert r['simulation']['soc_error_pp'] is None
    try: score(obs,**dict(kw,model='T100'))
    except ValueError: pass
    else: raise AssertionError('mismatched aircraft')
    data.update(height_ref='dsm',start_imputed=True)
    engine.write_text(json.dumps(data))
    r,_=score(obs,height_ref='bare_ground',**kw)
    assert r['simulation']['errors']['height_bare_ground_m']['paired']==0
    assert r['simulation']['errors']['used_pp']['paired']==0
    data['dynamics_complete']=False
    engine.write_text(json.dumps(data))
    r,_=score(obs,**kw)
    assert r['simulation']['status']=='incomplete_simulation'
    print('PASS common clock, duplicate/conflicting frames, height reference, out-of-window, missing SOC, model rejection, incomplete simulation')


def archive(root,p):
    # Legacy simulation has no aircraft label. Deliberately use only the unscored reader.
    with np.load(p,allow_pickle=False) as f:
        use=np.arange(0,len(f['t']),10)
        df=pd.DataFrame(dict(t_s=f['t'][use],height_m=f['agl'][use],height_ref='bare_ground',
                             speed_ms=np.linalg.norm(f['uav_vel'][use,:2],axis=1),soc_pct=f['soc'][use]*100))
    obs=root/'archive.csv'
    df.to_csv(obs,index=False)
    r,frame=score(obs)
    assert r['samples']==len(df) and abs(r['by_height_reference']['bare_ground']['maximum']-df.height_m.max())<1e-5
    print('PASS archived simulation input',len(frame),'samples, no measured observations')

with TemporaryDirectory() as d:
    check(Path(d))
    if len(sys.argv)>1:
        archive(Path(d),Path(sys.argv[1]))
