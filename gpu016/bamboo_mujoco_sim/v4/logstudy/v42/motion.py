"""Kinematics only. Never label a movement class as pickup or release."""
from pathlib import Path
import pandas as pd,numpy as np
from .calibrate import ROOT,OLD

def blocks(t,vxy,vz,n):
    dt=np.diff(t)
    x=vxy[:-1];z=np.abs(vz[:-1])
    ok=(dt>0)&(dt<=.5)&np.isfinite(x)&np.isfinite(z)
    slow=np.hypot(x,z)<1
    masks={'slow':slow,'up':(~slow)&(z>=x)&(vz[:-1]>0),
           'down':(~slow)&(z>=x)&(vz[:-1]<0),'horizontal':(~slow)&(z<x)}
    assert np.all(np.sum(list(masks.values()),axis=0)[ok]==1)
    out={k:dt[v&ok].sum()/n for k,v in masks.items()}
    out['missing']=dt[~ok].sum()/n
    out['vertical']=out['up']+out['down']
    out['total']=dt.sum()/n
    return out

def main():
    d=pd.read_csv(ROOT/'paired.csv')
    rows=[]
    for r in d.itertuples():
        obs=pd.read_csv(OLD/'evaluated'/r.code/'matched.csv')
        m=blocks(obs.elapsed_s.to_numpy(),obs.speed_ms.to_numpy(),obs.vz_ms.to_numpy(),r.laps)
        y=dict(code=r.code,model=r.model,group=r.group,fold=r.fold,laps=r.laps,**{'real_'+k:v for k,v in m.items()})
        for prefix,root in [('old',OLD),('new',ROOT)]:
            if prefix=='new' and r.status!='complete':continue
            with np.load(root/'runs'/r.code/'telemetry.npz') as z:
                v=z['uav_vel']
                runs=blocks(z['t'],np.linalg.norm(v[:,:2],axis=1),v[:,2],r.laps)
                y.update({prefix+'_'+k:v for k,v in runs.items()})
        rows.append(y)
    q=pd.DataFrame(rows)
    q.to_csv(ROOT/'flight_motion.csv',index=False,float_format='%.4f')
    g=q.groupby(['model','fold','group'])
    agg=g[[k for k in q if k.startswith(('real_', 'old_', 'new_'))]].median()
    agg['flights']=g.size()
    agg['new_complete']=g.new_total.count() if 'new_total' in q else 0
    agg.to_csv(ROOT/'site_motion.csv',float_format='%.4f')
    cols=[p+'_'+k for k in ['slow','vertical','horizontal','total'] for p in ['real','old','new'] if p+'_'+k in q]
    print(agg[cols].round(1).to_string())
if __name__=='__main__': main()
