"""Whole-window diagnostics, not a decomposition of real hooking or waiting events."""
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).parent.resolve()

def profile(t,xy,vz):
    dt=np.diff(t)
    valid=np.isfinite(xy[:-1]) & np.isfinite(vz[:-1]) & (dt>0) & (dt<=.5)
    speed=np.hypot(xy[:-1],vz[:-1])
    result={'observed_seconds':float(dt[valid].sum()), 'excluded_seconds':float(dt[~valid].sum())}
    for k in (.5,1.,2.):
        result[f'low_speed_{k:g}_s']=float(dt[valid&(speed<k)].sum())
    result['moving_s']=result['observed_seconds']-result['low_speed_1_s']
    result['integrated_horizontal_m']=float((dt[valid]*xy[:-1][valid]).sum())
    result['integrated_abs_vertical_m']=float((dt[valid]*abs(vz[:-1][valid])).sum())
    return result

def main():
    runs=pd.read_csv(ROOT/'metrics.csv')
    rows=[]
    for code in runs.loc[runs.eval_status=='aligned','code']:
        obs=pd.read_csv(ROOT/'evaluated'/code/'matched.csv')
        with np.load(ROOT/'runs'/code/'telemetry.npz',allow_pickle=False) as s:
            obs_stats=profile(obs.elapsed_s.to_numpy(),obs.speed_ms.to_numpy(),obs.vz_ms.to_numpy())
            sim_stats=profile(s['t'],np.linalg.norm(s['uav_vel'][:,:2],axis=1),s['uav_vel'][:,2])
        r={'code':code,'model':runs.loc[runs.code==code,'model'].iloc[0]}
        # Non-overlapping 10-frame windows at ~10 Hz, excluding gaps or missing values.
        t,h,v=(obs[k].to_numpy() for k in ['elapsed_s','height_m','vz_ms'])
        i=np.arange(0,len(t)-10,10)
        i=i[(t[i+10]-t[i]<1.5)&(t[i+10]>t[i])]
        a=(h[i+10]-h[i])/(t[i+10]-t[i])
        b=np.array([v[j:j+10].mean() for j in i])
        keep=np.isfinite(a)&np.isfinite(b)
        if keep.sum()>1:
            a,b=a[keep],b[keep]
            r.update(obs_vz_height_rate_corr=np.corrcoef(a,b)[1,0],obs_vz_height_rate_mae=np.mean(abs(a-b)))
        for pref,item in [('obs',obs_stats),('sim',sim_stats)]:
            r.update({pref+'_'+k:v for k,v in item.items()})
        rows.append(r)
    d=pd.DataFrame(rows)
    d.to_csv(ROOT/'timing.csv',index=False,float_format='%.6f')
    agg=d.groupby('model').mean(numeric_only=True)
    agg.to_csv(ROOT/'timing_by_model.csv',float_format='%.6f')
    print(agg.T.round(2).to_string())

if __name__=='__main__':main()
