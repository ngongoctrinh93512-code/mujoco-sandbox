"""Forensic comparison. Use signed current and trapezoids, truncate at the same final matched frame. Never pad gaps."""
from pathlib import Path
import json,sys
import numpy as np, pandas as pd
sys.path.insert(0,'std')
from extract import stdrows
D=Path('/data/zh_dji_session41/raw')
out=[]
for _,r in pd.read_csv('v42/paired.csv').iterrows():
    c=r.code
    if not np.isfinite(r.observed_pp):continue
    s=pd.DataFrame(stdrows((D/(c+'.std')).read_bytes()))
    t=s.clock_s.round(3)
    s=s.loc[(t<=r.observed_s+.00001)&~t.duplicated(keep='last')].copy()
    t=s.clock_s.round(3).values
    assert t[0]==0 and abs(t[-1]-r.observed_s)<.001 and np.diff(t).max()<.2 and np.diff(t).min()>0
    assert s.batt_V.between(20,80).all() and s.discharge_A.between(-100,1000).all()
    assert abs((s.soc.iloc[0]-s.soc.iloc[-1])-r.observed_pp)<.01
    def integral(a):
        v=np.asarray(a)
        return (np.diff(t)*(v[1:]+v[:-1])*.5).sum()/3600
    V=s.batt_V; I=s.discharge_A
    E=integral(V*I); A=integral(I); B=s.batt_left_Ah.iloc[0]-s.batt_left_Ah.iloc[-1]
    z=json.load(open(f'v42/runs/{c}/engine.json')); P=z['total_energy_Wh']
    out.append(dict(code=c,model=r.model,laps=r.laps,obs_s=r.observed_s,pred_s=r.new_s,obs_pp=r.observed_pp,pred_pp=r.new_pp,error_pp=r.new_err_pp,
        obs_VI_Wh=E,positive_only_Wh=integral(V*I.clip(lower=0)),pred_Wh=P,error_Wh=P-E,pct_error=100*(P/E-1),
        amp_hours=A,delta_remaining_Ah=B,Ah_diff_pct=100*(A/B-1),mean_obs_kw=E*3.6/r.observed_s,mean_pred_kw=P*3.6/r.new_s,
        time_effect_Wh=(r.new_s-r.observed_s)*P/r.new_s,power_effect_Wh=P*r.observed_s/r.new_s-E))
a=pd.DataFrame(out)
a.to_csv('energy/energy_wh.csv',index=False,float_format='%.5f')
print(a.round(2).to_string(index=False))
print('MAE Wh,MAPE,MedAPE,total difference %,Ah max %,clip max Wh',a.error_Wh.abs().mean(),a.pct_error.abs().mean(),a.pct_error.abs().median(),100*(a.pred_Wh.sum()/a.obs_VI_Wh.sum()-1),a.Ah_diff_pct.abs().max(),(a.positive_only_Wh-a.obs_VI_Wh).abs().max())
print('VI total,sim total',a.obs_VI_Wh.sum(),a.pred_Wh.sum())
