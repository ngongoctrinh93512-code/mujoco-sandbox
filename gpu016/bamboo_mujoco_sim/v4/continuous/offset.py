"""Exploratory, cross-site additive residuals. No fitted parameters enter the simulator."""
from pathlib import Path
import json
from battery import audit
import pandas as pd, numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree
here=Path(__file__).resolve().parent
v3=here.parents[1]/'v3'
def fit():
    v=pd.read_csv(v3/'results.csv')
    tasks=pd.read_csv(here/'tasks.csv')
    target=v[v.record_id.isin(tasks.record_id)]
    assert len(target)==len(tasks)==114
    candidate=v[v.split.isin(['dev','test']) & (v.success==True)
        & ~v.site_id.isin(target.site_id) & ~v.aircraft_fe.isin(target.aircraft_fe)].copy()
    tr=Transformer.from_crs(4326,32648,always_xy=True)
    def points(d,p):return np.stack(tr.transform(d[p+'_lon'],d[p+'_lat']),axis=1)
    index=cKDTree(np.vstack([points(target,k) for k in ('base','far')]))
    candidate['separation_m']=np.minimum(*[index.query(points(candidate,k))[0] for k in ('base','far')])
    readings=audit(candidate.record_id)
    rows=[]
    for r in candidate[candidate.separation_m>=500].itertuples():
        # Approximate v4 continuous cost on v3 calibration sorties only. Subtract the surplus
        # landing and takeoff of repeated v3 laps, add 2.5 s of re-climb at takeoff mean power.
        with np.load(v3/'final/main'/(r.record_id+'.npz')) as a:
            t,e,phase=a['t'],a['energy_Wh'],a['phase']
            it=np.flatnonzero(phase=='TAKEOFF_A')[-1]
            il=np.flatnonzero(phase=='LAND_A')[0]
            skipped_s=t[it]+r.cycle_time_s-t[il]-2.5
            skipped_wh=e[it]+r.total_energy_Wh-e[il]-2.5*e[it]/t[it]
        n=r.platform_laps
        approx_s=n*r.cycle_time_s-(n-1)*skipped_s
        approx_pp=100*(n*r.total_energy_Wh-(n-1)*skipped_wh)/2152.5
        rows.append(dict(record_id=r.record_id,site_id=r.site_id,separation_m=r.separation_m,platform_laps=n,
            seconds_per_lap=(r.flight_s-approx_s)/n,battery_reason=readings.loc[r.record_id,'battery_reason'],pp_per_lap=(readings.loc[r.record_id,'obs_pp']-approx_pp)/n))
    d=pd.DataFrame(rows)
    d.to_csv(here/'offset_train.csv',index=False)
    # Equal weight per site, independent of how many missions it provided.
    med=d.groupby('site_id')[['seconds_per_lap','pp_per_lap']].median()
    pars={'train_n':len(d),'train_sites':len(med),'positive_n':int(d.pp_per_lap.count()),
          'positive_sites':int(med.pp_per_lap.count()),'min_separation_m':d.separation_m.min(),
          'delta_s_per_lap':med.seconds_per_lap.median(),'delta_pp_per_lap':med.pp_per_lap.median()}
    print(pars)
    (here/'offset_model.json').write_text(json.dumps(pars,indent=2))
    return pars
def evaluate(pars):
    d=pd.read_csv(here/'missions.csv')
    d['residual_adjusted_s']=d.pred_s+d.requested_laps*pars['delta_s_per_lap']
    d['residual_adjusted_pp']=d.pred_pp+d.requested_laps*pars['delta_pp_per_lap']
    d[['record_id','split','residual_adjusted_s','residual_adjusted_pp']].to_csv(here/'offset_predictions.csv',index=False)
    scores={}
    for label,g in d[d.dynamics_complete].groupby('split'):
        q=g[g.obs_pp>0]
        scores[label]=dict(n=len(g),pos_n=len(q),
            time_MAE_s=(g.residual_adjusted_s-g.obs_s).abs().mean(),
            time_MdAPE_pct=((g.residual_adjusted_s/g.obs_s-1).abs()*100).median(),
            time_bias_pct=(g.residual_adjusted_s.sum()/g.obs_s.sum()-1)*100,
            pos_battery_MAE_pp=(q.residual_adjusted_pp-q.obs_pp).abs().mean(),
            pos_battery_MdAPE_pct=((q.residual_adjusted_pp/q.obs_pp-1).abs()*100).median())
    text=json.dumps(scores,indent=2)
    print(text)
    (here/'offset_scores.json').write_text(text)
if __name__=='__main__':
    model=fit()
    if (here/'missions.csv').exists():evaluate(model)
