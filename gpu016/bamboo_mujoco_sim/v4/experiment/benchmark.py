"""Paired conditions. A missing battery reading excludes only that outcome."""
import numpy as np,pandas as pd,json
from pathlib import Path
from contracts.schema import CONSTANTS
V=Path('../v3'); E=Path('experiment')
def load():
    d=pd.read_parquet(next(Path('../inputs/zhushan_v2').glob('02*parquet')),columns='record_id battery_start_pct battery_end_pct model_max_lift_kg road_base_any_m road_far_any_m bamboo_base_share bamboo_far_share start_end_dist_m'.split())
    x=pd.read_csv(V/'truth.csv').merge(pd.read_csv(V/'audit.csv')[['record_id','detected']],validate='1:1').merge(d,validate='1:1')
    assert len(x)==2633
    x.loc[x.record_id.isin(pd.read_csv(V/'confirm_ids.csv').record_id),'split']='confirm'
    s=x.battery_start_pct;e=x.battery_end_pct
    ok=s.between(0,100)&e.between(0,100)&(s>e)&np.isclose(s-e,x.battery_used_pct)&x.battery_has_measurement.eq(True)
    x['obs_pp']=(s-e).where(ok)
    x['battery_audit']=np.select([ok,(s==-1)|(e==-1),s.isna()|e.isna()],['valid','sentinel','absent'],'other')
    assert (x.loc[x.battery_used_pct<=0,'battery_audit']=='sentinel').all()
    assert np.allclose(x.model_battery_kwh.dropna(),CONSTANTS['battery_kwh'])
    x['agree']=(x.detected==x.platform_laps)&(x.start_end_dist_m<=30)
    x['road_direction_flag']=x.road_far_any_m<x.road_base_any_m
    x['forest_direction_flag']=x.bamboo_base_share>x.bamboo_far_share
    x['catalog_mass_flag']=x.payload_per_lap_kg>x.model_max_lift_kg
    x['student_s']=(74.6+2*x.range_m/11.98)*x.platform_laps
    x['student_Wh']=11000*x.student_s/3600
    x['student_pp']=x.student_Wh/21.32
    x['student_norm_pp']=x.student_Wh/(10*x.model_battery_kwh)
    t=x.model.eq('T100S')
    x['strata_s']=(np.where(t,76.2,59.3)+2*x.range_m/np.where(t,12.,10.42))*x.platform_laps
    x['strata_pp']=x.strata_s*np.where(t,11010,12490)/3600/(10*x.model_battery_kwh)
    x['obs_s']=x.flight_s
    out=x['record_id split model range_m platform_laps detected agree obs_s obs_pp battery_audit road_direction_flag forest_direction_flag catalog_mass_flag student_s student_Wh student_pp student_norm_pp strata_s strata_pp'.split()].copy()
    out.to_csv(E/'audit.csv',index=False)
    print(x.groupby(['split','battery_audit']).size())
    return out
def paired(x,comp):
    rows=[];rng=np.random.default_rng(52133)
    for group,d in x.groupby('split'):
        for subset,s in [('all',d),('counts_closed',d[d.agree])]:
            for target in ['s','pp']:
                z=s.dropna(subset=['obs_'+target])
                if not len(z): continue
                obs=z['obs_'+target]
                for variant in ['student','strata',comp]+(['student_norm'] if target=='pp' else []):
                    pred=z[variant+'_'+target]; ae=abs(pred-obs);err=(pred/obs-1)*100
                    rec=dict(split=group,subset=subset,target=target,method=variant,n=len(z),MAE=ae.mean(),MdAPE=abs(err).median(),p90=ae.quantile(.9),total_bias_pct=100*(pred.sum()/obs.sum()-1))
                    if group=='confirm' and variant==comp:
                        delta=ae-abs(z['student_'+target]-obs)
                        rec['delta_MAE_vs_student']=delta.mean()
                        rec['lower'],rec['upper']=np.quantile(rng.choice(delta,(5000,len(delta))).mean(1),[.025,.975])
                    rows.append(rec)
    result=pd.DataFrame(rows)
    result.to_csv(E/(comp+'_vs_student.csv'),index=False)
    print(result.query('subset=="all" and split=="confirm"').round(3).to_string(index=False))
def main():
    x=load()
    d=pd.read_csv(V/'results.csv')
    m=x.merge(d[d.success.eq(True)][['record_id','cycle_time_s','total_energy_Wh']])
    m['v3_s']=m.cycle_time_s*m.platform_laps;m['v3_pp']=m.total_energy_Wh*m.platform_laps/21.525
    paired(m,'v3')
    entries=[]
    for p in Path('continuous/runs').glob('R*.json'):
        a=json.loads(p.read_text())
        if a['dynamics_complete']:entries.append(dict(record_id=p.stem,v4_s=a['cycle_time_s'],v4_pp=a['total_energy_Wh']/21.525))
    if entries:
        d=x.merge(pd.DataFrame(entries),validate='1:1');paired(d,'v4')
        d.to_csv(E/'paired.csv',index=False)
if __name__=='__main__':main()
