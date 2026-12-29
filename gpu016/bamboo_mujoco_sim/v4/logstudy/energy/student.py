"""Frozen plug-in formulas on available bamboo data. Descriptive audit, not independent evaluation."""
import pandas as pd,numpy as np
from pathlib import Path
cols='record_id sample_bamboo_main model platform_laps battery_start_pct battery_end_pct battery_used_pct battery_has_measurement range_m flight_s account_fe site_id aircraft_fe date'.split()
x=pd.read_parquet(next(Path('../../inputs/zhushan_v2').glob('02*parquet')),columns=cols)
assert x.record_id.is_unique
x=x[x.sample_bamboo_main.eq(1)]
print(len(x),x.model.value_counts().head(5))
x=x[x.model.isin(['T100','T100S']) & (x.range_m>0)&(x.platform_laps>0)&(x.flight_s>0)].copy()
s=x.battery_start_pct.astype(float);e=x.battery_end_pct.astype(float)
good=s.between(0,100)&e.between(0,100)&(s>e)&np.isclose(s-e,x.battery_used_pct.astype(float))&x.battery_has_measurement.eq(True)
x['obs']=(s-e).where(good)
rows=[]
for scope,g in [('all',x),('100-500',x[x.range_m.between(100,500)]),('four-five',x[x.platform_laps.isin([4,5])])]:
    for model,d in g.groupby('model',observed=True):
        if len(d)==0:continue
        for variant,T,V,P in [('main',74.6,11.98,11),('strata',*( (59.3,10.42,12.49) if model=='T100' else (76.2,12,11.01) ))]:
            t=(T+2*d.range_m/V)*d.platform_laps
            z=d[d.obs.notna()]
            pp=P*1000*t.loc[z.index]/3600/21.32
            err=pp-z.obs
            # Diagnostic with observed duration instead of the predicted value. Do not count as a forecast.
            pp_at_true_time=P*1000*z.flight_s/3600/21.32
            rate=pp_at_true_time-z.obs
            clock=pp-pp_at_true_time
            assert np.allclose(rate+clock,err)
            rel=100*abs(err/z.obs)
            rows.append(dict(group=scope,model=model,formula=variant,N=len(d),time_per_lap_mae=((t-d.flight_s)/d.platform_laps).abs().mean(),time_mdape=100*(t/d.flight_s-1).abs().median(),battery_N=len(z),accounts=z.account_fe.nunique(),sites=z.site_id.nunique(),machines=z.aircraft_fe.nunique(),mae_pp=err.abs().mean(),actual_duration_mae=rate.abs().mean(),clock_mae_pp=clock.abs().mean(),actual_duration_mdape=(100*(rate/z.obs).abs()).median(),bias_pp=err.mean(),mdape=rel.median(),p90ape=rel.quantile(.9),sum_bias_pct=100*err.sum()/z.obs.sum(),over10pp=(err.abs()>10).mean()*100))
m=pd.DataFrame(rows)
m.to_csv('energy/student_v2.csv',index=False,float_format='%.4f')
print(m.round(2).to_string(index=False))
