from pathlib import Path
import pandas as pd
import numpy as np

def source(clean=True):
    p=next(Path('../../../inputs/zhushan_v2').glob('02*parquet'))
    x=pd.read_parquet(p,columns='record_id model date datetime_bjt site_id aircraft_fe pilot_fe account_fe sample_bamboo_main range_m dh_m battery_start_pct battery_end_pct battery_used_pct battery_has_measurement platform_laps flight_s net_payload_kg net_payload_per_lap_kg base_lon base_lat far_lon far_lat wind_ms'.split())
    assert x.record_id.is_unique
    x=x[x.sample_bamboo_main.eq(1)&x.model.isin(['T100','T100S'])].copy()
    s,e=x.battery_start_pct.astype(float),x.battery_end_pct.astype(float)
    x['soc']=x.battery_has_measurement.eq(True)&s.gt(e)&e.ge(0)&s.le(100)&np.isclose(s-e,x.battery_used_pct.astype(float))
    x['good']=x.platform_laps.gt(0)&x.net_payload_kg.gt(0)&x.flight_s.gt(0)&x.range_m.gt(10)&x.net_payload_per_lap_kg.between(20,140)
    g=x.groupby(['model','date','aircraft_fe'],observed=True)
    x['day']=g.ngroup()
    if clean: x=x[g.good.transform('all')].copy()
    x['wind_ms']=x.wind_ms.astype(float).fillna(1.).clip(lower=0)
    return x
