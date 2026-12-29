"""Private on 16. Only random serials and anonymous group codes go to release tables."""
import numpy as np, pandas as pd, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
V4=ROOT.parents[1]
def key(s):
    return hashlib.sha256(('zh43-locked-v1|'+str(s)).encode()).hexdigest()
def get():
    cols='record_id model sample_bamboo_main account_fe pilot_fe aircraft_fe site_id date base_lon base_lat far_lon far_lat range_m dh_m platform_laps payload_per_lap_kg battery_has_measurement battery_start_pct battery_end_pct battery_used_pct flight_s wind_ms'.split()
    x=pd.read_parquet(next((V4.parent/'inputs/zhushan_v2').glob('02*parquet')),columns=cols)
    assert x.record_id.is_unique
    s,e=x.battery_start_pct.astype(float),x.battery_end_pct.astype(float)
    ok=x.sample_bamboo_main.eq(1)&x.model.isin(['T100','T100S'])&(x.range_m>0)&(x.flight_s>0)&(x.platform_laps>0)
    ok&=s.between(0,100)&e.between(0,100)&(s>e)&np.isclose(s-e,x.battery_used_pct.astype(float))&x.battery_has_measurement.eq(True)
    x=x[ok].copy()
    assert len(x)==47121 and (x.platform_laps==x.platform_laps.astype(int)).all()
    x['obs_pp']=(s-e)[ok];x['obs_s']=x.flight_s
    x['laps']=x.platform_laps.astype(int)
    x['code']='Z'+x.record_id.map(key).str[:12]
    assert x.code.is_unique
    for k,c in [('account','account_fe'),('pilot','pilot_fe'),('machine','aircraft_fe'),('site','site_id')]:
        assert x[c].notna().all()
        x[k]=pd.factorize(x[c].map(key),sort=True)[0]+1
    x['student_s']=(74.6+2*x.range_m/11.98)*x.laps
    x['student_pp']=x.student_s*11000/3600/21.32
    return x.sort_values('code').reset_index(drop=True)
