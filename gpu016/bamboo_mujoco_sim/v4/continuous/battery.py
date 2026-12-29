"""Audit the original v2.1 readings, including positive differences with invalid endpoints."""
from pathlib import Path
import pandas as pd, numpy as np
def audit(ids):
    path=Path(__file__).resolve().parents[2]/'inputs/zhushan_v2/02_竹山架次.parquet'
    cols=['record_id','battery_start_pct','battery_end_pct','battery_used_pct','battery_has_measurement']
    raw=pd.read_parquet(path, columns=cols).set_index('record_id',verify_integrity=True).loc[list(ids)].copy()
    start,end,used=(raw[c].astype(float) for c in cols[1:4])
    flag=raw.battery_has_measurement.fillna(False)
    raw['battery_reason']=np.select([
        start.isna()|end.isna()|used.isna(),(start==-1)|(end==-1),
        ~start.between(0,100)|~end.between(0,100),end>=start,
        ~np.isclose(start-end,used,rtol=0,atol=1e-6),~flag],
        ['missing','invalid_sentinel','outside_range','not_discharge','difference_mismatch','no_measurement'],default='valid')
    raw['obs_pp']=used.where(raw.battery_reason=='valid')
    return raw
