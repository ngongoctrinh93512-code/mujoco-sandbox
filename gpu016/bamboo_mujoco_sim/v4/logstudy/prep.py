import pandas as pd,json
from pathlib import Path
L=Path('/data/zh_dji_session41')
d=pd.DataFrame(json.load(open(L/'records/list.json')))
d['year']=pd.to_datetime(d.start_timestamp,unit='s').dt.year
d['duration']=d.end_timestamp-d.start_timestamp
print(d.groupby('year')[['delivery_net_weight','delivery_work_lap','duration']].median())
b=pd.read_parquet('../../inputs/zhushan_v2/02_竹山架次.parquet',columns='record_id sample_bamboo_main model dh_m range_m site_id payload_per_lap_kg wind_ms base_lon base_lat far_lon far_lat flight_s platform_laps'.split())
print('formats',d.serial_number.str.len().value_counts().head(),d.serial_number.str.startswith("R").mean())
for f in ['serial_number','id']:
 print(f,d[f].astype(str).isin(b.record_id).sum(), ('R'+d[f].astype(str)).isin(b.record_id).sum())
x=d.merge(b,left_on='serial_number',right_on='record_id')
print(x.groupby(['model','year','sample_bamboo_main']).size());print(x.groupby('model').site_id.nunique());print(x.groupby('model').range_m.describe());print('4/5 + w',x[x.platform_laps.isin([4,5])].groupby(['model','sample_bamboo_main']).size())
x.to_csv('matched.csv',index=False)
