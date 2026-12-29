from pathlib import Path
import pandas as pd,numpy as np,sqlite3,json,hashlib
from scipy.spatial import cKDTree
from pyproj import Transformer
base=Path('../inputs/zhushan_v2')
db='/data/bamboo_econ_20261103/haotian_site/tracks.sqlite'
if __name__=='__main__':
 d=pd.read_parquet(next(base.glob('02*parquet')))
 old=pd.read_parquet(base/'zhushan_v2_100_real_tracks.parquet')
 day=d[(d.site_id=='A0023_S0006')&(d.date.astype(str)=='2026-05-20')&(d.aircraft_fe==189)].copy()
 dev=d[d.record_id.isin(old.record_id)].copy()
 assert len(dev)==100 and len(day)==33
 conn=sqlite3.connect('file:'+db+'?mode=ro',uri=True)
 ids={x[0] for x in conn.execute('select r from records')}
 e=d[d.sample_bamboo_main & d.model.isin(['T100S','T100']) & d.base_lon.between(103.81,104.57)&d.far_lon.between(103.81,104.57)&d.base_lat.between(28.33,28.96)&d.far_lat.between(28.33,28.96)&d.range_m.between(60,800)&d.payload_per_lap_kg.between(20,100)&(d.platform_laps>0)&(d.flight_s>0)&d.wind_ms.notna()&d.record_id.isin(ids)].copy()
 a=pd.concat([dev,day])
 tr=Transformer.from_crs(4326,32648,always_xy=True)
 def xy(f,p):return np.stack(tr.transform(f[p+'_lon'],f[p+'_lat']),axis=1)
 tree=cKDTree(np.vstack([xy(a,p) for p in ['base','far']]))
 e['sep']=np.minimum(*[tree.query(xy(e,p))[0] for p in ['base','far']])
 e=e[(e.sep>=500)&~e.site_id.isin(a.site_id)].sort_values('record_id').sample(frac=1,random_state=20261214)
 e['order']=e.groupby('site_id').cumcount()
 e=e.sort_values('order',kind='stable').head(2500)
 print('eligible test',len(e),e.site_id.nunique(),e.sep.min(),flush=True)
 assert len(e)>=2000
 cols='record_id base_lon base_lat far_lon far_lat range_m payload_per_lap_kg wind_ms'.split()
 truth='site_id aircraft_fe date model flight_s platform_laps battery_used_pct battery_has_measurement model_battery_kwh trajectory_length_m dh_m net_payload_kg'.split()
 d=pd.concat([day.assign(split='day'),e[:256].assign(split='test'),dev.assign(split='dev'),e[256:].assign(split='geometry')])
 assert d.record_id.is_unique
 d[cols+truth+['split','sep']].to_csv('truth.csv',index=False)
 d[(d.split!='geometry')&(d.platform_laps>0)][cols].to_csv('jobs.csv',index=False)
 print(d.groupby('split').size(),d.groupby('split').battery_has_measurement.sum(),flush=True)
