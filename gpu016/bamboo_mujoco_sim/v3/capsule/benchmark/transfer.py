"""Independent, reduced-order timing and discharge baselines. No KML input."""
import numpy as np,pandas as pd,glob,json
from scipy.spatial import cKDTree
from pyproj import Transformer
from scipy.optimize import least_squares
d=pd.read_parquet(glob.glob('../inputs/*/02*')[0])
q=pd.read_csv('truth.csv')
d=d[d.sample_bamboo_main & d.model.isin(['T100','T100S']) & d.range_m.between(60,800)&d.payload_per_lap_kg.between(20,100)&(d.platform_laps>0)&(d.flight_s>0)&d.wind_ms.notna()&d.dh_m.notna()].copy()
t=Transformer.from_crs(4326,32648,always_xy=True)
def xy(g,p):return np.stack(t.transform(g[p+'_lon'],g[p+'_lat']),axis=1)
tree=cKDTree(np.vstack([xy(q,p) for p in ('base','far')]))
d['sep']=np.minimum(*[tree.query(xy(d,p))[0] for p in ('base','far')])
train=d[(d.province_name=='四川省')&(d.sep>=500)&~d.site_id.isin(q.site_id)&~d.aircraft_fe.isin(q.aircraft_fe)].copy()
assert not set(train.record_id)&set(q.record_id)
test=d[d.province_name.isin(['江西省','福建省','浙江省'])&~d.aircraft_fe.isin(train.aircraft_fe)].copy()
print('n',len(train),len(test),train.aircraft_fe.nunique(),train.battery_used_pct.count())
print(train[['platform_laps','range_m','flight_s']].describe())
def features(d):
 dist=d.range_m.to_numpy(float);z=d.dh_m.to_numpy(float);w=d.wind_ms.to_numpy(float);m=d.payload_per_lap_kg.to_numpy(float)
 h=dist/12.5
 # Smooth separable leg duration scale, based on maximum horizontal / vertical travel time.
 climb=np.maximum(z,0);drop=np.maximum(-z,0)
 out=np.maximum(h,climb/7.5+drop/4.)
 back=np.maximum(h,drop/7.5+climb/4.)
 return np.column_stack([np.ones(len(d)),h,out-h,back-h,w,(m-70.)/10.,(m-70)*back/300])
def fit(kind):
 x=features(train)
 y=(train[kind]/train.platform_laps).to_numpy(float)
 ok=np.isfinite(y)
 if kind=='battery_used_pct':ok &= y>0
 # robust loss offsets the influence of long gaps without deleting any time observation
 f=least_squares(lambda b:x[ok]@b-y[ok],np.zeros(x.shape[1]),loss='soft_l1',f_scale=10 if kind=='flight_s' else 2)
 return f.x
bt=fit('flight_s');be=fit('battery_used_pct')
json.dump(dict(time=bt.tolist(),discharge=be.tolist(),n=len(train)),open('reduced_model.json','w'))
train[['record_id','sep']].to_csv('calibration_ids.csv',index=False)
for g,name in [(test,'external'),(q,'internal')]:
 g=g.copy();g['simple']=74.8+2*g.range_m/12.5
 g['reduced']=features(g)@bt;g['reduced_pp']=features(g)@be
 g['real']=g.flight_s/g.platform_laps.where(g.platform_laps>0)
 g['real_pp']=g.battery_used_pct/g.platform_laps.where(g.platform_laps>0)
 if name=='internal':g['province_name']=g.split
 g[['record_id','site_id','province_name','real','simple','reduced','reduced_pp','real_pp']].to_csv(name+'.csv',index=False)
 for k,h in g.groupby('province_name'):
  print(k,len(h),(h.simple-h.real).abs().mean(),(h.reduced-h.real).abs().mean(),(h.reduced_pp-h.real_pp).abs().mean())
