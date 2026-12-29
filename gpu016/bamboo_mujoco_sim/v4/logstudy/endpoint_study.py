import numpy as np,pandas as pd
from pathlib import Path
import sys
sys.path.insert(0,'std')
from extract import val,parse,sub
L=Path('/data/zh_dji_session41/raw')
sample=pd.read_csv('sample.csv').set_index('code')

q=pd.read_csv('quality.csv').set_index('code')
rows=[]
for code,r in q.iterrows():
 if code=='ref':continue
 d=pd.read_csv('observed/'+code+'.csv')
 t=d.t_s.values
 coords=[sub(parse(x),2) for x in parse((L/(code+'.bin')).read_bytes())[2]]
 xy=np.array([[val(y,1),val(y,2)] for y in coords])
 clock=np.array([val(sub(parse(y),1),28) for y in parse((L/(code+'.std')).read_bytes())[1][:len(xy)]]).round(3)
 ix=~pd.Series(clock).duplicated(keep='last')
 assert np.allclose(clock[ix],t)
 j=sample.loc[code]
 def dist_to(lon,lat):return np.linalg.norm((xy[ix]-[lon,lat])*[111319*np.cos(np.deg2rad(lat)),110900],axis=1)
 dist=dist_to(j.base_lon,j.base_lat);distB=dist_to(j.far_lon,j.far_lat)
 v=d.speed_ms.values;z=d.vz_ms.values
 dt=np.diff(t,append=t[-1]);dt[dt>.5]=0
 slow=(v<1)&(np.abs(z)>=.5)
 for rad in [10,20,30]:
    a=dist<rad;b=distB<rad
    near=a|b
    def sec(mask):return (dt*mask).sum()
    kg=d.load_proxy_kg.values
    valid=np.isfinite(kg)
    rows.append(dict(code=code,model=r.model,radius=rad,low_vertical_s=sec(slow),near_A_s=sec(a&slow),near_B_s=sec(b&slow),either_s=sec(near&slow),fraction=sec(near&slow)/sec(slow),time_fraction=sec(near)/sec(dt>0),nearB_up_s=sec(b&slow&(z>0)),nearB_up_mass_seen_s=sec(b&slow&(z>0)&valid),nearB_up_loaded_s=sec(b&slow&(z>0)&(kg>=20)),nearA_down_s=sec(a&slow&(z<0)),nearA_down_mass_seen_s=sec(a&slow&(z<0)&valid),nearA_down_loaded_s=sec(a&slow&(z<0)&(kg>=20))))
x=pd.DataFrame(rows);x.to_csv('endpoint_study.csv',index=False,float_format='%.3f')
print(x.groupby(['model','radius'])[['fraction','time_fraction']].median())
print(x[x.radius==20].groupby('model').sum(numeric_only=True).T)
