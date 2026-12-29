import pandas as pd,numpy as np,sys
from pathlib import Path
sys.path.insert(0,'std')
from wire import parse
def coord(b):
 a=parse(parse(b)[2][0])
 return a[1][0],a[2][0]
x=pd.read_csv('sample.csv').set_index('code')
data=[]
for p in sorted(Path('/data/zh_dji_session41/raw').glob('F*.bin')):
 r=x.loc[p.stem]
 pos=np.array([coord(b) for b in parse(p.read_bytes())[2]])
 ok=(abs(pos[:,0]-r.base_lon)<.1)&(abs(pos[:,1]-r.base_lat)<.1)
 if not ok.any():continue
 def diff(lon,lat):
    return np.linalg.norm((pos-[lon,lat])*[111319*np.cos(np.deg2rad(lat)),110900],axis=1)
 da=diff(r.base_lon,r.base_lat);db=diff(r.far_lon,r.far_lat)
 data.append(dict(code=p.stem,first_to_A_m=da[0],last_to_A_m=da[-1],closest_B_m=db.min(),peak_from_A_m=da[ok].max(),range_v2_m=r.range_m,invalid=(~ok).sum()))
df=pd.DataFrame(data)
print(df.describe().round(2).to_string());df.to_csv('endpoints.csv',index=False,float_format='%.2f')
