import pandas as pd, numpy as np
from pathlib import Path
L=Path('/data/zh_dji_session41')
x=pd.read_csv('matched.csv')
print(x.groupby([x.base_lon.astype(int),x.base_lat.astype(int)]).size().sort_values().tail(10))
t=x[x.sample_bamboo_main & (x.delivery_work_lap>0) & (x.delivery_net_weight>0)&(x.range_m>50)&(x.duration>40)].copy()
t['kg']=t.delivery_net_weight/t.delivery_work_lap/1000
print(t.groupby(['model','year','delivery_work_lap']).kg.median().head(27))
t=t.sample(frac=1,random_state=1214)
t['rank']=t.groupby(['model','year','delivery_work_lap','site_id']).cumcount()
t=t.sort_values('rank',kind='stable')
a=[]
for m,y,n,count in [('T100',2025,4,16),('T100S',2026,4,10),('T100',2025,5,16),('T100S',2026,3,14),('T100',2026,4,7),('T100',2026,5,7),('T100',2025,3,8),('T100S',2026,2,5),('T100',2026,3,6)]:
 a.append(t[(t.model==m)&(t.year==y)&(t.delivery_work_lap==n)].head(count))
b=pd.concat(a).sample(frac=1,random_state=14);b.insert(0,'code',[f'F{i:03}' for i in range(1,len(b)+1)])
print(b.groupby([b.base_lon.astype(int),b.base_lat.astype(int)]).size())
b.to_csv('sample.csv',index=False)
b[['code','id']].to_csv(L/'selection.csv',index=False)
