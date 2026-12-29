from pathlib import Path
import pandas as pd,numpy as np
r=Path(__file__).resolve().parent
x=pd.read_parquet(r/'tagged.parquet')
p=pd.read_parquet(r.parent/'out/pass_pairs.parquet')
d=x[x.分组.isin(['自动','手动']) & (x.drone_type=='T70P') & (x.w==8)]
b=p[(p.setting==8)&(p.drone_type=='T70P')].groupby('fid').agg(间距=('measured','median'),偏差=('absdiff','median'))
a=d.join(b,on='fid').dropna(subset=['间距'])
a=a[(a.n_disc>=.9*a.active)&(a.n_auger>=.9*a.active)&(a.n_setting>=.9*a.active)]
both=a.groupby('device').分组.nunique()
rows=[]
for title,g in [('全部',a),('两种模式均有',a[a.device.isin(both[both==2].index)]),*a.groupby('device')]:
    for kind,c in g.groupby('分组'):
        rows.append(dict(范围=title,模式=kind,架次=len(c),机身数=c.device.nunique(),航距=c.间距.median(),绝对差=c.偏差.median(),半米内=(c.偏差<=.5).mean(),盘速代理=c.disc.median(),绞龙代理=c.auger.median(),速度=c.speed.median(),雷达高=c.radar.median(),余料kg=c.load.median()/1000))
t=pd.DataFrame(rows)
print(t.to_string(index=False))
t.to_csv(r/'T70P同档.csv',index=False,encoding='utf-8-sig',float_format='%.6f')
