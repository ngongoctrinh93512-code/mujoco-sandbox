from pathlib import Path
import numpy as np,pandas as pd
r=Path(__file__).resolve().parent
a=pd.read_parquet(r/'tagged.parquet')
assert a.fid.is_unique and len(a)==75429
p=pd.read_csv(r/'航距.csv')
assert p.iloc[0].有航线对==26653 and p[p.口径=='双核 手动'].有航线对.iloc[0]==2573
b=a[(a.drone_type=='T100S')&(a.分组.isin(['自动','手动']))&(a.match_n>=10)].dropna(subset=['match_rpm','match_auger']).copy()
b['默认等效绞龙']=20/666.66667*6.4*b.match_v/.010439
b['绞龙绝对差']=(b.默认等效绞龙-b.match_auger).abs()
b['盘速绝对差']=(1100-b.match_rpm).abs()
print('T100S near default',b.groupby('分组').size(),b.device.nunique())
out=b.groupby('分组')[['match_rpm','match_auger','match_v','match_h','默认等效绞龙','绞龙绝对差','盘速绝对差']].quantile([.1,.5,.9])
print(out.to_string())
out.to_csv(r/'相近工况.csv',encoding='utf-8-sig',float_format='%.6f')
d=pd.read_csv(r/'逐机分模式.csv',dtype={'机身':str})
assert d.机身.nunique()==132 and not d.duplicated(['机身','分组']).any()
rows=[]
for m,g in d.groupby('分组'):
    s=g[['切换','命中','预报','架次','决策点']].sum()
    loss=np.average(g[['motion','road','ridge40','ridge50']],weights=g.决策点,axis=0)
    rows.append(dict(模式=m,机身数=len(g),**s.to_dict(),精确率=s.命中/s.预报,召回率=s.命中/s.切换,运动设备=loss[0],加入道路=loss[1],再加田埂040=loss[2],再加田埂050=loss[3],改善机身=(g.road>g.ridge40).sum()))
v=pd.DataFrame(rows)
print(v.to_string(index=False))
v.to_csv(r/'闸态验证.csv',index=False,encoding='utf-8-sig',float_format='%.8f')
