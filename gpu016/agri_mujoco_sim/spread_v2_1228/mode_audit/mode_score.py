"""Score unchanged, out-of-aircraft models inside each confirmed mode. Local mirror."""
from pathlib import Path
import sys,json,os
import numpy as np,pandas as pd,duckdb
r=Path(__file__).resolve().parent
sys.path.insert(0,str(r.parent))
import irl
w=json.loads((r.parent/'out/irl_weights.json').read_text())
labels=pd.read_parquet(r/'tagged.parquet',columns=['fid','分组','device'])
labels=labels[labels.分组.isin(['自动','手动']) & labels.device.notna()].copy()
labels['fold']=labels.device.map(lambda d:int(d,16)%5)
c=duckdb.connect()
c.execute(f"set threads={int(os.getenv('N_WORKERS','10'))}")
rows=[]
for i in range(5):
    d=c.sql(f"""select a.* exclude(time,cell,map90,tick,shiftroad,shift1),b.分组 from '{r.parent}/cache/irl.parquet' a join labels b using(fid,device) where b.fold={i} and a.mode=case when b.分组='自动' then 4 else 1 end""").df()
    print(i,len(d),flush=True)
    for (m,id),b in d.groupby(['分组','device']):
        row=dict(分组=m,机身=id,折=i,架次=b.fid.nunique(),决策点=len(b),切换=(b['on']!=b.next_on).sum())
        for model in ['motion','road','ridge40','ridge50']:
            res=irl.scores(b,model,np.array(w[f'{i}_{model}']))
            row[model]=res['loss']
            if model=='ridge40':
                row['命中']=res['switch_hits'];row['预报']=res['switch_calls']
        rows.append(row)
a=pd.DataFrame(rows)
a.to_csv(r/'逐机分模式.csv',index=False,encoding='utf-8-sig')
for m,b in a.groupby('分组'):
    print(m,len(b),b[['架次','决策点','切换','命中','预报']].sum().to_dict(),np.average(b[['motion','road','ridge40','ridge50']],weights=b.决策点,axis=0), (b.road>b.ridge40).sum(),flush=True)
