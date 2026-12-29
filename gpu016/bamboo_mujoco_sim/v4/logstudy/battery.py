from pathlib import Path
import sys,json
sys.path.insert(0,'std')
from wire import parse
import numpy as np,pandas as pd
records=[]
for p in sorted(Path('/data/zh_dji_session41/raw').glob('F*.bin')):
 d=[parse(x) for x in parse(p.read_bytes())[2]]
 def read(t,k):return t.get(k,[0])[0]
 z=pd.Series([read(parse(read(t,11) or b''),2) for t in d],dtype=float)
 s=z.where(z.between(1,100))
 rec=dict(code=p.stem,coverage=s.notna().mean(),start=s.iloc[0],end=s.iloc[-1],maxrise=s.dropna().diff().max(),maxfall=s.dropna().diff().min(),rises=(s.diff()>0).sum())
 if rec['coverage']>.98 and rec['start']>rec['end']:
    rec['drop']=rec['start']-rec['end']
 records.append(rec)
d=pd.DataFrame(records)
print(d.round(3).to_string(index=False));d.to_csv('soc_review.csv',index=False)
