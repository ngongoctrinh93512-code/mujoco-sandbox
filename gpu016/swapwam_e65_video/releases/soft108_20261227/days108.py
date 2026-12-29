import pandas as pd,numpy as np,json,hashlib
from pathlib import Path
R=Path('..');src=R/'inputs/yu.parquet'
assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((R/'E68/independent/approved_source.json').read_text())['sha256']
e=pd.read_csv(R/'E99/events99.csv').merge(pd.read_csv(R/'E73/anomaly/events.csv').query('kind=="transport"')[['rid','seq','start','end']],left_on=['case','seq'],right_on=['rid','seq'],validate='1:1')
raw=pd.read_parquet(src,columns=['rid','t_s','rel_h_m','vxy','vup','load_kg','mode'],filters=[('rid','in',list(e.case.unique()))])
d={i:x.sort_values('t_s') for i,x in raw.groupby("rid")};rows=[]
for r in e.itertuples():
    v=d[r.case].iloc[round(10*r.start):round(10*r.start)+101]
    assert len(v)==101 and r.end-r.start>=10 and abs(v.t_s.iloc[0]-r.start)<.001
    y=v.iloc[0];w=dict(case=r.case,day=r.day,seq=r.seq,code=int(y['mode']))
    for j in [0,10,20,30,40,50,60,80,100]:
        for name,value in [('z',v.rel_h_m.iloc[j]-y.rel_h_m),('vz',v.vup.iloc[j]),('v',v.vxy.iloc[j]),('kg',v.load_kg.iloc[j])]:
            w[name+str(j//10)]=round(float(value),5)
    rows.append(w)
assert len(rows)==666
df=pd.DataFrame(rows)
assert df.case.nunique()==196
print(df.isna().sum().sum())
df.to_csv('events108.csv',index=False)
g=[]
for name,k in [('all',df),('seq1',df[df.seq==1])]:
    for group in [['day'],['day','code']]:
        for key,b in k.groupby(group):
            g.append(dict(sample=name,day=int(b.day.iloc[0]),code=int(b.code.iloc[0]) if len(group)==2 else 0,trips=len(b),flights=b.case.nunique(),**b.iloc[:,4:].median().to_dict()))
s=pd.DataFrame(g)
s.to_csv('days108.csv',index=False)
print(s.iloc[:4][['day','trips','flights','vz1','z3','z6','v3','v6']])
