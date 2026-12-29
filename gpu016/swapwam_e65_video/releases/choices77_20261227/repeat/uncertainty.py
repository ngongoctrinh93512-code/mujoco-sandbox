from pathlib import Path
import pandas as pd,numpy as np
D=Path(__file__).resolve().parent
x=pd.read_csv(D/'checked20.csv')
x['rid']=x.key.str.split('.').str[0]
rng=np.random.default_rng(772)
rows=[]
for day,g in x.groupby('day'):
    for field in ['xyz','speed']:
        delta=g['aligned_'+field]-g['original_'+field]
        d=delta.groupby(g.rid).agg(['sum','size'])
        pick=rng.integers(len(d),size=(5000,len(d)))
        y=d['sum'].values[pick].sum(1)/d['size'].values[pick].sum(1)
        rows.append(dict(day=day,n=len(g),flights=len(d),field=field,mean_delta=delta.mean(),
            lo=np.quantile(y,.025),hi=np.quantile(y,.975),better=(delta<0).sum(),worse=(delta>0).sum(),equal=(delta==0).sum(),
            aligned_p90=g['aligned_'+field].quantile(.9)))
u=pd.DataFrame(rows)
u.to_csv(D/'uncertainty.csv',index=False,float_format='%.6f')
print(u.round(3).to_string(index=False))
