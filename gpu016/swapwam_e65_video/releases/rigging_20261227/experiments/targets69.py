"""Freeze predictions at launch. Never copy the measured evaluation metrics to the worker."""
from pathlib import Path
import numpy as np,pandas as pd,json
r=pd.read_csv('rate/terminal.csv').query("route=='short'")
a=r[r.radius==20][['rid','lap','real_sec','real_start_h']].merge(r[r.radius==5][['rid','lap','real_sec','real_start_h']],on=['rid','lap'],validate='1:1',suffixes=('_20','_5'))
a['outside']=a.real_sec_20-a.real_sec_5
keys=['outside','real_sec_5','real_start_h_20','real_start_h_5']
s=pd.read_csv('../inputs/start.csv')
m=a.groupby('rid')[keys].mean().reset_index().merge(s,on='rid').merge(pd.read_csv('../E64/battery/sorties.csv')[['rid','duration','day']],on='rid').sort_values('start_ts_ms')
assert set(m.day)=={'2026-12-07','2026-12-08'} and len(m)==97
def forward(m):
    initial=m[m.day=='2026-12-07'][keys].median().values
    out={};froms=[]
    for q in m[m.day=='2026-12-08'].itertuples():
        prev=m[(m.day==q.day)&(m.start_ts_ms+m.duration*1000<q.start_ts_ms)].tail(3)
        values=prev[keys].median().values if len(prev) else initial
        assert np.isfinite(values).all()
        out[q.rid]=list(np.round(values,5))
        froms.append(dict(rid=q.rid,history=' '.join(prev.rid),**dict(zip(keys,values))))
    return out,froms
v,u=forward(m)
for k in v:
    i=m.loc[m.rid==k,'start_ts_ms'].item()
    altered=m.copy();altered.loc[m.start_ts_ms>=i,keys]=1000.
    assert v[k]==forward(altered[altered.start_ts_ms<=i])[0][k]
assert len(v)==43 and set(pd.read_csv('both/audit.csv').rid)==set(v)
Path('unload.json').write_text(json.dumps(v,indent=2))
pd.DataFrame(u).to_csv('unload_donors.csv',index=False)
print(pd.DataFrame(v).T.describe().round(2))
