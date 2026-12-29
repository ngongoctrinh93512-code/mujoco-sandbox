"""Use only the stored donor identifier and that donor's completed historical flight. No target outcomes."""
from pathlib import Path
import pandas as pd,numpy as np,hashlib,json
p=Path('../inputs/yu.parquet')
assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads(Path('../E68/independent/approved_source.json').read_text())['sha256']
a=pd.read_csv('gentle/audit.csv')
ids=list(a.loaded_donor.unique())
legs=pd.read_csv('../E64/v7/physics/trips.csv').set_index(['rid','lap'])
r=pd.read_parquet(p,columns=['rid','rel_h_m','dem_ground_m','t_s'],filters=[('rid','in',ids)])
out={}
for row in a.itertuples():
    assert row.loaded_donor!=row.rid and row.loaded_complete<row.launch
    g=r[r.rid==row.loaded_donor].sort_values('t_s').reset_index(drop=True)
    src=legs.loc[row.loaded_donor,row.loaded_lap]
    i=int(src.hook_i)
    assert abs(g.t_s.iloc[i]-src.hook_s)<.001 and src.work_date==row.loaded_day
    out[row.rid]=float(g.rel_h_m.iloc[i])+float(g.dem_ground_m.iloc[0])-float(g.dem_ground_m.iloc[i])
Path('origins.json').write_text(json.dumps(out,allow_nan=False,sort_keys=True))
print('prior only',len(out),np.quantile(list(out.values()),[0,.1,.5,.9,1]))

