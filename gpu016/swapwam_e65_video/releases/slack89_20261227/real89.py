"""Judge: real telemetry only on the source workstation."""
from pathlib import Path
import hashlib,json,sys
import pandas as pd,numpy as np
R=Path('..')
source=R/'inputs/yu.parquet'
assert hashlib.sha256(source.read_bytes()).hexdigest()==json.loads((R/'E68/independent/approved_source.json').read_text())['sha256']
ref=pd.read_csv(R/'E73/anomaly/events.csv')
ref=ref[(ref.kind=='transport')&ref.day.str.startswith('2026-12-')].sort_values(['rid','end'])
assert len(ref)==666 and ref.rid.nunique()==196
cols=['t_s','rel_h_m','vxy','vup','load_kg','mode']
raw=pd.read_parquet(source,columns=['rid']+cols,filters=[('rid','in',list(ref.rid.unique()))],use_threads=False)
records=[]
for i,df in raw.groupby('rid'):
    x=df.sort_values('t_s')[cols].to_numpy(float)
    for n,q in enumerate(ref[ref.rid==i].itertuples()):
        j=round(q.end*10);stop=min(len(x),j+81)
        a=x[j-50:stop].copy()
        assert q.issued-q.end>=1.9999 and np.max(np.abs(np.arange(-50,stop-j)*.1+q.end-a[:,0]))<.001
        assert a[50,4]<=32 and np.nanmax(a[50:71,4])<40
        a[a[:,4]<0,4]=np.nan
        a[:,0]=np.arange(-50,stop-j);a[:,1]-=float(x[j,1])
        records.append(dict(case=i,day=q.day,leg=n+1,arm='real',mode=int(x[j,5]),event=q.end,delay=round(q.issued-q.end,3),trace=[[v if np.isfinite(v) else None for v in row] for row in a[:,:5].round(5).tolist()]))
print('transports',len(records),'full',sum(len(t['trace'])==131 for t in records),'frames',len(raw))
Path('windows89.json').write_text(json.dumps(records,allow_nan=False))
