"""No test rows, no prior battery history. Reuse only the early, observed decision table."""
import numpy as np,pandas as pd,json
from pathlib import Path
x=pd.read_csv('../E64/v4/decisions/truth.csv').query("fold=='fit' and phase!='terminal'").sort_values(['rid','lap'])
b=pd.read_csv('../E64/battery/sorties.csv').query("fold=='fit'")
assert set(x.day)==set(b.day)=={'2026-12-07','2026-12-22'} and len(x)==330
x=x.merge(b[['rid','s1']],on='rid',validate='m:1')
grp=x.groupby('rid')
success=x.category.eq('next_delivered')
x['y']=(x.end-x.s1).where((success&grp.category.shift(-1).eq('no_new_departure'))|x.category.eq('departed_no_delivery'))
x['lag']=-grp.end.diff()
x['med']=x.groupby('rid').lag.transform(lambda s:s.rolling(4,min_periods=1).median())
assert np.array_equal(x.lag.isna(),x.lap==1)
def predict(f,v):
    a=v.lag.fillna(f['ref']);b=v.med.fillna(f['ref'])
    return (f['w']*a+(1.-f['w'])*b+f['shift']).clip(lower=0.)
def fit(q):
    ref=float(q.lag.median());v=q[q.y.notna()];options=[]
    for w in np.linspace(0.,1.,5):
        z=w*v.lag.fillna(ref)+(1.-w)*v.med.fillna(ref)
        d=v.y-z;shift=float(d.median())
        options.append((round((d-shift).abs().mean(),10),float(w),shift))
    _,w,shift=min(options)
    return dict(ref=ref,w=w,shift=shift,n=len(v))
out={}
for line,u in x.groupby('route'):
    f=fit(u);err=[]
    for rid,z in u.dropna(subset=['y']).groupby('rid'):
        pred=predict(fit(u[u.rid!=rid]),z)
        err.extend((z.y-pred).tolist())
    print(line,f);assert len(err)==f['n']
    out[line]=dict(**f,residual=err)
p=Path('work/pack_fit.json')
s=json.dumps(out,indent=2,allow_nan=False)
if p.exists():assert p.read_text()==s
else:p.write_text(s)

