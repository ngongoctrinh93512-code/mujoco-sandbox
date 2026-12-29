"""Offline checkpoint. Recompute the upstream screen. No release on in-sample data."""
import csv,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
def read(f):
    with (P/f).open() as s:return list(csv.DictReader(s))
def report():
    rows=read('gate_end.csv');steps=read('gate_next.csv')
    assert len(rows)==len(set(r['rid'] for r in rows))==96 and len(steps)==len(set((r['rid'],r['lap']) for r in steps))==245
    assert all(r['method']=='local' for r in rows+steps)
    assert {(r['rid'],r['route']) for r in steps}<={(r['rid'],r['route']) for r in rows}
    table={}
    for kind in ('short','long'):
        a=np.array([[float(r[k]) for k in ('soc','real','t','real_t')] for r in rows if r['route']==kind])
        b=np.array([[float(r[k]) for k in ('pp','real_pp')] for r in steps if r['route']==kind])
        assert np.isfinite(a).all() and np.isfinite(b).all()
        soc,real,t,rt=a.T
        err=abs(soc-real); low=real<20
        wape=100*abs(t-rt).sum()/rt.sum()
        mae=err.mean();p90=np.percentile(err,90);nx=abs(b[:,0]-b[:,1]).mean()
        miss=int((low&(soc>=20)).sum())
        table[kind]=dict(n=len(a),n_next=len(b),time_wape_pct=wape,end_mae_pp=mae,end_p90_pp=p90,
            next_mae_pp=nx,low=int(low.sum()),miss=miss,false_positive=int((~low&(soc<20)).sum()),
            errors_pass=bool(wape<=10 and mae<=5 and p90<=10 and nx<=3))
    reasons=['E65 lacks independent whole-shift flight validation','Real camera synchronization and replay events not verified']
    for route,d in table.items():
        if not d['errors_pass']:reasons.append(route+' upstream battery/time error screen')
        if d['miss']:reasons.append(route+' upstream low-SOC misses')
    return dict(training_ready=not reasons,blocked_by=reasons,E64_v7_local_conditional_only=table)
if __name__=='__main__':print(json.dumps(report(),indent=2))

