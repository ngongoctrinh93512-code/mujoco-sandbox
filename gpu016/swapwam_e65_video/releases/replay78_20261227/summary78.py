"""Complete-case paired comparisons with identical cases across controllers. All failures kept in totals."""
from score78 import arms,records,save
from statistics import mean
import numpy as np,sys
partial='--partial' in sys.argv
source=records('partial.csv' if partial else 'scores.csv')
by={arm:{r['case']:r for r in source if r['arm']==arm} for arm in arms}
assert all(set(b)==set(by['base']) for b in by.values())
def value(r,k):return float(r[k])
def add(r):
    return (r['group']=='cohort')
cases=list(by['base']);cohort=[k for k in cases if add(by['base'][k])]
groups=dict(cohort=cohort,strict=[k for k in cohort if by['base'][k]['drop_match']=='True'],
    donor4=[k for k in cohort if by['base'][k]['mode'].startswith('4to')],
    donor1=[k for k in cohort if by['base'][k]['mode'].startswith('1to')],
    both4=[k for k in cohort if by['base'][k]['mode']=='4to4'],all=cases,pilot=['R3389476488'])
cols='xyz20 v20 x20 y20 z20 xy20 xyz35 v35 xyz_hook v_hook xyz_radius v_radius sec wh loaded_sec loaded_wh loaded_pp err_sec err_pp abs_sec abs_pp clear'.split()
# Secondary check only. This gate reads the completed donor mode, never the newly flown segment.
by['prior4']={k:by['feedback' if by['base'][k]['mode'].startswith('4to') else 'base'][k] for k in cases}
totals=[];deltas=[];percase=[]
for label,ids in groups.items():
    if not ids:continue
    common=[k for k in ids if all(by[a][k]['finished']=='1' for a in arms)]
    for a in [*arms,'prior4']:
        row=dict(group=label,arm=a,n=len(ids),completed=sum(int(by[a][k]['finished']) for k in ids),
            signed=sum(int(by[a][k]['signed']) for k in ids),low=sum(int(by[a][k]['low']) for k in ids),common=len(common))
        for field in cols:
            keys=[k for k in common if all(by[aa][k][field] for aa in arms)]
            v=np.array([value(by[a][k],field) for k in keys])
            b=np.array([value(by['base'][k],field) for k in keys])
            row[field]=v.mean() if len(v) else None
            if not len(v) or a=='base':continue
            d=v-b
            rng=np.random.default_rng(7813)
            lo,hi=np.quantile(rng.choice(d,(3000,len(d)),replace=True).mean(1),[.025,.975])
            deltas.append(dict(group=label,arm=a,metric=field,n=len(d),delta=d.mean(),median=np.median(d),p90=np.quantile(v,.9),p90_base=np.quantile(b,.9),
                lower=lo,upper=hi,decrease=int((d< -1e-6).sum()),increase=int((d>1e-6).sum()),equal=int((abs(d)<=1e-6).sum())))
        totals.append(row)
        if label in ('cohort','both4','pilot'):
            print(label,a,len(ids),row['completed'],*[round(row[v],3) if row[v]!=None else None for v in ('xyz20','v20','xyz35','xyz_radius','abs_sec','abs_pp','wh')])
for k in cases:
    r=by['base'][k];x=by['feedback'][k]
    row=dict(case=k,mode=r['mode'],group=r['group'],kg=r['kg'],gate_lag=r['gate_lag'],gate_v=r['gate_v'])
    for m in ['xyz20','v20','xyz35','xyz_hook','abs_sec','abs_pp','wh','clear']:
        row[m]=r[m];row[m+'_feedback']=x[m]
        row['d_'+m]=value(x,m)-value(r,m) if x[m] and r[m] and x['finished']==r['finished']=='1' else None
    percase.append(row)
if not partial:
    assert len(cohort)==47 and len(cases)==48
    save('summary.csv',totals);save('effect.csv',deltas);save('change.csv',percase)
