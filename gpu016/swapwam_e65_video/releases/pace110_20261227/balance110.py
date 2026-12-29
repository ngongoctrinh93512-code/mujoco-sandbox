"""Summarise historical-prediction references and 10 Hz closed-loop residuals with matched denominators."""
import csv,numpy as np
def read(f):return list(csv.DictReader(open(f)))
def save(f,rows):
    with open(f,'w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def table(rows):
    x={(r['case'],r['arm'],r['window']):r for r in rows}
    assert len(rows)==len(x)
    return x
series=read('windows110.csv')
old=read('prior110.csv')
assert min(float(r['lead']) for r in old)>0
by=table(series+old)
real={r['case'] for r in old if r['paired']=='1'}
ids=[r['case'] for r in series if r['window']=='total' and r['arm']=='pace']
assert set(ids)==real and len(ids)==46
arms=['previous','recent5','hold','rise','plane','soft','pace']
out=[]
for part,g in [('all',ids),('early',[i for i in ids if by[i,'pace','total']['group']=='early']),('late',[i for i in ids if by[i,'pace','total']['group']=='late']),('8th',[r['case'] for r in old if r['day']=='8' and r['arm']=='recent5' and r['window']=='total']),('25th',[r['case'] for r in old if r['day']=='25' and r['arm']=='recent5' and r['window']=='total'])]:
    for period in ['initial','climb','departure','total']:
        for metric in ['z_mae','v_mae','vz_mae']:
            block=arms[:2] if part.endswith('th') else arms
            val={k:np.array([float(by[i,k,period][metric]) for i in g]) for k in block}
            for k,t in val.items():
                out.append(dict(group=part,window=period,key=metric,model=k,n=len(g),mean=t.mean(),median=np.median(t),wins_vs_previous=int(sum(t<val['previous']-1.e-6)),wins_vs_recent5=int(sum(t<val['recent5']-1.e-6))))
save('balance110.csv',out)
for row in out:
    if row['group']=='all' and row['window']=='total':print(row['key'],row['model'],round(row['mean'],3),row['wins_vs_recent5'])
