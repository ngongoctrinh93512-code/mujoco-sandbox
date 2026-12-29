import pandas as pd,numpy as np,json,hashlib
from pathlib import Path
old=json.load(open('../E100/inputs100.json'))
ev=pd.read_csv('../E99/events99.csv')
coverage=pd.read_csv('../E79/history/range_coverage.csv').set_index('rid')
flights=ev.drop_duplicates('case').set_index('case')
new={};rows=[]
for r in pd.read_csv('../E104/inventory104.csv').itertuples():
    if not pd.isna(coverage.loc[r.case,'dh']):continue
    i=r.case
    assert old[i]['delta']==0 and not old[i]['nav']
    prior=r.prior.split();u=flights.loc[i]
    expected=flights[(flights.finished<u.begin)&flights.day.isin([22,25])].sort_values('finished',ascending=False).index[:5].tolist()
    assert prior==expected and i not in prior and len(set(prior))==5
    v=ev[ev.case.isin(prior)];assert v.finished.max()<u.begin
    terms={}
    for k in ['B','A']:
        valid=v[(v['central'+k+'sd']<=1.5)&(v['central'+k+'n']>=3)]
        values=valid.groupby('case')['central'+k+'err'].median().dropna()
        terms[k]=float(values.median())
        terms[k+'n']=len(values)
    ok=min(terms['An'],terms['Bn'])>=3
    delta=terms['B']-terms['A'] if ok else 0.
    rows.append(dict(case=i,prior=r.prior,lead=u.begin-v.finished.max(),delta=delta,**terms))
    if ok:new[i]=delta
assert len(rows)==8
pd.DataFrame(rows).to_csv('estimates109.csv',index=False)
print(pd.DataFrame(rows).drop(columns='prior').round(2))
Path('shift109.json').write_text(json.dumps(new,allow_nan=False))
