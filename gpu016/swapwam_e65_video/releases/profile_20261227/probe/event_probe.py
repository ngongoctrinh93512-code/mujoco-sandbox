"""One observer, identical lock and cadence in the simulation and the Yu telemetry review. No filling from future sensor data."""
from pathlib import Path
import os,json,math,sys
import numpy as np
import pandas as pd
from anomaly.detector import Detector
os.chdir(Path(__file__).resolve().parent)
assert __debug__
def sim(tag,rid):
    roots=['E70','E71','E72']
    if tag=='rate':roots=['E73']
    q=[Path('..',r,tag,'continuous',rid+'_archive_keep') for r in roots]
    d,=[p for p in q if (p/'result.json').exists()]
    x=np.load(d/'trace.npz')['flight']
    z=json.loads((d/'result.json').read_text())
    dup=np.flatnonzero(np.diff(x[:,0])==0)
    assert np.array_equal(x[dup],x[dup+1])
    x=np.delete(x,dup,axis=0);z['copies']=len(dup)
    assert z['case']==rid and np.all(np.diff(x[:,0])>0)
    marks=np.arange(1,int(math.floor(x[-1,0]*10))+1)*.1
    take=np.searchsorted(x[:,0],marks,side='right')-1
    assert min(take)>=0 and min(marks-x[take,0])>=0 and max(marks-x[take,0])<=.101
    o=Detector();events=[]
    for t,r in zip(marks,x[take]):
        events.extend(o.step(t,*r[1:4],r[6],r[9]/9.81))
    assert o.t==marks[-1]
    return events,z
def series(g):
    kinds=['transport','high','low_candidate','low_rebound','local','gap','uncertain','no_transfer_return']
    return dict(**{k:sum(q['kind']==k for q in g) for k in kinds},
        local_s=sum(q['end']-q['start'] for q in g if q['kind']=='local'),
        local_hi=sum(q['high_seconds'] for q in g if q['kind']=='local'),
        hot=sum(q['kind']=='local' and q['high_seconds']>20 for q in g))
def review(full=False,add=False):
    base=pd.read_csv('anomaly/events.csv')
    v=pd.read_csv('../E72/flights.csv')
    rows=[]
    for trial,arm,line,n in [('syncz','damped','short',43),('crest','guided','long',53)]+([('rate','crest','long',53)] if add else []):
        u=v[v.arm==('crest' if trial=='rate' else trial)]
        if trial=='rate':
            active={p.parent.name.split('_')[0] for p in Path('rate/continuous').glob('R*/result.json')}
            u=u[u.rid.isin(active)]
        if full:assert len(u)==n
        for j in u.itertuples():
            real=base[base.rid==j.rid].to_dict('records')
            a,z0=sim(arm,j.rid);b,z1=sim(trial,j.rid)
            common=not z0['metrics']['failure'] and not z1['metrics']['failure']
            for tag,g,signed in [('real',real,j.orders),(arm,a,z0['metrics']['delivered']),(trial,b,z1['metrics']['delivered'])]:
                r=series(g)
                rows.append(dict(trial=trial,line=line,arm=tag,rid=j.rid,common=common,orders=j.orders,signed=signed,copies=0 if tag=='real' else (z0 if tag==arm else z1)['copies'],gap_signed=r['transport']-signed,**r))
    out=pd.DataFrame(rows);res=[]
    for name,c in [('all',out),('common',out[out.common])]:
        for (tag,arm),g in c.groupby(['trial','arm']):
            res.append(dict(trial=tag,arm=arm,cohort=name,n=len(g),mismatch=(g.gap_signed!=0).sum(),**g.drop(columns='common').sum(numeric_only=True).to_dict()))
    s=pd.DataFrame(res);print(s[['trial','arm','cohort','n','signed','transport','mismatch','local','low_rebound','no_transfer_return','local_hi']].round(1).to_string(index=False))
    if full:
        pre='next_' if add else ''
        s.to_csv(pre+'signal_summary.csv',index=False);out.to_csv(pre+'signal_cases.csv',index=False)
if __name__=='__main__':review('--final' in sys.argv,'--rate' in sys.argv)

