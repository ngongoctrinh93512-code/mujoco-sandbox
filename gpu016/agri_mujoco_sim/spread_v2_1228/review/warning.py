"""Manual-labelled source-day holdout. Causal warning for the next 0.5 s."""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd,json,math,hashlib
import pyarrow.parquet as pq
import lightgbm as lgb
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from functools import partial
from types import SimpleNamespace
# Same verified linkage and holdout as the 1 s study, keeping source-day consistency.
exec(Path('micro.py').read_text().split('# Current field')[0])
a=a[a.label.eq(1)].reset_index(drop=True)
a['id']=a.index
a['part']=np.where(a.test,2,0)
for _,group in a[~a.test].groupby('src'):
    days=sorted(group.date.unique())
    if len(days)>=2:a.loc[group.index[group.date>=days[int(.85*len(days))]],'part']=1
print(a.groupby(['src','part']).size(),flush=True)
ids=a.set_index('rid').id.to_dict()
def readfile(file):
    cols='rid t_s spread_on vx vy vxy vup spread_valve spread_rate radar_alt_m hopper_g swath_m'.split()
    d=pq.read_table(file,columns=cols,use_threads=False).to_pandas()
    d=d[d.rid.isin(ids)].copy()
    if not len(d):return
    ix=d.rid.map(ids).to_numpy()
    part=a.part.to_numpy()[ix]
    t=d.t_s.to_numpy()
    gate=d.spread_on.to_numpy()==1
    change=np.r_[False,(ix[:-1]==ix[1:])&(gate[:-1]!=gate[1:])]
    age=np.arange(len(t))-np.maximum.accumulate(np.where(change|np.r_[True,ix[:-1]!=ix[1:]],np.arange(len(t)),0))
    i=np.arange(20,len(t)-5)
    i=i[(ix[i-20]==ix[i+5])&(np.abs(t[i+5]-t[i-20]-2.5)<.02)]
    i=i[(part[i]>0)|(np.rint(t[i]*10).astype(int)%5==0)]
    edge=np.cumsum(change)
    # The last tick in each alert window is included. All features end at tick i.
    res=dict(id=ix[i],part=part[i],tick=np.rint(t[i]*10).astype(int),gate=gate[i],target=edge[i+5]>edge[i],age=age[i],speed=d.vxy.to_numpy()[i],climb=d.vup.to_numpy()[i])
    v=d.vxy.to_numpy();x=d.vx.to_numpy();y=d.vy.to_numpy()
    for lag in [2,5,10,20]:
        j=i-lag
        res['dv'+str(lag)]=v[i]-v[j]
        res['angle'+str(lag)]=np.abs(np.arctan2(x[i]*y[j]-y[i]*x[j],x[i]*x[j]+y[i]*y[j]))
        res['state'+str(lag)]=gate[j]
    for col in cols[7:]:
        y=d[col].to_numpy()
        res[col]=y[i];res[col+'_delta']=y[i]-y[i-5]
    # Denominator: all observed switches with >= 2 s of history and preceding alert coverage.
    j=np.flatnonzero(change);j=j[(part[j]>0)&(j>=21)]
    j=j[(ix[j]==ix[j-21])&(np.abs(t[j]-t[j-21]-2.1)<.02)]
    return pd.DataFrame(res),pd.DataFrame(dict(id=ix[j],tick=np.rint(t[j]*10).astype(int),gate=~gate[j],part=part[j]))
def score(d,y,pred,h):
    count=0;hit=0;leads=[0]*5
    wanted=defaultdict(list)
    for key,t,gate in zip(y.id,y.tick,y.gate):wanted[key,gate].append(t)
    last={};used=set()
    for key,t,gate in zip(d.id[pred>=h],d.tick[pred>=h],d.gate[pred>=h]):
        if t-last.get((key,gate),-50)<5:continue
        last[key,gate]=t;count+=1
        for target in wanted[key,gate]:
            if t<target<=t+5 and (key,target) not in used:
                used.add((key,target));hit+=1;leads[target-t-1]+=1;break
    return dict(steps_before=leads,threshold=float(h),alerts=count,hits=hit,events=len(y),precision=hit/max(count,1),recall=hit/len(y),f1=2*hit/(len(y)+count))
if __name__=='__main__':
    fs=[f for s in sources for f in sorted((s/'trajectories_spread').glob('*.parquet'))]
    with ThreadPoolExecutor(5) as pool: pairs=[p for p in pool.map(readfile,fs) if p is not None]
    data=pd.concat([x[0] for x in pairs],ignore_index=True)
    edges=pd.concat([x[1] for x in pairs],ignore_index=True)
    print(data.groupby('part').size(),edges.groupby('part').size(),flush=True)
    train,val,test=[data[data.part==i].copy() for i in range(3)]
    Y=edges[edges.part==1];Z=edges[edges.part==2]
    out=dict(test_sorties=int(test.id.nunique()),test_frames=len(test),test_events=len(Z))
    for tag,n in [('motion',20),('machine',len(data.columns)),('missing',len(data.columns)),('stale',len(data.columns))]:
        feats=[s for s in data.columns[:n] if s not in ('part','tick','id','target')]
        print(tag,feats,flush=True)
        if tag in ('missing','stale'):
            # Shift each source record at its own 0.5 s equivalent. Keep original state and movement current.
            for df in (train,val,test):
                for col in feats[16:]:
                    if tag=='missing':
                        df[col]=df[col].isna().astype(float).to_numpy()
                    else:
                        shift=1 if df is train else 5
                        src=data.loc[df.index,col]
                        df[col]=src.shift(shift).where((df.id==df.id.shift(shift))&(df.tick-df.tick.shift(shift)==5)).to_numpy()
        model=lgb.LGBMClassifier(n_estimators=90,num_leaves=25,learning_rate=.09,min_child_samples=100,n_jobs=10,verbosity=-1,random_state=21,force_col_wise=True)
        model.fit(train[feats],train.target)
        model.booster_.save_model('out/warning_'+tag+'.txt')
        p=model.predict_proba(val[feats])[:,1]
        scores=[score(val,Y,p,h) for h in np.arange(.05,.81,.025)]
        best=max(scores,key=lambda s:s['f1'])
        q=model.predict_proba(test[feats])[:,1]
        result=score(test,Z,q,best['threshold'])
        print(tag,best,result,flush=True)
        out[tag]=dict(validation=best,test=result,brier=float(np.mean((q-test.target)**2)),features=feats)
    Path('out/alerts.json').write_text(json.dumps(out,indent=2))
