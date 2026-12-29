"""Chronological, per-route proxy prediction. No actuation or automatic completion logic."""
import csv,json,os
from pathlib import Path
import numpy as np
def past(z):
    assert z.shape==(21,5)
    h=z[:,1];v=z[:,2];u=z[:,3];kg=z[:,4]
    assert np.isfinite(z[:,:4]).all()
    tail=kg[-11:];valid=tail[np.isfinite(tail)]
    assert len(valid)>0
    low=float(np.median(valid));hs=np.median(v[-6:]);vs=np.median(abs(u[-6:]))
    flag=int(low>=10 or hs>.5 or vs>.5)
    sensors=[float(kg[np.isfinite(kg)][0]),low,valid[-1],float(np.nanmax(tail)),float(np.mean(kg<=10)),float(np.mean(~np.isfinite(kg)))]
    motion=[h[-1]-h[0],np.ptp(h),u[0],np.mean(u[-6:]),np.mean(v),max(v),hs,vs]
    return flag,sensors+motion
def extract(r):
    x=np.array(r['trace'],float);j=50+round(10*r['delay'])
    assert j in (70,71) and x[j,0]==j-50
    flag,features=past(x[j-20:j+1])
    q=x[j+1:,4]
    target=int((np.convolve((q>=40.).astype(int),np.ones(6),'valid')==6).any())
    return dict(case=r['case'],leg=r['leg'],day=r['day'][-2:],complete=int(np.isfinite(q).all()),flag=flag,target=target),features
def fit(x,y,z):
    mu=x.mean(0);sigma=np.maximum(x.std(0),.001)
    def scale(q):return np.column_stack((np.ones(len(q)),np.clip((q-mu)/sigma,-6,6)))
    a=scale(x);b=scale(z)
    w=np.zeros(a.shape[1]);pen=5*np.eye(len(w));pen[0,0]=0.
    def prob(x):return 1/(1+np.exp(-np.clip(x@w,-35,35)))
    for i in range(60):
        p=prob(a)
        step=np.linalg.solve((a.T*(p*(1-p)))@a+pen,a.T@(p-y)+pen@w)
        w-=step
        if np.max(abs(step))<1e-10:break
    assert np.max(abs(step))<1.e-7
    return prob(b)
def save(path,r):
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
data=json.loads((Path(os.getenv('E89','../E89'))/'windows89.json').read_text())
a,x=zip(*(extract(r) for r in data));x=np.array(x)
y=np.array([r['target'] for r in a]);days=np.array([r['day'] for r in a])
assert len(data)==666 and np.isfinite(x).all()
metrics=[];predictions=[]
for dev,test in [('07','08'),('22','25')]:
    u=days==dev;v=days==test
    points=[a[i] for i in np.flatnonzero(v)]
    ids=np.array([r['case'] for r in points])
    assert not set(ids)&{a[i]['case'] for i in np.flatnonzero(u)}
    scores=dict(constant=np.full(len(ids),np.mean(y[u])),rule=np.array([r['flag'] for r in points]),load=fit(x[u,:6],y[u],x[v,:6]),both=fit(x[u],y[u],x[v]))
    for i,r in enumerate(points):predictions.append(dict(r,**{k:p[i] for k,p in scores.items()}))
    for scope,subset in [('all',np.ones(len(ids),bool)),('complete',np.array([bool(r['complete']) for r in points]))]:
        if not any(subset):continue
        t=y[v][subset];name,group=np.unique(ids[subset],return_inverse=True);m=len(name)
        draw=np.random.default_rng(92).integers(0,m,size=(10000,m))
        totals=np.bincount(group)[draw].sum(axis=1)
        for k,p in scores.items():
            score=p[subset];warn=score>=.5
            d=(t-score)**2-(t-scores['load'][subset])**2
            boot=np.bincount(group,weights=d)[draw].sum(axis=1)/totals
            row=dict(day=test,scope=scope,model=k,n=len(t),flights=m,positive=t.sum(),tp=t[warn].sum(),fp=(1-t[warn]).sum(),fn=t[~warn].sum(),brier=np.mean((t-score)**2),vs_load=d.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975))
            metrics.append(row)
            print(test,scope,k,len(t),t.sum(),row['tp'],row['fp'],row['fn'],*[round(float(row[f]),3)for f in ('brier','vs_load','lo','hi')])
save('matched92.csv',predictions);save('scores92.csv',metrics)
