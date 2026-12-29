"""Ordered, per-flight image ablation, labels joined only after causal windows are built."""
import csv,hashlib,json,os
from pathlib import Path
import numpy as np
def save(path,items):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
def window(m,p):
    assert len(m)==len(p)==9
    dx=np.diff(m,axis=0)
    # All models have velocity history, acceleration and force proxies derived from the same instruments.
    meter=np.r_[m.ravel(),dx[:,3:6].ravel(),np.linalg.norm(dx[:,3:6],axis=1),np.abs(dx[:,3:6]).ravel()]
    def motion(v):
        d=np.diff(v,axis=0)
        return np.r_[v[:-1].ravel(),d[:,:3].ravel(),np.linalg.norm(d[:,:2],axis=1)]
    return dict(meter=meter,still=np.r_[meter,p[-1]],video=np.r_[meter,p[-1],motion(p)],
                reverse=np.r_[meter,p[-1],motion(p[::-1])],repeat=np.r_[meter,p[-1],motion(np.tile(p[-1],(9,1)))])
def sample(data,k):
    return window(data['meter'][k-8:k+1],data['pix'][k-8:k+1])
def fit(x,y,ridge=10.):
    x=np.asarray(x,np.float64)
    center=x.mean(0);std=x.std(0);std[std<1e-5]=1.
    a=np.clip((x-center)/std,-5,5);avg=y.mean(0)
    w=np.linalg.solve(a.T@a+ridge*np.eye(x.shape[1]),a.T@(y-avg))
    return (center,std,w,avg)
def evaluate(model,x):
    x=np.asarray(x,np.float64)
    c,s,w,b=model
    return np.maximum(0.,np.clip((x-c)/s,-5,5)@w+b)
def main():
    jobs=list(csv.DictReader(open(Path(os.environ.get('E85','../E85'))/'base/run/jobs.csv')))
    ids=[r['case'] for r in jobs];assert len(set(ids))==48
    a=[];manifest=[];labels=[]
    for h in ['14','16']:
        x=dict(np.load('base/features94'+h+'.npz'));assert set(x)=={'case','meter','pix','event','t'}
        manifest+=json.load(open('base/manifest94'+h+'.json'))
        a.append(x);labels.append('base/labels94'+h+'.npz')
    assert len(manifest)==48 and set(t[0] for t in manifest)==set(ids)
    data={k:np.concatenate([b[k] for b in a]) for k in a[0]}
    keys=[];features=[]
    for i in ids:
        pos=np.flatnonzero(data['case']==i)
        if not len(pos):assert i in ids[:30];continue
        assert np.all(np.diff(pos)==1) and np.allclose(np.diff(data['t'][pos]),.25)
        assert list(data['event'][pos][data['event'][pos]>0])==[1,2]
        for k in pos[8:-4]:
            z=sample(data,k)
            if data['event'][k]>0:
                test={r:data[r][:k+5].copy() for r in ('meter','pix')}
                for arr in test.values():arr[k+1:]=1e6
                alt=sample(test,k)
                for key in z:assert np.array_equal(z[key],alt[key])
            keys.append(k);features.append(z)
    X={key:np.stack([v[key] for v in features]) for key in features[0]}
    assert all(np.isfinite(x).all() for x in X.values())
    obs=np.concatenate([np.load(p)['swing'] for p in labels])
    assert len(obs)==len(data['case'])
    Y=np.array([[obs[k+1:k+5].max(),obs[k]] for k in keys])
    cases=data['case'][keys];m=np.isin(cases,ids[:30]);events=data['event'][keys]
    assert len(set(cases[m]))==28 and set(cases[~m])==set(ids[30:])
    print('windows',m.sum(),(~m).sum(),'events',sum(events[~m]>0),'steps',sum(t[3] for t in manifest),'frames',len(obs),'hits',int(data['pix'][:,6].sum()))
    assert sum(events[~m]>0)==36
    model={key:fit(X[key][m],Y[m]) for key in ('meter','still','video')}
    np.savez_compressed('predict94.npz',**{k+str(i):a for k,params in model.items() for i,a in enumerate(params)})
    pred={key:evaluate(model.get(key,model['video']),x) for key,x in X.items()}
    # A test-time change of every held-out label must leave the fitted weights and predictions fixed.
    altered=Y.copy();altered[~m]+=500.
    for key in model:
        z=fit(X[key][m],altered[m])
        assert np.allclose(pred[key],evaluate(z,X[key]),rtol=0,atol=1e-10)
    out=[];paired=[];summary=[];detail=[]
    for j,target in enumerate(['next1','current']):
        for k in np.flatnonzero((~m)&(events>0)):
            detail.append(dict(case=cases[k],event=events[k],target=target,actual=Y[k,j],**{key:v[k,j] for key,v in pred.items()}))
        for subset,ok in [('all',~m),('both',(~m)&(events>0)),('10pct',(~m)&(events==1)),('55pct',(~m)&(events==2))]:
            vals=[]
            for i in ids[30:]:
                ix=ok&(cases==i);assert ix.any()
                row={k:np.abs(v[ix,j]-Y[ix,j]).mean() for k,v in pred.items()}
                out.append(dict(case=i,target=target,subset=subset,n=ix.sum(),**row));vals.append(row)
            val={k:np.array([r[k] for r in vals]) for k in pred}
            stats=dict(target=target,subset=subset,flights=18,n=ok.sum(),**{k:a.mean() for k,a in val.items()})
            summary.append(stats);print(target,subset,*[round(stats[k],4) for k in pred])
            for l,r in [('video','meter'),('still','meter'),('video','still'),('reverse','video'),('repeat','video')]:
                v=val[l]-val[r];rng=np.random.default_rng(94)
                b=rng.choice(v,(20000,18)).mean(1)
                z=(rng.integers(18,size=(20000,6,1))+np.arange(3)).reshape(-1,18)%18
                paired.append(dict(target=target,subset=subset,left=l,right=r,delta=v.mean(),less=sum(v<0),lo=np.quantile(b,.025),hi=np.quantile(b,.975),blocklo=np.quantile(v[z].mean(1),.025),blockhi=np.quantile(v[z].mean(1),.975)))
    for name,records in [('paired',paired),('summary',summary),('decisions',detail),('percase',out)]:save(name+'94.csv',records)
if __name__=='__main__':main()
