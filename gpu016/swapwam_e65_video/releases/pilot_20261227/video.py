"""Single-decision, two-action policy-gradient diagnostic on archived synthetic video."""
import numpy as np,pandas as pd
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
def normalize(a,b):
    mu=a.mean(0);sd=a.std(0);sd[sd<1.e-6]=1.
    f=lambda z:np.clip((z-mu)/sd,-3,3)/np.sqrt(a.shape[1])
    return f(a),f(b)
def fit(train,features,r):
    x=np.column_stack([np.ones(len(train)),train])
    test=np.column_stack([np.ones(len(features)),features])
    d=r[:,1]-r[:,0];d=d/max(np.mean(abs(d)),1.e-8)
    w=np.zeros(x.shape[1])
    for i in range(400):
        p=1/(1+np.exp(-x@w))
        w+=.5*(x.T@(d*p*(1-p))/len(p)-.04*w)
    return test@w
def rule(x,y,u):
    def gen():
        for c in [0,1]:yield np.full(len(x),c),np.full(len(y),c)
        for a,b in zip(x.T,y.T):
            v=np.unique(a)
            for t in (v[1:]+v[:-1])/2:
                for side in [True,False]:
                    yield ((a>t)==side).astype(int),((b>t)==side).astype(int)
    return max(gen(),key=lambda pair:u[np.arange(len(x)),pair[0]].sum())[1]
def decide(x,vid,back,repeat,tr,te,r):
    a,b=normalize(x[tr],x[te])
    z=np.zeros(len(te),int)
    plans=dict(nominal=z,slow=z+1,best_fixed=z+r.mean(0).argmax(),threshold=rule(x[tr],x[te],r),digital=fit(a,b,r))
    for name,q in [('still',96),('video',288)]:
        for tag,v in [('',vid[te]),('_wrong',np.roll(vid[te],1,axis=0)),('_repeat',repeat[te]),('_reverse',back[te])]:
            if name=='still' and tag in ['_repeat','_reverse']:continue
            c,d=normalize(vid[tr,:q],v[:,:q])
            plans[name+tag]=fit(np.c_[a,c],np.c_[b,d],r)
    return plans
def main():
    o=np.load('obs.npz',allow_pickle=False);j=np.load('judge.npz',allow_pickle=False)
    assert set(o.files)=={'ids','obs','movie','back','repeat'}
    assert np.array_equal(o['ids'],j['ids']) and len(set(o['ids']))==36
    x=o['obs'];vid=o['movie'];back=o['back'];rep=o['repeat']
    assert x.shape==(36,5) and vid.shape==(36,288) and np.isfinite(np.c_[x,vid,rep,back]).all()
    assert np.array_equal(vid[:,:96],rep[:,:96]) and np.array_equal(vid[:,:96],back[:,:96])
    sites=j['sites'];ok,net,sec,kg,wh=j['v'].transpose(2,0,1)
    u=ok*np.clip(.5+(net-sec*62.288942631409974/3600)/110,.001,.999)
    records=[]
    for site in np.unique(sites):
        tr=np.flatnonzero(sites!=site);te=np.flatnonzero(sites==site)
        assert len(tr)==24 and len(te)==12
        plans=decide(x,vid,back,rep,tr,te,u[tr])
        for name,s in plans.items():
            a=(s>0).astype(int)
            for ix,i in enumerate(te):
                q=(i,a[ix])
                records.append(dict(site=site,k=o['ids'][i],arm=name,a=q[1],score=s[ix],u=u[q],fail=1-ok[q],sec=sec[q],wh=wh[q],kg=kg[q],net=net[q],regret=u[i].max()-u[q]))
    d=pd.DataFrame(records);d.to_csv('decisions.csv',index=False)
    g=d.groupby('arm').agg(n=('k','size'),slow=('a','sum'),fail=('fail','sum'),utility=('u','mean'),regret=('regret','mean'),net=('net','sum'),sec=('sec','sum'),kg=('kg','sum'),wh=('wh','sum'))
    p=d.pivot(index='k',columns='arm',values='a')
    for k in ['digital','still','video']:g['vs_'+k]=p.ne(p[k],axis=0).sum()
    g['wh_per_kg']=g.wh/g.kg
    g['kg_hour']=g.kg*3600/g.sec
    g.to_csv('video_summary.csv')
    d.groupby(['arm','site']).u.mean().unstack().to_csv('video_sites.csv')
    print(g.round(5).to_string())
if __name__=='__main__':main()
