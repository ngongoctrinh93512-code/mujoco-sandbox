"""Finite-horizon MaxEnt IRL for the spread gate. Conditional on observed motion, no future GPS."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from concurrent.futures import ThreadPoolExecutor
import duckdb
OUT=Path('out')
N=int(os.getenv('N_WORKERS','10'))
variants=['simple','motion','road','ridge40','ridge50','shift']
names='bias on prev v v_sq accel lateral mode1 mode4 on_v on_accel on_lateral on_mode1 on_mode4'.split()
def design(d,variant):
    on=d['on'].to_numpy(float)*2-1
    v=d.v.to_numpy()/8
    a=d.acc.to_numpy().clip(-6,6)/3
    turn=d.turn.to_numpy().clip(0,8)/3
    m=(d['mode'].to_numpy()==1)*1.; u=(d['mode'].to_numpy()==4)*1.
    x=[np.ones(len(d)),on,d.prev.to_numpy(float),v,v*v,a,turn,m,u,on*v,on*a,on*turn,on*m,on*u]
    if variant!='simple':
        for col,scale in [('auger',150.),('rpm',1000.),('agl',5.),('load',50000.),('spacing',8.)]:
            y=d[col].to_numpy(float)
            avail=np.isfinite(y)&(y>=0.)
            w=np.where(avail,np.minimum(3.,y/scale),0.)
            x.extend([w,w*on,avail*1.])
        elapsed=np.log1p(d.elapsed.to_numpy(float))/5.
        x.extend([elapsed,elapsed*on])
    if variant not in ('motion','simple'): x.extend([d.hereroad.to_numpy()/5,d.aheadroad.to_numpy()/5,d.farroad.to_numpy()/5])
    if variant.startswith('ridge'):
        j='0' if variant=='ridge40' else '1'
        x.extend([d['here'+j].to_numpy()/5,d['ahead'+j].to_numpy()/5,d['far'+j].to_numpy()/5])
    if variant=='shift': x.append(d.shift0.to_numpy()/5)
    return np.ascontiguousarray(np.column_stack(x),float),on,d.next_on.to_numpy(float),d.later.to_numpy(float)
def probs(w,x,on):
    # a,b in {0,1}. Shared running reward plus state-dependent switching utility.
    z=x@w[:-2]; first=z+w[-2]*on
    p=np.exp(np.clip(first,-60,60)); q=np.exp(np.clip(z,-60,60))
    r=p*q*np.exp(np.clip(w[-1],-60,60)); norm=1+p+q+r
    return (p+r)/norm,(q+r)/norm,r/norm,norm,z,first
def fit(d,model,prior=None):
    x,on,a,b=design(d,model)
    reg=1e-5*len(d) if prior is None else 25.
    center=np.zeros(x.shape[1]+2) if prior is None else prior
    def fg(w):
        pa,pb,p11,norm,z,first=probs(w,x,on)
        value=np.log(norm).sum()-a@first-b@z-w[-1]*(a@b)
        grad=np.r_[x.T@(pa+pb-a-b),on@(pa-a),p11.sum()-a@b]
        return (value+.5*reg*np.sum((w-center)**2))/len(d),(grad+reg*(w-center))/len(d)
    res=minimize(fg,center,jac=True,method='L-BFGS-B',options={'maxiter':850,'gtol':1e-6,'ftol':1e-10})
    if not res.success: print('optimizer',model,res.message,np.linalg.norm(res.jac),flush=True)
    return res.x
def scores(d,model,w):
    x,on,a,b=design(d,model)
    pa,pb,p11,norm,z,first=probs(w,x,on)
    switch=(on>0)!=a
    s=np.where(on>0,1-pa,pa)
    nll=np.log(norm)-a*first-b*z-w[-1]*a*b
    return dict(loss=nll.mean(),brier=np.mean((pa-a)**2),switch_score=s[switch].sum(),
                switch_expected=s.sum(),switches=switch.sum(),n=len(d),switch_hits=((s>=.5)&switch).sum(),
                switch_calls=(s>=.5).sum(),switch_mae=np.mean(np.abs(s-switch)))
def aircraft(pair):
    dev,ix=pair
    d=data.iloc[ix]
    days=np.sort(d.day.unique());fold=int(dev,16)%5
    train=d[d.day<days[int(.8*len(days))]]
    test=d[d.day>=days[int(.8*len(days))]]
    summary=dict(device=dev,days=len(days),flights=d.fid.nunique(),decisions=len(d),train=len(train),test=len(test),fold=fold)
    for variant in variants:
        prior=priors[(fold,variant)]
        ext=d[d.shift0>=0] if variant=='shift' else d
        if len(ext):
            for k,v in scores(ext,variant,prior).items(): summary['external_'+variant+'_'+k]=v
        if variant in ['road','ridge40']:
            ext=d[d.shift0>=0]
            if len(ext): summary['shift_common_'+variant]=scores(ext,variant,prior)['loss']
        if variant=='shift': continue
        if len(train):
            train0=train if len(train)<=65000 else train.sample(65000,random_state=31)
            w=fit(train0,variant,prior)
            for k,v in scores(test,variant,w).items(): summary['future_'+variant+'_'+k]=v
        if variant=='ridge40':
            w=fit(d if len(d)<=100000 else d.sample(100000,random_state=51),variant,prior)
            summary.update(zip(['ridge_current','ridge_ahead','ridge_far','first_persistence','joint_persistence'],w[-5:]))
            summary['ridge_sum']=w[-5:-2].sum()
            summary['weights']=json.dumps(w.tolist())
            summary['has_variation']=bool((d.here0>0).any() and (d.here0==0).any() and (d['on']!=d.next_on).any())
    return summary
def prior_fit(key):
    fold,variant=key
    train=pooltrain[fold]
    if variant=='shift': train=train[train.shift0>=0]
    return key,fit(train,variant)
if __name__=='__main__':
    c=duckdb.connect();c.execute(f'set threads={N}')
    data=c.sql("""select * exclude(time,cell,map90,tick,shiftroad,shift1) from 'cache/irl.parquet' where device is not null""").df()
    groups=data.groupby('device').indices
    print('devices',len(groups),'rows',len(data),flush=True)
    allfold=data.device.map({k:int(k,16)%5 for k in groups}).values
    pooltrain={i:data.iloc[np.random.default_rng(100+i).choice(np.flatnonzero(allfold!=i),110000,replace=False)] for i in range(5)}
    with ThreadPoolExecutor(N) as pool:
        priors=dict(pool.map(prior_fit,[(i,j) for i in range(5) for j in variants]))
        print('prior done',flush=True)
        import json
        json.dump({f'{i}_{j}':w.tolist() for (i,j),w in priors.items()},open(OUT/'irl_weights.json','w'))
        rows=[]
        for j,s in enumerate(pool.map(aircraft,groups.items())):
            rows.append(s)
            if j%10==0:print('device',j+1,flush=True)
    d=pd.DataFrame(rows)
    d.to_csv(OUT/'aircraft.csv',index=False)
    summaries=[]
    for split in ['external','future']:
        n=d[split+'_road_n']; sub=d[n>0]
        for model in variants[:-1]:
            pre=split+'_'+model+'_'
            w=sub[pre+'n']; loss=sub[pre+'loss']; sw=sub[pre+'switches']
            summaries.append(dict(split=split,model=model,planes=len(sub),n=w.sum(),mean_plane=loss.mean(),mean_decision=np.average(loss,weights=w),
                brier=np.average(sub[pre+'brier'],weights=w),wins_vs_road=int((loss<sub[split+'_road_loss']).sum()),switches=sw.sum(),
                precision=sub[pre+'switch_hits'].sum()/max(1,sub[pre+'switch_calls'].sum()),recall=sub[pre+'switch_hits'].sum()/sw.sum()))
    m=pd.DataFrame(summaries)
    m.to_csv(OUT/'irl_results.csv',index=False); print(m.to_string())
    print(d[['shift_common_road','shift_common_ridge40','external_shift_loss','ridge_sum']].mean())
    print('negative',sum(d.ridge_sum<0),'variation',sum(d.has_variation),flush=True)
