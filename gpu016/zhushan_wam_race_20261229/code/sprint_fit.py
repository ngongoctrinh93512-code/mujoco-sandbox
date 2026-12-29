"""Matched local calibration. Posterior action values and a safety-constrained Gibbs policy.
Training data always precede the comparison, no test directory or seed is read.
"""
from sprint import *
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import softmax
from scipy.linalg import cho_factor,cho_solve
from height_actions import derive

H=load('code/height.json')
ALL_IDS=C+list(range(29,37))
w0=[0,3,4]
def actions(s):
    return np.vstack([A21,np.array(H.get(s,[FAST[0]]*8))[:,[0,2,3]]])
def embed(m):
    if m=='sensors':return None
    f=future(m)
    x=np.zeros((20,8,3,f.shape[-1]))
    for k,v in enumerate(['start','center','finish']):
        for part in [0,1]:
            with np.load(f'encoder/height_{v}_{part}_{m}.npz') as z:
                assert list(z['sites'])==S[part::2] and str(z['sha'])==str(np.load('encoder/'+m+'.npz')['sha'])
                assert list(z['arms'])==list(range(29,37))
                x[part::2,:,k]=z['x']
    for j,s in enumerate(S):
        if s not in H:x[j]=0.
    assert np.isfinite(x).all()
    return np.concatenate([f,x],1)

def corpus():
    assert H==derive()
    z=np.full((len(S),6,len(ALL_IDS),14),np.nan)
    z[:,:,:21]=train_rows()
    for s,plans in H.items():
        for b,i in itertools.product(w0,range(29,37)):
            r=load(f'raw/height_train/{s}_{b}_{i}.json')
            assert r['seed']==7291000+100*S.index(s)+b
            assert r['site']==s and r['i']==i and r['b']==b and r['requested']==plans[i-29]
            assert r['dt']==.002 and all(v==plans[i-29][2] for v in r['loaded_commands'])
            z[S.index(s),b,ALL_IDS.index(i)]=record(BANK['names'],r)
    assert np.isfinite(z[...,0]).sum()==1920
    return z

def gauss(x,s=1.):
    x=np.asarray(x).reshape(len(x),-1)
    u=cdist(x,x,'sqeuclidean')
    return np.exp(-.5*u/s)
def norm(x):
    return (x-x.mean(0))/np.maximum(x.std(0),.0001)
def med(x):
    x=x.reshape(len(x),-1)
    q=cdist(x,x,'sqeuclidean')
    return np.exp(-q/max(.00001,np.median(q)))
def optfit(y,m):
    # Equal three common wind draws for the enlarged action set. Additional original
    # draws are reserved for the historical safety check and the old methods.
    z=y[:,w0].transpose(0,2,1,3)
    j,u=np.where(np.isfinite(z[:,:,0,0]))
    L=np.stack([actions(s) for s in S])[j,u]
    h,v,kg=L.T
    vals=z[j,u]
    ref=embed(m)
    loc=med(norm(X[:,[0,1,2,4,5,8,9,10,11,14,16,19]]))
    act=gauss(L/[5.,2.,6.])
    near=(j[:,None]==j[None,:]).astype(float)
    sensor=loc[np.ix_(j,j)]
    if ref is None:K=sensor*act
    else:
        a=ref[j,u]
        K=.35*med(a[:,:,:256])+.35*med(a[:,:,:256]-ref[j,0,:,:256])+.30*med(a[:,:,256:276])
    context=(.20+.80*act)*(.2+.4*sensor+1.4*near)+.85*K*(.4+near)
    # Paired return model. Denoise mass scatter without treating an unsuccessful journey as transport.
    net,safe,col,laps,mass,duration,soc,energy,clr,swing=vals[:,:,:10].transpose(2,0,1)
    clean=net+.65*safe*(kg[:,None]*laps-mass).clip(-8.,8.)*.16448169275842278*3600/np.maximum(1.,duration)
    failure=1.-safe
    av=clean.mean(1)
    sd=clean.std(1)
    # Separate conditional utility from known local outcomes. Smoothness prior
    # shares conditional value between nearby sites and counterfactual WAM futures.
    obs=np.stack([clean, failure, col, np.clip(clr-h[:,None],-50,0),swing,(95.4-soc)/np.maximum(laps,1)],2)
    mu=np.mean(obs,axis=(0,1))
    B=cho_solve(cho_factor(context+np.eye(len(j))*.32), (obs.mean(1)-mu))
    pred=context@B+mu
    # Confidence term from variation across the matching weather and from risk in
    # the visual prior. No sling head is available for sensor-only and small controls.
    q=pred[:,0]-140*pred[:,1].clip(0.,1.)-200*pred[:,2].clip(0.,1.)
    stress=np.full(len(j),.47)
    if m.startswith('5B'):stress=a[:,:,-2:].sum(2).mean(1)
    safe_hist=np.nanmin(y[j,:,u,1],axis=1)==1
    gap=np.nanmin(y[j,:,u,8],axis=1)
    ok=safe_hist&(gap>=3.5)
    # Reward values in yuan/hour. Penalise the variance of flight length in laps,
    # low landing charge and tension sensitivity of heavy bundles.
    mean_floor=av-.35*sd
    penalty=.75*np.maximum(0,20.-soc.min(1))
    penalty+=.8*np.maximum(0,6-gap)
    penalty+=.45*np.maximum(0,kg-82.)**2
    penalty+=np.maximum(0,kg-78.)*(stress-.47)*3.5
    logits=mean_floor+.28*np.clip(q-av,-16,16)-penalty
    plan={};stats=[];controls={}
    for n,s in enumerate(S):
        ii=np.where(j==n)[0]
        ix=ii[ok[ii]]
        if not len(ix):ix=ii[:1]
        # Exact one-step offline entropy-regularized policy, masked before normalization.
        p=softmax(logits[ix]/2.)
        action=ix[p.argmax()]
        plan[s]=ALL_IDS[u[action]]
        for idx,prob in zip(ix,p):
            stats.append(dict(method=m,site=s,i=ALL_IDS[u[idx]],net=net[idx].mean(),mean=av[idx],sd=sd[idx],value=q[idx],
                penalty=penalty[idx],stress=stress[idx],score=logits[idx],prob=prob,selected=int(idx==action),
                laps=laps[idx].mean(),soc=soc[idx].min(),drop=pred[idx,5],clearance=gap[idx]))
        for key,ev in [('Mean',net.mean(1)),('Maximin',net.min(1)),('LCB',net.mean(1)-.5*net.std(1)),('Normalized',mean_floor)]:
            controls.setdefault(key,{})[s]=ALL_IDS[u[ix[ev[ix].argmax()]]]
    return plan,stats,controls
def fit():
    y=corpus()
    plans={};table=[]
    for m in VARS:
        p,t,control=optfit(y,m)
        plans[m]=p;table.extend(t)
    plans.update(control)
    return plans,pd.DataFrame(table)
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    p,t=fit()
    t.to_csv(D/'local_fit.csv',index=False)
    print(pd.DataFrame(p).to_string())
    dst=D/'local.json'
    if dst.is_file():assert p==load(dst)
    else:dst.write_text(json.dumps(p))

