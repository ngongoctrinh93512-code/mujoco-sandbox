"""Generalization across sites, source labels only. Predict a lap and integrate over battery limits."""
from source_pack import *
from scipy.spatial.distance import cdist
from scipy.special import ndtr,expit
from scipy.linalg import cho_solve,cho_factor
import itertools
def init(path):
    global P,X,S,T,Y,TT,visual
    P=dict(np.load(path));S=list(P['sites']);X=P['X'];T=P['train'];TT=P['target'];Y=P['Y']
    assert list(np.array(S)[TT])==SIX and not set(T)&set(TT) and len(T)==len(Y)==14
    visual={m:P[m].astype(float) for m in VARS if m!='sensors'}
def scenarios(sites):
    return [(j,b,[2.6,(45,135,225,315,90)[(SIX.index(S[j])+b-1)%5],1.26 if b>=4 else .7,7. if b>=4 else 3.5]) for j in sites for b in range(1,6)]
def rbf(z,tr):
    x=z.reshape(len(z),-1);d=cdist(x,x,'sqeuclidean')
    scale=np.median(d[np.ix_(tr,tr)][np.triu_indices(len(tr),1)])
    return np.exp(-d/max(1.e-12,scale))
def kernels(mode,tr):
    # Only calibration inputs are used to set the distance scale.
    xx=(X-X[tr].mean(0))/np.maximum(.01,X[tr].std(0))
    geom=rbf(xx[:,[0,1,2,3,4,6,7,19]],tr)
    dyn=rbf(xx[:,[8,9,10,11,12,14,15,16,17]],tr)
    state=.5*geom+.5*dyn
    if mode=='sensors':return state,state
    z=visual[mode]
    loc=np.mean([rbf(z[:,:,j,:256].mean(1),tr) for j in range(z.shape[2])],0)
    resp=rbf(z[...,:256]-z[:,:1,:,:256],tr)
    risk=rbf(z[...,256:276],tr)
    return state,.45*loc+.25*resp+.3*risk
def wind(w):
    angle=np.deg2rad(w[:,1])
    return np.column_stack([w[:,0]/2.6*np.cos(angle),w[:,0]/2.6*np.sin(angle),(w[:,0]-2.6),w[:,2]-.7,(w[:,3]-4)/4])
def prior(j,i,load):
    x=X[j];h,v,_=A[i].T
    d=x[:,0];m=load-x[:,8];dh=h-40.21;dt=(1/v-1/9)*d
    # First-order prior for OLS residuals, in charge percentage points and seconds per lap
    drop=x[:,4]+.006*x[:,4]*m+.167*dh+.093*dt
    duration=x[:,6]+.42*dh+.85*dt
    return np.c_[drop,duration],np.c_[np.ones(len(i)),dh/10,dt/12,m/7,(x[:,4]-24)/8,(d-300)/200,
          x[:,1]/90,m*(d-300)/1400,(x[:,8]-78)/4,x[:,4]-x[:,5],x[:,10]/20-1,(x[:,9]-100)/20]
def linear_fit(x,y):
    weight=np.ones(len(x))
    for _ in range(4):
        k=cho_solve(cho_factor(x.T@(x*weight[:,None])+np.diag([2]+[45]*(x.shape[1]-1))),x.T@(weight[:,None]*y))
        weight=1/np.maximum(1,np.abs((y-x@k)/np.array([1.35,4.5])).max(1))
    return k
def design(indices,cond,limit):
    a,b,i=np.where(np.isfinite(Y[indices,:,:limit,0]))
    ii=indices[a];j=T[ii];y=Y[ii,b,i]
    # Exclude contact-induced and charge-truncated trajectories only from continuous dynamics regressions.
    usable=(y[:,3]>0)&(y[:,1]==1)
    mass=y[:,4]/np.maximum(1,y[:,3]);base,x=prior(j,i,mass)
    obs=np.column_stack([(97-y[:,6]-1.6)/np.maximum(y[:,3],1),(y[:,5]-129.)/np.maximum(y[:,3],1)])
    lin=linear_fit(x[usable],(obs-base)[usable])
    delta=(obs-base-x@lin).clip([-3,-12],[3,12])
    # Prediction only sees nominal package mass and not the payload realization.
    s=np.repeat([e[0] for e in cond],limit);u=np.tile(np.arange(limit),len(cond));w=np.repeat([e[2] for e in cond],limit,0)
    new,xnew=prior(s,u,A[u,2]);new+=xnew@lin
    # Hazard model includes every outcome including failures.
    ac=A[:limit]/[6.,1.6,7.]
    ka=np.exp(-.5*cdist(ac,ac,'sqeuclidean'))
    kact=ka[np.ix_(i,i)];knew=ka[np.ix_(u,i)]
    kmet=np.exp(-.5*cdist(wind(W[b]),wind(W[b]),'sqeuclidean'))
    ktest=np.exp(-.5*cdist(wind(w),wind(W[b]),'sqeuclidean'))
    tar=np.c_[y[:,8]-(A[i,0]-40),y[:,9],1.-y[:,1],y[:,2],y[:,12],y[:,10],y[:,11],y[:,13],y[:,0]]
    return j,i,y,s,u,w,kact,knew,kmet,ktest,tar,new,delta,usable,lin
def transition(prep,kernels,mix=.65):
    j,i,y,s,u,w,kact,knew,kmet,ktest,tar,new,delta,usable,lin=prep
    k0,k1=kernels
    S=(1.-mix)*k0+mix*k1
    def kernel(v,ka,kw):return (.25+S[np.ix_(v,j)])*(.35+.65*ka)*(1+.20*kw)
    L=kernel(j,kact,kmet);R=kernel(s,knew,ktest)
    m=tar.mean(0)
    pred=R@cho_solve(cho_factor(L+np.eye(len(j))*.55),tar-m)+m
    resid=R[:,usable]@cho_solve(cho_factor(L[np.ix_(usable,usable)]+np.eye(usable.sum())*1.5),delta[usable])
    return dict(s=s,u=u,w=w,base=new,corr=resid,haz=pred)
def project(t,eta=1.,mult=1.,penalty=1.,weight=.1,limit=15):
    s,u,w=[t[x] for x in ('s','u','w')];h,v,k=A[u].T
    # Integrate probabilities of meeting the continuation test on each leg (sag margin begins at 55%).
    drop,seconds=(t['base']+eta*t['corr']).T
    charge=(78-.03*np.maximum(h-30,0))/np.maximum(drop,10)-.14
    sd=mult*(.085+.018*w[:,3])*(24/np.maximum(drop,14))
    prob=ndtr((charge[:,None]-np.arange(2,7))/sd[:,None])
    pm=np.c_[np.ones(len(k)),prob]-np.c_[prob,np.zeros(len(k))]
    lap=np.arange(1,7)
    wh=np.maximum(0,drop[:,None]*lap+1.6)*19.7
    net=(k[:,None]*lap*.1644816927584-wh*.000793623434631-18.66)*3600/(np.maximum(60,seconds[:,None])*lap+129)-40.005398
    gross=(net*pm).sum(1)
    clearance,swing,fail,crash,tension,sway,lowbat,ceil,learned=t['haz'].T
    clearance+=h-40
    # Cost of low clearance and unsafe transport. No access to true minimum during prediction.
    danger=expit((4.-clearance)/1.5)
    physics=160*danger+95*expit((swing-27.)/2.)+95*tension.clip(0,1)+60*lowbat.clip(0,1)
    empirical=110*fail.clip(0,1)+200*crash.clip(0,1)
    score=(1.-weight)*gross+weight*learned-penalty*(.72*physics+.28*empirical)
    # Penalize large packages on a route where the reference cable already carried high transient loads.
    # Predefined before evaluating the expanded set. Shared by all modalities.
    peak=X[s,9]/np.maximum(X[s,8],1.)
    stress=expit((peak-1.45)/.025)
    score-=55.*stress*np.clip((k-76.)/6.,0.,1.2)
    assert np.isfinite(score).all()
    return score.reshape(-1,limit),np.c_[drop,seconds,charge,gross,clearance,swing,fail,crash,score].reshape(-1,limit,9)
def folds(limit):
    for j in range(len(T)):
        test=[(T[j],b,w) for b,w in enumerate(W) if b in (0,3,4) or limit==7]
        yield j,test,np.delete(np.arange(len(T)),j)
def evidence(limit,modes):
    stacks={m:[] for m in modes};ys=[];rows=[]
    for j,test,ids in folds(limit):
        print('fold',j,S[T[j]],flush=True)
        prep=design(ids,test,limit)
        for m in modes:
            matrices=kernels(m,T[ids])
            stacks[m].append(transition(prep,matrices))
        ys.extend(Y[j,[r[1] for r in test],:limit])
        rows.extend(test)
    return {m:{k:np.concatenate([r[k] for r in v]) for k in v[0]} for m,v in stacks.items()},np.array(ys),rows
def value(sel,labels):
    t=labels[np.arange(len(sel)),sel];net,safe,crash=t[:,:3].T
    return np.array([(net-120*(1-safe)-300*crash).mean(),net.mean(),safe.sum(),crash.sum()])
def cv(limit,modes):
    tt,y,rows=evidence(limit,modes)
    result={}
    # Shared grid; choose by mean over input variants to isolate representation effects.
    opts=list(itertools.product([.5,1.],[.85,1.3],[.15,.4,.8,1.3],[0.,.1,.25]))
    for m,t in tt.items():
        result[m]=np.stack([value(project(t,*kw,limit=limit)[0].argmax(1),y) for kw in opts])
    score=np.mean([v[:,0] for v in result.values()],0)
    best=int(np.argmax(score));print('best',opts[best],score[best])
    for m in modes:print(m,result[m][best].round(3),'individual',result[m][:,0].max().round(3))
    return opts[best],dict(options=opts,best=best,score={m:v.tolist() for m,v in result.items()})
if __name__=='__main__':
    import sys
    init('transfer/'+sys.argv[1]+'.npz');cv(int(sys.argv[2]),VARS)

