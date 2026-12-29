"""Battery-scale transition model on action-conditioned video futures.

Multi-output kernel ridge on a tensor product of scene/action and weather kernels.
Use only previously collected matched simulation histories to fit each model. No race files.
"""
import os,json,itertools,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import solve,cho_factor,cho_solve
from extra import EXTRA
R=Path('results');F=Path('fit')
def read(k):return json.loads((R/(k+'.json')).read_text())
Z={**read('dev6')['sites'],**read('test6')['sites']}
S=sorted(Z);N=len(S)
SIX='A0034_S0148 A0048_S0015 A0058_S0019 A0061_S0057 A0009_S0026 A0055_S0021'.split()
M=np.asarray(read('dev6')['menu']+EXTRA)
# Recorded training conditions. Order speed, direction, gust, load SD
W0=np.array([[2.6,45,.7,3.5],[2.6,135,1.26,7.],[2.6,225,.7,3.5],[2.6,315,1.26,7.],[3.6,90,1.40,7.],[2.,270,.5,3.]])
def new_conditions():
    weather=[]
    for j,s in enumerate(S):
        i=SIX.index(s) if s in SIX else 10+j
        for b in range(1,6 if s in SIX else 4):
            weather.append((j,b,[2.6,[45,135,225,315,90][(i+b-1)%5],.7*(1.8 if b>=4 else 1),7. if b>=4 else 3.5]))
    return weather
TAGS=['net_yuan_per_h_schemeA','net_yuan_per_h_raw','safe_pass','true_phys_collision','min_canopy_clr_m',
      'energy_wh','laps','total_time_s','raw_kg','max_swing_deg','end_soc_pct']
Y=np.array([[[[r[k] for k in TAGS] for r in row] for row in Z[s]['rows']] for s in S]).astype(float).transpose(0,2,1,3)
assert Y.shape==(20,7,6,len(TAGS))
def features(mode):
    if mode=='sensors':return None
    f=np.load('encoder/'+mode+'.npz')
    assert list(f['sites'])==S
    return f['x'].astype(float)
def rb(x,s=1.):
    r=cdist(x,x,'sqeuclidean')
    return np.exp(-r/(s*max(1.e-12,np.median(r[r>1.e-10]))))
def scene_kernel(mode,k=7,vs=1.):
    # One row per (scene, plan). Probes are available prior to all scored decisions.
    f=features(mode)
    arm=(M[:k,[0,2,3]]-np.array([35,9,78]))/np.array([6.,2.,10.])
    A=np.tile(arm,(N,1));siteids=np.repeat(np.arange(N),k)
    site_feat=[]
    for s in S:
        p=Z[s]['probe'];probe=Z[s]['rows'][0][0]
        site_feat.append([p['d']/200,p['gain']/80,p['span']/80,p['rad'][2]/12,
            probe['end_soc_pct']/25,probe['energy_wh']/700,probe['max_swing_deg']/10])
    X=np.repeat(site_feat,k,axis=0)
    Is=(siteids[:,None]==siteids[None,:]).astype(float)
    phys=rb(A)
    geo=rb(X)
    if f is None:visual=np.zeros_like(geo)
    else:
        a=f[:,:k,:256]
        delta=a-a[:,0:1,:]
        visual=.45*rb(a.reshape(N*k,-1))+.4*rb(delta.reshape(N*k,-1))+.15*rb(f[:,:k,256:276].reshape(N*k,-1))
    # The visual term has variation across both sites and interventions.
    return (1+.5*geo+2.*Is)*(.15+.85*phys)+vs*visual*(.4+phys+Is)
def weatherfeat(w):
    w=np.array(w);ang=np.deg2rad(w[:,1])
    return np.column_stack([w[:,0]*np.cos(ang)/2.6,w[:,0]*np.sin(ang)/2.6,(w[:,0]-2.6)/1.6,
                            (w[:,2]-.8), (w[:,3]-4)/4])
def kwind(a,b):
    return np.exp(-.5*cdist(weatherfeat(a),weatherfeat(b),'sqeuclidean'))
def predict(K,keep,weather,k=7,lam=1.,rho=.25):
    # Solve (K_x ⊗ K_w + lambda I) B = Y in separated eigenbases.
    # Returns [site,plan,condition,channel]. k may exceed the training library.
    ins=np.arange(N*k).reshape(N,k)[:,:7].flatten()
    y=Y[:,:,keep,:].reshape(N*7,len(keep),-1)
    mean=y.mean((0,1))
    if k==7:L=K
    else:L=K[np.ix_(ins,ins)]
    e,U=np.linalg.eigh(L)
    V=1+rho*kwind(W0[keep],W0[keep]);r,Q=np.linalg.eigh(V)
    b=np.einsum('ij,jkl,km->iml',U.T,y-mean,Q,optimize=True)
    b/=lam+e[:,None,None]*r[None,:,None]
    right=Q.T@(1+rho*kwind(W0[keep],weather))
    left=K[:,ins]@U
    out=np.einsum('ij,jkl,km->iml',left,b,right,optimize=True)+mean
    return out.reshape(N,k,len(weather),-1)
def control(pred,keep,blend=.7,margin=3.5,risk=1.,fallback=0):
    y=Y[:,:,keep,:]
    mean=y.mean(2)
    pred=pred[:,:7]
    # forecast mass, charge and time jointly. Include the ratio-of-expectations in the score.
    f=blend*pred+(1-blend)*mean[:,:,None,:]
    payout=(f[...,8]*.1644816927584-f[...,5]*.000793623434631-18.66)*3600/np.clip(f[...,7],180,1500)-40.005398
    good=f[...,2].clip(0,1)
    sc=.6*f[...,1]+.4*payout-risk*(135*(1.-good)+320*f[...,3].clip(0,1))
    # Historical gate, no access to test-time minimum clearance or failure labels.
    ok=(y[...,2].min(2)==1)&(y[...,4].min(2)>=margin)
    empty=~ok.any(1)
    ok[empty]=(y[empty,...,2].min(2)==1)
    empty=~ok.any(1)
    ok[empty,fallback]=True
    sc[~ok]=-1.e6
    return sc.argmax(1),sc
def metrics(sel):
    out=Y[np.arange(N)[:,None],sel,np.arange(1,6)]
    def group(g):
        r=out[g]
        return (round(float(r[...,0].mean()),3),int(r[...,2].sum()),int(r[...,3].sum()))
    return group(np.arange(N)),group([S.index(s) for s in SIX])
def cv(mode,settings):
    ks={v:scene_kernel(mode,vs=v) for v in set(x[0] for x in settings)}
    outputs={key:[] for key in settings}
    for b in range(1,6):
        keep=[i for i in range(6) if i!=b]
        cache={}
        for key in settings:
            v,lam,rho,blend,margin,risk=key
            p=key[:3]
            if p not in cache:cache[p]=predict(ks[v],keep,W0[[b]],lam=lam,rho=rho)
            sel,_=control(cache[p],keep,blend=blend,margin=margin,risk=risk)
            outputs[key].append(sel)
    return {k:np.concatenate(v,axis=1) for k,v in outputs.items()}
def basic():
    out=[]
    for b in range(1,6):
        y=Y[:,:,[i for i in range(6) if i!=b]]
        score=y[...,0].mean(2)
        out.append(score.argmax(1))
    return np.stack(out,1)
def check():
    keep=[0,1,2];k=scene_kernel('5B_full')
    p=predict(k,keep,W0[[3,4]])
    l=1+.25*kwind(W0[keep],W0[keep]);r=1+.25*kwind(W0[[3,4]],W0[keep])
    y=Y[:,:,keep].reshape(420,-1)
    q=np.kron(k,r)@solve(np.kron(k,l)+np.eye(420),y-y.mean(0),assume_a='pos')+y.mean(0)
    assert abs(p.reshape(280,-1)-q).max()<1.e-6
    print('kernel solve',abs(p.reshape(280,-1)-q).max())
if __name__=='__main__':
    check()
    print('mean',metrics(basic()))
    cand=list(itertools.product([1.,4.],[.1,1.,4.],[.10,.55],[.4,.85],[3.5,4.5],[.6,1.5]))
    for name in ['5B_full','sensors','M3_RGB1f_full','M1_WAM_Full17f_full']:
        out=cv(name,cand)
        def score(k):
            a,b=metrics(out[k]);return a[0]+a[1]*2-a[2]*6
        best=max(out,key=score)
        print(name,best,metrics(out[best]),'median',np.median([metrics(v)[0][0] for v in out.values()]))
        if name=='5B_full':
            for j,s in enumerate(S): print(s,''.join(map(str,out[best][j])),''.join(map(str,basic()[j])))

