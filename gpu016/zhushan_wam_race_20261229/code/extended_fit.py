"""Eleven tested actions. Ridge regularization/settings frozen from the seven-action validation."""
from fit_world import *
from lock import MODES
from scipy.linalg import cho_factor,cho_solve
A=[0,1,2,3,4,5,6,7,9,8,12]
def load_pilot():
    p=np.full((N,len(A),6,len(TAGS)),np.nan)
    p[:,:7]=Y
    for s,b,i in itertools.product(SIX,[0,3,4],A[7:]):
        r=json.load(open('raw/pilot/%s_%d_%d.json'%(s,b,i)))
        assert r['seed']==7291000+100*S.index(s)+b and list(M[i])==r['requested']
        assert r['site']==s and r['b']==b and r['i']==i
        assert all(v==M[i,2] for v in r['loaded_commands'])
        p[S.index(s),A.index(i),b]=[r[k] for k in TAGS]
    assert np.isfinite(p[...,0]).sum()==912
    return p
def compute(m,key,cond,p):
    v,lam,rho,blend,margin,risk=key
    # Use common spatial scale and interaction features for the larger action set.
    scene=scene_kernel(m,len(M),vs=v)
    seen,a,b=np.where(np.isfinite(p[...,0]))
    i=seen*len(M)+np.array(A)[a];y=p[seen,a,b]
    l=scene[np.ix_(i,i)]*(1+rho*kwind(W0[b],W0[b]))
    left=cho_factor(l+np.eye(len(i))*lam)
    B=cho_solve(left,y-y.mean(0))
    idx=np.array([j for j,b,w in cond])
    right=(idx[:,None]*len(M)+np.array(A)).ravel()
    testweather=np.repeat([w for j,b,w in cond],len(A),axis=0)
    r=scene[np.ix_(right,i)]*(1+rho*kwind(testweather,W0[b]))
    raw=(r@B+y.mean(0)).reshape(len(cond),len(A),-1)
    h=p[idx]
    avg=np.nanmean(h,axis=2)
    f=blend*raw+(1-blend)*avg
    pay=(f[...,8]*.1644816927584-f[...,5]*.000793623434631-18.66)*3600/np.clip(f[...,7],180,1500)-40.005398
    sc=.6*f[...,1]+.4*pay-risk*(135*(1-f[...,2].clip(0,1))+320*f[...,3].clip(0,1))
    ok=(np.nanmin(h[...,2],axis=2)==1)&(np.nanmin(h[...,4],axis=2)>=margin)
    assert ok.any(1).all()
    sc[~ok]=-1.e6
    return np.array(A)[sc.argmax(1)].tolist(),raw
def run():
    p=load_pilot()
    locked=json.load(open('fit/locked.json'));pars=locked['params']
    cond=[r for r in new_conditions() if S[r[0]] in SIX]
    keys=[(S[j],b) for j,b,w in cond]
    actions={};fc={}
    for m in MODES:
        actions[m],fc[m]=compute(m,pars[m],cond,p)
        if m!='5B_full':
            actions[m+'_paired'],fc[m+'_paired']=compute(m,pars['5B_full'],cond,p)
    hist=p[[j for j,b,w in cond],:,:,0]
    for m,score in [('Mean',np.nanmean(hist,2)),('Maximin',np.nanmin(hist,2)),('Median',np.nanmedian(hist,2)),
            ('LCB',np.nanmean(hist,2)-.5*np.nanstd(hist,2))]:
        actions[m]=np.array(A)[score.argmax(1)].tolist()
    jobs=sorted(set((s,b,i) for choices in actions.values() for (s,b),i in zip(keys,choices) if i>=7))
    for k,arr in actions.items():print(k, sum(i>=7 for i in arr),sum(x!=y for x,y in zip(arr,actions['5B_full'])))
    print('followup',len(jobs))
    np.savez_compressed('fit/extended.npz',**fc)
    Path('code/extension_locked.json').write_text(json.dumps(dict(keys=keys,actions=actions,jobs=jobs,arms=A),indent=1))
if __name__=='__main__':run()

