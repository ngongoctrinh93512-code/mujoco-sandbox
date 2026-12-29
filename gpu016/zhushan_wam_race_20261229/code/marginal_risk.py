"""Estimate extra overload interruptions from paired duration and payload changes.
Rates are learned from development trials, never from the new test site's realized load.
"""
from marginal_fit import *
def rate(train,m,query):
    t=train[train.comparable].copy()
    t['perkg']=t.retie/t.d
    g=t.groupby(['site','i','d'])
    target=g.perkg.mean()
    keys=list(target.index);allkeys=keys+sorted(set(query)-set(keys))
    n=g.size().values
    x=gram(allkeys,m,np.arange(len(keys)))
    a=np.array([context(*k) for k in allkeys])
    loc=np.array([k[0] for k in allkeys])
    l=cdist(a[:,[7,8]]*[2.,16.],a[:,[7,8]]*[2.,16.],'sqeuclidean')
    match=(loc[:,None]==loc[None,:]).astype(float)
    mat=.5*x+.5*np.exp(-.5*l)*(.35+.65*match)+.6*match
    mu=np.average(target,weights=n)
    beta=cho_solve(cho_factor(mat[:len(n),:len(n)]+np.diag(.05+4/n)),target.to_numpy()-mu)
    estimates=(mu+mat[:,:len(n)]@beta).clip(0.,.25)
    lookup=dict(zip(allkeys,estimates))
    return np.array([np.clip(lookup[k]*k[2],-1.,1.) for k in query])
def cross(t,m,sites):
    # Group all counterfactuals under the same weather realization, including different actions.
    fold=t.site if sites else (t.seed//10000)%5
    pr=np.full(len(t),np.nan)
    for f in sorted(set(fold)):
        v=fold==f;q=t[v]
        pr[v]=rate(t[~v],m,list(zip(q.site,q.i,q.d)))
    assert np.all(np.isfinite(pr))
    return pr
def run(extra=True,write=True):
    a=linked(extra);q=a[a.comparable].copy()
    if write:OUTM.mkdir(exist_ok=True)
    report=q.groupby(['d','retie']).agg(n=('net','size'),kg_change_beyond_command=('excess','mean'),sec=('seconds','mean'),net=('net','mean')).reset_index()
    if write:report.to_csv(OUTM/'interruptions.csv',index=False)
    print(report.round(2).to_string(index=False))
    cv=[]
    for m in (VARS if write else ['sensors']):
        for sites in [False,True]:
            p=cross(a,m,sites)
            y=p[a.comparable]
            observed=q.retie.to_numpy()
            assert (observed*q.d>=0).all()
            high=(abs(y)>=.15)&(q.d>0)
            cv.append(dict(mode=m,split='sites' if sites else 'seed_blocks',n=len(q),
                brier=np.mean((y-observed)**2),risk_flags=high.sum(),caught=int(q[high].retie.sum()),total=int((q.retie>0).sum())))
    res=pd.DataFrame(cv)
    print(res.round(4).to_string(index=False))
    if write:res.to_csv(OUTM/'interruption_cv.csv',index=False)
if __name__=='__main__':run()
