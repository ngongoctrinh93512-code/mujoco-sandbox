"""Fit a second candidate by matching exposure to power and clearance risks among source sites.
Inputs always exclude the six evaluation outcomes. Run before unsealing independent outcomes."""
from transport import *
import transport as t
def profile(s):
    x=t.X[s]
    ratio=x[...,9]/np.maximum(1,x[...,8])
    return (x[...,16]>=.5)&(ratio<1.45)&(x[...,19]<120.)
def runs(ids,cond,mode,limit=15):
    sources=t.T[ids]; group=profile(sources)
    base=design(ids,cond,limit)
    kk=kernels(mode,sources)
    original=transition(base,kk)
    pred=project(original,*([1.,1.3,.4,.1] if limit==7 else [.5,1.3,.4,.25]),limit=limit)
    # On routes with little sensor loss, no major probe shock and a moderate elevation change,
    # estimate transport on donors with this same engine and exposure only.
    assert group.sum()>=3
    local=design(ids[group],cond,limit)
    loc=transition(local,kernels(mode,sources[group]),mix=.65)
    a=profile(original['s'])
    # Stability: share the broad prior and global ridge fit; refine only the residual with comparable donors.
    dyn=dict(original)
    dyn['corr']=.5*original['corr']+.5*loc['corr']
    dyn['haz']=loc['haz']
    for key in ['base','corr','haz']:dyn[key]=dyn[key].reshape(len(cond),limit,-1)
    return dyn,pred,a.reshape(len(cond),limit),original
def policy(run,eta,sd,risk,sh,limit=15):
    yy,first,a,origin=run
    dyn=dict(origin)
    for key in ['base','corr','haz']:dyn[key]=yy[key].reshape(len(a)*limit,-1)
    _,forecast=project(dyn,eta,sd,0.,0.,limit)
    gross=forecast[...,3]
    clearance=forecast[...,4]; fail=forecast[...,6].clip(0,1)
    minclear=expit((4.-clearance)/1.25)
    tension=dyn['haz'][:,4].clip(0,1).reshape(len(a),limit)
    # Account for structural sensitivity of return to rounding by one transport lap.
    score=gross-risk*(165*minclear+115*fail+110*tension)
    # Select a low-cost option among adjacent and similarly rated actions.
    score-=sh*(12.5-A[:limit,1])**2
    score=np.where(a,score,first[0])
    return score,forecast
def train_and_select(limit=15):
    grid=list(itertools.product([.4,1.],[.7,1.,1.3],[.12,.35,.75],[0.,1.]))
    modes=VARS
    labels=[];scores={m:[] for m in modes}
    for j,test,ids in folds(limit):
        labels.extend(t.Y[j,[e[1] for e in test],:limit])
        for m in modes:
            r=runs(ids,test,m,limit)
            scores[m].append(np.stack([policy(r,*k,limit)[0].argmax(1) for k in grid]))
    labels=np.array(labels)
    summary={m:np.array([value(z,labels) for z in np.concatenate(scores[m],axis=1)]) for m in modes}
    idx=np.mean([v[:,0] for v in summary.values()],0).argmax()
    kw=grid[idx]
    print('chosen on training environments',kw)
    out={};trial=scenarios(t.TT)
    for m in modes:
        print(m,summary[m][idx].round(3))
        r=runs(np.arange(14),trial,m,limit)
        q,_=policy(r,*kw,limit)
        out[m]=[arms[j] for j in q.argmax(1)]
    return dict(limit=limit,actions=out,params=kw,grid=grid,chosen=int(idx),cv={m:v.tolist() for m,v in summary.items()})
if __name__=='__main__':
    init(OUT/'full.npz')
    for limit in [7,15]:
        data=train_and_select(limit)
        f=OUT/f'stratified_{limit}.json'
        if f.exists():assert load(f)==json.loads(json.dumps(data))
        else:f.write_text(json.dumps(data))

