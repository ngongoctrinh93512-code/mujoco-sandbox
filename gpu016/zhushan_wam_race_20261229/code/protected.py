"""A conservative tie resolution policy. Use the local and full-domain clearance forecasts jointly."""
from regimes import *
def decision(r,kw,eps,limit=15):
    local,org,match,allpred=r
    sc,d=policy(r,*kw,limit)
    # When expected earnings are close, use the less aggressive height forecast.
    # Compare both subpopulation and global confidence, in metres.
    f=org[1]
    clearance=.70*d[...,4]+.30*f[...,4]
    # Relative cost of conservative choice approximately 1-2% of hourly revenue.
    keep=sc>=sc.max(1,keepdims=True)-eps
    # Penalize the sharp logistic transition in success at 3m. Tie-break second by speed.
    pad=6.*expit((6.-clearance)/1.3)
    tie=(sc-pad+.6*A[:limit,1])
    # Same transformation for all modalities. Keep original planner under poor probe quality.
    return np.where(match,np.where(keep,tie,-np.inf),sc),d
def train():
    init(OUT/'full.npz')
    saved=load(OUT/'stratified_15.json')
    kw=saved['params']
    opts=[0.,1.,2.,3.,5.]
    yy=[];modes=VARS
    predictions={m:[] for m in modes}
    for j,test,ids in folds(15):
        yy.extend(t.Y[j,[e[1] for e in test],:15])
        for m in modes:
            r=runs(ids,test,m,15)
            predictions[m].append(np.stack([decision(r,kw,e)[0].argmax(1) for e in opts]))
    summary={m:np.array([value(z,np.array(yy)) for z in np.concatenate(predictions[m],1)]) for m in modes}
    mean=np.mean(list(summary.values()),0)
    print('Safety tie-break CV',mean.round(2))
    # Within 0.5 CNY/h of the best CV criterion use a 2 CNY/h equivalence band.
    valid=np.where(mean[:,0]>=mean[:,0].max()-.5)[0]
    eps=opts[min(valid,key=lambda i:abs(opts[i]-2.))]
    orders={};outputs={}
    for m in modes:
        r=runs(np.arange(14),scenarios(t.TT),m,15)
        z,d=decision(r,kw,eps)
        orders[m]=[arms[k] for k in z.argmax(1)]
        outputs[m]=d
    np.savez_compressed(OUT/'physical.npz',**outputs)
    return dict(kw=kw,eps=eps,cv={m:v.tolist() for m,v in summary.items()},actions=orders)
if __name__=='__main__':
    p=train();print('eps',p['eps'])
    for k,z in p['actions'].items():print(k,z)
    dst=OUT/'protected.json'
    if dst.exists():assert load(dst)==p
    else:dst.write_text(json.dumps(p))
