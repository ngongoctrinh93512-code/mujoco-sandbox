"""Score precomputed proposals against laps 2..n. No model selection on held-out records."""
from routes import *
from tracks import frechet
from itertools import combinations
from multiprocessing import Pool
import hashlib

def directed(p,q):
    # p and q have broadcastable batch dimensions and shape (...,51,2).
    x,y=np.moveaxis(q,-1,0)
    dx,dy=np.diff(x,axis=-1)[...,None,:],np.diff(y,axis=-1)[...,None,:]
    X=p[...,0,None]-x[...,None,:-1]
    Y=p[...,1,None]-y[...,None,:-1]
    t=np.clip((X*dx+Y*dy)/np.maximum(1.e-12,dx**2+dy**2),0,1)
    return np.sqrt(((X-t*dx)**2+(Y-t*dy)**2).min(-1))

def paired(pred,truth,already_arc=()):
    # pred P,2,N,2; truth L,2,N,2. Arc sample predictions identically to references.
    p=np.asarray([r if i in already_arc else [arc(a) for a in r] for i,r in enumerate(pred)])[:,None]
    q=truth[None]
    ds=np.concatenate([directed(p,q),directed(q,p)],axis=-1)
    D=np.sqrt(((p[...,0,None]-q[...,None,:,0])**2+(p[...,1,None]-q[...,None,:,1])**2))
    f=frechet(D.reshape(-1,N,N)).reshape(*D.shape[:3])
    both=np.median(ds,axis=(-1,-2))
    return dict(cte=both,empty=np.median(ds[:,:,0],axis=-1),loaded=np.median(ds[:,:,1],axis=-1),
                p90=np.quantile(ds,.90,axis=-1).max(-1),frechet=f.max(-1),
                along=np.mean(np.linalg.norm(p-q,axis=-1),axis=(-1,-2)))

def pure(xy,e0):
    # Independently detect the first return from distance to the initial fix alone.
    # Use relative orientation, restoring the original coordinate frame only for scoring.
    cut=causal_prefix(xy)
    if cut is None or cut[1]>e0:return None,None
    b,e=cut
    pre=xy[:e+1]-xy[0]
    span=np.linalg.norm(pre[b]);x,y=pre[b]/span
    rotation=np.array([[x,-y],[y,x]])
    pred=predict(inputs(pre@rotation,b,span))
    return pred@rotation.T+xy[0],e

def first_end(xy,span,b):
    # Reproduce the v3 oracle first endpoint exactly; all later targets start here or later.
    R=np.clip(.22*span,12,50)
    a=np.linalg.norm(xy,axis=-1);bb=np.linalg.norm(xy-[span,0.],axis=-1)
    start=b+np.flatnonzero(a[b:]<=R)[0]
    revisit=start+np.flatnonzero(bb[start:]<=R)[0]
    return start+a[start:revisit].argmin()

def row_score(r):
    rid=r.record_id
    with np.load(V/'refs'/(rid+'.npz')) as z:xy=z['xy'];legs=z['legs']
    with np.load(ROOT/'routes'/(rid+'.npz')) as p:
        recipes=p['routes'];b=int(p['b']);e=int(p['end'])
        line=p['line'];copy=p['copy']
    e0=first_end(xy,r.span,b)
    assert e<=e0 and np.allclose(xy[e0],legs[0,-1,-1])
    assert causal_prefix(xy[:e+1],r.span)==(b,e)
    # The waypoints generator consumes only the prefix; future sample deletion cannot change it.
    prior=PRIOR.get(rid)
    feat=inputs(xy[:e+1],b,r.span,prior)
    assert np.array_equal(predict(feat,ensemble=True),recipes)
    pred=dict(line=line,copy=copy,fullcopy=legs[0],main=recipes[0],alt1=recipes[1],
              alt2=recipes[2],alt3=recipes[3],alt4=recipes[4])
    nom,e1=pure(xy,e0)
    if nom is not None:
        pred['pure']=nom
        assert np.allclose(pure(xy[:e1+1],e0)[0],nom,rtol=1e-8,atol=1e-8)
    if prior is not None:
        pred['older']=np.array([arc(np.array(prior[k])) for k in ('waypoints_to_B','waypoints_to_A')])
        pred['blend']=predict(feat,history=.5)
    truth=legs[1:];n=len(truth)
    s=paired(list(pred.values()),truth,[i for i,m in enumerate(pred) if m in ('line','copy','fullcopy','older')])
    # All metrics treat a pair as indivisible. Report oracle choices only for the route bank.
    fields={f'{name}_{key}':val[j] for j,name in enumerate(pred) for key,val in s.items()}
    bank=[list(pred).index(name) for name in ('main','alt1','alt2','alt3','alt4')]
    fields['best_cte']=s['cte'][bank].min(axis=0)
    fields['best_p90']=s['p90'][bank].min(axis=0)
    fields['best_frechet']=s['frechet'][bank].min(axis=0)
    fields['best_p90_index']=s['p90'][bank].argmin(axis=0)
    for m in ('line','copy','fullcopy','main','best'):
        fields[m+'_covered']=(fields[m+'_p90']<=10).astype(float)
        fields[m+'_covered5']=(fields[m+'_p90']<=5).astype(float)
    fields['precision10']=(s['p90'][bank]<=10).mean(axis=0)
    fields['matched_candidates10']=np.any(s['p90'][bank]<=10,axis=1).mean()
    fields['diversity_m']=np.mean([np.linalg.norm(a-b,axis=-1).mean() for a,b in combinations(recipes,2)])
    fields.update(record_id=rid,site_id=r.site_id,split=r.split,lap=np.arange(2,n+2),detected=r.detected,
                  platform_laps=r.platform_laps,agree=int(r.detected==r.platform_laps),span=r.span,
                  cut=e,first_end=e0,pure_cut=np.nan if e1 is None else e1,train_n=e+1,
                  n_raw=len(xy),cut_dist=np.linalg.norm(xy[e]),extra_older=0 if not prior else len(prior['sources']))
    return pd.DataFrame(fields)

if __name__=='__main__':
    d=records()
    PRIOR=json.loads((V/'prior.json').read_text())
    ids=set(d.record_id)
    for rid,entry in PRIOR.items():
        assert rid in ids and all(i not in ids and (pd.Timestamp(entry['target'])-pd.Timestamp(t)).total_seconds()>1800 for i,t in entry['sources'])
    jobs=list(d[d.detected>=2].sort_values('split').to_dict(orient='records'))
    from types import SimpleNamespace
    with Pool(14) as p:
        rows=[]
        for i,row in enumerate(p.imap(row_score,map(lambda d:SimpleNamespace(**d),jobs),chunksize=6)):
            rows.append(row)
            if i%300==0:print(i,flush=True)
    z=pd.concat(rows,ignore_index=True)
    assert len(z)==(d.detected-1).clip(lower=0).sum()
    z.to_csv('by_lap.csv.gz',index=False,float_format='%.9g')
    print(z.groupby('split')[['line_cte','copy_cte','fullcopy_cte','main_cte','pure_cte','best_cte','older_cte','blend_cte']].median().to_string())
