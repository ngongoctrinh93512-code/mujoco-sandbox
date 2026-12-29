"""Nested out-of-pack motion inputs for the 5B vs M1 vs sensor test.
Motion labels are only available inside fit for the corresponding training sets.
"""
from cmdp_motion9 import encode,decode,base,fit,infer,Motion
from cmdp_motion_fit9 import summary
from cmdp_report import csvwrite
from pathlib import Path
import numpy as np, time,hashlib,json
S=Path('cmdp_collect9')
D=Path('cmdp_stack9')
def patch(e,a,p,left,truth,groups,sites,k,hold):
    b,x=base(e,a,p,left)
    source=(sites!=hold)&(k<2)
    activity=(sites!=hold)&(k<=2) if hold else (k<=2)
    score=(k>=3)&((sites==hold) if hold else True)
    ids=np.flatnonzero(activity|score)
    out=np.full_like(a,np.nan)
    stamp=[]
    # A row of a downstream training battery never conditions on its own later
    # sensors. Exclude the entire evaluation site before generating any inputs.
    for bucket in [0,1,2]:
        src=source&(k!=bucket) if bucket<2 else source
        dest=(activity&(k==bucket)) if bucket<2 else (activity&(k==2))|score
        assert not set(groups[src])&set(groups[dest])
        if hold:assert hold not in set(sites[src])
        assert np.isnan(out[dest]).all()
        y=decode(encode(a[src],truth[src]))
        r=fit(x[src],y-b[src])
        est=infer(a[dest],left[dest],b[dest],x[dest],r)
        # Route camera is centered and no lateral command is available.
        # Preserve the neutral lateral target for both models.
        est[:,:,1]=a[dest,:,1]
        out[dest]=est
        stamp.append(dict(held=hold or 'pack',bucket=bucket,n_src=int(src.sum()),n_dest=int(dest.sum()),
                     source=' '.join(map(str,np.unique(groups[src]))),dest=' '.join(map(str,np.unique(groups[dest])))))
        if not hold and bucket==2:
            # Ensure the live adapter also maintains neutral lateral displacement.
            r['center'].reshape(16,5)[:,1]=0.
            r['beta'].reshape(-1,16,5)[:,:,1]=0.
            np.savez_compressed(D/'motion.npz',**r)
    assert np.isfinite(out[ids]).all()
    assert np.array_equal(out[ids][:,:,[0,1,5]],a[ids][:,:,[0,1,5]])
    return ids,out[ids].astype(np.float32),stamp
def main():
    D.mkdir(exist_ok=True)
    z=dict(np.load(S/'data.npz'))
    with np.load(S/'labels.npz') as scores:
        assert np.array_equal(scores['t'],z['t']) and np.array_equal(scores['group'],z['group'])
        truth=scores['motion']
    e=z['ego'].astype(float);a=z['previous'].astype(float);g=z['group'];s=z['site'];k=z['k']
    p=z['power_kw'];left=z['left']
    assert len(set(g))==18 and len(set(s))==3
    b,_=base(e,a,p,left)
    hold=np.zeros_like(b)
    hold[:,:,0]=np.minimum(left[:,None],e[:,4:5]*15*(np.arange(1,17)*.5))
    hold[:,:,2:]=e[:,None,[4,3,7]]*[15.,10.,40.]
    pred=dict(command=a,persist=encode(a,hold),inertia=encode(a,b),route=np.full_like(a,np.nan))
    ledger=[];records=[];indices=[];motions=[]
    for title in [None,*sorted(set(s))]:
        parts=(g,s,k,title)
        ids,m,stamp=patch(e,a,p,left,truth,*parts)
        hide=truth.copy();hide[(k>=2)|(s==title)]=np.nan
        idx,again,_=patch(e,a,p,left,hide,*parts)
        assert np.array_equal(idx,ids) and np.array_equal(again,m)
        if title is None:
            pred['same']=m.astype(float)
        else:
            use=s[ids]==title
            pred['route'][ids[use]]=m[use]
        ledger.extend(stamp)
        indices.append(ids);motions.append(m)
        records.extend([title or 'pack']*len(ids))
    assert np.isfinite(pred['route'][k>=3]).all()
    summary(z,pred,decode(encode(a,truth)),rows:=[],dest=D)
    csvwrite(D/'summary.csv',rows);csvwrite(D/'folds.csv',ledger)
    ids=np.concatenate(indices);motions=np.concatenate(motions)
    # Deduplicate motion calls while retaining independent fold destinations.
    keys=np.column_stack([ids,motions.reshape(len(ids),112)])
    _,take,inv=np.unique(keys,axis=0,return_index=True,return_inverse=True)
    assert np.array_equal(keys[take][inv],keys)
    np.savez_compressed(D/'lookup.npz',idx=ids,fold=np.array(records),inverse=inv,original=ids[take])
    np.savez_compressed(D/'queries.npz',motion=motions[take],**{f:z[f][ids[take]] for f in ['site','leg','bin_id','ego']})
    print('calls',len(take),'raw',len(ids),flush=True)
    model=Motion(D/'motion.npz');times=[]
    for i in np.flatnonzero(k>=2):
        t=time.perf_counter()
        q=model(e[i],a[i],p[i],left[i])
        times.append(1e3*(time.perf_counter()-t))
        assert np.allclose(q,pred['same'][i],atol=1.e-6)
    (D/'runtime.json').write_text(json.dumps(dict(calls=len(times),p95_ms=np.quantile(times,.95),peak_ms=max(times)),indent=2)+'\n')
    for r in rows:
        if r['site']=='pooled' and r['leg']=='both' and r['horizon']=='all':print(r['model'],r['n'],r['height_m'],r['fwd_m'],r['speed_mps'],r['vz_mps'])
if __name__=='__main__':main()
