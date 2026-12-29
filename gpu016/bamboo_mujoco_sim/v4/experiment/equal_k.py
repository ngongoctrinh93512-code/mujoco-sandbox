"""Post-hoc equal-size geometric controls. Every model has same offsets. GPU016 CPU only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path('forecast').resolve()))
import numpy as np,pandas as pd,json
from evaluate_routes import directed
from tracks import arc
from multiprocessing import Pool
methods=['straight','copy','no_history','enhanced']
def one(rid):
    z=np.load('forecast/routes/'+rid+'.npz');a=z['line']
    enhanced=np.load('forecast/enhanced/routes/'+rid+'.npz')
    ref=np.load('../v3/refs/'+rid+'.npz')
    xy=ref['xy'];b,e=int(z['b']),int(z['end']);legs=ref['legs'][1:]
    close=np.stack([arc(np.vstack([s[0],p,s[-1]])) for p,s in zip([xy[:b+1],xy[b:e+1]],a)])
    delta=z['routes']-z['routes'][0]
    other=np.concatenate([a+delta,close+delta,enhanced['no_history']+delta,enhanced['routes']],axis=0)
    pred=np.array([[arc(p) for p in c] for c in other])
    pred[5]=close # original vertices were already arc sampled once, identical to closure.py
    pred=pred[:,None];t=legs[None]
    d=np.concatenate([directed(pred,t),directed(t,pred)],axis=-1)
    p90=np.quantile(d,.9,axis=-1).max(-1).reshape(4,5,len(legs))
    out=dict(record_id=rid)
    for threshold in (5,10):
        for method,m in zip(methods,p90<=threshold):
            out.update({f'{method}_{threshold}_{name}':val for name,val in [('set',m.any(0).mean()),('one',m[0].mean()),('precision',m.mean())]})
    return out
if __name__=='__main__':
    df=pd.read_csv('forecast/enhanced/by_record.csv.gz')
    df=df[df.split.isin(['test','confirm','geometry'])]
    with Pool(10) as pool:out=list(pool.imap(one,df.record_id,chunksize=5))
    q=df[['record_id','site_id','best_covered','best_covered5']].merge(pd.DataFrame(out),validate='1:1').merge(pd.read_csv('forecast/closure.csv.gz')[['record_id','closure_covered']],validate='1:1')
    assert len(q)==2320
    for col,new in [('best_covered','enhanced_10_set'),('best_covered5','enhanced_5_set'),('closure_covered','copy_10_one')]:
        assert np.allclose(q[col],q[new]),col
    q.to_csv('experiment/equal_k.csv',index=False)
    v=q.groupby('site_id').sum(numeric_only=True);n=q.groupby('site_id').size().to_numpy()
    idx=np.random.default_rng(882).integers(0,len(v),(5000,len(v)))
    s=q[v.columns].mean().to_dict()
    for a in methods[1:-1]:
        for t in [5,10]:
            for typ in ['set','one','precision']:
                k=f'{t}_{typ}'
                delta=v['enhanced_'+k]-v[a+'_'+k]
                boot=delta.to_numpy()[idx].sum(1)/n[idx].sum(1)
                s[f'enhanced_minus_{a}_{k}']=[delta.sum()/n.sum(),*np.quantile(boot,[.025,.975])]
    s.update(n=len(q),sites=len(v))
    print(s)
    Path('experiment/equal_k.json').write_text(json.dumps(s,indent=2))
