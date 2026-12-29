"""A control: give copied prefix the same two endpoint constraints without x-monotonicity."""
from routes import *
from evaluate_routes import paired
from multiprocessing import Pool
from types import SimpleNamespace

def evaluate(r):
    with np.load(V/'refs'/(r.record_id+'.npz')) as z:
        xy=z['xy'];truth=z['legs'][1:]
    b,e=causal_prefix(xy,r.span)
    prefix=xy[:e+1]
    # Keep raw within-leg geometry; only append connectors at given endpoints.
    A=[0.,0.];B=[r.span,0.]
    repair=[np.vstack((A,prefix[:b+1],B)),np.vstack((B,prefix[b:],A))]
    mono=predict(inputs(prefix,b,r.span),sigma=0,cross=0,shrink=0)
    score=paired([repair,mono],truth)
    out=dict(record_id=r.record_id,site_id=r.site_id,split=r.split,agree=int(r.detected==r.platform_laps))
    for j,name in enumerate(('closure','monotone')):
        out.update({name+'_'+k:np.median(s[j]) for k,s in score.items()})
        out[name+'_covered']=np.mean(score['p90'][j]<=10.)
    return out

if __name__=='__main__':
    d=records()
    with Pool(6) as pool:
        z=pd.DataFrame(pool.map(evaluate,[SimpleNamespace(**r) for r in d[d.detected>=2].to_dict(orient='records')],chunksize=8))
    z.to_csv('closure.csv.gz',index=False)
    for name in ['test','confirm','new2500','dev','day']:
        g=z[z.split.isin(['test','confirm','geometry'])] if name=='new2500' else z[z.split==name]
        print(name,len(g),g.closure_cte.median(),g.monotone_cte.median(),g.closure_covered.mean(),g.monotone_covered.mean(),flush=True)
