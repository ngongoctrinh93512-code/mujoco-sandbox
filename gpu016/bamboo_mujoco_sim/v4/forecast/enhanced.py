"""Freeze weak regularization on dev and evaluate separately. No writes to routes/."""
from routes import *
from routes import _rdp_simplify
from evaluate_routes import paired,directed
from summary import overall
from multiprocessing import Pool
from itertools import product
from types import SimpleNamespace
import os
OUT=ROOT/'enhanced'
GRID=[dict(sigma=s,cross=c,shrink=a,history=h) for s,c,a,h in product([0,.65,1.25],[0,.025,.05],[0,.02,.05],[0,.10,.25,.4,.65])]
PRIOR=json.loads((V/'prior.json').read_text())
WORKERS=int(os.environ.get('WORKERS','4'))

def prefix_data(r):
    with np.load(V/'refs'/(r.record_id+'.npz')) as z:
        xy=z['xy'];b,e=causal_prefix(xy,r.span)
        return inputs(xy[:e+1],b,r.span,PRIOR.get(r.record_id)),z['legs'][1:]

def dev_objective(r):
    assert r.split=='dev'
    f,y=prefix_data(r)
    scores=[]
    for i in range(0,len(GRID),10):
        p=np.array([[arc(l) for l in predict(f,**p)] for p in GRID[i:i+10]])[:,None]
        q=y[None]
        ds=np.concatenate([directed(p,q),directed(q,p)],axis=-1)
        scores.extend(np.median(np.median(ds,axis=(-1,-2)),axis=1))
    return scores

def tune(dev):
    with Pool(WORKERS) as pool:
        tab=np.array(pool.map(dev_objective,dev))
    grid=pd.DataFrame(GRID)
    grid['median_cte_m']=np.median(tab,axis=0)
    grid['mean_cte_m']=np.mean(tab,axis=0)
    grid.to_csv(OUT/'dev_grid.csv',index=False)
    best={k:GRID[mask.median_cte_m.idxmin()] for k,mask in
          [('no_history',grid[grid.history==0]),('enhanced',grid)]}
    print('dev',len(dev),best,flush=True)
    (OUT/'params.json').write_text(json.dumps(best,indent=2)+'\n')

def evaluate(r):
    f,y=prefix_data(r)
    routes=predict(f,ensemble=True,**PARAMS['enhanced'])
    pred=predict(f,**PARAMS['no_history'])
    np.savez_compressed(OUT/'routes'/(r.record_id+'.npz'),routes=routes,no_history=pred)
    score=paired([*routes,pred],y)
    row=dict(record_id=r.record_id,lap=np.arange(2,len(y)+2))
    for name in score:
        row['main_'+name]=score[name][0]
        row['nohist_'+name]=score[name][5]
        if name in ('cte','p90','frechet'):
            row['best_'+name]=score[name][:5].min(axis=0)
    for m in ('main','best','nohist'):
        row[m+'_covered']=(row[m+'_p90']<=10).astype(float)
        row[m+'_covered5']=(row[m+'_p90']<=5).astype(float)
    row['precision10']=(score['p90'][:5]<=10).mean(axis=0)
    row['matched_candidates10']=np.any(score['p90'][:5]<=10,axis=1).mean()
    return pd.DataFrame(row),{k:_rdp_simplify(leg,tol_m=.9).tolist() for k,leg in zip(('waypoints_to_B','waypoints_to_A'),routes[0])}

def compute():
    d=records()
    jobs=[SimpleNamespace(**r) for r in d[d.detected>=2].to_dict(orient='records')]
    tune([r for r in jobs if r.split=='dev'])
    global PARAMS
    PARAMS=json.loads((OUT/'params.json').read_text())
    with Pool(WORKERS) as pool:
        pred,ways=zip(*pool.map(evaluate,jobs,chunksize=10))
    (OUT/'waypoints.json').write_text(json.dumps(dict(zip([r.record_id for r in jobs],ways)),separators=(',',':')))
    z=pd.concat(pred,ignore_index=True)
    z.to_csv(OUT/'by_lap.csv.gz',index=False,float_format='%.9g')

def summarize():
    z=pd.read_csv(OUT/'by_lap.csv.gz')
    baseline=pd.read_csv(ROOT/'by_lap.csv.gz')
    cols=['record_id','lap','site_id','split','agree','detected','diversity_m','extra_older']
    z=z.merge(baseline[cols+[k for k in baseline if k.startswith(('line_','copy_','fullcopy_'))]],on=['record_id','lap'],validate='1:1')
    assert len(z)==len(baseline)
    keys=['record_id','site_id','split','agree']
    agg={k:('mean' if k.endswith(('_covered','_covered5')) or k in ('precision10','matched_candidates10') else 'median')
         for k in z if k not in keys+['lap']}
    g=z.groupby(keys,as_index=False).agg(agg);g['n_laps']=g.detected-1
    g.to_csv(OUT/'by_record.csv.gz',index=False,float_format='%.9g')
    obj={}
    for split in ['confirm','test','new2500','geometry','day','dev']:
        sub=[split] if split!='new2500' else ['confirm','test','geometry']
        h=g[g.split.isin(sub)]
        obj[split]={}
        for key,t in [('all',h),('matched',h[h.agree==1]),('history',h[h.extra_older>0]),('no_prior',h[h.extra_older==0])]:
            if not len(t):continue
            s=overall(t,key in ['all','matched'])
            s.update(nohist_cte=t.nohist_cte.median(),nohist_covered=t.nohist_covered.mean())
            obj[split][key]=s
        print(split,{k:round(obj[split]['all'][k],4) for k in ['n','line_cte','copy_cte','fullcopy_cte','main_cte','nohist_cte','best_cte','main_covered','best_covered']},flush=True)
    (OUT/'summary.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    (OUT/'routes').mkdir(parents=True,exist_ok=True)
    if '--summary' not in sys.argv:compute()
    summarize()
