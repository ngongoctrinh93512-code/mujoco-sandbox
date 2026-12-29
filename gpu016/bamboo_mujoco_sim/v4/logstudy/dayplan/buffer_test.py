"""Secondary geographic exclusion. Only retain training days with all A/B >1km from test A/B."""
import numpy as np
from scipy.spatial import cKDTree
from run_days import source,task,split,token,calibrate,evaluate,observations,dump,Pool,Path
from diagnostics import details

def points(g):
    a=np.deg2rad(g[['base_lon','base_lat','far_lon','far_lat']].to_numpy().reshape(-1,2))
    x,y=a.T
    return 6371000*np.column_stack([np.cos(y)*np.cos(x),np.cos(y)*np.sin(x),np.sin(y)])
if __name__=='__main__':
    x=source()
    tasks=[];meta=[];folds=[]
    for m,g in x.groupby('model',observed=True):
        for acct,test in g.groupby('account_fe',observed=True):
            train=split(g,acct,test)
            dist=cKDTree(points(test)).query(points(train))[0].reshape(-1,2).min(axis=1)
            near=train.day[dist<1000].unique()
            remain=train[~train.day.isin(near)]
            assert dist[~train.day.isin(near)].min()>=1000
            p=calibrate(remain,m)
            anon=token('A'+str(acct))
            folds.append(dict(model=m,account=anon,extra_excluded=len(near),train=len(remain),energy_fit=p['energy_records']))
            for i,d in test.groupby('day'):
                code=token(i)
                cfg=task(d,code)
                meta.append(dict(code=code,model=m,account=anon,target_kg=cfg['target_kg'],site_count=len(cfg['routes']),**observations(d)))
                tasks.append((cfg,p))
    out=Path('buffer')
    out.mkdir(exist_ok=True)
    dump(out/'folds.csv',folds)
    with Pool(12) as pool:
        dump(out/'daily.csv',[dict(md,**res[0]) for md,res in zip(meta,pool.imap(evaluate,tasks,chunksize=5))])
    details(out/'daily.csv')
