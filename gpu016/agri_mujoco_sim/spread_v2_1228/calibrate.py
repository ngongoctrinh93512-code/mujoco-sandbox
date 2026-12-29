"""Grouped fivefold validation. Deployment profiles refitted after out-of-fold scoring."""
import pandas as pd
import numpy as np
from inventory import OUT,json
from fertilizer.auger_feed import AugerFeedDynamics,FeedConfig
from response import GateFeed

def fit(df,ev):
    cfg={'scale':float(((df.start-df.end)/df.raw).median())}
    for edge in ['rise','fall']:
        z=ev[ev.edge==edge].groupby('fid')[cols].median().median().to_numpy().clip(0,1)
        assert np.isfinite(z).all()
        cfg[edge]=(np.maximum.accumulate(z) if edge=='rise' else np.minimum.accumulate(z)).tolist()
    return cfg
def shape(model,cfg,edge):
    f=GateFeed(FeedConfig.from_airframe(model),cfg) if cfg else AugerFeedDynamics(FeedConfig.from_airframe(model))
    if edge=='fall': f.flow_kg_s=1.
    return np.array([f.step(.1,float(edge=='rise'),1000)['flow_kg_s'] for _ in range(20)])
if __name__=='__main__':
    a=pd.read_parquet(OUT/'inventory.parquet')
    a.groupby(['drone_type','reason']).size().unstack(fill_value=0).to_csv(OUT/'screen.csv')
    a=a[(a.reason=='ok') & a.drone_type.isin(['T100S','T70P','T60'])].copy()
    e=pd.read_parquet(OUT/'edges.parquet').merge(a[['fid','account','fold','drone_type']])
    cols=['t'+str(i) for i in range(20)]
    # Fall target is relative to the immediately preceding running rate, not peak cruise.
    b=e[['t-3','t-2','t-1']].median(axis=1)
    e=e[(e.edge=='rise')|(b*e.plateau>=.15)].copy()
    ix=e.edge=='fall'
    e.loc[ix,cols]=e.loc[ix,cols].div(b.loc[e.index[ix]],axis=0)
    allfits={}; folds={}; scores=[]; curves=[]; mass=[]
    for model,d in a.groupby('drone_type'):
        v=e[e.drone_type==model]
        for k in sorted(d.fold.unique()):
            train=d[d.fold!=k]; test=d[d.fold==k].copy()
            assert not set(train.account)&set(test.account)
            cfg=fit(train,v[v.fold!=k])
            folds[f'{model}_{k}']=cfg
            test['delta']=test.start-test.end
            for name,scale in [('identity',1.),('legacy_fixed',1.1322),('oof',cfg['scale'])]:
                test[name]=abs(test.raw*scale-test.delta)
            mass.append(test)
            for edge in ['rise','fall']:
                samples=v[(v.fold==k)&(v.edge==edge)].copy()
                if not len(samples): continue
                y=samples[cols].to_numpy()
                for name,profile in [('old',None),('new',cfg)]:
                    pred=shape(model,profile,edge)
                    samples[name]=abs(y-pred).mean(axis=1)
                    samples['pred_'+name]=[pred]*len(samples)
                scores.append(samples.groupby(['drone_type','edge','account','fold','fid'],as_index=False).agg(old=('old','mean'),new=('new','mean'),events=('frame','size')))
                for i,col in enumerate(cols):
                    curves.append([model,k,edge,i,len(samples),samples[col].median(),samples.pred_old.iloc[0][i],samples.pred_new.iloc[0][i]])
        allfits[model]=fit(d,v)
    for name,data in [('profiles',allfits),('folds',folds)]:
        (OUT/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False))
    p=pd.concat(scores)
    p.to_csv(OUT/'flight_shape.csv',index=False)
    q=pd.concat(mass)
    q.to_csv(OUT/'flight_mass.csv',index=False)
    pd.DataFrame(curves,columns='model fold edge tick events measured_median old new'.split()).to_csv(OUT/'curves.csv',index=False)
    for x,keys,metrics,title in [(p,['drone_type','edge'],['old','new'],'shape'),(q,['drone_type'],['identity','legacy_fixed','oof'],'mass')]:
        x['all']=1
        g=x.groupby(keys)
        y=g.agg(n=('fid','size'),accounts=('account','nunique'))
        if title=='shape':y['events']=g.events.sum()
        acc=x.groupby(keys+['account'])[metrics].mean()
        acc.to_csv(OUT/('accounts_'+title+'.csv'))
        for key in metrics:
            y[key]=g[key].mean()
            y[key+'_median']=g[key].median()
            y[key+'_account']=acc.groupby(level=list(range(len(keys))))[key].mean()
        y.to_csv(OUT/(title+'.csv')); print(y.to_string(),flush=True)
    print(q.groupby('drone_type')[['rpm','speed','swath','radar']].median())
