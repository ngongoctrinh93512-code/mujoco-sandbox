"""Conditional choice IRL from normalized motion profiles. All raw data stay on gpu016."""
from pathlib import Path
import pandas as pd,numpy as np,json
from scipy.optimize import minimize
from scipy.special import logsumexp
out=Path('behavior');out.mkdir(exist_ok=True)
w=Path('work_irl');u=Path('work_yu')
fields=['L_speed','E_speed','L_excess','E_excess','L_joint','E_joint']
units=np.array([2.,2.,15.,15.,.25,.25])
extras=['dist','dz','netload','L_p90','E_p90','L_vertical','E_vertical','L_seconds','E_seconds','turnB','round_gate','cycle','end_soc','pairs','L_mid','E_mid']
summary=fields+extras
def source():
    y=pd.read_parquet(w/'yu.parquet').merge(pd.read_parquet(u/'qc.parquet')[['rid','eligible','gps_cross_qc_pass']],on='rid',validate='1:1')
    n=pd.read_parquet(w/'nation.parquet')
    assert not set(y.rid)&set(n.rid)
    excludes=(u/'exclude.txt').read_text().split() if (u/'exclude.txt').exists() else []
    keys=pd.read_parquet(u/'release_keys.parquet')
    assert len(keys)==57172
    mine=keys[keys.rid.isin(y.rid)]
    n=n.merge(keys,on='rid',validate='1:1',how='left')
    assert n.pilot_fe.notna().all() and not set(mine.pilot_fe)&set(n.pilot_fe)
    assert not set(mine.account_fe)&set(n.account_fe) and not set(mine.aircraft_fe)&set(n.aircraft_fe)
    n=n[~n.owner_hash.isin(excludes)].copy()
    n['owner_hash']=n.pilot_fe
    y=y[y.eligible & y.gps_cross_qc_pass & y.outbound.notna()].copy()
    n=n[n.gps_cross_qc_pass & n.outbound.notna()].copy()
    for a in (n,y):
        a['work_date']=a.work_date.astype(str).str[:10]
        a['test']=a.work_date.isin(['2026-12-08','2026-12-25'])
        assert np.isfinite(a[fields]).all().all()
    print('Sources',len(y),len(n),n.owner_hash.nunique(),len(excludes),flush=True)
    return y,n
def neighbors(n,r,cal=1.,kg=True,used=None):
    scales=[.22314,min(35,15+.03*r.dist),11]
    z=np.array([np.log(n.dist.values/r.dist),n.dz.values-r.dz,n.netload.values-r.netload]).T/scales
    if not kg:z[:,2]=0
    ix=np.flatnonzero((np.max(abs(z),axis=1)<=cal)&(n.outbound.values==r.outbound))
    if used is not None:ix=ix[~used[ix]]
    if not len(ix):return ix
    order=ix[np.argsort((z[ix]**2).sum(1),kind='stable')]
    # A distinct frozen pilot key provides at most one alternative per decision.
    return order[~pd.Series(n.owner_hash.values[order]).duplicated().values][:5]
def matched(y,n,cal=1.,kg=True,unique=False):
    taken=None
    if unique:
        taken=np.zeros(len(n),bool)
        y=y.sample(frac=1,random_state=61229).sort_values('test',kind='stable')
    pairs=[];matched=[];counts=[];used=set()
    for r in y.itertuples():
        ix=neighbors(n,r,cal,kg,taken)
        if len(ix)<2:continue
        if unique:
            ix=ix[:2];taken[ix]=True
        a=n.iloc[ix]
        pair=np.vstack([[getattr(r,k) for k in fields],a[fields].values])
        pairs.append(pair)
        rec=dict(day=r.work_date,di=int(r.outbound),test=r.test,controls=len(ix))
        for k in summary:
            rec['y_'+k]=getattr(r,k);rec['n_'+k]=a[k].median()
        matched.append(rec);counts.extend(ix);used.update(a.owner_hash)
    df=pd.DataFrame(matched)
    if df.empty:return df,pairs,dict(n=0,days=0,unique_controls=0,owners=0,max_reuse=0)
    print('matched',cal,kg,len(df),'distinct',len(set(counts)),len(used),'by direction/day',df.groupby(['di','test']).size().to_dict(),flush=True)
    return df,pairs,dict(n=len(df),days=df.day.nunique(),unique_controls=len(set(counts)),owners=len(used),max_reuse=int(pd.Series(counts).value_counts().max()))
def report(df,kind):
    rows=[]
    for direction,g in df.groupby('di'):
        days=g.day.unique()
        rng=np.random.default_rng(20261229)
        samples=rng.integers(len(days),size=(2000,len(days)))
        for name in summary:
            both=g[['y_'+name,'n_'+name]].dropna()
            if not len(both):continue
            gap=both.iloc[:,0]-both.iloc[:,1]
            m=gap.groupby(g.day).median().reindex(days)
            boots=np.nanmean(m.values[samples],axis=1)
            lo,hi=np.nanquantile(boots,[.025,.975])
            rows.append(dict(match=kind,outbound=direction,feature=name,n=len(gap),days=m.notna().sum(),yu=both.iloc[:,0].median(),
              peer=both.iloc[:,1].median(),pair_diff=gap.median(),day_mean=m.mean(),day_lo=lo,day_hi=hi,
              train=gap[~g.test.loc[gap.index]].median(),test=gap[g.test.loc[gap.index]].median()))
    return pd.DataFrame(rows)
def fit(df,pairs,di):
    # Fit separately by direction, equiprobable training days. Standardize
    # relative to available peer choices. Bound extreme unsupported behavior.
    use=df.di==di
    tr=use&~df.test;te=use&df.test
    X=[np.clip((q-np.median(q[1:],axis=0))/units,-2.5,2.5) for q in pairs]
    weights=(1./df.loc[tr].groupby('day').day.transform('size')).to_dict()
    def value(b):
        return sum(w*(logsumexp(X[i]@b)-X[i][0]@b) for i,w in weights.items())/sum(weights.values())+.15*(b@b)
    result=minimize(value,np.zeros(len(fields)),method='BFGS')
    assert result.success,result.message
    b=result.x
    def evaluate(idx):
        z=[X[i]@b for i in idx]
        if not z:return {}
        return dict(n=len(z),win=np.mean([a[0]>a[1:].max() for a in z]),chance=np.mean([1/len(a) for a in z]),
             log_gain=np.mean([a[0]-logsumexp(a)+np.log(len(a)) for a in z]))
    return dict(weights=b.tolist(),train_days=df[tr].day.nunique(),test_days=df[te].day.nunique(),train=evaluate(df.index[tr]),test=evaluate(df.index[te]))
if __name__=='__main__':
    import warnings
    warnings.filterwarnings('ignore',category=RuntimeWarning)
    y,n=source()
    tables=[];results={};model={}
    for name,c,k in [('main',1.,True),('tight',.75,True),('no_load',1.,False),('no_reuse',1.,True)]:
        d,p,meta=matched(y,n,c,k,name=='no_reuse');results[name]=meta
        tables.append(report(d,name))
        if name=='main':
            model={str(j):fit(d,p,j) for j in (0,1)}
            print(model,flush=True)
    pd.concat(tables).to_csv(out/'compare.csv',index=False)
    print(tables[0].query('feature in ["dist","dz","netload","L_speed","E_speed","L_excess","E_excess","cycle","end_soc","turnB"]').round(2).to_string(index=False))
    doc=dict(expert=len(y),reference=len(n),owners=n.owner_hash.nunique(),overlap=results,fields=fields,scale=units.tolist(),model=model)
    (out/'fit.json').write_text(json.dumps(doc,indent=2,allow_nan=False))

