"""Temporal and spatial audit. Keep paired rows, do not treat sliding windows as iid."""
import numpy as np,pandas as pd,json,itertools
from pathlib import Path
def get(name):return json.load(open('encoder/'+name+'.json'))
def table():
    D=get('prefix');a=get('forecast')
    h=np.array(D['H']);I=np.linspace(0,len(h)-1,1600).round().astype(int)
    assert np.array_equal(h[I],a['H'])
    f=np.array(D['flight']);day=np.array(D['day'])
    assert np.array_equal(f[I],a['flight']) and np.array_equal(day[I],a['day'])
    assert len(set(f))==107
    d=pd.read_csv('results/route.csv')
    assert np.allclose(d.h,h,atol=1.e-5)
    i,j=np.array(a['pairs']).T
    # unordered all-window pairs between different flights (fixed 1600 subset)
    u,v=np.triu_indices(len(I),1)
    sep=abs(h[I[u]]-h[I[v]])
    ok=f[I[u]]!=f[I[v]]
    sets={k:(u[q],v[q]) for k,q in [('close',ok&(sep>0)&(sep<2)),('medium',ok&(sep>=2)&(sep<5)),('far',ok&(sep>=5))]}
    stats=[]
    losses={}
    def add(name,pred,q=None):
        y=np.array(pred)
        err=abs(h-y) if len(y)==len(h) else abs(h[I]-y)
        ysub=y[I] if len(y)==len(h) else y
        if q is None:q=-ysub
        q=np.array(q)
        z=h[I];e=abs(z-ysub)
        utility=np.array(a['u'])
        orig=np.mean(((q[i]-q[j])*(utility[i]-utility[j])>0)+.5*(abs(q[i]-q[j])<1.e-12))
        def rank(l,r):
            assert (z[r]!=z[l]).all()
            return .5+.5*np.sign((q[l]-q[r])*(z[r]-z[l])).mean()
        losses[name]=e
        return dict(name=name,MAE=e.mean(),mae_all=err.mean() if len(y)==len(h) else np.nan,archived=orig,
            accuracy=rank(i,j),**{k:rank(*idx) for k,idx in sets.items()},p90=np.quantile(e,.90),
            under3=np.mean(z-ysub>3),loaded=e[np.array(a['loaded'])>.5].mean(),
            far10=e[d.distance.to_numpy()[I]>10].mean(),equalflight=pd.Series(e).groupby(f[I]).mean().mean(),
            **{'day'+str(g):e[day[I]==g].mean() for g in range(3)})
    for mode in ['realized','estimated','last','zero']:
        if mode in a:stats.append(add(mode,a[mode]['H'],a[mode]['q']))
    for mode in ['KnnE','KnnEA','KnnA']:stats.append(add(mode,a[mode]))
    for mode in ['place','track']:stats.append(add(mode,d[mode]))
    for mode in ['ego','rgb1','hist5']:
        ys=[]
        for seed in [2601,2602,2603]:
            name=mode+'_'+str(seed);ys.append(D[name])
            stats.append(add(name,D[name]))
        stats.append(add(mode+'_ens',np.mean(ys,axis=0)))
    raw=pd.DataFrame(stats).set_index('name')
    assert round(raw.loc['realized','MAE'],3)==1.432 and raw.loc['realized','archived']==.98
    raw.to_csv('results/forecast_table.csv')
    print(raw[['MAE','mae_all','archived','close','far','under3','far10']].round(4).to_string())
    print('pairs',len(set(tuple(sorted(x)) for x in a['pairs'])),len(set(i)|set(j)),(f[I[i]]==f[I[j]]).sum(),
          {k:len(x[0]) for k,x in sets.items()})
    rows=[]
    for a1,a2 in [('estimated','realized'),('last','estimated'),('zero','estimated'),('hist5_ens','estimated'),
                   ('hist5_ens','rgb1_ens'),('track','hist5_ens'),('track','realized')]:
        if a1 not in losses or a2 not in losses:continue
        diff=losses[a1]-losses[a2]
        means=pd.Series(diff).groupby(f[I]).mean().values
        lo,hi=np.percentile(np.random.default_rng(2912).choice(means,(20000,len(means))).mean(1),[2.5,97.5])
        rows.append(dict(first=a1,second=a2,window=diff.mean(),byflight=means.mean(),lo=lo,hi=hi,
               **{'day'+str(g):diff[day[I]==g].mean() for g in range(3)}))
    pd.DataFrame(rows).to_csv('results/forecast_contrasts.csv',index=False)
    if Path('encoder/blocked.json').exists():
        B=get('blocked');rows=[]
        for key,vals in B.items():
            idx=np.array(vals['test'])
            for mode in ['track','ego','rgb1','hist5']:
                for how in ['random','blocked']:
                    preds=np.array([vals[how+'_'+str(seed)+'_'+mode] for seed in [2601,2602,2603]])
                    error=abs(preds-h[idx])
                    es=error.mean(1)
                    rows.append(dict(region=key,mode=mode,scheme=how,ntrain=vals['ntrain'],nval=len(idx),flights=len(set(f[idx])),
                       mae=es.mean(),sd=es.std(ddof=1),ensemble=abs(preds.mean(0)-h[idx]).mean(),
                       meanH=h[idx].mean(),constant=abs(h[idx]-np.median(h[idx])).mean(),s1=es[0],s2=es[1],s3=es[2]))
        tab=pd.DataFrame(rows)
        tab.to_csv('results/blocked_table.csv',index=False)
        print(tab.pivot(index=['region','scheme'],columns='mode',values='mae').round(3))
if __name__=='__main__':table()
