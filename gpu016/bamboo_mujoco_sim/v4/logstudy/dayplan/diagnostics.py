import pandas as pd, numpy as np,json
from run_days import source,task,split,token,calibrate,evaluate,observations,dump,Pool,Path

def details(file):
    d=pd.read_csv(file)
    out=[]
    for model,g in d.groupby('model'):
        o=dict(model=model,n=len(g),n_soc=int(g.obs_pp.notna().sum()),accounts=g.account.nunique(),soc_accounts=g[g.obs_pp.notna()].account.nunique())
        for k in ['laps','sorties','s','pp']:
            y=g['obs_'+k]
            pred=g['pred_'+k]
            ok=y.notna()
            o[k+'_coverage']=100*y[ok].between(g['lo_'+k][ok],g['hi_'+k][ok]).mean()
            o[k+'_width']=(g['hi_'+k]-g['lo_'+k])[ok].mean()
            if k in ('s','pp'):
                o[k+'_shared_mae']=(g['shared_'+k]-y).abs().mean()
                o[k+'_shared_mdape']=100*(g['shared_'+k]/y-1).abs().median()
        o['obs_45_pct']=100*g.obs_45.sum()/g.obs_sorties.sum()
        o['pred_45_pct']=100*g.pred_45.sum()/g.pred_sorties.sum()
        o['laps_per_sortie_mae']=(g.pred_laps/g.pred_sorties-g.obs_laps/g.obs_sorties).abs().mean()
        o['kg_per_lap_bias_pct']=100*(g.obs_laps.sum()/g.pred_laps.sum()-1)
        o['over_budget_days']=(g.over_budget>0).sum()
        out.append(o)
    tab=pd.DataFrame(out)
    tab.to_csv(file.parent/'diagnostics.csv',index=False)
    print(tab.round(2).T)
    z=d.dropna(subset=['obs_pp']).copy()
    z['mae_pp']=(z.pred_pp-z.obs_pp).abs()
    z['student_mae_pp']=(z.student_pp-z.obs_pp).abs()
    z['ape_pct']=100*z.mae_pp/z.obs_pp
    z.groupby(['model','account']).agg({'mae_pp':'mean','student_mae_pp':'mean','ape_pct':'median','code':'size'}).to_csv(file.parent/'accounts.csv')

def forward():
    x=source()
    meta=[];work=[]
    for m,g in x.groupby('model',observed=True):
        dates=sorted(g.date.unique())
        cutoff=dates[int(.8*len(dates))]
        train=g[g.date<cutoff]
        test=g[g.date>=cutoff]
        assert train.date.max()<test.date.min()
        print(m,cutoff,len(train),len(test),test.day.nunique(),test.site_id.isin(train.site_id).mean())
        if train.soc.sum()<20:
            print(m,'SKIP no prior electrical support',train.soc.sum(),test.soc.sum())
            continue
        p=calibrate(train,m)
        for i,d in test.groupby('day'):
            code=token(i)
            c=task(d,code)
            meta.append(dict(code=code,model=m,account=token('A'+str(d.account_fe.iloc[0])),target_kg=c['target_kg'],site_count=len(c['routes']),**observations(d)))
            work.append((c,p))
    out=Path('forward')
    out.mkdir(exist_ok=True)
    with Pool(10) as pool:
        dump(out/'daily.csv',[dict(md,**res[0]) for md,res in zip(meta,pool.imap(evaluate,work,chunksize=5))])
    details(out/'daily.csv')
if __name__=='__main__':
    details(Path('daily.csv'))
    forward()
