"""Additional diagnostics, all outcomes strictly scored on same cases."""
from data import get,V4,ROOT
from validate import inputs
from model import estimate
import json,numpy as np,pandas as pd
from pathlib import Path
def score(g,p,t):
    d=p-g.obs_pp
    return dict(n=len(g),accounts=g.account.nunique(),sites=g.site.nunique(),mae_pp=d.abs().mean(),bias_pp=d.mean(),mdape=100*(d.abs()/g.obs_pp).median(),p90ape=100*(d.abs()/g.obs_pp).quantile(.9),sum_bias_pct=100*d.sum()/g.obs_pp.sum(),time_mdape=100*((t-g.obs_s).abs()/g.obs_s).median(),site_equal=d.abs().groupby(g.site).mean().mean(),account_equal=d.abs().groupby(g.account).mean().mean(),over10pp=(d.abs()>10).mean()*100)
def boot(g,other,rng):
    delta=(g.pred_pp-g.obs_pp).abs()-(g[other+'_pp']-g.obs_pp).abs()
    a=delta.groupby(g.site).agg(['sum','size']).to_numpy()
    b=a[rng.integers(len(a),size=(5000,len(a)))].sum(axis=1)
    return np.quantile(b[:,0]/b[:,1],[.025,.975])
def diagnostics():
    x=pd.read_csv('predictions.csv')
    old=set(pd.read_csv(V4/'fleet/closed_results.csv').record_id)|set(pd.read_csv(ROOT.parent/'sample.csv').record_id)
    a=get();past=set(a[a.record_id.isin(old)].code)
    print('past records',len(past))
    logs=[];acc=[];rr=np.random.default_rng(4317)
    for (m,s),g in x.groupby(['model','split']):
        for name,u in [('all',g),('4-5',g[g.laps.isin([4,5])]),('clean',g[~g.reference_mass_flag & (g.obs_pp>=10)&~g.code.isin(past)])]:
            for tag in ['student','student_strata','count_only','fixed','pred','clock_only']:
                q=score(u,u[tag+'_pp'],u[('pred' if tag=='clock_only' else tag)+'_s'])
                if name=='all' and tag!='pred':
                    q['new_minus_method_lo'],q['new_minus_method_hi']=boot(u,tag,rr)
                logs.append(dict(model=m,split=s,subset=name,method=tag,**q))
        if s=='account':
            for k,v in g.groupby('account'):
                acc.append(dict(model=m,account=k,student_mae=(v.student_pp-v.obs_pp).abs().mean(),count_mae=(v.count_only_pp-v.obs_pp).abs().mean(),**score(v,v.pred_pp,v.pred_s)))
    pd.DataFrame(logs).to_csv('ablations.csv',index=False,float_format='%.5f')
    pd.DataFrame(acc).to_csv('by_account.csv',index=False,float_format='%.5f')
    # Substitute all test labels and end-of-flight signals, then check frozen predictions.
    fp=json.load(open('fold_params.json'))
    for c in fp:
        mask=(x.model==c['model'])&(x.split==c['split'])&(x.fold==c['fold'])
        g=x.loc[mask]
        d=a.set_index('code').loc[g.code].copy()
        t,y=estimate(c, *inputs(d));assert np.allclose(y,g.pred_pp,atol=1e-7,rtol=0)
        for col in ['obs_s','obs_pp','flight_s','battery_used_pct','battery_start_pct','battery_end_pct']:d[col]=np.nan
        assert all(np.array_equal(u,v) for u,v in zip((t,y),estimate(c,*inputs(d))))
        d['payload_per_lap_kg']=np.nan
        assert np.allclose(estimate(c,*inputs(d,True))[1],g.fixed_pp,atol=1e-7,rtol=0)
    print('test-label invariance OK',len(fp))
def dyn():
    df=pd.read_csv('queue.csv')
    preds=pd.read_csv('predictions.csv').query('split=="site"')
    x=df.merge(preds,on=['code','model','laps','site','account'],validate='one_to_one')
    assert len(x)==660
    d=get();old=set(pd.read_csv(V4/'fleet/closed_results.csv').site)|set(pd.read_csv(ROOT.parent/'sample.csv').site_id)
    x['old_site']=x.code.isin(d[d.site_id.isin(old)].code)
    x['status']='pending'
    for i,r in x.iterrows():
        f=Path('dynamics')/(r.code+'.json')
        if not f.exists():continue
        z=json.load(open(f));x.loc[i,'status']=z['status']
        if z['status']!='complete':
            x.loc[i,'reason']=z.get('dynamics_failure','error')
            continue
        x.loc[i,'phys_s']=z['cycle_time_s']
        x.loc[i,'phys_pp']=z['total_energy_Wh']/21.525
        x.loc[i,'hybrid_pp']=z['total_energy_Wh']/21.525*r.pred_s/z['cycle_time_s']
    rows=[]
    for (st,m),g in x.groupby(['stage','model']):
        for sub,u in [('all',g),('new_site',g[~g.old_site]),('previous_site',g[g.old_site])]:
            v=u[u.status=='complete']
            if not len(v):continue
            for tag in ['student','count_only','phys','hybrid','pred']:
                rows.append(dict(stage=st,model=m,subset=sub,method=tag,scheduled=len(u),pending=(u.status=='pending').sum(),failed=len(u)-len(v)-(u.status=='pending').sum(),**score(v,v[tag+'_pp'],v[('pred' if tag=='hybrid' else tag)+'_s'])))
    for z,name in [(x,'dynamics_cases'),(pd.DataFrame(rows),'dynamics_scores')]:
        p=Path(name+'.tmp');z.to_csv(p,index=False,float_format='%.6f');p.replace(name+'.csv')
    print(x.groupby(['stage','model','status']).size())
if __name__=='__main__':
    import sys
    if '--dyn-only' not in sys.argv:diagnostics()
    dyn()
