"""Run from logstudy. Same actual trip count, known distance, fixed historical formulas, no fitting."""
import pandas as pd,numpy as np,json
from pathlib import Path
F=Path('energy')
a=pd.read_csv('../experiment/audit.csv')
base=pd.read_csv('../fleet/closed_results.csv').query('obs_pp==obs_pp and not mass_flag')
s=pd.read_csv('sample.csv').merge(pd.read_csv('v42/split.csv'),validate='one_to_one')
assert not base.record_id.isin(s.record_id).any() and not base.site.isin(s.site_id).any()
assert len(base)==70
x=base.merge(a[['record_id','range_m','platform_laps','student_s','student_pp','student_norm_pp','strata_s','strata_pp']],validate='one_to_one')
assert len(x)==70 and (x.platform_laps==x.laps).all()
x['code']=['B%03d'%i for i in range(1,71)]
x['site_group']=pd.factorize(x.site)[0]+1
x['machine_group']=pd.factorize(x.machine)[0]+1
x['v41_pp']=x.pred_pp;x['v41_s']=x.pred_s
x['v42_pp']=np.nan;x['v42_s']=np.nan
for i,r in x.iterrows():
    f=F/'results'/(r.record_id+'.json')
    if not f.exists():continue
    z=json.loads(f.read_text())
    assert z['model']==r.model and z['requested_laps']==r.laps
    if not z['dynamics_complete']:continue
    assert len(z['deliveries'])==r.laps and z['phase_ledger'][-1]['phase']=='LAND_A'
    assert abs(sum(v['energy_Wh'] for v in z['phase_ledger'])-z['total_energy_Wh'])<1e-5
    x.loc[i,'v42_pp']=z['total_energy_Wh']/21.525;x.loc[i,'v42_s']=z['cycle_time_s']
x['student_norm_s']=x.student_s
x['strata_orig_pp']=x.strata_pp*21.525/21.32;x['strata_orig_s']=x.strata_s
xs=x.dropna(subset=['v42_pp'])
print(len(xs),'of',len(x))
W=pd.read_csv('energy/energy_wh.csv').merge(s[['code','range_m']],validate='one_to_one')
W['student_Wh']=11000*(74.6+2*W.range_m/11.98)*W.laps/3600
W['strata_Wh']=11010*(76.2+2*W.range_m/12)*W.laps/3600
for col in ['student_Wh','strata_Wh','pred_Wh']:
    print(col,(W[col]-W.obs_VI_Wh).abs().mean(),100*(W[col]/W.obs_VI_Wh-1).abs().mean())
W.to_csv(F/'paired_wh.csv',index=False,float_format='%.5f')
if len(xs)<70:quit()
x[['code','model','group','site_group','machine_group','laps','range_m','load','start','obs_s','obs_pp','student_s','student_pp','student_norm_pp','strata_s','strata_pp','strata_orig_pp','v41_s','v41_pp','v42_s','v42_pp']].to_csv(F/'paired_soc.csv',index=False,float_format='%.6f')
rng=np.random.default_rng(421)
def interval(g,d):
    grouped=d.groupby(g.site_group).agg(['sum','size']).to_numpy()
    sums=grouped[rng.integers(len(grouped),size=(5000,len(grouped)))].sum(axis=1)
    return np.quantile(sums[:,0]/sums[:,1],[.025,.975])
rows=[]
for key,g in [('all',x),*x.groupby('model'),*x.groupby('group'),('4-5',x[x.laps.isin([4,5])]),('100-500m',x[x.range_m.between(100,500)])]:
    for m in ['student','student_norm','strata','strata_orig','v41','v42']:
        q=g[m+'_pp'];d=q-g.obs_pp
        u=g[m+'_s'];t=u-g.obs_s
        rel=100*(d/g.obs_pp).abs()
        delta=d.abs()-(g.student_pp-g.obs_pp).abs()
        lo,hi=interval(g,delta)
        rows.append(dict(subset=key,method=m,n=len(g),sites=g.site.nunique(),machines=g.machine.nunique(),mae_pp=d.abs().mean(),bias_pp=d.mean(),median_ape=rel.median(),p90_ape=rel.quantile(.9),sum_bias_pct=100*d.sum()/g.obs_pp.sum(),mae_s=t.abs().mean(),median_time_ape=100*(t/g.obs_s).abs().median(),wins_vs_student=(delta<0).sum(),delta_mae=delta.mean(),ci_lower=lo,ci_upper=hi,over_10pp=(d.abs()>10).sum(),over_budget=(q>g.start-10).sum()))
m=pd.DataFrame(rows); m.to_csv(F/'summary.csv',index=False,float_format='%.5f')
print(m[m.method.isin(['student','strata','v42'])].round(2).to_string(index=False))
