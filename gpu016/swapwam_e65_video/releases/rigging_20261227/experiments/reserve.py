"""Observed renewals only. Distinguish an issued alert from a retrospective model replay."""
from pathlib import Path
import pandas as pd,numpy as np,json,sys
sys.path.insert(0,'../E66/policy')
from rules import risk,rules
from work import pack_rule
z=pd.read_csv('../E67/issued.csv').sort_values(['rid','trip'])
assert len(z)==341 and z._merge.eq('both').all() and z.lap.eq(z.trip).all()
def make(q):
    # No future order, start SOC, final leg label, weight, next segment or simulation here.
    h=np.zeros((5,6),np.float32);s=0.;pred=[]
    for lap,soc in enumerate(q,1):
        h[:-1]=h[1:].copy();h[-1]=[1,0,0,s-soc if lap>1 else 0,soc,0]
        obs=dict(home=[route=='short'],clocks=[0,0,0],history=h,instruments=[0]*6+[soc])
        d=rules[route]
        val=d['ref'] if lap==1 else h[-1,3]
        med=d['ref'] if lap==1 else np.median(h[h[:,0]>0][1:,3])
        average=d['w']*val+(1-d['w'])*med+d['shift']
        cost,p=pack_rule.reserve(route,soc,[float(r[3]) for r in h[h[:,0]>0][1:]])
        obs['mask']=[int(i in (8,10)) for i in range(13)]
        assert pack_rule.action(obs)==(10 if p>=1/6 else 8)
        pred.append(dict(pack=p,pack_loss=cost,rid=rid,lap=lap+1,anchor=soc,fixed=risk(obs,'fixed'),adaptive=risk(obs,'adaptive'),typical=d['fixed'],estimated=average))
        s=soc
    return pred
scores=[]
for (route,rid),g in z.groupby(['route','rid']):
    assert list(g.trip)==list(range(1,len(g)+1)) and g.time.is_monotonic_increasing
    x=g.soc.values
    a=make(x)
    assert all(a[:i]==make(x[:i]) for i in range(1,len(x)+1))
    scores.extend(a)
u=z[['route','rid','lap','decision_soc','soc']].merge(pd.DataFrame(scores),on=['rid','lap'],validate='1:1')
assert len(u)==245
ph=pd.read_csv('phases.csv');ph=ph[ph.stage.isin(['first_decision','next_decision'])].sort_values(['arm','rid','lap'])
meta=pd.read_csv('../E66/all96/targets.csv').groupby('rid').soc_start.first()
ph['rollout']=ph.rid.map(meta)-ph.groupby(['arm','rid']).sim_pp.cumsum()
out=[]
for line,g in u.groupby('route'):
    low=g.soc<20
    for j in ['fixed','adaptive','always','never']:
        risk_value=g[j] if j in g else g.soc*0.+int(j=='always')
        warn=risk_value>=1/6
        err=(g.anchor-g.soc-g['typical' if j=='fixed' else 'estimated']).abs() if j in g else None
        out.append(dict(route=line,source='issued',model=j,n=len(g),expected=len(g),mae=err.mean() if err is not None else None,low=low.sum(),miss=(~warn&low).sum(),fp=(warn&~low).sum(),alerts=warn.sum(),brier=((risk_value-low.astype(float))**2).mean()))
    for arm,w in ph[ph.route==line].groupby('arm'):
        v=g.merge(w[['rid','lap','sim_pp','rollout']],on=['rid','lap'],validate='1:1')
        if len(v)==0:continue
        for label,y in [('continuous',v.rollout),('anchored',v.anchor-v.sim_pp)]:
            a=v.soc<20;b=y<20;d=y-v.soc
            out.append(dict(route=line,source='replay_'+label,model=arm,n=len(v),expected=len(g),mae=d.abs().mean(),p90=d.abs().quantile(.9),bias=d.mean(),low=a.sum(),miss=(a&~b).sum(),fp=(b&~a).sum(),alerts=b.sum()))
r=pd.DataFrame(out)
r.to_csv('reserve_summary.csv',index=False);u.to_csv('reserve_issued.csv',index=False)
print(r[r.model.isin(['fixed','adaptive','joint','settle','rig'])].drop(columns=['bias','p90']).round(3).to_string(index=False))

# Issue first, grade only one more attempt including failed departures.
issued=pd.DataFrame(scores)
issued.lap-=1
w=pd.read_csv('../E66/all96/targets.csv')
issued=issued.merge(w[['rid','lap','soc_end','orders','over100','route','category']],on=['rid','lap'],validate='1:1').sort_values(['rid','lap'])
next_outcome=issued.groupby('rid').category.shift(-1)
ok=issued.category.eq('next_delivered')&next_outcome.eq('no_new_departure')
failed=issued.category.eq('departed_no_delivery')
issued['verifiable']=ok|failed
issued.to_csv('all_alerts.csv',index=False)
v=issued[issued.verifiable].copy()
check=pd.read_csv('../E65/online_energy/detail.csv').query("task=='G' and method=='adaptive' and observed_soc==observed_soc")
assert set(zip(v.rid,v.lap,v.soc_end))==set(zip(check.rid,check.lap,check.observed_soc))
assert len(v)==92 and len(issued)==341 and sum(failed)==1 and v.rid.nunique()==92
v.to_csv('observed_finish.csv',index=False)
result=[]
for line,g in v.groupby('route'):
    for label,h in [('all',g),('within100',g[~g.over100])]:
        low=h.soc_end<20
        for rule in ['fixed','adaptive','pack','always','never']:
            p=h[rule] if rule in h else h.soc_end*0.+int(rule=='always')
            alert=p>=1/6
            fn=int((low&~alert).sum());fp=int((~low&alert).sum())
            err=(h.anchor-h.soc_end-h[{'fixed':'typical','adaptive':'estimated','pack':'pack_loss'}[rule]]).abs() if rule in h else None
            result.append(dict(route=line,subset=label,rule=rule,n=len(h),low=low.sum(),miss=fn,fp=fp,alert=alert.sum(),weighted=5*fn+fp,mae=err.mean() if err is not None else None,brier=((p-low.astype(float))**2).mean()))
r=pd.DataFrame(result)
r.to_csv('finish_summary.csv',index=False)
print(r.query('subset=="all"').round(3).to_string(index=False))
