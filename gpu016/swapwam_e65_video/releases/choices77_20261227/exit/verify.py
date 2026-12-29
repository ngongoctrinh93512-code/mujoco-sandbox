
"""Frozen forecast, leave-one-donor sensitivity, and paired day-specific diagnostics."""
from distribution import *
assert __debug__
assert H(D/'protocol.md')==(D/'protocol.sha').read_text().split()[0]
d=read('details').query('mode=="weighted"')
a=read('manifest')
y=read('targets')
p=read('forecast')
for r in a.itertuples():
    j=json.loads((R/'E66/all96/scenario'/(r.rid+'.json')).read_text())
    assert len(j['loads'])==r.orders
    folders=[R/k/'continuous'/(r.rid+'_archive_keep')/'result.json' for k in (['E73/rate'] if r.route=='long' else ['E71/syncz','E72/syncz'])]
    src,=[f for f in folders if f.exists()]
    z=json.loads(src.read_text())
    eq(r.initial,z['config']['soc']);eq([r.wh,r.seconds],[z['metrics']['wh'],z['metrics']['seconds']])
e=read('window_audit')
assert len(e[e.in_exit])==3 and len(p)==384 and p.complete.sum()==356
assert p.loc[~p.complete,'mean_s'].isna().all()
assert not (set(read('bank').rid)&set(a.rid))
assert len(y)==197 and len(read('unassigned'))==4
# All rates and simulator outputs come from fixed inputs. Test completeness outside forecast routine.
assert d.truth.lt(20).sum()==17 and len(d)==89
rng=np.random.default_rng(7705)
changes=[];loo=[];cases=[]
for route,g in d.groupby('route'):
    refs=read('bank').query('route==@route')
    old=read('metrics').query('route==@route')
    for var,model in [('base','base'),('mean_soc','weighted_mean'),('q90_soc','weighted_q90'),('order_soc','weighted_order'),('stress','stress')]:
        test=g[var]<20
        expected=old.query('model==@model').iloc[0]
        assert (test & g.truth.ge(20)).sum()==expected.fp
        assert (~test & g.truth.lt(20)).sum()==expected['miss']
        eq(abs(g[var]-g.truth).mean(),expected.mae)
    for x,y0 in [('mean_soc','base'),('mean_soc','stress'),('order_soc','stress'),('q90_soc','stress'),('if_known','base')]:
        delta=(abs(g[x]-g.truth)-abs(g[y0]-g.truth)).values
        ci=np.quantile(delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(axis=1),[.025,.975])
        changes.append(dict(route=route,method=x,baseline=y0,n=len(delta),mae_change=delta.mean(),lo=ci[0],hi=ci[1]))
    for idx,omit in refs.iterrows():
        z=refs.drop(index=idx)
        low=g.truth.values<20
        rank=np.argsort(z.extra_wh.values,kind='stable')
        amounts=z.extra_wh.values[rank]
        kernel=(z.n.values[None,:]==g.n.values[:,None])*np.exp(-abs(z.s0.values[None,:]-g.s0.values[:,None])/5.)
        weights=kernel+10./len(z);weights/=weights.sum(axis=1,keepdims=True)
        ptotal=np.cumsum(weights[:,rank],axis=1)
        for mode,level in [('q90',.9),('order',np.ceil(.90*(len(z)+1))/len(z))]:
            due=amounts[(ptotal<level-1e-12).sum(axis=1)]
            flag=soc(U(g.initial)-g.wh-due)<20
            loo.append(dict(route=route,omit=omit.rid,removed_exit=int(omit.has_exit),mode=mode,fp=(flag&~low).sum(),miss=(~flag&low).sum()))
    for r in g.itertuples():
        cond=refs.n.eq(r.n)*np.exp(-abs(r.s0-refs.s0)/5)
        raw=cond+10./len(refs);probs=raw/raw.sum()
        eq((refs.extra_wh*probs).sum(),r.mean_wh)
        eq((refs.extra_s*probs).sum(),r.mean_s)
        eq((probs*(U(r.initial)-r.wh-refs.extra_wh<U(20))).sum(),r.p_low)
        if r.truth<20:
            cases.append(dict(rid=r.rid,route=r.route,orders=r.orders,base=r.base,actual=r.truth,stress=r.stress,mean=r.mean_soc,q90=r.q90_soc,order=r.order_soc,known=r.if_known,necessary_wh=U(r.base)-U(20),historical_max_wh=refs.extra_wh.max(),observed_extra_wh=r.extra_wh,p_low=r.p_low,actual_duration=r.duration,sim_duration=r.seconds))
print(save(changes,'paired').round(3).to_string(index=False))
print(save(loo,'leave_one').groupby(['route','mode','removed_exit']).agg(n=('fp','size'),min_fp=('fp','min'),max_fp=('fp','max'),min_fn=('miss','min'),max_fn=('miss','max')))
print(save(cases,'low_cases').query('route=="long"').round(3).to_string(index=False))
print('PASS',flush=True)

