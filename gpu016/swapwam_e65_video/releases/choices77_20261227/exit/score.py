
from distribution import *
def main():
    pred=read('forecast')
    manifest=read('manifest')
    a=read('targets').merge(manifest,on=['rid','route'],validate='1:1')
    eq(a.s0,a.initial);eq(a.orders,a.n)
    risk=pd.read_csv(R/'E76/risk.csv').query('kind=="sim"')
    sim=pd.read_csv(R/'E76/end.csv').query('kind=="sim"')
    eq(sim.set_index('rid').loc[a.rid,'energy'],a.wh)
    assert len(a)==len(sim)==96 and len(risk)==89
    d=a.merge(risk[['rid','base','stress','truth','low_share']],on='rid',how='left',validate='1:1')
    assert d.base.isna().equals(~d.completed)
    u=d[d.completed].copy()
    eq(u.base,soc(U(u.initial)-u.wh));eq(u.s1,u.truth)
    y=pd.read_csv(R/'E76/risk_score.csv').query('kind=="sim"')
    print('failures',d[~d.completed].groupby('route').s1.agg(['size','min','max']))
    save(d[~d.completed],'censored')
    scores=[];coverage=[];details=[]
    def report(g,name,estimate,dt=0.,pr=None):
        low=g.truth.values<20;alarm=np.asarray(estimate)<20
        err=estimate-g.truth
        terr=g.seconds+dt-g.duration
        scores.append(dict(route=route,model=name,n=len(g),low=sum(low),alarms=alarm.sum(),miss=(low&~alarm).sum(),fp=(~low&alarm).sum(),bias=err.mean(),mae=abs(err).mean(),p90=abs(err).quantile(.90),time_bias=terr.mean(),time_mae=abs(terr).mean(),brier=np.mean((pr-low.astype(float))**2) if pr is not None else np.nan))
        if name in ['base','stress','fixed']:
            old=y[y.day.eq(g.day.iloc[0])&y['mode'].eq(name)].iloc[0]
            assert scores[-1]['miss']==old.fn and scores[-1]['fp']==old.fp
    for route,g in u.groupby('route'):
        report(g,'base',g.base,pr=(g.base<20).astype(float))
        report(g,'stress',g.stress,pr=g.low_share)
        report(g,'fixed',g.base-5.)
        report(g,'known_events',soc(U(g.initial)-g.wh-g.extra_wh),g.extra_s)
        report(g,'known_no_exit',soc(U(g.initial)-g.wh-g.extra_wh+g.exit_wh),g.extra_s-g.exit_s)
        for mode,p in pred[pred.route.eq(route)].groupby('mode'):
            h=g.merge(p.drop(columns=['reason']),on=['rid','route'],validate='1:1')
            assert len(h)==len(g)
            report(h,mode+'_mean',h.mean_soc,h.mean_s,h.p_low)
            report(h,mode+'_q90',h.q90_soc,h.mean_s)
            report(h,mode+'_order',h.order_soc,h.mean_s)
            coverage.append(dict(route=route,mode=mode,n=len(h),observed_s=h.extra_s.mean(),predicted_s=h.mean_s.mean(),observed_wh=h.extra_wh.mean(),predicted_wh=h.mean_wh.mean(),exit_observed=h.has_exit.sum(),exit_expected=h.pexit.sum(),drop_observed=h.has_drop.gt(0).sum(),drop_expected=h.pdrop.sum(),pickup_observed=h.has_pickup.gt(0).sum(),pickup_expected=h.ppickup.sum(),seconds_abs=abs(h.mean_s-h.extra_s).mean(),wh_abs=abs(h.mean_wh-h.extra_wh).mean(),above_q90=(h.extra_wh>h.p90_wh+1.e-5).sum()))
            h['if_known']=soc(U(h.initial)-h.wh-h.extra_wh)
            h['without_extra']=soc(U(h.truth)+h.extra_wh)
            h['order_alarm']=h.order_soc<20;h['q90_alarm']=h.q90_soc<20;h['stress_alarm']=h.stress<20
            details.append(h)
    detail=save(pd.concat(details,ignore_index=True),'details')
    metrics=save(scores,'metrics')
    print(metrics[metrics.model.isin(['base','stress','fixed','known_events','weighted_order','weighted_q90','weighted_mean','prior_order','prior_q90','no_exit_order'])].round(3).to_string(index=False))
    print(save(coverage,'coverage').round(2).to_string(index=False))
    print(detail.query('route=="long" and mode=="weighted" and (truth<20 or order_alarm==True)')[['rid','n','base','truth','stress','mean_soc','q90_soc','order_soc','p_low','extra_wh','extra_s','if_known']].round(2).to_string(index=False))
    e=[]
    for day,g in read('targets').groupby('day'):
        for kind in ['exit','drop','pickup','mixed','extra']:
            wh=g[kind+'_wh'];dt=g[kind+'_s'];after=soc(U(g.s1)+wh)
            e.append(dict(day=day,kind=kind,n=len(g),affected=(wh>0).sum(),mean_s=dt.mean(),mean_wh=wh.mean(),share=wh.sum()/g.extra_wh.sum(),observed_low=(g.s1<20).sum(),crossing=((g.s1<20)&(after>=20)).sum(),max_wh=wh.max()))
    print(save(e,'impact').round(2).to_string(index=False))
if __name__=='__main__':main()

