"""Frame and job matched comparisons with a prespecified all-new stratum. Failed cases stay in failure denominators."""
from pathlib import Path
import os,sys
import pandas as pd,numpy as np
os.chdir(Path(__file__).resolve().parent)
rng=np.random.default_rng(7122026)
assert __debug__
def pair(v,k='rid'):
    p=v.groupby(k,sort=True).mean(numeric_only=True)
    baseline=p['a'].values;candidate=p['b'].values
    d=candidate-baseline
    m=rng.choice(d,(5000,len(d)),replace=True).mean(1)
    return dict(n=len(d),intervals=len(v),old=baseline.mean(),new=candidate.mean(),delta=d.mean(),lo=np.quantile(m,.025),hi=np.quantile(m,.975),better=int((d< -1e-6).sum()),worse=int((d>1e-6).sum()))
def table(full=False):
    f=pd.read_csv('flights.csv');p=pd.read_csv('phases.csv');df=pd.read_csv('pairs.csv')
    if full:assert len(f)==106 and len(df)==53
    a71=pd.read_csv('../E71/flights.csv');p71=pd.read_csv('../E71/phases.csv')
    a71=pd.concat([a71[a71.arm!='crest'],pd.read_csv('../E72/flights.csv').query("arm=='crest'")])
    p71=pd.concat([p71[p71.arm!='crest'],pd.read_csv('../E72/phases.csv').query("arm=='crest'")])
    out=[];c=[]
    for tag,src,tot in [('rate','crest',53),('rate','guided',53),('rate','gentle',53)]:
        cand=f[f.arm==tag];old=a71[(a71.arm==src)&a71.rid.isin(cand.rid)]
        g=old.merge(cand,on=['rid','orders','real_end','real_seconds'],suffixes=('_a','_b'),validate='1:1')
        assert len(g)==len(cand) and (len(g)==tot or not full)
        targets=df[df.test==tag].set_index('rid')
        assert set(targets.index)==set(g.rid)
        w=p71[p71.arm==src].merge(p[p.arm==tag],on=['rid','stage','lap'],suffixes=('_a','_b'),validate='1:1')
        assert np.allclose(w.real_pp_a,w.real_pp_b) and np.allclose(w.real_t_a,w.real_t_b)
        for part,q in [('all',g),('pilot',g[g.prior_b]),('outside',g[~g.prior_b])]:
            if len(q)==0:continue
            # "outside" means not part of the candidate's pilot, not a blind split.
            keys=dict(test=tag,base=src,part=part)
            r=q[q.completed_a&q.completed_b]
            assert (r.kg_a-r.kg_b).abs().max()<1e-5
            if len(r):
                c.append(dict(**keys,n=len(q),paired=len(r),orders=r.orders.sum(),kg=r.kg_a.sum(),old=q.completed_a.sum(),new=q.completed_b.sum(),
                  recovered=(q.completed_b&~q.completed_a).sum(),lost=(q.completed_a&~q.completed_b).sum(),
                  old_signed=q.delivered_a.sum(),new_signed=q.delivered_b.sum(),low=(r.real_end<20).sum(),
                  old_missed=((r.real_end<20)&~r.sim_low_a).sum(),new_missed=((r.real_end<20)&~r.sim_low_b).sum(),
                  old_wh=r.wh_a.sum(),new_wh=r.wh_b.sum(),delta_wh_pct=100*(r.wh_b.sum()/r.wh_a.sum()-1.),
                  old_sec=r.seconds_a.sum(),new_sec=r.seconds_b.sum(),delta_sec_pct=100*(r.seconds_b.sum()/r.seconds_a.sum()-1.)))
            for j in ['end_error','dt','seconds','wh']:
                v=r[['rid',j+'_a',j+'_b']].copy()
                v.columns=['rid','a','b'];v[['a','b']]=v[['a','b']].abs()
                if len(v):out.append(dict(**keys,stage='common',metric=j,**pair(v)))
            for stage,z in w[w.rid.isin(q.rid)].groupby('stage'):
                for j in ['dp','dt']:
                    v=z[['rid',j+'_a',j+'_b']].copy()
                    v.columns=['rid','a','b'];v[['a','b']]=v[['a','b']].abs()
                    out.append(dict(**keys,stage=stage,metric=j,**pair(v)))
    paired=pd.DataFrame(c);acc=pd.DataFrame(out)
    print(paired.query("part=='all'")[['test','base','n','paired','recovered','lost','old_signed','new_signed','orders','delta_wh_pct','delta_sec_pct']].round(3).to_string(index=False))
    print(acc.query("stage=='common' and metric=='end_error' and part=='all'").round(3).to_string(index=False))
    if full:
        paired.to_csv('working_sets.csv',index=False);acc.to_csv('paired_errors.csv',index=False)
if __name__=='__main__':table('--final' in sys.argv)

