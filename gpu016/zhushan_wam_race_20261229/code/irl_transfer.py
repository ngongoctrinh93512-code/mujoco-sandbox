"""Fit motion contrasts and deploy within support. Requires work_irl, work_yu only on server."""
from irl_match import *
import warnings
warnings.filterwarnings('ignore',category=RuntimeWarning)
def restricted(df,pairs):
    # Reduce six-dimensional specification to three reproducible differences.
    sub=[0,4,5]
    masked=[q*np.isin(np.arange(6),sub) for q in pairs]
    result=fit(df,masked,0)
    stats=[]
    for day in sorted(df.loc[df.di==0,'day'].unique()):
        z=df.copy();z['test']=z.day==day
        f=fit(z,masked,0)
        stats.append([f['test']['n'],f['test']['log_gain'],f['test']['win'],f['test']['chance']])
    result['day_cv']=dict(zip(['n_mean','log_gain','win','chance'],np.mean(stats,axis=0)))
    result['day_cv']['positive_days']=int((np.array(stats)[:,1]>0).sum())
    result['day_cv']['total_days']=len(stats)
    return result
def main():
    y,n=source();d,p,_=matched(y,n)
    fit0=restricted(d,p)
    print(fit0,flush=True)
    (out/'robust.json').write_text(json.dumps(fit0,indent=2,allow_nan=False))
    # Control distributions at a constant reference bundle, so the fit cannot create
    # phantom preferences for cargo mass or confuse it with a tension measurement.
    ref=n[n.outbound.eq(0)&n.netload.between(56,100)]
    demo=d[d.di.eq(0)&~d.test&d.y_netload.between(56,100)]
    rows=[]
    for s in pd.read_csv(out/'sites.csv').itertuples():
        # Environment dz is B minus A; loaded flight goes from B to A.
        peer=ref[(np.abs(np.log(ref.dist/s.dist))<=.22314)&((ref.dz+s.dz).abs()<=min(35.,15+.03*s.dist))]
        adequate=(len(peer)>=20 and peer.pilot_fe.nunique()>=3)
        sub=demo[(np.abs(np.log(demo.y_dist/s.dist))<=.35)&((demo.y_dz+s.dz).abs()<=40)]
        # Support shrunk by number of available days; no expert transfer out of domain.
        support=(len(sub)/(len(sub)+5))*(sub.day.nunique()/(1+sub.day.nunique())) if adequate else 0.
        row=dict(site=s.site,ref_n=len(peer),ref_pilots=peer.pilot_fe.nunique(),ref_ok=int(adequate),
                 yu_n=len(sub),yu_days=sub.day.nunique(),weight=support)
        for field in fields:
            for a,label in zip([.1,.5,.9],['lo','center','hi']):
                row[field+'_'+label]=peer[field].quantile(a)
        rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv(out/'context.csv',index=False)
    print(df.iloc[:,:7].to_string(index=False),flush=True)
    # Intersection with the frozen release and strict bamboo proxy. Neither
    # overlapping crops nor pilot IDs within one operation prove who flew.
    keys=pd.read_parquet(u/'release_keys.parquet')
    y=y.merge(keys,on='rid',how='left',validate='1:1')
    for tag,criterion in [('release',-1),('bamboo',.5)]:
        a=y[y.bamboo_far_share>criterion];b=n[n.bamboo_far_share>criterion]
        print(tag,len(a),len(b))
        if len(a)>0:
            dd,_,metrics=matched(a,b)
            (out/(tag+'_support.json')).write_text(json.dumps(dict(expert=len(a),reference=len(b),**metrics),indent=2))
            if len(dd):report(dd,tag).to_csv(out/(tag+'.csv'),index=False)
if __name__=='__main__':main()

