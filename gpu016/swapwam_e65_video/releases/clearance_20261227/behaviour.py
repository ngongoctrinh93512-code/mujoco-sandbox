"""Matched forward-progress diagnostics. The previous leg comparator predicts sensor values only, never flies."""
from pathlib import Path
import pandas as pd,numpy as np
f=pd.read_csv('sorties.csv')
p=pd.read_csv('profile_pairs.csv')
k=['rid','lap','loc'];metrics=['v','h','y','vz']
idx=f[f.completed].groupby('arm').rid.agg(set)
frames=[];changes=[]
for group,records in [('matched',idx.strict&idx.guided),('guided_completed',idx.guided)]:
    prev=None
    for arm in (('guided','strict') if group=='matched' else ('guided',)):
        z=p[p.rid.isin(records)&p.arm.eq(arm)].sort_values(k)
        assert z.groupby(['rid','lap']).size().eq(18).all()
        if prev is not None:
            pd.testing.assert_frame_equal(prev,z[k+[m+'_real' for m in metrics]].reset_index(drop=True))
        prev=z[k+[m+'_real' for m in metrics]].reset_index(drop=True)
        for m in metrics:
            for bucket,x in [('1',z[z.lap==1]),('2',z[z.lap==2]),('3+',z[z.lap>=3])]:
                frames.append(dict(group=group,arm=arm,field=m,lap=bucket,n=len(x)//18,flights=x.rid.nunique(),sim=x[m].mean(),real=x[m+'_real'].mean(),mae=(x[m]-x[m+'_real']).abs().mean()))
            xy=z[k+[m,m+'_real']].copy();xy['lap']+=1
            paired=z.merge(xy,on=k,suffixes=('','_prior'),validate='1:1')
            assert len(paired)==len(z)-18*len(records)
            key=dict(group=group,arm=arm,field=m)
            for bucket,w in [('1to2',paired[paired.lap==2]),('later',paired[paired.lap>2]),('all',paired)]:
                truth=w[m+'_real'];pred=w[m];naive=w[m+'_real_prior'];delta_real=truth-naive;delta_sim=pred-w[m+'_prior']
                # Compare both errors on the same set of positions. Do not treat 18 points per lap as independent.
                g=pd.DataFrame(dict(rid=w.rid,err=abs(pred-truth),carry=abs(delta_real),var=abs(delta_sim),change_error=abs(delta_real-delta_sim))).groupby('rid').mean()
                gap=(g.err-g.carry).values
                boot=np.random.default_rng(42).choice(gap,(5000,len(gap)),replace=True).mean(axis=1)
                lo,hi=np.quantile(boot,[.025,.975])
                changes.append(dict(**key,transition=bucket,pairs=len(w)//18,n=len(g),sim_mae=g.err.mean(),prior_mae=g.carry.mean(),change_sim=g['var'].mean(),delta_error=g.change_error.mean(),beat_prior=(gap<0).sum(),diff=gap.mean(),lo=lo,hi=hi))
d=pd.DataFrame(changes)
d.to_csv('behaviour.csv',index=False)
pd.DataFrame(frames).to_csv('by_lap.csv',index=False)
print(d.query("group=='guided_completed' and transition=='all'").round(3).to_string(index=False))
print(pd.DataFrame(frames).query("group=='guided_completed' and field=='v'").round(2).to_string(index=False))

