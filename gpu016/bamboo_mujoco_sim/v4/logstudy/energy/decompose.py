"""Diagnose frozen V4.2 error accounting. These hybrids are not refitted."""
import pandas as pd, numpy as np
x=pd.read_csv('energy/paired_soc.csv')
z=[]
for key,d in [('all',x),*x.groupby('model'),*x.groupby('group')]:
    rate=d.v42_pp/d.v42_s
    base=d.student_pp/d.student_s
    obs=d.obs_pp
    for name,t,r in [('student',d.student_s,base),('v42',d.v42_s,rate),('student_time_v42_rate',d.student_s,rate),('v42_time_student_rate',d.v42_s,base),('observed_time_student_rate',d.obs_s,base),('observed_time_v42_rate',d.obs_s,rate)]:
        err=t*r-obs
        c=(t-d.obs_s)*r
        p=d.obs_s*r-obs
        assert np.allclose(c+p,err)
        z.append(dict(subset=key,method=name,n=len(d),mae_pp=err.abs().mean(),bias_pp=err.mean(),time_bias_pp=c.mean(),rate_bias_pp=p.mean(),time_mae_s=(t-d.obs_s).abs().mean()))
m=pd.DataFrame(z);m.to_csv('energy/decomposition.csv',index=False,float_format='%.5f')
print(m.iloc[:6].round(2).to_string(index=False))
