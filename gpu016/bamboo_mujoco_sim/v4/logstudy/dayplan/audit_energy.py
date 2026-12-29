"""Diagnostic decomposition only. Observed clock is never supplied to plan()."""
import pandas as pd
from pathlib import Path

def audit(folder):
    d=pd.read_csv(folder/'wh_pairs.csv')
    out=[]
    for k in ['first','second']:
        y=d[k+'_Wh']
        t=d[k+'_s']
        p=d[k+'_est']
        s=d[k+'_time']
        rt=p/s
        clock=(s-t)*(rt+y/t)/2
        rate=(rt-y/t)*(s+t)/2
        assert (clock+rate-(p-y)).abs().max()<1e-6
        out.append(dict(leg=k,n=len(y),pred_mdape=100*(p/y-1).abs().median(),
                        diagnostic_true_time_mdape=100*(rt*t/y-1).abs().median(),
                        mean_error_wh=(p-y).mean(),clock_wh=clock.mean(),rate_wh=rate.mean()))
    pd.DataFrame(out).to_csv(folder/'energy_split.csv',index=False)
    a=pd.read_csv(folder/'daily.csv')
    b=pd.read_csv(folder/'frames.csv')
    assert set(a.code)==set(b.code) and b.code.is_unique and b.frames.min()>0
    print('Validated',len(a),'days',int(b.frames.sum()),'frames')
if __name__=='__main__':audit(Path('.'))
