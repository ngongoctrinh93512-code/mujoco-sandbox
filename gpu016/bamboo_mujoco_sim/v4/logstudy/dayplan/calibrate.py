import numpy as np, pandas as pd, json
from scipy.optimize import lsq_linear
from dataset import source
from weights import fit_weights,CAP_G

def fit(a,b,prior,lower,upper,delta):
    beta=np.array(prior,dtype=float)
    for i in range(7):
        w=np.sqrt(np.minimum(1,delta/np.maximum(1e-6,np.abs(b-a@beta))))
        beta=lsq_linear(np.vstack([a*w[:,None],np.eye(6)*4]),np.r_[b*w,np.array(prior)*4],bounds=(lower,upper)).x
    return beta

def calibrate(x,m):
    n=x.platform_laps.to_numpy(float)
    W=fit_weights(x[['model','day','net_payload_kg','platform_laps']].rename(columns={'net_payload_kg':'kg','platform_laps':'laps'}).to_dict('records'),m)
    d,z,w,kg,s,pp=[x[k].to_numpy(float) for k in ['range_m','dh_m','wind_ms','net_payload_per_lap_kg','flight_s','battery_used_pct']]
    a=np.stack([np.ones(len(n)),d/300,z.clip(0)/100,(-z).clip(0)/100,w/2,(kg-70)/30],axis=1)
    valid=kg<=CAP_G[m]/1000
    ok=valid & x.soc.to_numpy(bool)
    if ok.sum()<20: raise ValueError('Insufficient SOC coverage')
    h=15.
    clock=fit(a[valid],((s-h)/n)[valid],[65,50,5,5,1,1],[25,30,0,0,0,0],[150,150,75,75,30,20],18)
    kw=fit(a[ok],(pp*21.525*3.6/s)[ok],[11,0,0,.3,0,1],[6,-1,-1,0,0,0],[18,1,1,3,1,4],1.)
    tab=pd.DataFrame(dict(day=x.day.values,s=s,base=(a@clock)*n,net=s-h,energy=pp*21.525,proxy=(a@kw)*s/3.6))
    t=tab[valid].groupby('day').sum()
    k=tab[ok].groupby('day').sum()
    rate=(k.energy/k.proxy).clip(.7,1.4)
    dur=(t.net/t.base).clip(.55,1.8)
    # Retain joint variation when observed. For missing SOC days, sample training-day rate factors.
    rate=rate.reindex(dur.index).fillna(pd.Series(np.random.default_rng(44).choice(rate,len(dur)),index=dur.index))
    return dict(weights=W,clock=clock.tolist(),kw=kw.tolist(),overhead_s=h,residuals=np.round(np.stack([dur,rate],axis=1),6).tolist(),energy_records=int(ok.sum()))

if __name__=='__main__':
    x=source()
    p={m:calibrate(g,m) for m,g in x.groupby('model',observed=True)}
    for m,v in p.items(): print(m,v['clock'],v['kw'],v['energy_records'])
    open('params.json','w').write(json.dumps(p))
