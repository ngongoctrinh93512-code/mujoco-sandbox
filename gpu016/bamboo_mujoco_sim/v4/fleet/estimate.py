"""Aggregate field estimator, independent of MuJoCo. Grouped cross-validation on gpu016."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from contracts.airframes import MODELS
from continuous.battery import audit

OUT=Path('fleet')
COLS='record_id model model_confidence sample_bamboo_main aircraft_fe site_id county_fe range_m dh_m wind_ms platform_laps payload_per_lap_kg flight_s'.split()
def load():
    x=pd.read_parquet('../inputs/zhushan_v2/02_竹山架次.parquet',columns=COLS)
    x=x[x.sample_bamboo_main & x.model.isin(MODELS)].set_index('record_id',verify_integrity=True)
    x=x.join(audit(x.index))
    x['cap']=x.model.map({k:v.takeoff_kg-v.empty_kg for k,v in MODELS.items()})
    x['valid']=(x.platform_laps>0)&(x.payload_per_lap_kg>0)&(x.payload_per_lap_kg<=x.cap+1e-6)&(x.range_m>0)&(x.flight_s>0)&x[['wind_ms','dh_m','aircraft_fe','site_id','county_fe']].notna().all(axis=1)
    return x

def design(x,kg=None):
    """Return a single round trip, plus one shared takeoff/landing term."""
    kg=x.payload_per_lap_kg if kg is None else np.full(len(x),kg)
    return np.column_stack([np.ones(len(x)),np.ones(len(x)),x.range_m/100,
                   x.dh_m.clip(lower=0)/100,(-x.dh_m).clip(lower=0)/100,kg/70,x.wind_ms])

def fit(x,target,aggregate=False):
    A=design(x)
    A[:,1:]*=x.platform_laps.to_numpy()[:,None]
    y=x[target].to_numpy()
    if not aggregate:
        # Estimate average resource per repetition. Fixed overhead folded into each trip.
        # Do not extrapolate an intercept from endogenously stopped missions.
        A[:,0]=0
        A=A/x.platform_laps.to_numpy()[:,None]
        y=y/x.platform_laps.to_numpy()
    # Robust nonnegative regression.
    w=np.ones(len(x))
    for _ in range(10):
        b=nnls(A*w[:,None],y*w)[0]
        e=A@b-y
        w=np.sqrt(np.minimum(1.,max(1e-6,1.345*np.median(abs(e))/.6745)/np.maximum(1e-6,abs(e))))
    return b

def predict(b,x,kg=None):
    single=design(x,kg)[:,1:]@b[1:]
    return b[0],single

def summarize(s,pred='pred_pp'):
    d=s[pred]-s.obs_pp
    return dict(n=len(s),counties=int(s.county_fe.nunique()),sites=int(s.site_id.nunique()),machines=int(s.aircraft_fe.nunique()),
                mae=abs(d).mean(),med=abs(d).median(),bias=d.mean(),p90=abs(d).quantile(.9),
                mdape=(100*abs(d)/s.obs_pp).median(),within10=(abs(d)<=10).mean())
def main():
    raw=load()
    a=raw[raw.valid].copy()
    for m,s in raw.groupby('model'):
        print(m,'all / valid battery / positive laps / eligible / eligible battery',len(s),s.obs_pp.count(),(s.platform_laps>0).sum(),s.valid.sum(),s.loc[s.valid,'obs_pp'].count())
        print(s[s.obs_pp.notna()&s.platform_laps.isin([4,5])].groupby('platform_laps').agg({'obs_pp':'size','battery_start_pct':'median','battery_end_pct':'median','range_m':'median'}))
    all_fit={}; logs=[];predictions=[]
    for m,rows in a.groupby('model'):
        all_fit[m]={}
        for target in ['obs_pp','flight_s']:
            tested=rows.dropna(subset=[target])
            all_fit[m][target]=fit(tested,target).tolist()
            for county,test in tested.groupby('county_fe'):
                tr=a[(a.county_fe!=county)&~a.aircraft_fe.isin(test.aircraft_fe)&~a.site_id.isin(test.site_id)].dropna(subset=[target])
                train=tr[tr.model==m]
                assert len(train)>20 and not set(train.site_id)&set(test.site_id) and not set(train.aircraft_fe)&set(test.aircraft_fe)
                b=fit(train,target)
                p=fit(tr,target)
                intercept=fit(train,target,True)
                logs.append(dict(model=m,county=county,target=target,n_train=len(train),n_test=len(test),**dict(zip('once repeat distance uphill downhill load wind'.split(),b))))
                out=test.copy()
                # Fixed load predictions are independent of recorded payload and trip count.
                fixed,unit=predict(b,test,70)
                out['fixed70_once']=fixed
                out['fixed70_per']=unit
                once,per=predict(b,test)
                out['once']=once;out['per']=per
                for prefix,coef in [('pred',b),('pooled',p),('free_intercept',intercept)]:
                    h,u=predict(coef,test)
                    out[prefix+'_pp']=h+u*test.platform_laps
                out['fixed70_pp']=fixed+unit*test.platform_laps
                out['target']=target
                predictions.append(out)
    (OUT/'coefficients.json').write_text(json.dumps(all_fit,indent=2))
    pd.DataFrame(logs).to_csv(OUT/'folds.csv',index=False)
    table=pd.concat(predictions)
    scores=[]
    for (m,t),s in table.groupby(['model','target']):
        if t=='flight_s':
            s=s.copy();s['obs_pp']=s.flight_s
        for label,sub in [('all',s),('4',s[s.platform_laps==4]),('5',s[s.platform_laps==5]),('high_conf',s[s.model_confidence>=.99])]:
            for col in ['pred_pp','fixed70_pp','pooled_pp','free_intercept_pp']:
                scores.append(dict(model=m,target=t,group=label,method=col,**summarize(sub,col)))
    df=pd.DataFrame(scores)
    df.to_csv(OUT/'scores.csv',index=False)
    print(df.query('method=="pred_pp" or group=="all"').round(3).to_string(index=False))
    q=table[table.target=='obs_pp'].copy()
    for reserve in [0,10,15,20]:
        q['budget_laps_'+str(reserve)]=np.maximum(0,np.floor((q.battery_start_pct-reserve-q.fixed70_once)/q.fixed70_per))
    q['estimated_end']=q.battery_start_pct-q.pred_pp
    q['est4_70']=q.fixed70_once+q.fixed70_per*4
    q['est5_70']=q.fixed70_once+q.fixed70_per*5
    q.to_csv(OUT/'oof.csv',float_format='%.7g')
    print(q.loc['R4210033698'].to_string())
    print('all coefficients',all_fit)
    print('budget sensitivity, conditional on observed end >= reserve')
    for r in [0,10,15,20]:
        z=q[q.platform_laps.isin([4,5])&(q.battery_end_pct>=r)]
        print(r,z.assign(covered=z['budget_laps_'+str(r)]>=z.platform_laps).groupby(['model','platform_laps']).covered.agg(['size','mean']))
if __name__=='__main__':main()
