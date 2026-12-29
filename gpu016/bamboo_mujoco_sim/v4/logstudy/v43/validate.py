from data import get,ROOT,key
from model import design,estimate,TIME,RATE
import numpy as np,pandas as pd,json,hashlib
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree
def robust(X,y,prior,lo,hi):
    # Huber IRLS. Ridge toward a mild distance and count response in smaller groups.
    b=np.array(prior); eye=np.eye(len(b))*np.sqrt(12);eye[0,0]=.001
    for _ in range(12):
        e=np.abs(y-X@b)
        w=np.sqrt(np.minimum(1.,max(.05,1.5*np.median(e))/np.maximum(e,1e-9)))
        b=lsq_linear(np.vstack([X*w[:,None],eye]),np.r_[y*w,eye@prior],bounds=(lo,hi),method='bvls').x
    return b.tolist()
def inputs(d,neutral=False):
    return [d.laps,d.range_m,d.dh_m,70. if neutral else d.payload_per_lap_kg.fillna(70).clip(20,120),d.wind_ms]
def fit(d):
    t,r=design(*inputs(d))
    time=robust(t,np.log(d.obs_s.to_numpy()/500),[0,.55,.2,.65,.05,.05,0,0],[-2,.1,0,.05,0,0,-.3,-.2],[2,1,.9,2,.6,.6,.3,.4])
    rate=robust(r,np.log(d.obs_pp.to_numpy()/d.obs_s.to_numpy()/.14),[0,0,0,0,.2,0],[-1,-.35,-.3,-.3,0,-.2],[1,.35,.3,.3,.6,.3])
    domain={n:np.quantile(x,[.01,.99]).tolist() for n,x in zip(['laps','distance_m','rise_m','payload_kg','wind_ms'],inputs(d))}
    return dict(time=time,rate=rate,time_keys=TIME,rate_keys=RATE,domain=domain)
def folds(d):
    for a,u in d.groupby('account'):
        tr=d[(d.account!=a)&~d.pilot.isin(u.pilot)&~d.machine.isin(u.machine)&~d.site.isin(u.site)]
        yield 'account',int(a),tr,u
    # Group by site and purge nearby bases even under different site numbers.
    sf=d.site.map(lambda a:int(key(a)[:8],16)%5)
    for k in range(5):
        u=d[sf==k];tr=d[sf!=k]
        def xy(t):return np.c_[t.base_lon*95000,t.base_lat*110900]
        tr=tr[cKDTree(xy(u)).query(xy(tr))[0]>=150]
        yield 'site',k,tr,u
    dates=sorted(d.date.unique())
    cut=dates[int(.8*len(dates))]
    yield 'forward',0,d[d.date<cut],d[d.date>=cut]
def run():
    x=get()
    rows=[];logs=[];config={};coefs=[]
    for m,d in x.groupby('model'):
        for split,k,tr,u in folds(d):
            assert len(tr)>100 and len(u)>0 and set(tr.code).isdisjoint(u.code)
            overlaps={c:len(set(u[c])&set(tr[c])) for c in ['account','pilot','machine','site']}
            if split=='account': assert not any(overlaps.values())
            if split=='site':assert overlaps['site']==0
            if split=='forward':assert tr.date.max()<u.date.min()
            c=fit(tr)
            logs.append(dict(model=m,split=split,fold=k,train=len(tr),test=len(u),shared_accounts=overlaps['account'],shared_pilots=overlaps['pilot'],shared_machines=overlaps['machine'],shared_sites=overlaps['site'],last_train=str(tr.date.max())[:10],first_test=str(u.date.min())[:10]))
            coefs.append(dict(model=m,split=split,fold=k,**c))
            out=u[['code','model','account','site','laps','obs_s','obs_pp','student_s','student_pp']].copy()
            out['split']=split;out['fold']=k
            out['pred_s'],out['pred_pp']=estimate(c,*inputs(u))
            out['fixed_s'],out['fixed_pp']=estimate(c,*inputs(u,True))
            out['clock_only_pp']=out.pred_s*(11000/3600/21.32)
            out['student_strata_s']=(59.3+2*u.range_m/10.42 if m=='T100' else 76.2+2*u.range_m/12)*u.laps
            out['student_strata_pp']=out.student_strata_s*(12490 if m=='T100' else 11010)/3600/21.32
            # Sanity check against the strong stopping-pattern baseline. No target from test.
            out['count_only_pp']=u.laps.map(tr.groupby('laps').obs_pp.median()).fillna(tr.obs_pp.median())
            out['count_only_s']=u.laps.map(tr.groupby('laps').obs_s.median()).fillna(tr.obs_s.median())
            out['reference_mass_flag']=u.payload_per_lap_kg.isna()|(u.payload_per_lap_kg>(83.4 if m=='T100' else 93.4))
            out['reserve_pp']=u.battery_start_pct-10
            rows.append(out)
        config[m]=fit(d)
    result=pd.concat(rows,ignore_index=True)
    assert not result.duplicated(['split','code']).any()
    for s in ['site','account']:assert set(result[result.split==s].code)==set(x.code)
    assert np.isfinite(result.select_dtypes('number').values).all()
    result.to_csv('predictions.csv',index=False,float_format='%.8f')
    pd.DataFrame(logs).to_csv('folds.csv',index=False)
    for name,obj in [('fit',config),('fold_params',coefs)]:
        open(name+'.json','w').write(json.dumps(obj,indent=2,allow_nan=False))
    print('OOF',result.groupby(['model','split']).size().to_dict(),flush=True)
if __name__=='__main__':run()
