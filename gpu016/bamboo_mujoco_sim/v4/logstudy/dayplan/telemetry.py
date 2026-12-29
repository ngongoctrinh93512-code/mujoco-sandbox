"""Independent integration targets from matched V2 logs. Evaluate first two 25m returns only."""
import math,json
from pathlib import Path
import numpy as np,pandas as pd
from dataset import source
from run_days import split,calibrate
from simulate import cost,trace

def predict(r,p):
    wh0=t0=0
    out=[]
    for i in range(2):
        s,wh=cost(r,70,p,p['overhead_s']/2 if i==0 else 0)
        lap=dict(first=i==0,last=False,seconds=s,wh=wh,model='T100S',seed=44+i,kg=70,soc_start=100,soc_end=100-wh/21.525)
        path=trace(lap,r)
        # Same definition as v43/repeat.py. No scaling to the observed flight clock.
        armed=False
        for pt in path:
            radius=math.hypot(pt['x_m'],pt['y_m'])
            if radius>=45: armed=True
            if armed and radius<=25: break
        if not armed or radius>25: raise ValueError('No matching simulated return')
        out.append((t0+pt['t_s'],wh0+pt['energy_wh']))
        t0=s-pt['t_s']
        wh0=wh-pt['energy_wh']
    return out

if __name__=='__main__':
    v=pd.read_csv('../v43/bamboo_detail.csv')
    valid=v[v.status.eq('paired')].copy()
    keys=set(valid.code)
    mapping={}
    for f in Path('/data/zh_dji_session41/pilot/details').glob('*.check'):
        c='N'+json.loads(f.read_text())['sha_playback'][:14]
        if c in keys: mapping[f.stem]=c
    x=source(False)
    z=x[x.record_id.isin(mapping)].copy()
    z['code']=z.record_id.map(mapping)
    assert set(z.code)==keys and z.code.is_unique and set(z.model)=={'T100S'}
    g=source()
    g=g[g.model.eq('T100S')]
    rows=[]
    for acct,test in z.groupby('account_fe',observed=True):
        p=calibrate(split(g,acct,test),'T100S')
        for a in test.itertuples():
            r=dict(x_m=float(a.range_m),y_m=0.,dz_m=float(a.dh_m),wind_ms=float(a.wind_ms))
            base=(74.6+2*a.range_m/11.98)*11/3.6
            pred=predict(r,p)
            rows.append(dict(code=a.code,student=base,first_est=pred[0][1],second_est=pred[1][1],first_time=pred[0][0],second_time=pred[1][0]))
    d=pd.DataFrame(rows).merge(valid,on='code',validate='one_to_one')
    d=d[['code','student','first_est','second_est','first_time','second_time','first_Wh','second_Wh','first_s','second_s','Ah_gap_pct','return_count','laps','load_side_proxy']]
    d.to_csv('wh_pairs.csv',index=False)
    print('matched',len(d),'accounts',z.account_fe.nunique(),'sites',z.site_id.nunique(),'count matched',sum(d.return_count==d.laps),'Ah gap',d.Ah_gap_pct.median())
    print(d.load_side_proxy.value_counts())
    for k in ['first','second']:
        for estimator in [k+'_est','student']+(['first_Wh'] if k=='second' else []):
            y=d[k+'_Wh']
            pred=d[estimator]
            print(k,estimator,'Wh MdAPE',round(100*(pred/y-1).abs().median(),2),'MAE',round((pred-y).abs().mean(),2),'bias',round(100*(pred.sum()/y.sum()-1),2))
        print(k,'time',round(100*(d[k+'_time']/d[k+'_s']-1).abs().median(),2))
