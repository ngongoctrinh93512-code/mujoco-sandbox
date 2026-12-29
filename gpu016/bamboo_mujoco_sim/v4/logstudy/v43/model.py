"""Conditional duration and average SOC drain. No flight identifiers or outcomes enter predict()."""
import numpy as np
import json,math
from pathlib import Path
MODEL_IDS=('T100','T100S')
TIME=['intercept','log_laps','log_laps_to_3','distance','up','down','mass','wind']
RATE=['intercept','distance','up','down','mass','wind']
def design(n,d,h,m,w):
    n,d,h,m,w=np.broadcast_arrays(*[np.atleast_1d(np.asarray(z,float)) for z in (n,d,h,m,w)])
    if not all(np.isfinite(z).all() for z in (n,d,h,m,w)) or (n<1).any() or (n%1!=0).any() or (d<=0).any() or (m<=0).any() or (w<0).any():
        raise ValueError('invalid or missing mission input')
    common=[np.log1p(d/300)-np.log(2),np.maximum(h,0)/150,np.maximum(-h,0)/150,(m-70)/30,w/2]
    return np.column_stack([np.ones_like(n),np.log(n/4),np.minimum(np.log(n/3),0),*common]),np.column_stack([np.ones_like(n),*common])
def estimate(coef,n,d,h,m,w):
    t,r=design(n,d,h,m,w)
    sec=500*np.exp(t@coef['time'])
    pps=.14*np.exp(r@coef['rate'])
    return sec,sec*pps
def one(aircraft,laps,distance_m,rise_m,payload_kg=70.,wind_ms=1.,start_pct=100.,reserve_pct=10.,path=None):
    if aircraft not in MODEL_IDS:raise ValueError('T100 or T100S required')
    if not 0<=reserve_pct<start_pct<=100:raise ValueError('invalid SOC')
    cfg=json.loads(Path(path or Path(__file__).with_name('fit.json')).read_text())[aircraft]
    t,q=estimate(cfg,laps,distance_m,rise_m,payload_kg,wind_ms)
    warning=[]
    for name,v in zip(['laps','distance_m','rise_m','payload_kg','wind_ms'],[laps,distance_m,rise_m,payload_kg,wind_ms]):
        lo,hi=cfg['domain'][name]
        if not lo<=v<=hi:warning.append('outside training P01-P99: '+name)
    if payload_kg>({'T100':83.4,'T100S':93.4}[aircraft]):warning.append('above configured reference gross mass including 1.6 kg rig proxy')
    return dict(model=aircraft,requested_laps=laps,seconds=float(t[0]),drain_pp=float(q[0]),nominal_equivalent_Wh=float(q[0]*21.525),
                predicted_remaining_unclipped=float(start_pct-q[0]),margin_above_reserve_pp=float(start_pct-reserve_pct-q[0]),
                warnings=warning,scope='Conditional on trip count. Not a maximum range or safety decision.')
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser()
    for k in ['aircraft','laps','distance_m','rise_m','payload_kg','wind_ms']:
        a.add_argument(k,type=str if k=='aircraft' else int if k=='laps' else float)
    a.add_argument('--start_pct',type=float,default=100)
    a.add_argument('--reserve_pct',type=float,default=10)
    print(json.dumps(one(**vars(a.parse_args())),indent=2))
