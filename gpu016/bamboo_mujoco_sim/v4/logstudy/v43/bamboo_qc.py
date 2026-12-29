"""Continually evaluate the tagged V2 sample without using subsequently observed time as input."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json,sys,hashlib,sqlite3,time,subprocess,os
import numpy as np,pandas as pd
from data import ROOT,V4,get,key
from model import estimate
from repeat import run,D
def one(item):
    f,meta,a,model,cfg=item
    nm='N'+json.load(open(f))['sha_playback'][:14]
    n=meta.get('delivery_work_lap') or 0
    r=dict(code=nm,model=model,laps=n,status='missing_input')
    if model!=meta.get('drone_type'):return dict(r,status='model_mismatch')
    if n<=0 or not all(np.isfinite(z) for z in a):return r
    dist,h,wind=a
    if dist<=0 or wind<0:return r
    pred_s,pred_pp=estimate(cfg,n,dist,h,70,wind)
    m=run((f,set([meta['serial_number']])))
    r.update(m)
    r.update(pred_s=pred_s[0],pred_pp=pred_pp[0],student_s=n*(74.6+2*dist/11.98))
    r['student_pp']=r['student_s']*11000/3600/21.32
    r['student_equiv_Wh']=r['student_pp']*21.32
    r['pred_equiv_Wh']=r['pred_pp']*21.525
    return r
def update(known,train,cfg):
    cache=Path('bamboo_cache');cache.mkdir(exist_ok=True)
    jobs=[]
    ranks=Counter()
    for f in D.glob('*.check'):
        if f.stem not in known:continue
        m=known[f.stem]
        if f.stem in train:raise ValueError('overlap with fit')
        d=json.load(open(f));ranks[m['model'],d['qc']]+=1
        out=cache/(d['sha_playback'][:14]+'.json')
        if d['qc']!='verified' or out.exists():continue
        if m['model'] not in cfg:continue
        meta=json.load(open(f.with_suffix('.json')))
        jobs.append((f,meta,(m['range_m'],m['dh_m'],m['wind_ms']),m['model'],cfg[m['model']]))
    if jobs:
        with ProcessPoolExecutor(max_workers=5) as pool:
            for r in pool.map(one,jobs):
                p=cache/(r['code'][1:]+'.json')
                p.with_suffix('.tmp').write_text(json.dumps(r,allow_nan=False));p.with_suffix('.tmp').replace(p)
    d=pd.DataFrame(json.load(open(f)) for f in cache.glob('*.json'))
    if d.empty:return
    assert d.code.is_unique
    rows=[]
    for m,u in d.groupby('model'):
        v=u.dropna(subset=['obs_Wh']) if 'obs_Wh' in u else u.iloc[:0]
        w=u[u.status=='paired']
        r=dict(model=m,checked=len(u),electrical=len(v),paired_loops=len(w),unavailable=len(u)-len(v))
        if len(v):
            r['ah_gap_median_pct']=v.Ah_gap_pct.median()
            for pre in ['student','pred']:
                r[pre+'_mae_pp']=(v[pre+'_pp']-v.obs_pp).abs().mean()
                r[pre+'_time_mdape']=(100*(v[pre+'_s']/v.duration-1).abs()).median()
                r[pre+'_wh_mdape']=(100*(v[pre+'_equiv_Wh']/v.obs_Wh-1).abs()).median()
        if len(w):
            r['count_agree']=int((w.return_count==w.laps).sum())
            r['first_mdape']=100*(w.first_Wh/w.second_Wh-1).abs().median()
            r['student_loop_mdape']=100*(w.student_Wh/w.second_Wh-1).abs().median()
        rows.append(r)
    for df,name in [(d,'bamboo_detail'),(pd.DataFrame(rows),'bamboo_summary')]:
        p=Path(name+'.tmp')
        df.to_csv(p,index=False,float_format='%.6f')
        p.replace(name+'.csv')
    print('checked',len(d),'new',len(jobs),'electrical',sum(r['electrical'] for r in rows),flush=True)
def main():
    os.umask(0o077)
    p=next((V4.parent/'inputs/zhushan_v2').glob('02*parquet'))
    d=pd.read_parquet(p,columns='record_id sample_bamboo_main model range_m dh_m wind_ms'.split())
    known=d[d.sample_bamboo_main.eq(1)].set_index('record_id').to_dict('index')
    train=set(get().record_id)
    cfg=json.load(open('fit.json'))
    while True:
        active=subprocess.run(['systemctl','is-active','--quiet','zh-lift-collect']).returncode==0
        update(known,train,cfg)
        if not active or '--once' in sys.argv:break
        time.sleep(120)
if __name__=='__main__':main()
