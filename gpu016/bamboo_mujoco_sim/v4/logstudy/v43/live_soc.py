"""Prospective collection checks on new V2 joins. Do not use start/end readings, signals or recorded mass in the predictor."""
from data import V4,get,ROOT,key
from model import estimate
import pandas as pd,numpy as np, json,time,os,sys,subprocess
from pathlib import Path
D=Path('/data/zh_dji_session41/pilot/details')
def one(f,meta,check,src,cfg):
    n=meta.get('delivery_work_lap') or 0
    code='N'+check['sha_playback'][:14]
    r=dict(code=code,model=src['model'],site='s'+key(src['site_id'])[:9],laps=n,quality='invalid_mission')
    if n<1 or src['model']!=meta['drone_type'] or src['model'] not in cfg:return r
    dist=src['range_m'];h=src['dh_m'];w=src['wind_ms']
    if not (np.isfinite([dist,h,w]).all() and dist>0 and w>=0):return r
    t,p=estimate(cfg[src['model']],n,dist,h,70.,w)
    base=(74.6+2*dist/11.98)*n
    z=pd.read_csv(f.parent/(check['sha_playback']+'.csv.gz'),usecols=['t_s','soc_raw'])
    seconds=float(z.t_s.iat[-1]-z.t_s.iat[0])
    if seconds<=0:return r
    s=z.soc_raw.astype(float)
    r.update(obs_s=seconds,pred_s=t[0],pred_pp=p[0],student_s=base,student_pp=base*11000/3600/21.32)
    if not s.between(1,100).all() or not s.iat[0]>s.iat[-1]:return dict(r,quality='missing_or_invalid_soc')
    recovery=float((s-s.cummin()).max())
    r.update(obs_pp=s.iat[0]-s.iat[-1],max_recovery=recovery,quality='strict' if recovery==0 else 'recovery_le1' if recovery<=1 else 'review')
    return r
def update(known,seen,cfg):
    cache=Path('soc_cache');cache.mkdir(exist_ok=True)
    for f in D.glob('*.check'):
        if f.stem not in known:continue
        a=json.load(open(f))
        if a.get('qc')!='verified':continue
        p=cache/(a['sha_playback'][:14]+'.json')
        if p.exists():continue
        assert f.stem not in seen
        r=one(f,json.load(open(f.with_suffix('.json'))),a,known[f.stem],cfg)
        p.with_suffix('.tmp').write_text(json.dumps(r,allow_nan=False));p.with_suffix('.tmp').replace(p)
    x=pd.DataFrame(json.load(open(f)) for f in cache.glob('*.json'))
    assert x.code.is_unique
    rows=[]
    for m,g in x.groupby('model'):
        for name,d in [('time_only',g[g.obs_s.notna()]),('strict',g[g.quality=='strict']),('mild_recovery_included',g[g.quality.isin(['strict','recovery_le1'])])]:
            r=dict(model=m,group=name,n=len(d),sites=d.site.nunique(),checked=len(g),strict_soc=int((g.quality=='strict').sum()))
            if len(d):
                for pre in ['student','pred']:
                    r[pre+'_mdape_time']=100*(d[pre+'_s']/d.obs_s-1).abs().median()
                    if name=='time_only':continue
                    diff=d[pre+'_pp']-d.obs_pp
                    r[pre+'_mae_pp']=diff.abs().mean()
                    r[pre+'_mdape_soc']=100*(diff.abs()/d.obs_pp).median()
                    r[pre+'_bias_pct']=100*diff.sum()/d.obs_pp.sum()
            rows.append(r)
    for df,nm in [(x,'live_cases'),(pd.DataFrame(rows),'live_summary')]:
        p=Path(nm+'.tmp');df.to_csv(p,index=False,float_format='%.5f');p.replace(nm+'.csv')
    print('v2',len(x),'quality',x.groupby(['model','quality']).size().to_dict(),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    d=pd.read_parquet(next((V4.parent/'inputs/zhushan_v2').glob('02*parquet')),columns='record_id model site_id range_m dh_m wind_ms sample_bamboo_main'.split())
    known=d[d.sample_bamboo_main.eq(1)].set_index('record_id').to_dict('index')
    fit=set(get().record_id); cfg=json.load(open('fit.json'))
    while True:
        active=subprocess.run(['systemctl','is-active','--quiet','zh-lift-collect']).returncode==0
        update(known,fit,cfg)
        if not active or '--once' in sys.argv:break
        time.sleep(120)
