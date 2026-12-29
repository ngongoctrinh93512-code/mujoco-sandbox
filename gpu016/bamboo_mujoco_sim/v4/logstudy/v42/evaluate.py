"""Paired site-held-out comparison on native and common flight clocks."""
from pathlib import Path
from hashlib import sha256
import json,sys,time
import pandas as pd,numpy as np
from .calibrate import ROOT,OLD
from ..align.score import score

FIELDS=['height_m','speed_ms','vz_ms']
def row_score(q):
    code=q.code
    x=dict(code=code,model=q.model,group=q.group,fold=q.fold,status=q.status)
    prior=OLD/'runs'/code
    current=ROOT/'runs'/code
    base=json.loads((prior/'engine.json').read_text())
    obs=ROOT.parent/'observed'/(code+'.csv')
    last=pd.to_numeric(pd.read_csv(obs,usecols=['t_s']).t_s).dropna().iloc[-1]
    x.update(laps=base['requested_laps'],observed_s=last,old_s=base['cycle_time_s'],
             old_budget=base['battery_status'],start_imputed=base['start_imputed'])
    if not (current/'engine.json').exists():
        x['reason']='missing_engine'
        return x
    candidate=json.loads((current/'engine.json').read_text())
    for name,value in base['sim_config'].items():
        if name not in ('cruise_clearance_m','hook_dwell_s','release_dwell_s'):
            assert candidate['sim_config'][name]==value
    assert candidate['requested_laps']==base['requested_laps']
    x.update(reason=candidate.get('dynamics_failure') or '',new_budget=candidate['battery_status'],
              released=len(candidate['deliveries']),mass_flag=candidate['airframe']['over_reference_mass'])
    if not candidate['dynamics_complete']:
        return x
    frames=[]
    for key,path in [('old',prior),('new',current)]:
        report,d=score(obs, takeoff=0.,landing=float(last),sim=path/'telemetry.npz',engine=path/'engine.json',model=q.model)
        s=report['simulation']
        if key=='new':
            folder=ROOT/'evaluated'/code
            folder.mkdir(parents=True,exist_ok=True)
            d.to_csv(folder/'matched.csv',index=False,float_format='%.6f')
            (folder/'summary.json').write_text(json.dumps(report,allow_nan=False,indent=2))
        frames.append(d)
        x.update(observed_pp=report['measured_used_pp'],samples=len(d))
        x[key+'_s']=s['duration_s']
        x[key+'_err_s']=s['duration_error_s']
        x[key+'_abs_pct']=100*abs(s['duration_error_s'])/last
        x[key+'_overlap']=int(d.in_sim_window.sum())
        x[key+'_pp']=s['used_pp']
        x[key+'_err_pp']=s['soc_error_pp']
        for field in FIELDS:
            x[key+'_'+field+'_mae']=float(d[field+'_error'].abs().mean())
        with np.load(path/'telemetry.npz',allow_pickle=False) as z:
            x[key+'_peak_dsm']=float(z['agl'].max())
            x[key+'_loaded_swing']=float(abs(z['swing_deg'][z['loaded']]).max()) if z['loaded'].any() else None
    old,new=frames
    assert old.t_s.equals(new.t_s) and set(old.height_ref)=={'takeoff'}
    for field in FIELDS:
        a,b=old[field+'_error'],new[field+'_error']
        both=a.notna()&b.notna()
        x['common_'+field+'_n']=int(both.sum())
        x['old_common_'+field+'_mae']=float(a[both].abs().mean())
        x['new_common_'+field+'_mae']=float(b[both].abs().mean())
    return x

def aggregate(d):
    r=d[d.status=='complete']
    x=dict(n=len(d),sites=d.group.nunique(),completed=len(r),failed=len(d)-len(r),
           start_imputed=int(d.start_imputed.sum()))
    for name in ('old','new'):
        b=d.get(name+'_budget',pd.Series(index=d.index,dtype=str))
        x[name+'_within']=int((b=='within').sum())
        x[name+'_exceeded']=int((b=='exceeded').sum())
        x[name+'_known_start_within']=int(((b=='within')&~d.start_imputed).sum())
    if not len(r):return x
    x.update(paired_n=len(r),soc_paired=int(r.new_err_pp.notna().sum()),
             faster_time_fit=int((r.new_err_s.abs()<r.old_err_s.abs()).sum()),
             better_common_height=int((r.new_common_height_m_mae<r.old_common_height_m_mae).sum()))
    for name in ('old','new'):
        a=lambda col: pd.to_numeric(r[name+'_'+col],errors='coerce')
        x[name+'_time_mae']=a('err_s').abs().mean()
        x[name+'_time_bias']=a('err_s').mean()
        x[name+'_time_mdape_pct']=a('abs_pct').median()
        x[name+'_overlap']=a('overlap').sum()/r.samples.sum()
        x[name+'_soc_mae']=a('err_pp').abs().mean()
        x[name+'_peak_dsm_median']=a('peak_dsm').median()
        x[name+'_max_swing_median']=a('loaded_swing').median()
        for field in FIELDS:
            for prefix in ('','common_'):
                col=prefix+field+'_mae'
                x[name+'_'+col]=a(col).mean()
    return x

def main():
    for line in (ROOT/'freeze.sha256').read_text().splitlines():
        h,f=line.split()
        assert sha256((ROOT/f).read_bytes()).hexdigest()==h
    q=pd.read_csv(ROOT/'queue.csv')
    assert len(q)==24
    fixed=pd.read_csv(ROOT/'split.csv')
    q=q.merge(fixed,on=['code','model','fold'],validate='one_to_one')
    assert len(q)==24
    d=pd.DataFrame([row_score(r) for r in q.itertuples()]).sort_values('code')
    d.to_csv(ROOT/'paired.csv',index=False,float_format='%.6f')
    d[d.status!='complete'].to_csv(ROOT/'failures.csv',index=False)
    summary=[]
    for fold in ['test','train','all']:
        x=d[d.fold==fold] if fold!='all' else d
        for model in ['T100','T100S','combined']:
            r=x[x.model==model] if model!='combined' else x
            summary.append(dict(model=model,fold=fold,**aggregate(r)))
    group=pd.DataFrame(summary)
    group.to_csv(ROOT/'summary.csv',index=False,float_format='%.6f')
    print(group[group.fold=='test'].T.round(3).to_string(),flush=True)

if __name__=='__main__':
    if '--watch' in sys.argv:
        limit=time.monotonic()+1800
        while 'done' not in (ROOT/'run.log').read_text().splitlines() and time.monotonic()<limit:
            time.sleep(10)
    main()
