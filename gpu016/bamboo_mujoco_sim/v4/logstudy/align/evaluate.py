"""Score completed runs in the frozen queue. Keep missing inputs and failed tasks."""
import csv, json, math, os, time
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .score import score

ROOT=Path(__file__).parent.resolve()


def row_score(row):
    code=row['code']
    out=dict(code=code,model=row['model'],run_status=row['status'],eval_status='not_complete')
    if row['status'] != 'complete':
        return out
    sim=ROOT/'runs'/code
    obs=ROOT.parent/'observed'/(code+'.csv')
    if not obs.exists() or obs.stat().st_size==0:
        out.update(eval_status='missing_observations')
        return out
    frame=pd.read_csv(obs, usecols=['t_s'])
    last=pd.to_numeric(frame.t_s,errors='coerce').dropna().iloc[-1]
    info, df=score(obs, takeoff=0., landing=float(last),sim=sim/'telemetry.npz',engine=sim/'engine.json',model=row['model'])
    siminfo=info['simulation']
    if siminfo['status']!='aligned':
        out.update(eval_status=siminfo['status'])
        return out
    surface=siminfo['surface_ref']
    assert surface=='dsm'
    src = json.loads((sim/'engine.json').read_text())
    info['alignment']='first and last playback timestamps, not true lift-off or touchdown'
    info['reference_note']='DSM proxy only. Do not combine sensor-relative or unknown heights with modeled DSM clearance.'
    out.update(eval_status='aligned', laps=src['requested_laps'], n=info['samples'], clock_gaps=info['time_gaps_over_1_5s'],
               unpaired_times=siminfo['outside_or_in_sim_gap'], observed_window_s=last,
               sim_s=siminfo['duration_s'], record_window_error_s=siminfo['duration_error_s'],
               measured_used_pp=info['measured_used_pp'],sim_used_pp=siminfo['used_pp'],
               soc_delta_error_pp=siminfo['soc_error_pp'],soc_increases=info['soc_increases'],
               start_imputed=siminfo['start_imputed'],budget=siminfo['budget_status'])
    for ref,desc in info['by_height_reference'].items():
        out['height_'+ref+'_n']=desc['n']
        out['height_'+ref+'_median_m']=desc.get('median')
        out['height_'+ref+'_p90_m']=desc.get('p90')
    for field,scores in siminfo['errors'].items():
        out[field+'_paired']=scores['paired']
        out[field+'_mae']=scores['mae']
        out[field+'_bias']=scores.get('bias')
    with np.load(sim/'telemetry.npz',allow_pickle=False) as z:
        agl=z['agl']
        out.update(sim_dsm_median_m=float(np.median(agl)),sim_dsm_p90_m=float(np.quantile(agl,.9)))
    dest=ROOT/'evaluated'/code
    dest.mkdir(parents=True,exist_ok=True)
    for name,data in [('matched.csv',df.to_csv(index=False,float_format='%.6f')),
                      ('summary.json',json.dumps(info,indent=2,allow_nan=False))]:
        tmp=dest/(name+'.tmp')
        tmp.write_text(data)
        tmp.replace(dest/name)
    return out


def main():
    with (ROOT/'queue.csv').open() as file:
        rows=list(csv.DictReader(file))
    assert len(rows)==24
    results=[]
    for row in rows:
        try:
            result=row_score(row)
        except Exception as exc:
            result=dict(code=row['code'],model=row['model'],run_status=row['status'],eval_status='error_'+type(exc).__name__)
        results.append(result)
    tab=pd.DataFrame(results)
    tab.to_csv(ROOT/'metrics.tmp',index=False,float_format='%.6f')
    (ROOT/'metrics.tmp').replace(ROOT/'metrics.csv')
    groups=[]
    for model,g in tab[tab.model.isin(['T100','T100S'])].groupby('model'):
        v=g[g.eval_status=='aligned']
        summary=dict(model=model,queued=len(g),complete=int(g.run_status.eq('complete').sum()),aligned=len(v))
        if len(v):
            summary.update(record_window_mean_bias_s=v.record_window_error_s.mean(),
                           record_window_mae_s=v.record_window_error_s.abs().mean(),
                           record_window_mdape_pct=(100*v.record_window_error_s.abs()/v.observed_window_s).median(),
                           overlap_share=float(1-v.unpaired_times.sum()/v.n.sum()),
                           observed_samples=int(v.n.sum()),total_observed_window_s=v.observed_window_s.sum(),
                           total_sim_s=v.sim_s.sum(),soc_eligible=int(v.soc_delta_error_pp.notna().sum()),
                           soc_mae_pp=pd.to_numeric(v.soc_delta_error_pp,errors='coerce').abs().mean())
            for k in ['height_takeoff_m','speed_ms','vz_ms']:
                scores=pd.to_numeric(v[k+'_mae'],errors='coerce').dropna()
                summary[k+'_flights']=len(scores)
                summary[k+'_samples']=int(v[k+'_paired'].sum())
                if len(scores):
                    summary[k+'_mean_mae']=scores.mean()
                    summary[k+'_median_mae']=scores.median()
                    summary[k+'_mean_bias']=pd.to_numeric(v[k+'_bias'],errors='coerce').mean()
        groups.append(summary)
    pd.DataFrame(groups).to_csv(ROOT/'by_model.tmp',index=False,float_format='%.6f')
    (ROOT/'by_model.tmp').replace(ROOT/'by_model.csv')
    print(tab.groupby(['model','run_status','eval_status']).size().to_string(),flush=True)
    return (not tab.run_status.isin(['running','waiting']).any() and tab.loc[tab.run_status=='complete','eval_status'].eq('aligned').all())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',type=int,default=0,help='Seconds to wait for paired inputs')
    limit=time.monotonic()+parser.parse_args().watch
    while not main() and time.monotonic()<limit:
        time.sleep(30)
