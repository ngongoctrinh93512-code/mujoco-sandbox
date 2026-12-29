"""Independent post-run evaluation on v2.1 KML and per-sortie observations (run on gpu016)."""
import sys, json
from battery import audit
from pathlib import Path
import numpy as np
import pandas as pd
root = Path(__file__).resolve().parents[1]
v3 = root.parent / 'v3'
sys.path.insert(0, str(v3))
from tracks import arc, score
out = root / 'continuous'
runs = out / 'runs'
rid0 = 'R4210033698'
nominal = 2152.5
def load(path):
    return json.loads(path.read_text())

def verify_single():
    single = runs / ('single_'+rid0+'.npz')
    ref = v3 / 'final/main' / (rid0+'.npz')
    with np.load(single) as a, np.load(ref) as b:
        for k in b.files:
            assert np.array_equal(a[k], b[k]), k
        assert np.all(a['lap']==1)
        return {'id':rid0, 'identical_keys':b.files, 'frames':len(a['lap'])}

def metrics(p):
    q = p.loc[p.dynamics_complete].copy()
    assert not q.empty
    m = q.loc[q.obs_pp.notna()]
    pos = m.loc[m.obs_pp>0]
    a = q.dropna(subset=['cte_m'])
    hits = q.battery_status.eq('within')
    z = dict(tasks=len(p), requested_laps=int(p.requested_laps.sum()), released=int(p.released.sum()),
             dynamics_complete=len(q), budget_ok=int(hits.sum()),
             exceeded=int(q.battery_status.eq('exceeded').sum()),
             raw_battery_audit=p.battery_reason.value_counts().to_dict(),
             valid_but_incomplete=int((p.obs_pp.notna()&~p.dynamics_complete).sum()),
             obs_pp=len(m), pos_pp=len(pos),
             time_MAE_s=(q.pred_s-q.obs_s).abs().mean(), time_MdAPE_pct=((q.pred_s/q.obs_s-1).abs()*100).median(),
             time_P90_AE_s=(q.pred_s-q.obs_s).abs().quantile(.90),
             time_bias_s=(q.pred_s-q.obs_s).mean(),
             time_total_sim_s=q.pred_s.sum(), time_total_obs_s=q.obs_s.sum(),
             time_total_bias_pct=(q.pred_s.sum()/q.obs_s.sum()-1)*100,
             battery_MAE_pp=(m.pred_pp-m.obs_pp).abs().mean(),
             pos_battery_MAE_pp=(pos.pred_pp-pos.obs_pp).abs().mean(),
             pos_battery_MdAPE_pct=((pos.pred_pp/pos.obs_pp-1).abs()*100).median(),
             battery_positive_bias_pp=(pos.pred_pp-pos.obs_pp).mean(),
             pairable=len(a), pairable_laps=int(a.requested_laps.sum()),
             cte_median_m=a.cte_m.median(), frechet_median_m=a.frechet_m.median(),
             line_cte_median_m=a.line_cte_m.median(),
             count_matched_time_MdAPE_pct=((a.pred_s/a.obs_s-1).abs()*100).median(),
             naive_time_MAE_s=(q.naive_s-q.obs_s).abs().mean(),
             naive_time_MdAPE_pct=((q.naive_s/q.obs_s-1).abs()*100).median(),
             naive_time_total_s=q.naive_s.sum(),
             naive_battery_MAE_pp=(m.naive_pp-m.obs_pp).abs().mean(),
             naive_pos_battery_MdAPE_pct=((pos.naive_pp/pos.obs_pp-1).abs()*100).median(),
             nominal_exceeded=int((q.pred_pp>100).sum()),
             over40=int((q.peak_agl_m>40).sum()), over50=int((q.peak_agl_m>50).sum()),
             over60=int((q.peak_agl_m>60).sum()))
    if q.split.iloc[0]=='confirm':
        # Paired bootstrap by site. One sortie per site in this group only.
        assert q.site_id.is_unique
        rng=np.random.default_rng(3310)
        for block, label, obs, pred, ref in [(q,'time','obs_s','pred_s','naive_s'),
                                            (pos,'battery_positive','obs_pp','pred_pp','naive_pp')]:
            dd=((block[pred]-block[obs]).abs()-(block[ref]-block[obs]).abs()).to_numpy()
            if len(dd):
                z[label+'_MAE_diff']=dd.mean()
                z[label+'_MAE_diff_ci95']=np.quantile(rng.choice(dd,(5000,len(dd))).mean(axis=1), [.025,.975]).tolist()
    return {k:None if isinstance(v,float) and np.isnan(v) else v for k,v in z.items()}

def verify_ledger(x, a, n):
    events=x['phase_ledger']
    assert n==x['requested_laps']
    assert np.all(np.diff(a['t'])>0) and np.all(np.diff(a['energy_Wh'])>0)
    assert np.all(np.diff(a['soc'])<=0) and np.all(np.diff(a['lap'])>=0)
    assert np.isclose(sum(p['duration_s'] for p in events), x['cycle_time_s'], atol=1e-7,rtol=0)
    assert np.isclose(sum(p['energy_Wh'] for p in events), x['total_energy_Wh'], atol=1e-7,rtol=0)
    assert all(i['end_s']==j['start_s'] and i['end_Wh']==j['start_Wh'] for i,j in zip(events,events[1:]))
    assert x['success']==(x['dynamics_complete'] and x['battery_status']=='within')
    if x['dynamics_complete']:
        assert (x['battery_crossing'] is not None)==(x['total_energy_Wh']>x['battery_budget_Wh'])
        assert len(x['deliveries'])==n
        expected=[]
        for lap in range(1,n+1):
            expected.extend(['TAKEOFF_A' if lap==1 else 'RECLIMB_A','CRUISE_TO_B','DESCEND_HOOK_B',
                             'LIFT_OFF_B','CLIMB_CRUISE_TO_A','SETTLE_RELEASE_A'])
        expected.append('LAND_A')
        assert [e['phase'] for e in events]==expected
        assert np.array_equal(np.unique(a['lap']),np.arange(1,n+1))

def main(partial=False):
    outdata=[]
    stages=[]
    trips=[]
    truth=pd.read_csv(v3/'results.csv').set_index('record_id')
    jobs=pd.read_csv(out/'tasks.csv').set_index('record_id')
    energy=audit(jobs.index)
    assert len(jobs)==114 and jobs.platform_laps.sum()==500
    missing=[]
    for rid, task in jobs.iterrows():
        r=truth.loc[rid]
        obs=energy.loc[rid]
        path=runs/(rid+'.json')
        if not path.exists():
            missing.append(rid)
            continue
        assert r.split==task.split and int(r.platform_laps)==task.platform_laps
        x=load(path)
        n=int(task.platform_laps)
        f=runs/(rid+'.npz')
        with np.load(f) as a:
            verify_ledger(x,a,n)
            z=a['agl']; lap=a['lap']; phase=a['phase']; xy=a['uav_pos'][:,:2]
        complete=x['dynamics_complete']
        wh=x['total_energy_Wh'] if complete else np.nan
        br=x['battery_crossing'] or {}
        row=dict(record_id=rid,site_id=r.site_id,split=r.split,span_m=r.span,requested_laps=n,detected=int(r.detected),
                 released=len(x['deliveries']),payload_per_lap_kg=r.payload_per_lap_kg,
                 dynamics_complete=complete,dynamics_failure=x['dynamics_failure'],
                 battery_status=x['battery_status'],first_excess_lap=br.get('lap'),
                 first_excess_phase=br.get('phase'),first_excess_s=br.get('time_s'),
                 obs_s=r.flight_s,pred_s=x['cycle_time_s'] if complete else np.nan,
                 naive_s=r.cycle_time_s*n,obs_pp=obs.obs_pp,raw_start_pct=obs.battery_start_pct,
                 raw_end_pct=obs.battery_end_pct,raw_used_pp=obs.battery_used_pct,battery_reason=obs.battery_reason,
                 pred_Wh=wh,Wh_per_kg=wh/(n*r.payload_per_lap_kg),pred_pp=100*wh/nominal,
                 naive_pp=100*r.total_energy_Wh*n/nominal,margin_Wh=x['battery_budget_Wh']-wh,
                 peak_agl_m=z.max(),share_agl_over40=(z>40).mean(),share_agl_over50=(z>50).mean(),
                 cte_m=np.nan,frechet_m=np.nan,line_cte_m=np.nan)
        for e in x['phase_ledger']:
            stages.append(dict(record_id=rid,split=r.split,**e))
        comparable=complete and r.detected==n
        if comparable:
            with np.load(v3/'refs'/(rid+'.npz')) as ref:
                legs=ref['legs']
            assert len(legs)==n
        lap_rows=[]
        landing=x['phase_ledger'][-1]['energy_Wh'] if complete else np.nan
        for k in np.unique(lap):
            step=[e for e in x['phase_ledger'] if e['lap']==k]
            if len(step)==0: continue
            dt=step[-1]['end_s']-step[0]['start_s']
            dw=step[-1]['end_Wh']-step[0]['start_Wh']
            lap_result=dict(record_id=rid,split=r.split,lap=k,lap_s=dt,energy_Wh=dw,pp=100*dw/nominal,
                            cumulative_Wh=step[-1]['end_Wh'],
                            agl_max_m=z[lap==k].max(),cte_m=np.nan,frechet_m=np.nan)
            if len(x['deliveries'])>=k:
                lap_result.update(x['deliveries'][k-1])
            if complete:
                lap_result['prefix_plus_land_Wh']=step[-1]['end_Wh']+(landing if k<n else 0)
            if comparable:
                prediction=np.stack([arc(xy[(lap==k)&(phase==label)]) for label in ('CRUISE_TO_B','CLIMB_CRUISE_TO_A')])
                s=score(prediction,legs[k-1:k])
                lap_result.update(cte_m=s['cte'],frechet_m=s['frechet'],empty_cte_m=s['empty'],loaded_cte_m=s['loaded'])
            lap_rows.append(lap_result)
        if complete:
            row['prefix_laps_with_landing']=sum(p['prefix_plus_land_Wh']<=x['battery_budget_Wh'] for p in lap_rows)
        if comparable:
            q=np.linspace([0,0],[r.span,0],51)
            line=np.stack([q,q[::-1]])
            row.update(cte_m=np.median([p['cte_m'] for p in lap_rows]),frechet_m=np.median([p['frechet_m'] for p in lap_rows]),
                       line_cte_m=np.median([score(line,legs[k:k+1])['cte'] for k in range(n)]))
        trips.extend(lap_rows)
        outdata.append(row)
    assert partial or not missing,missing
    df=pd.DataFrame(outdata)
    print('Missing',len(missing),flush=True)
    if df.empty:return
    stats=dict(single=verify_single(), missing=missing, groups={group:metrics(p) for group,p in df.groupby('split')})
    prefix='partial_' if missing else ''
    for tab,arr in [('phases',stages),('trips',trips),('missions',outdata)]:
        pd.DataFrame(arr).to_csv(out/(prefix+tab+'.csv'),index=False,float_format='%.8f')
    report=json.dumps(stats,indent=2,allow_nan=False)
    (out/(prefix+'summary.json')).write_text(report)
    print(report)
if __name__=='__main__':
    main('--partial' in sys.argv)
