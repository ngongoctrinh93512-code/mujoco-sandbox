"""Evaluate only after simulation. Keep all attempts and avoid treating unused energy as a negative label."""
import pandas as pd, numpy as np, json, math
from pathlib import Path
from continuous.battery import audit
from fleet.closed import tasks

def metrics(q):
    d=q[q.complete]
    b=d[d.obs_pp.notna()]
    ok=d[d.obs_pp.notna()&(~d.mass_flag)]
    paired=b[b.old_pp.notna()]
    times=d[d.old_s.notna()]
    def ape(x,y):return (100*abs(x/y-1)).median()
    return dict(tasks=len(q),complete=len(d),mass_flag=q.mass_flag.sum(),start_imputed=q.start_imputed.sum(),
       verified_starts_within=int((~d.start_imputed&d.within&~d.mass_flag).sum()),
       time_mdape=ape(d.pred_s,d.obs_s),time_mae=(d.pred_s-d.obs_s).abs().mean(),
       valid=q.obs_pp.notna().sum(),valid_complete=len(b),pp_mdape=ape(b.pred_pp,b.obs_pp),
       pp_mae=(b.pred_pp-b.obs_pp).abs().mean(),pp_bias=(b.pred_pp-b.obs_pp).mean(),
       valid_complete_mass_ok=len(ok),pp_mdape_mass_ok=ape(ok.pred_pp,ok.obs_pp),
       pp_mae_mass_ok=(ok.pred_pp-ok.obs_pp).abs().mean(),paired=len(paired),
       paired_old_mae=(paired.old_pp-paired.obs_pp).abs().mean(),
       paired_new_mae=(paired.pred_pp-paired.obs_pp).abs().mean(),
       paired_time_n=len(times),paired_old_time_mae=(times.old_s-times.obs_s).abs().mean(),
       paired_new_time_mae=(times.pred_s-times.obs_s).abs().mean())

def main():
    root=Path('fleet')
    truth=pd.read_csv('../v3/truth.csv').set_index('record_id')
    base=pd.read_csv('continuous/missions.csv').set_index('record_id')
    b=audit(truth.index)
    rows=[];phases=[]
    for r,o in tasks():
        rid=r['record_id'];n=o['mission_laps']
        z=json.loads((root/'runs'/f'{rid}_{n}.json').read_text())
        t=truth.loc[rid]; ref=b.loc[rid]
        assert z['model']==t.model and z['requested_laps']==n
        assert abs(z['airframe']['rig_proxy_kg']-1.6)<1e-6
        c=z['dynamics_complete']
        if c:
            assert len(z['deliveries'])==n and z['phase_ledger'][-1]['phase']=='LAND_A'
            for field,total in [('duration_s','cycle_time_s'),('energy_Wh','total_energy_Wh')]:
                assert abs(sum(v[field] for v in z['phase_ledger'])-z[total])<1e-5
        for e in z['phase_ledger']:
            phases.append(dict(record_id=rid,model=t.model,planned=n,complete=c,**e))
        if n!=t.platform_laps:continue
        pp=z['total_energy_Wh']/21.525 if c else np.nan
        sec=z['cycle_time_s'] if c else np.nan
        start=ref.battery_start_pct
        obs=ref.obs_pp
        group=base.loc[rid,'split'] if rid in base.index else 'extra'
        rows.append(dict(record_id=rid,model=t.model,group=group,original_split=t.split,laps=n,
         machine=t.aircraft_fe,site=t.site_id,load=t.payload_per_lap_kg,mass_flag=z['airframe']['over_reference_mass'],
         complete=c,reason=z['dynamics_failure'],delivered=len(z['deliveries']),start=o['start_pct'],start_imputed=not (10<start<=100),
         within=z['battery_status']=='within',obs_s=t.flight_s,pred_s=sec,obs_pp=obs,pred_pp=pp,
         old_pp=base.loc[rid,'pred_pp'] if rid in base.index else None,old_s=base.loc[rid,'pred_s'] if rid in base.index else None,
         time_component_pp=(sec-t.flight_s)*pp/sec,rate_component_pp=t.flight_s*pp/sec-obs,
         worst_delivery_m=max((v['delivery_error_m'] for v in z['deliveries']),default=np.nan)))
    d=pd.DataFrame(rows)
    assert len(d)==123 and d.record_id.is_unique
    d.to_csv(root/'closed_results.csv',index=False)
    pd.DataFrame(phases).to_csv(root/'phase_ledger.csv',index=False)
    summary=pd.DataFrame([dict(cohort=g,model=m,**metrics(q)) for (g,m),q in d.groupby(['group','model'])])
    summary.to_csv(root/'closed_scores.csv',index=False)
    print(summary.round(3).to_string(index=False))
    print(d[d.record_id=='R4210033698'].T)
    print(d[~d.complete][['record_id','reason']])
    print('>3m unload distance', (d[d.complete].worst_delivery_m>3).sum())
    print('mean components time,rate')
    print(d[d.complete & d.obs_pp.notna()].groupby(['group','model'])[['time_component_pp','rate_component_pp']].mean())
if __name__=='__main__':main()
