"""Summarise finished cases only. Incomplete runs retain elapsed and failure detail."""
import json
from pathlib import Path
import pandas as pd
from .run import ROOT, SCENARIOS

def main():
    z={k:json.loads((ROOT/(k+'.json')).read_text()) for k in SCENARIOS}
    cases=[];phases=[]
    compare={'soft25':'soft34','slow25':'soft25','slow34':'soft34'}
    for name,a in z.items():
        c=a['sim_config'];nom=a['airframe']['nominal_Wh']
        assert a['scene_id']=='R4210033698' and c['seed']==2062550051
        assert a['requested_laps']==1 and not a['airframe']['over_reference_mass']
        assert abs(c['start_pct']-98.)<1e-6
        done=a['dynamics_complete']
        q=a['phase_ledger']
        if done:
            assert abs(sum(i['duration_s'] for i in q)-a['cycle_time_s'])<1e-5
            assert abs(sum(i['energy_Wh'] for i in q)-a['total_energy_Wh'])<1e-5
            assert q[-1]['phase']=='LAND_A' and len(a['deliveries'])==1
        ref=compare.get(name,'reference');b=z[ref]
        ok=done and b['dynamics_complete']
        cases.append(dict(case=name,model=a['model'],controller=a['controller'],
            complete=done,status=a['battery_status'],failure=a['dynamics_failure'],
            last_phase=q[-1]['phase'],elapsed_s=a['cycle_time_s'],spent_Wh=a['total_energy_Wh'],
            pp=a['pp'],peak_agl_m=a['peak_agl'],delivery_m=a['delivery_error_m'] if done else None,
            peak_loaded_swing_deg=a['loaded_max_swing_deg'],collision_count=a['collision_count'],reference=ref,
            delta_s=a['cycle_time_s']-b['cycle_time_s'] if ok else None,
            delta_pp=a['pp']-b['pp'] if ok else None))
        for i in q:
            phases.append(dict(case=name,complete=done,phase=i['phase'],duration_s=i['duration_s'],
                               energy_Wh=i['energy_Wh'],pp=i['energy_Wh']*100/nom))
    r=pd.DataFrame(cases)
    p=pd.DataFrame(phases)
    r.to_csv(ROOT/'summary.csv',index=False,float_format='%.5f')
    p.to_csv(ROOT/'phases.csv',index=False,float_format='%.5f')
    print(r.to_string(index=False))
    print(p.pivot(index='case',columns='phase',values='duration_s').round(2).to_string())
    print(p.pivot(index='case',columns='phase',values='pp').round(2).to_string())
if __name__=='__main__': main()
