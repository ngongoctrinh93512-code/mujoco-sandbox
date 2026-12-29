"""No new launches. Evaluate the four-site gate and write auditable reasons."""
from pathlib import Path
import csv,sys,json
def load(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def gate(path):
    d=Path(path)
    table=load(d/'batteries.csv');tot=load(d/'summary.csv')
    by={(r['site'],r['mode']):r for r in table}
    main='5B_full';modes=set(r['mode'] for r in table)
    reasons=[];detail={}
    assert {'5B_full','M1_WAM_Full17f_full','static','sensors'}<=modes
    if 'latent_mean' not in modes:reasons.append('no_matched_latent_ablation')
    for s in sorted({r['site'] for r in table}):
        row=by[s,main]
        other=[by[s,m] for m in sorted(modes-{main})]
        valid=[r for r in other if int(r['safe'])]
        why=[]
        if int(row['collision']):why.append('collision')
        if not int(row['safe']):why.append('failed_simulator_or_safety_threshold')
        if float(row['soc'])<15:why.append('reserve')
        if int(row['over_1s']):why.append('deadline_miss')
        if not valid:why.append('no_qualified_reference')
        best=max(valid,key=lambda r:float(r['feasible_rate'])) if valid else None
        delta=None
        if best:
            if float(row['clr_m'])<float(best['clr_m']):why.append('clearance_worse')
            if float(row['warning_per_loaded_tick'])>float(best['warning_per_loaded_tick']):why.append('tension_warning_rate_worse')
            if float(row['swing_deg'])>=28. and float(best['swing_deg'])<28.:why.append('swing_violation')
            if int(row['safe']):
                delta=float(row['feasible_rate'])-float(best['feasible_rate'])
                if delta<=0:why.append('no_positive_return_difference')
        if 'latent_mean' in modes:
            a=by[s,'latent_mean']
            if not int(a['safe']) or not int(row['safe']) or float(row['feasible_rate'])<=float(a['feasible_rate']):
                why.append('positive_live_feature_effect_unverified')
        reasons.extend(s+' '+w for w in why)
        detail[s]=dict(best_qualified=best['mode'] if best else None,delta_yuan_h=delta,reasons=why)
    record=dict(gate=not reasons,site=detail,reasons=reasons,strict_holdout_available_here=False)
    (d/'gate.json').write_text(json.dumps(record,indent=2,ensure_ascii=False))
    print(d,'eligible to expand',not reasons)
if __name__=='__main__':gate(sys.argv[1])
