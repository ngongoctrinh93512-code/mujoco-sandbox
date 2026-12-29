"""Offline record audit. No replay editing or simulator calls."""
from pathlib import Path
import json,csv,sys,statistics,math
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'code'))
from cmdp_endurance import GRID,SITES,HASH
from cmdp_finance import turnover,SCENARIOS
import hashlib
for f,h in HASH.items():assert hashlib.sha256((D.parent/'code'/f).read_bytes()).hexdigest()==h
model=json.loads((D.parent/'cmdp_resource2/model.json').read_text())
rows=[]
for site in SITES:
    name=site+'_sensors.json'
    ref=json.loads((D.parent/'cmdp_guard'/name).read_text())
    original=ref['finance']['bottleneck']['rate']
    for i in range(-1,len(GRID[site])):
        if i<0:q=ref
        else:
            q=json.loads((D/f'case{i}'/name).read_text())
            m,v=GRID[site][i];assert q['initial']==[ref['initial'][0],v,m if m is not None else ref['initial'][2]]
        for k in ['conditions','physics','site','mode','seed','control_hz','dt','substeps','d','dz']:assert q[k]==ref[k],k
        assert not q['conditions']['god_view_lookahead']
        assert q['mode']=='sensors'
        for leg in q['legs']:
            for j,r in enumerate(leg['commands']):
                assert abs(r['clock']-leg['entry']-j)<.051
                if j+1<len(leg['commands']):assert r['ticks']==20
            assert leg['ticks']==sum(z['ticks'] for z in leg['commands'])
        a=q['decisions']
        first=a[0] if a else None
        b=first['plan'] if first else {}
        if first and first['chosen']=='continue':
            assert b['soc_lower']>=16. and b['p_safe']>=.94 and b['measured_sw']<28.
        accepted=bool(q['safe_pass'] and q['success'] and not q['true_phys_collision'] and q['clearance']>=3
                      and q['swing']<28 and not q['violations'] and q['soc']>=15.)
        amt=q['kg'] if accepted else 0.
        f=turnover(amt,q['seconds'],q['wh'],'bottleneck')
        if accepted:assert abs(f['rate']-q['finance']['bottleneck']['rate'])<1.e-6
        upper=b['next_wh']*(1.+model['cal']['1'])
        if q['initial'][2]<model['min_mass']-4:
            assert b.get('payload_kg')==q['initial'][2]
        ret=[z for leg in q['legs'] if leg['loaded'] for z in leg['commands']]
        rows.append(dict(site=site,case=i,seed=q['seed'],initial_kg=q['initial'][2],v_ref=q['initial'][1],
           v_cmd_med=statistics.median(z['v'] for z in ret) if ret else None,
           v_obs_med=statistics.median(z['vxy'] for z in ret) if ret else None,
           hz_commands=sum(len(x['commands']) for x in q['legs']),loaded_hz_commands=len(ret),
           first_decision_reason=b['reason'],first_sw_obs=b.get('measured_sw'),p_safe=b.get('p_safe'),soc_lower=b.get('soc_lower'),
           next_wh_same_mass_adjusted=upper,same_mass_margin_wh=b['available_wh']-upper,
           laps=q['laps'],safe_pass=int(q['safe_pass']),accepted=int(accepted),kg=q['kg'],credited_kg=amt,
           min_clearance=q['clearance'],peak_swing=q['swing'],tension_count=q['n_tension'],no_warning_pass=int(accepted and not q['n_tension']),
           margin_breach_3m=int(q['margin_breach_3m']),early_land=int(q['low_soc_early_land']),
           second_wh=a[1]['wh']-first['wh'] if len(a)>1 else None,second_mass_cmd=b['payload_kg'] if len(a)>1 else None,
           second_error_wh=(a[1]['wh']-first['wh'])-b['next_wh'] if len(a)>1 else None,
           end_soc=q['soc'],collision=int(q['true_phys_collision']),violations=q['violations'],reason=q['failure_reason'],
           first_action=first['chosen'] if first else None,stock=first['stock'] if first else None,
           first_wh=first['wh'] if first else None,first_soc=first['soc'] if first else None,
           remaining_wh=b.get('available_wh'),nominal_next_wh=b.get('next_wh'),landing_reserve_wh=b.get('land_wh'),
           landing_used_wh=q['wh']-a[-1]['wh'] if a and q['success'] else None,wh=q['wh'],seconds=q['seconds'],
           cycle_s=f['cycle_s'],break_even_kg=f['cost_yuan']*1000./SCENARIOS['bottleneck'].fare_t,
           break_even_fare=f['cost_yuan']*1000./amt if amt else None,
           wait_s=f['wait_s'],rate=f['rate'],gain=f['rate']-original,kg_h=f['kg_h']))
with (D/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('rows',len(rows),'second accepted',sum(r['accepted'] and r['laps']>=2 for r in rows))
