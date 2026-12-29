"""Read-only review of matched batteries. Infeasible returns are never eligible for a win."""
import json,csv,sys,numpy as np
from pathlib import Path
from cmdp_finance import aggregate,turnover
def csvwrite(path,rows):
    with open(path,'w',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def report(folder):
    folder=Path(folder);rows=[];direction=[];by={};cond={}
    for f in sorted(folder.glob('*_*.json')):
        r=json.loads(f.read_text());s=r['site'];m=r['mode'];cond.setdefault(s,r['conditions'])
        assert cond[s]==r['conditions'] and r['conditions']['god_view_lookahead']==False
        assert r['control_hz']==20 and abs(r['dt']-.002)<1e-9 and r['substeps']==25
        assert s not in by.setdefault(m,{})
        by[m][s]=r
        C=[]
        for l in r['legs']:
            c=l['commands'];C.extend(c)
            assert np.max(abs(np.array([i['t'] for i in c])-l['entry']-np.arange(len(c))))<=.05001
            assert sum(i['ticks'] for i in c)==l['ticks']
            assert all(i['clip_lag_m']>=-1e-5 and i['ticks']<=21 for i in c)
            assert all(max(abs(k-u) for k,u in zip(i['readback'],(i['dh'],i['v'])))<1e-5 for i in c if i['ticks']>=18)
        for loaded in (False,True):
            a=[i for i in C if i['loaded']==loaded]
            if not a:continue
            direction.append(dict(site=s,mode=m,loaded=int(loaded),n=len(a),lo_dh=min(i['dh'] for i in a),hi_dh=max(i['dh'] for i in a),
                min_v=min(i['v'] for i in a),max_v=max(i['v'] for i in a),mean_v=np.mean([i['v'] for i in a]),
                fallback=sum(i['feasible']==0 for i in a),lost_radar=sum(not i['locked'] for i in a)))
        k=r['kg'],r['seconds'],r['wh']
        v=turnover(*k,'bottleneck')
        assert abs(v['rate']-r['finance']['bottleneck']['rate'])<1.e-7
        rows.append(dict(site=s,mode=m,seed=r['seed'],laps=r['laps'],kg=k[0],seconds=k[1],wh=k[2],
            wait_s=v['wait_s'],cycle_s=v['cycle_s'],counterfactual_rate=v['rate'],feasible_rate=v['rate'] if r['safe_pass'] else '',
            safe=int(r['safe_pass']),collision=int(r['true_phys_collision']),clr_m=r['clearance'],swing_deg=r['swing'],
            tension_warn=r['n_tension'],loaded_ticks=r['loaded_ticks'],warning_per_loaded_tick=r['n_tension']/max(r['loaded_ticks'],1),
            violations=r['violations'],soc=r['soc'],failure=r['failure_reason'],decisions=len(C),
            no_action=sum(c['feasible']==0 for c in C),p95_ms=1000*np.percentile([c['latency_s'] for c in C],95) if C else '',
            over_1s=sum(c['latency_s']>=1. for c in C)))
    assert len(cond)==4 and all(len(v)==4 for v in by.values())
    out=[]
    for mode,allr in sorted(by.items()):
        for group in ['known','external','all']:
            z=[r for s,r in allr.items() if group=='all' or (s.startswith('A')==(group=='known'))]
            C=[i for r in z for l in r['legs'] for i in l['commands']]
            q=[(r['kg'],r['seconds'],r['wh']) for r in z]
            failed=sum(not r['safe_pass'] for r in z)
            x=aggregate(q,'bottleneck')
            out.append(dict(mode=mode,group=group,n=len(z),passed=len(z)-failed,collisions=sum(r['true_phys_collision'] for r in z),
                min_clearance=min(r['clearance'] for r in z),peak_swing=max(r['swing'] for r in z),
                tension_warning_per_loaded_tick=sum(r['n_tension'] for r in z)/max(1,sum(r['loaded_ticks'] for r in z)),
                min_soc=min(r['soc'] for r in z),commands=len(C),no_action=sum(i['feasible']==0 for i in C),
                p95_ms=np.percentile([i['latency_s']*1000 for i in C],95) if C else '',
                over_1s=sum(i['latency_s']>=1 for i in C),counterfactual_rate=x['rate'],
                eligible_rate=x['rate'] if not failed else '',zero_credit_rate=aggregate([(r['kg'] if r['safe_pass'] else 0.,r['seconds'],r['wh']) for r in z],'bottleneck')['rate'],
                sufficient_packs=aggregate(q,'primary')['rate']))
    csvwrite(folder/'batteries.csv',rows);csvwrite(folder/'directions.csv',direction);csvwrite(folder/'summary.csv',out)
    for r in out:
        if r['group']=='all':print(r)
if __name__=='__main__':report(sys.argv[1])

