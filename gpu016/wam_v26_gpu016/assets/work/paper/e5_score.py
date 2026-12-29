"""Post-seal scoring only. No training or access to controls."""
from pathlib import Path
from collections import Counter
import numpy as np
import json,hashlib
import e5_sign

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/'out/e5'
A=[0,-30,30]
STAMP='eb58379f885168cb8e19fc205c057493f79fb48d5bdf884a034d6a49cbf62e74'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,obj):
    path=OUT/name
    txt=json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if path.exists():
        if path.read_text()!=txt:raise ValueError('different output already present: '+name)
    else:
        with path.open('x') as fp:fp.write(txt)

def checked():
    seal=read(OUT/'sealed.json')
    assert sha(OUT/'lock.json')==seal['locked']==STAMP and sha(OUT/'branches.jsonl')==seal['sha256']
    lock=read(OUT/'lock.json')
    paths=[HERE/'e5_design.md',HERE/'e5_run.py',HERE/'e5_sign.py',HERE/'e5_heads.py',
           OUT/'heads.json',ROOT/'flight/zhushan_branch.py',ROOT/'round2/e4/frozen.json',
           ROOT/'gpu/out/state.npz',HERE/'out/flight/features.npz',ROOT.parent/'env_gym.py',ROOT.parent/'policy_api.py']
    assert lock['sha256']=={p.name:sha(p) for p in paths}
    records=list(map(json.loads,(OUT/'branches.jsonl').read_text().splitlines()))
    assert len(records)==len(lock['jobs'])==seal['records']==380
    index={}
    for r,planned in zip(records,lock['jobs']):
        sig=r.pop('digest')
        assert hashlib.sha256((json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()).hexdigest()==sig
        assert all(r[k]==v for k,v in planned.items())
        assert r['has_real_chm'] and abs(r['dt']-.002)<1e-9 and r['inject']>5
        assert r['n_laps_completed']==len(r['laps'])
        assert all(abs(lap['payload_kg']-r['payload'])<1e-5 for lap in r['laps'])
        index[r['arm'],r['rep'],r['site'],r['offset']]=r
    assert len(index)==380 and lock['offsets']==A
    return lock['sites'],index,seal

def gate(r):
    return int(bool(r['success'] and r['safety_passed'] and r['n_laps_completed']==r['laps_requested']
                    and not r['safety_violations'] and r['n_violations']==0
                    and r['min_canopy_clearance_m'] is not None and r['min_canopy_clearance_m']>=3.))

def paired(a,b,sites):
    delta=a-b
    s,ix=np.unique([i.split('_')[0] for i in sites],return_inverse=True)
    assert len(s)==8
    w=np.random.default_rng(82903).multinomial(len(s),np.full(len(s),1/len(s)),5000)[:,ix]
    w=w/w.sum(1,keepdims=True)
    diff=np.einsum('ij,j->i',w,delta.mean(0))
    return dict(delta=int(delta.sum()),wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                difference_pp=float(delta.mean()*100),descriptive_interval_pp=np.quantile(100*diff,[.025,.975]).tolist())

def score_heads(sites,y,heads):
    idx=np.arange(len(sites))
    choices={}
    passes={}
    scores={}
    noise={}
    assert heads['sites']==sites and heads['offsets']==A
    for path in (HERE/'heads.py',HERE/'e5_heads.py',HERE/'out/flight/features.npz',ROOT/'results/edge.jsonl'):
        assert heads['config']['sha256'][path.name]==sha(path)
    for name,row in heads['models'].items():
        p=np.array(row['scores'])
        c=p.argmax(1)
        assert row['choice']==c.tolist() and p.shape==(19,3) and np.asarray(A)[c].tolist()==row['chosen_offset']
        z=y[:,idx,c]
        choices[name]=c
        passes[name]=z
        scores[name]=dict(passed=int(z.sum()),rate=float(z.mean()),brier=float(((y-p)**2).mean()),
                          above_half_but_failed=int(((p>=.5)&(y==0)).sum()),
                          straight_sites=int((c==0).sum()),choices=row['chosen_offset'])
    for name,bands in heads['noise'].items():
        clean=choices[name]
        noise[name]={}
        for ch,levels in bands.items():
            noise[name][ch]={}
            for level,freq in levels.items():
                p=np.array(freq)
                assert p.shape==(19,3) and np.min(p)>=0 and np.allclose(p.sum(1),1)
                success=float((p*y).sum())
                noise[name][ch][level]=dict(mean_passed=success,
                    delta_vs_clean=success-scores[name]['passed'],route_changed_fraction=float(1-p[idx,clean].mean()))
    a='vla/trajectory'
    b='vla/no_future'
    diff=paired(passes[a],passes[b],sites)
    diff['changed_sites']=int((choices[a]!=choices[b]).sum())
    vla_effect={}
    for kind in ('no_future','energy_order','terminal_energy','final_state','trajectory'):
        vla_effect[kind]=paired(passes['vla/'+kind],passes['no_vla/'+kind],sites)
    return dict(models=scores,primary_full_vs_none=diff,added_vla=vla_effect,
                noise=noise,config=heads['config'])

def panel(groups):
    y=np.asarray([[gate(r) for r in g] for g in groups],int)
    eligible=y.sum(1)
    idx=np.arange(len(y))
    profit=np.array([[r['cum_profit_yuan'] for r in g] for g in groups])
    selected=y[idx,profit.argmax(1)]
    fails=[r for g in groups for r in g if not gate(r)]
    return dict(groups=len(y),passed_branches=int(y.sum()),straight=int(y[:,0].sum()),
                by_offset=y.sum(0).tolist(),feasible=int((eligible>0).sum()),
                choices_matter=int(((eligible>0)&(eligible<3)).sum()),
                n_with_0_1_2_3_routes=np.bincount(eligible,minlength=4).tolist(),
                reasons=dict(Counter(r['failure_reason'] or '|'.join(r['safety_violations']) or 'other' for r in fails)),
                positive_booking_on_failure=sum(r['cum_profit_yuan']>0 for r in fails),
                argmax_raw_profit_passed=int(selected.sum()),
                mean_passed_lap_profit_yuan=float(np.mean([r['laps'][0]['lap_profit_yuan'] for g in groups for r in g if gate(r)])) if y.sum() else None)

def cycle(r):
    c=r['rates']
    swaps=int(r['swap'])
    seconds=r['total_flight_s']+swaps*c['tau_swap_s']
    revenue=c['rev_yuan_per_ton']*r['total_payload_kg']/1000
    fixed=c['c_swap_yuan']*swaps
    swap_wait=c['w_time_yuan_h']*swaps*c['tau_swap_s']/3600
    flight_time=c['w_time_yuan_h']*r['total_flight_s']/3600
    electricity=c['c_elec_yuan_kwh']*r['total_energy_Wh']/1000
    net=revenue-fixed-swap_wait-flight_time-electricity
    return dict(net=net,seconds=seconds,wh=r['total_energy_Wh'],kg=r['total_payload_kg'],swaps=swaps,
                revenue=revenue,fixed=fixed,swap_wait=swap_wait,flight_time=flight_time,electricity=electricity,
                reported_net=r['cum_profit_yuan'],residual=net-r['cum_profit_yuan'])

def operations(sites,index):
    rows=[]
    for s in sites:
        a,b,c=[index[arm,0,s,0] for arm in ('full','fresh2','continue')]
        assert a['seed']==c['seed']!=b['seed']
        assert a['rates']==b['rates']==c['rates']
        paired_ok=bool(gate(a) and gate(b))
        continued=bool(gate(c))
        row=dict(site=s,continued_ok=continued,two_fresh_ok=paired_ok,
                 continuation_actions=[x.get('action_after_lap') for x in c['laps']],
                 continuation_failure=c['failure_reason'] or c['safety_violations'])
        if paired_ok and continued:
            one=cycle(c)
            first,second=cycle(a),cycle(b)
            two={k:first[k]+second[k] for k in one}
            assert one['swaps']==1 and two['swaps']==2 and one['kg']==two['kg']==144
            assert row['continuation_actions'][0]=='continue'
            row.update(one_battery=one,two_batteries=two,diff={k:one[k]-two[k] for k in one})
        rows.append(row)
    common=[r for r in rows if 'diff' in r]
    means={mode:{k:float(np.mean([r[mode][k] for r in common])) for k in common[0]['diff']}
           for mode in ('one_battery','two_batteries','diff')} if common else {}
    return dict(n_sites=len(rows),both_pass=len(common),rates=a['rates'],means_on_common=means,
                continuation_pass=sum(r['continued_ok'] for r in rows),
                fresh_pass=sum(r['two_fresh_ok'] for r in rows),rows=rows)

def matched(base,variant):
    pairs=[(a,b) for g,h in zip(base,variant) for a,b in zip(g,h)]
    assert len(pairs)==57 and all((a['site'],a['seed'],a['offset'])==(b['site'],b['seed'],b['offset']) for a,b in pairs)
    common=[(a,b) for a,b in pairs if gate(a) and gate(b)]
    return dict(n=len(pairs),both=len(common),
                only_edge=sum(gate(a) and not gate(b) for a,b in pairs),
                only_variant=sum(gate(b) and not gate(a) for a,b in pairs),
                neither=sum(not gate(b) and not gate(a) for a,b in pairs),
                common_mean_delta_wh=float(np.mean([b['total_energy_Wh']-a['total_energy_Wh'] for a,b in common])) if common else None,
                common_mean_delta_lap_profit=float(np.mean([b['laps'][0]['lap_profit_yuan']-a['laps'][0]['lap_profit_yuan'] for a,b in common])) if common else None)

def main():
    sites,index,seal=checked()
    arms={}
    for arm,reps in [('edge',4),('light',1),('full',1)]:
        g=[[index[arm,i,s,a] for a in A] for i in range(reps) for s in sites]
        assert all(len({r['seed'] for r in group})==len({r['initial_pct'] for r in group})==1 for group in g)
        arms[arm]=g
    assert all(arms['edge'][i][0]['seed']==arms['light'][i][0]['seed']==arms['full'][i][0]['seed'] for i in range(19))
    y=np.array([[gate(r) for r in group] for group in arms['edge']]).reshape(4,19,3)
    history=read(ROOT/'round2/e4/frozen.json')
    state=np.load(ROOT/'gpu/out/state.npz',allow_pickle=False)
    assert sites==history['sites']==state['sites'].tolist() and history['offsets']==A and state['gpu'].shape==(19,2,3,4,5)
    prior=np.array(history['historical'])[:,:,2]
    pred=state['gpu'][:,:,:,3,4].astype(float).mean(1)
    hist=prior[:,1:]<prior[:,:1]
    bits=pred[:,1:]<pred[:,:1]
    sign=e5_sign.evaluate(sites,hist,bits,y)
    assert sum(z['masks'] for z in sign['flips'])==2**38
    hh=score_heads(sites,y,read(OUT/'heads.json'))
    screens={arm:panel(g) for arm,g in arms.items()}
    screens['matched_edge']=panel(arms['edge'][:19])
    # Physical checks bypass policy scores. Candidate trajectories must diverge after their shared prefix.
    startdiff=[float(np.linalg.norm(np.subtract(r['start'][2:5],g[0]['start'][2:5])))
               for g in arms['edge'] for r in g[1:] if g[0]['start'] is not None and r['start'] is not None]
    midpoints=[[r['mid_y'] for g in arms['edge'] for r in g if r['offset']==a and r['mid_y'] is not None] for a in A]
    diagnostics=dict(max_loaded_start_diff_m=max(startdiff),n_pairs=len(startdiff),
                     midpoint_medians_m=[float(np.median(v)) for v in midpoints],
                     midpoint_records=[len(v) for v in midpoints],physics_steps=sum(round(r['total_flight_s']/r['dt']) for r in index.values()))
    report=dict(scope='E5, fixed 19 sites and 4 new wind seeds per site at historical edge battery',
                seal=seal,score_sha=sha(Path(__file__)),diagnostics=diagnostics,
                models=hh,panels=screens,cycles=operations(sites,index),
                matched={a:matched(arms['edge'][:19],arms[a]) for a in ['light','full']},
                sign_summary={k:{m:v['passed'] for m,v in sign[k].items()} for k in ('history','predicted')},
                disagreement=sign['actual']['k'])
    dump('signs.json',sign)
    dump('results.json',report)
    print('scores', {k:x['passed'] for k,x in hh['models'].items()})
    print('primary',hh['primary_full_vs_none'])
    print('outcomes',report['sign_summary'],report['disagreement'])
    print('panels', {k:x['n_with_0_1_2_3_routes'] for k,x in screens.items()})
    print('cycles',{k:v for k,v in report['cycles'].items() if k!='rows'})
    print('checks',diagnostics)

if __name__=='__main__':main()
