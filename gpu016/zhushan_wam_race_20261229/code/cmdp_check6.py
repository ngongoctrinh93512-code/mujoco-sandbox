"""Frozen per-site comparison including solver contact for every credited load."""
from pathlib import Path
import json,hashlib,numpy as np
from cmdp_tariff4 import valid
from cmdp_finance import aggregate,turnover
from cmdp_report import csvwrite
from cmdp_receipt6 import Resource
from cmdp_states import bin_for
D=Path("cmdp_race6")
MODES=['static','sensors','M1_WAM_Full17f_full','latent_mean','5B_entry','5B_full']
SITES=['A0009_S0026','A0034_S0081','A0058_S0132','DIKOU_XIELONGGANG']
def inspect(f):
    r=json.loads(f.read_text());m=r['mode'];site=r['site']
    assert m in MODES and site in SITES and f.name==f'{site}_{m}.json'
    b=json.loads(Path('cmdp_race5',site+'_static.json').read_text())
    for field in ('seed','conditions','physics','initial','dt','control_hz','substeps','d','dz'):
        assert r[field]==b[field],field
    assert not r['conditions']['god_view_lookahead'] and r['seed']==r['conditions']['seed']
    assert r['control_hz']==20 and abs(r['dt']-.002)<1.e-9 and r['substeps']==25
    C=[];receipts=[];credited=0.;refused=0
    if m=='static':
        assert r==b
        a=json.loads(Path('cmdp_drop6',f.name).read_text())
        assert abs(a['energy']-b['wh'])<1.e-6 and abs(a['total_kg']-b['kg'])<1.e-6
        for x,w in zip(a['events'][3::4],a['records']):
            receipts.append((x['contact'],x['tip_m'],w['payload_kg'],None,None))
    else:
        clip=json.loads(Path('code/cmdp_frames.json').read_text())[site]
        h,v,mass=r['initial'];planner=Resource(r['d'],r['dz'],v,h,mass)
        assert len(r['decisions'])==len(r['release'])==r['laps']
        assert len(r['legs'])==sum(u[0] in ('CRUISE_TO_B','CLIMB_CRUISE_TO_A') for u in r['phases'])
        for l in r['legs']:
            c=l['commands'];assert sum(q['ticks'] for q in c)==l['ticks']
            prev=(0.,r['entry_speed'] if l['loaded'] else 13.7)
            for j,q in enumerate(c):
                assert 0<q['ticks']<=21 and abs(q['t']-l['entry']-j)<.0501
                assert l['loaded']==q['loaded'] and abs(q['clock']-l['entry']-j)<1.e-6
                assert max(abs(q['dh']-prev[0]),abs(q['v']-prev[1]))<=1.00001
                if q['ticks']>=18:assert np.allclose(q['readback'],[q['dh'],q['v']])
                prev=(q['dh'],q['v'])
                pos=clip['back' if l['loaded'] else 'out'];dist=r['d']-q['remaining']
                assert q['bin']==(0 if m=='5B_entry' else bin_for(pos,dist))
                assert q['clip_lag_m']>=-1.e-5 and abs(q['clip_lag_m']-dist+pos[q['bin']])<1.e-5
                assert np.all(np.array(q['upper'])>=q['mean'])
            C+=c
        for i,(d,e) in enumerate(zip(r['decisions'],r['release'])):
            history=[cmd for l in r['legs'][i*2:i*2+2] for cmd in l['commands']]
            assert all(cmd['mass']==mass for cmd in history)
            for t,ten in d['tension_history']:planner.observe('SETTLE_RELEASE_A',t,ten)
            x=planner.settle(d['t'],d['wh'],d['soc'],mass,history,e['kg'])
            assert x['receipt']==d['plan']['receipt'] and x['action']==d['chosen'] and x['payload_kg']==d['plan']['payload_kg']
            if x['receipt']:credited+=e['kg']
            else:refused+=1
            assert abs(x['credited_kg']-credited)<1.e-5 and abs(x['credited_kg']-d['plan']['credited_kg'])<1.e-5
            if x['action']=='continue':
                assert x['receipt'] and x['soc_lower']>=16. and x['p_safe']>=.94 and x['available_wh']>=x['required_wh']>=x['emergency_wh']
            receipts.append((e['contact'],e['tip_m'],e['kg'],x['receipt'],x['unload_ratio']))
            mass=x['payload_kg']
    assert len(receipts)==r['laps'] and abs(sum(q[2] for q in receipts)-r['kg'])<1.e-6
    kg=sum(q[2] for q in receipts if q[0])
    no=sum(not q[0] for q in receipts)
    ok=valid(r) and no==0 and refused==0 and kg>0.
    latency=[q['latency_s']*1000. for q in C];miss=sum(x>=1000. for x in latency)
    profit=turnover(kg,r['seconds'],r['wh'],'bottleneck')
    row=dict(site=site,mode=m,eligible=int(ok and not miss),basic=int(valid(r)),no_contact=no,refused=refused,
        laps=len(receipts),contacts=len(receipts)-no,kg=r['kg'],contact_kg=kg,seconds=r['seconds'],wh=r['wh'],
        net=profit['net_yuan'],cycle=profit['cycle_s'],rate=profit['rate'] if ok and not miss else None,
        collision=int(r['true_phys_collision']),soc=r['soc'],gap=r['clearance'],swing=r['swing'],warn=r['n_tension']/max(1,r['loaded_ticks']),
        commands=len(C),over_1s=miss,p95_ms=np.percentile(latency,95) if C else None,peak_ms=max(latency,default=None),
        fallback=sum(not q['feasible'] for q in C))
    return row,[dict(site=site,mode=m,lap=j+1,contact=int(x[0]),tip=x[1],kg=x[2],receipt=x[3],fraction=x[4]) for j,x in enumerate(receipts)],latency
def main():
    for file in D.glob('*.sha256'):
        for line in file.read_text().splitlines():
            h,path=line.split()
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
    rows=[];laps=[];summary=[];timing={}
    for m in MODES:
        group=[];timing[m]=[]
        for s in SITES:
            r,l,ms=inspect(D/f'{s}_{m}.json')
            rows.append(r);group.append(r);laps+=l;timing[m]+=ms
        for label,sel in [('known',group[:3]),('external',group[3:]),('all',group)]:
            agg=aggregate([(v['contact_kg'],v['seconds'],v['wh']) for v in sel],'bottleneck')
            good=sum(v['eligible'] for v in sel)
            summary.append(dict(group=label,mode=m,n=len(sel),eligible=good,kg=agg['valid_kg'],cycle=agg['cycle_s'],
                 rate=agg['rate'] if good==len(sel) else None,p95_ms=np.percentile(timing[m],95) if timing[m] and label=='all' else None))
    csvwrite(D/'batteries.csv',rows);csvwrite(D/'receipts.csv',laps);csvwrite(D/'summary.csv',summary)
    issues=[]
    for site in SITES:
        ref={r['mode']:r for r in rows if r['site']==site}
        x=ref.pop('5B_full')
        if not x['eligible']:issues.append([site,'5B_ineligible'])
        for k,b in ref.items():
            if not b['eligible']:
                if k in ('5B_entry','latent_mean','sensors','M1_WAM_Full17f_full'):issues.append([site,k,'no_comparable_gain'])
                continue
            if x['eligible'] and x['rate']<=b['rate']:issues.append([site,k,'no_positive_rate_difference'])
            if x['gap']<b['gap']:issues.append([site,k,'lower_clearance'])
            if x['warn']>b['warn']:issues.append([site,k,'more_tension_warning_ticks'])
    verdict=dict(pilot_pass=not issues,issues=issues,strict_unseen=False)
    (D/'gate.json').write_text(json.dumps(verdict,indent=2))
    print([q for q in summary if q['group']=='all'],verdict)
if __name__=='__main__':main()
