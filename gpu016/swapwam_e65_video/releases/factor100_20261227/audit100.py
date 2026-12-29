"""Outcome denominators and common sets. Replay failures must match original physics."""
from pathlib import Path
import numpy as np,hashlib,json,csv
def save(p,rows):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
cases=list(csv.DictReader(open('cases100.csv')))
names=list(dict.fromkeys(r['case'] for r in cases))
d={(r['case'],r['arm']):r for r in cases}
arms=['joint','surface','nav','double']
assert len(names)==48 and len(d)==len(cases)==192
comm=[];failure=[];outcomes=[]
for label,group in [('all',names),('eligible',[i for i in names if int(d[i,'joint']['both_eligible'])]),('late',[i for i in names if d[i,'joint']['group']=='late'])]:
    for arm in arms:
        g=[d[i,arm] for i in group]
        fail=[r['failure'] for r in g if not int(r['ok'])]
        outcomes.append(dict(group=label,arm=arm,n=len(g),ok=len(g)-len(fail),failed=len(fail),score=np.mean([float(r['score']) for r in g]),**{u:fail.count(u) for u in sorted(set(fail))}))
    for scope,options in [('four',arms),('coordinated',['joint','surface','double'])]:
        ids=[i for i in group if all(int(d[i,k]['ok']) for k in options)]
        if not ids:continue
        for arm in options:
            record=dict(group=label,scope=scope,arm=arm,n=len(ids))
            for k in 'hook_mae z_mae z20_mae v_mae vz_mae duration_mae pp_mae initial_t_mae final_t_mae wh before_wh flight_wh post_wh loaded_wh hook_time seconds mean100 max_angle clear_sample'.split():
                record[k]=np.mean([float(d[i,arm][k]) for i in ids])
            comm.append(record)
save('common100.csv',comm);save('outcomes100.csv',outcomes)
for v in outcomes[:4]:print(v)
if Path('base/fail100').is_dir():
    for r in cases:
        if int(r['ok']) or r['arm']=='joint':continue
        file=r['case']+'_'+r['arm']+'.json'
        p=Path('base/runs100')/file
        x=json.loads((Path('base/fail100')/file).read_text())
        assert x['sha']==hashlib.sha256(p.read_bytes()).hexdigest() and x['failure']==r['failure']
        if x['failure']=='return_clearance':assert x['cruise_min']<.5 or x['contact']
        if x['failure']=='approach_clearance':assert x['approach_min']<.5 or x['contact']
        failure.append(x)
    assert len(failure)==sum(r['failed'] for r in outcomes[1:4])
    save('failures100.csv',failure)
    for key in sorted(set(q['failure'] for q in failure)):
        group=[q for q in failure if q['failure']==key]
        print(key,len(group),'sight',sum(q['sight'] for q in group),'contact',sum(q['contact'] for q in group),'tip XY, height error, local rise',*[round(float(np.median([q[k] for q in group])),3) for k in ('tip_xy','target_error','local_rise')])
