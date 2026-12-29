"""Sensitivity only. Never choose a policy, fee, or a subset from these returns."""
from cmdp_finance import BASE,REF_WH
from cmdp_report import csvwrite
from pathlib import Path
import json,csv,sys
# reserve the original baseline. Other rows are separate conditional cases.
def cases():
    with open('cmdp_real/turnaround.csv',encoding='utf-8-sig') as f:
        gaps={r['group']:float(r['changed_s_p50']) for r in csv.DictReader(f) if r['rule']=='work'}
    return [
        ('V5_single_port',120.,540.,18.66),
        ('V5_fast_port',120.,480.,18.66),
        ('V5_parallel',120.,0.,18.66),
        ('B3_only_fixed',120.,540.,8.+10000/3760),
        ('V5_yu_ground_clock',gaps['yu'],0.,18.66),
        ('V5_peer_ground_clock',gaps['other'],0.,18.66),
        ('B3_yu_ground_clock',gaps['yu'],0.,8.+10000/3760),
        ('B3_peer_ground_clock',gaps['other'],0.,8.+10000/3760)]
def costs(row,ground,port,fixed):
    duration=max(row['seconds']+ground,port*row['wh']/REF_WH)
    profit=row['kg']*BASE.fare_t/1000.-fixed-duration*BASE.wage_h/3600
    return duration,profit
def read(folder):
    models={}
    for p in sorted(Path(folder).glob('*.json')):
        if not p.name.startswith(('A00','DIKOU')):continue
        row=json.loads(p.read_text())
        models.setdefault(row['mode'],{})[row['site']]=row
    return models
def valid(row):
    return bool(row['success'] and row['safe_pass'] and row['soc']>=15. and row['swing']<28.
        and row['clearance']>=3. and not row['true_phys_collision'] and row['violations']==0)
def audit(folder):
    models=read(folder)
    dest=Path(folder)
    sites=sorted(next(iter(models.values())))
    assert len(models)==6 and all(sorted(u)==sites for u in models.values())
    assert len(sites) in (1,4)
    for site in sites:
        same=[(u[site]['initial'],u[site]['conditions'],u[site]['physics']) for u in models.values()]
        assert all(w==same[0] for w in same)
    table=[]
    for scenario,ground,port,fixed in cases():
        for group in (['all','known','external'] if len(sites)==4 else ['long']):
            cur=[]
            for method,data in models.items():
                rows=[row for site,row in data.items() if group in ('all','long') or (group=='known')==site.startswith('A')]
                sec=net=0.
                for row in rows:
                    a,b=costs(row,ground,port,fixed)
                    sec+=a;net+=b
                    if scenario=='V5_single_port':
                        assert abs(3600*b/a-row['finance']['bottleneck']['rate'])<1e-6
                complete=all(map(valid,rows))
                cur.append(dict(scenario=scenario,ground=ground,recharge_ref=port,fixed=fixed,group=group,
                    method=method,n=len(rows),passed=sum(map(valid,rows)),total_kg=sum(v['kg'] for v in rows),
                    total_s=sec,eligible_rate=3600*net/sec if complete else None))
            for r in cur:
                if r['eligible_rate'] is None:r['rank']=None
                else:r['rank']=1+sum(t['eligible_rate'] is not None and t['eligible_rate']>r['eligible_rate']+1e-8 for t in cur)
            table.extend(cur)
    csvwrite(dest/'accounting_cases.csv',table)
    for v in table:
        if v['method']=='5B_full' and v['group'] in ('all','long'):
            print(v['scenario'],v['passed'],v['rank'],v['eligible_rate'])
if __name__=='__main__':audit(sys.argv[1])

