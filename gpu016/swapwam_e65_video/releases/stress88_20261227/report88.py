import csv,hashlib,json
from pathlib import Path
from statistics import mean,median
def read(path):return list(csv.DictReader(open(path)))
def write(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
rows=sum([read('base/stress88audit'+str(n)+'.csv') for n in [14,16]],[])
assert len(rows)==len({(a['case'],a['arm'])for a in rows})==72
for q in rows:
    f=Path('base/stress88runs')/(q['case']+'_'+q['arm']+'.json');assert hashlib.sha256(f.read_bytes()).hexdigest()==q['sha']
    r=json.loads(f.read_text());assert str(r['metrics']['finished'])==q['finished'] and str(r['judge85']['accepted'])==q['valid']
    assert q['same_pre']=='True'
    if q['finished']=='True':
        assert q['receipt']==q['valid']==q['landed']=='True' and float(q['last2s_max_kg'])<32 and int(q['contact_ticks'])==151 and float(q['dwell'])>=8.8
    else:assert q['receipt']=='False'
summary=[]
for arm in ['baselo88','biaslo88','basehi88','biashi88']:
    g=[v for v in rows if v['arm']==arm];assert len(g)==18
    t=[v for v in g if v['finished']=='True']
    a=dict(arm=arm,n=len(g),ok=len(t),err=len(g)-len(t),valid=sum(x['valid']=='True' for x in g),touched=sum(bool(x['first_touch']) for x in g),low_min=min(float(x['low_s']) for x in t),max_tension=max(float(x['final_peak_kg']) for x in t),min_support=min(float(x['final_min_support']) for x in t))
    for k in ('triggered','changed','extra_gate'):a[k]=sum(x[k]=='True' for x in g)
    for k in ('score','impact','peak_support_ratio','wh','seconds'):
        vals=[float(x[k]) for x in (t if k in ('wh','seconds') else g) if x[k]!='']
        a[k]=mean(vals);a[k+'_max']=max(vals)
    print(arm,a);summary.append(a)
write('summary88.csv',summary);write('all88.csv',rows)
print([(q['case'],q['arm'],q['error'],q['extra_gate'])for q in rows if q['error'] or q['triggered']=='True'])
