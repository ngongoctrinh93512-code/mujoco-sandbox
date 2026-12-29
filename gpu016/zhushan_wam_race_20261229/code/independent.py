"""Independent integer-cent summation from raw records, separate from the pandas score files."""
from pathlib import Path
import csv,json
def read(path):return json.loads(Path(path).read_text())
manifest=read('code/confirm.json')
policies=manifest['policies'];K=manifest['keys']
six={x[0] for x in K if x[1]==5}
assert len(K)==72 and len(six)==6
def pair(s,b,i,j,r):
    if i==j:return 0,0
    def row(u):
        path='raw/confirm/%s_%s_%s.json'%(s,b,u) if not r else 'raw/pairs/%s_%s_%s_%s.json'%(s,b,u,r)
        return read(path)
    x=row(i);y=row(j)
    assert x['seed']==y['seed'] and x['site']==y['site']==s
    return round(100*x['net_yuan_per_h_schemeA'])-round(100*y['net_yuan_per_h_schemeA']),int(x['safe_pass'])-int(y['safe_pass'])
n=0
for v in csv.DictReader(open('results/pooled.csv')):
    c=30 if v['scope']=='six' else 72
    a=policies[v['second']]
    gaps=[];ok=0
    for r in range(7):
        rows=[pair(s,b,u,w,r) for (s,b),u,w in zip(K,policies['5B_full'],a) if c==72 or s in six]
        assert len(rows)==c
        gaps.append(sum(j for j,_ in rows))
        ok+=sum(k for _,k in rows)
    assert abs(sum(gaps)/(700*c)-float(v['avg']))<1.e-10 and ok==int(v['safe_change'])
    assert sum(g>0 for g in gaps)==int(v['won'])
    assert sum(g<0 for g in gaps)==int(v['lost'])
    n+=1
assert n==20
print('PASS all 20 pooled comparisons from raw responses in integer cents')

