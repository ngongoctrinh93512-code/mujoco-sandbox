import csv
from pathlib import Path
def read(p):return list(csv.DictReader(open(p+'.csv')))
data=read('events99')
bykey={r['key']:r for r in data}
assert len(bykey)==len(data)==666 and min(float(v['begin']) for v in data)==0
methods=['dem','body','central','wide','past']
def old(r):return (float(r['finished']),int(r['seq']))
def predict(lst,case):
    t=min(float(r['begin']) for r in lst if r['case']==case)
    s=max((r for r in lst if float(r['finished'])<t),key=old)
    return s['key'],[float(s[m] or s['dem']) for m in methods],t-float(s['finished'])
for p in ('prediction99','days99'):
    comparisons=read(p)
    assert len(comparisons)==(48 if p=='prediction99' else 96)
    for r in comparisons:
        i=r['case']
        cut=min(float(b['begin']) for b in data if b['case']==i)
        src,vals,dt=predict(data,i)
        assert src==r['source'] and dt>0,(src,r['source'],i)
        changed=[dict(b,**{m:'99999' for m in methods}) if float(b['finished'])>=cut else b for b in data]
        assert predict(changed,i)==(src,vals,dt)
        if p=='prediction99':
            assert all(abs(z-float(r[m]))<1.e-7 for m,z in zip(methods,vals))
        else:
            assert vals[:3]==[float(r[m]) for m in ('dem','last_body','last_echo')]
    print(p,len(comparisons),'OK')
