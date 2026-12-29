"""Check 100 matched exploration inputs and all causal prefixes against E83."""
from pathlib import Path
import csv,sys,json,numpy as np
sys.path.insert(0,str(Path('base').resolve()))
from fit83 import exploration_pair,read
def old(i,arm):
    return read(Path('../E83/learn')/(i+'_'+arm+'.json'))
rows=[]
for r in csv.DictReader(open('episodes.csv')):
    i=r['case'];arm=r['arm']
    if i not in read('weights/matched.json')['train']:continue
    q=read('base/train85/'+i+'_'+arm+'.json');z=old(i,arm)
    assert q['spec']==z['spec'] and q['initial_hash']==z['initial_hash']
    assert len(q['decisions'])==len(z['decisions'])
    for a,b in zip(q['decisions'],z['decisions']):
        for key in a:
            if key=='prior':assert abs(a[key]-b[key])<1e-9
            else:assert a[key]==b[key]
    ch=q['judge85']['changes']
    first=next((k for k,(a,b) in enumerate(zip(q['log'],z['log'])) if a[2:]!=b[2:]),None)
    if not ch:
        assert abs(q['metrics']['wh']-z['metrics']['wh'])<1.e-8
        import copy
        other=copy.deepcopy(z)
        other['metrics']['wh']=q['metrics']['wh']
        exploration_pair(q,other)
    else:
        assert q['decisions'][-1]['clock']<ch[0][0]
        assert q['track'][:int(ch[0][0])]==z['track'][:int(ch[0][0])]
        assert first is None or first*.25+1.e-5>=ch[0][0]
    m=q['metrics'];n=z['metrics']
    rows.append(dict(case=i,arm=arm,change=ch[0][1] if ch else '',whole=bool(n['finished'] and m['finished']),old=n['failure'],new=m['failure'],delta_wh=m['wh']-n['wh'],delta_sec=m['seconds']-n['seconds'],delta_reward=q['score']['undiscounted_return']-z['score']['undiscounted_return']))
assert len(rows)==100
with open('matched85.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('matched',len(rows),'both',sum(r['whole'] for r in rows),'affected',sum(bool(r['change']) for r in rows))
