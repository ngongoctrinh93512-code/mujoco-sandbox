"""10 Hz, non-interpolated holdout gates, outcomes and pairwise audits."""
from summ85 import *
import os
from collections import Counter
old=Path(os.environ.get('E85','../E85'))
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
ids=[r['case'] for r in read(old/'choices.json')]
targets={(r['case'],r['gate']):r for r in csv.DictReader(open('approach/stages.csv')) if r['arm']=='keep' and r['smooth']=='False'}
def summary(arms):
    groups={};gates=[];stats=[];notes=[];edited=[]
    for arm,folder in arms:
        db={q['case']:q for q in inputs('time87_'+folder) if q['arm']==arm}
        assert len(db)==len(ids)==18
        groups[arm]={i:db[i] for i in ids}
        for i in ids:
            q=db[i];home=old if folder in ('control','budget') else Path('.')
            file=home/'base'/folder/q['path'];assert sha(file)==q['sha']
            r=read(file);check(r);m=r['metrics'];assert q['moves']=='00' and q['success']==m['finished']==r['judge85']['accepted']
            if arm!='keep':
                b=read(old/'base'/'control'/(i+'_keep.json'));assert b['spec']==r['spec'] and b['records'][:2]==r['records'][:2] and b['initial_hash']==r['initial_hash']
            if arm in ('lower','bias'):
                b=read('base/early87/'+i+'_ramp.json')
                changes=[v for v in r['seating'] if v[5]>0]
                if not changes:assert pair(r,b) is None
                else:
                    start=changes[0][0]/10
                    assert all(a==c for a,c in zip(r['log'],b['log']) if a[0]*.25<start-1.e-6)
                    edited.append(dict(case=i,arm=arm,trigger=start,maxtrim=max(v[5] for v in changes),confirmed=any(v[6] for v in changes),success=q['success']))
            notes.append(dict(case=i,arm=arm,finished=q['success'],failure=m['failure'],score=check(r),wh=m['wh'],seconds=m['seconds'],edits=len(r.get('ramp',[])),changes=str(r['judge85']['changes'])))
            if not q['success']:continue
            assert q['detected']==1
            for g,e in q['early'].items():
                act=targets[i,'m'+g]
                line=dict(case=i,arm=arm,gate=int(g),swing=e[-1])
                for p,a in zip('tvz',e[:3]):
                    y=float(act[p+'_real']);line.update({p:a,p+'_real':y,p+'_bias':a-y,p+'_mae':abs(a-y)})
                gates.append(line)
        for g in (2,5,10,20,40,80,140,200):
            z=[r for r in gates if r['arm']==arm and r['gate']==g]
            stats.append(dict(arm=arm,gate=g,n=len(z),**{k:np.mean([r[k] for r in z]) for k in z[0] if k not in ('arm','gate','case')}))
    if edited:dump('corrected87',edited)
    dump('status87',notes);dump('early87_cases',gates);dump('early87_summary',stats)
    pairs=[(a,b) for a,b in [('budget','keep'),('ramp','keep'),('rampcap','budget'),('rampcap','keep'),('lower','keep'),('lower','ramp'),('lower','rampcap'),('bias','keep'),('bias','rampcap'),('bias','budget')] if a in groups and b in groups]
    analyse('motion87',groups,pairs)
    print('changes',edited)
    print('failed',[(q['case'],q['arm'],q['failure']) for q in notes if q['failure']])
    for group in groups:
        print(group,'avg utility',np.mean([r['score'] for r in notes if r['arm']==group]))
    return groups
if __name__=='__main__':
    arms=[('keep','control'),('budget','budget'),('ramp','early87'),('rampcap','early87')]
    if '--pre' not in sys.argv:arms.append(('lower','seat87runs'))
    if '--bias' in sys.argv:arms.append(('bias','bias87runs'))
    summary(arms)

