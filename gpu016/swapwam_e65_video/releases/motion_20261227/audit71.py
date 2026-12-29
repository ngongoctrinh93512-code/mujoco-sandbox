"""Recalculate all group metrics, eligibility and paired differences from the release CSVs."""
import os,sys,csv,json,math
from pathlib import Path
from collections import Counter
here=Path(__file__).resolve().parent
base=here.parent/'E70'
if not (base/'audit70.py').is_file():base=Path('/data/swapwam_e65_video/releases/clearance_20261227')
sys.path.insert(0,str(base))
from audit70 import statistics,yes,matches,rows
os.chdir(here)
if not __debug__:raise RuntimeError("Requires assertions")
def audit():
    f,p,s,h=map(rows,['flights','phases','summary','pairs'])
    assert len(f)==len(set((x['arm'],x['rid']) for x in f))==222
    assert len(h)==126
    tests={};checked=0
    for tag,src,n,total in [('speed','damped',43,190),('gentle','guided',53,151),('rise','guided',10,29),('crest','guided',10,29),('syncz','speed',10,47)]:
        a={x['rid']:x for x in f if x['arm']==tag}
        b={x['rid']:x for x in f if x['arm']==src and x['rid'] in a}
        assert len(a)==len(b)==n and sum(int(x['orders']) for x in a.values())==total
        both={i for i in a if yes(a[i]['completed']) and yes(b[i]['completed'])}
        z={x['rid']:x for x in h if x['test']==tag}
        assert set(z)==set(a)
        for i,x in a.items():
            assert all(x[k]==b[i][k] for k in ['orders','route','real_seconds','real_end','over100'])
            assert int(float(x['pre']))>10 and yes(z[i]['common'])==(i in both)
            if i in both:
                matches(b[i],dict(kg=float(x['kg'])))
                matches(z[i],dict(dwh=float(x['wh'])-float(b[i]['wh']),dseconds=float(x['seconds'])-float(b[i]['seconds'])))
            else:assert not z[i]['dwh'] and not z[i]['dseconds']
        prior={i for i in a if yes(a[i]['prior'])}
        for group,ids in dict(all=set(a),prior=prior,new=set(a)-prior,common=both,within100={i for i in a if not yes(a[i]['over100'])}).items():
            if not ids:continue
            for arm,pool in [(tag,a),(src,b)]:
                v,=[x for x in s if (x['test'],x['group'],x['arm'])==(tag,group,arm)]
                r=[pool[i] for i in sorted(ids)]
                m=statistics(r,[x for x in p if x['arm']==arm]);m['seconds']=m.pop('sec')
                matches(v,m);checked+=1
                assert json.loads(v['failures'])==dict(Counter(x['reason'] for x in r if x['reason']))
                if group!='all' or arm!=tag:continue
                checks=dict(complete=m['done']==n,delivered=m['delivered']==total,cycles=m['next_n']==m['next_expected'],wape=m['wape']<=10,mae=m['mae']<=5,p90=m['p90']<=10,next_mae=m['next_mae']<=3,no_missed_low=m['miss']==m['unknown']==0,low_cases=m['low']>0,
                  contact_coverage=r[0]['route']=='long' and all(not yes(x['touch']) and not yes(x['heavy_low']) and float(x['min_clear'])>0 for x in r),
                  full_sample=n>10,independent_holdout=False)
                tests[tag]=dict(n=n,checks=checks,failed=[k for k,v in checks.items() if not v])
    assert checked==len(s)
    return dict(ready_for_formal_rl=False,public_deploy=False,summary_rows=checked,tests=tests)
if __name__=='__main__':
    q=audit();path=Path('gate71.json')
    if sys.argv[1:]==['--write']:path.write_text(json.dumps(q,indent=2)+'\n')
    assert q==json.loads(path.read_text())
    print('PASS: summary rows',q['summary_rows'],'formal RL',q['ready_for_formal_rl'])
