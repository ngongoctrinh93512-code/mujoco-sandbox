"""Five matched actions per task at the same 55% observation. Freeze actor before accessing later rollouts."""
import csv,os,json,sys,hashlib,itertools
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path('base').resolve()))
from fit83 import check,pair,read,save,ridge
from pilot83 import predict
from branch86 import branch86
old=Path(os.getenv('E85','../E85'))
jobs=[x['case'] for x in csv.DictReader(open(old/'base/run/jobs.csv'))]
assert len(set(jobs))==48
train,hold=jobs[:30],jobs[30:]
kinds=['meter','still','video']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def csvout(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in rows for k in x)))
        w.writeheader();w.writerows(rows)
def verify(i,group):
    assert len(group)==5
    for a,r in enumerate(group):
        assert r['case']==i
        check(r)
        if 'judge85' in r:assert r['metrics']['finished']==r['judge85']['accepted']
        if r['decisions']:assert [e['a'] for e in r['decisions']]==[1,a]
        else:assert not r['metrics']['finished']
    return Counter(branch86(x,y) for x,y in itertools.combinations(group,2))
def fit(data,kind):
    z=[];a=[];y=[]
    for i,(state,utility) in data.items():
        if state is None:continue
        z.extend([state]*5);a.extend(range(5));y.extend(utility-utility.mean())
    coef=np.zeros((5,24));coef[1,0]=1.
    return {'variant':kind,'0':dict(center=[0.]*23,scale=[1.]*23,coef=coef.tolist()),'1':ridge(np.array(z),np.array(a),np.array(y),kind)}
def training(export=False):
    summary=[];data={};lags=Counter()
    meter={r['path']:r for host in (14,16) for r in read('base/reach86%d.json'%host)}
    prior={(r['case'],r['arm']):r for r in csv.DictReader(open(old/'episodes.csv'))}
    assert len(meter)==120
    for i in train:
        group=[]
        for a in range(5):
            arm='p1'+str(a);f=i+'_'+arm+'.json'
            p=Path('base/reach86')/f
            if p.exists():ref=meter[f]
            else:p=old/'base/train85'/f;ref=prior[i,arm]
            assert sha(p)==ref['sha']
            r=read(p);group.append(r)
            m=r['metrics'];j=r['judge85']
            assert r['arm']==arm and abs(m['wh']-float(ref['wh']))<1e-8
            summary.append(dict(case=i,a=a,sha=sha(p),score=check(r),wh=m['wh'],seconds=m['seconds'],finished=m['finished'],failure=m['failure'],low=m['low'],peak=j.get('peak'),impact=j.get('impact'),support=j.get('support'),tension=j.get('tension')))
        lags.update(verify(i,group))
        events=group[0]['decisions']
        data[i]=(events[-1]['z'] if events else None,np.array([check(q) for q in group]))
    U=np.stack([u for z,u in data.values()])
    rule=int(np.argmax(U.mean(0)))
    if export:
        csvout('train86',summary)
        print('matched',lags,'selected',rule,'values',U.mean(0),'best per mission',Counter(np.argmax(u) for z,u in data.values() if z))
        save(Path('fixed86.json'),dict(fixed=rule,utilities=U.mean(0).tolist(),training=train))
        for k in kinds:save(Path(k+'86.json'),fit(data,k))
        save(Path('verify86.json'),[[i,'video86','../video86.json','run','proof86'] for i in hold])
    return data
if __name__=='__main__':training(True)

