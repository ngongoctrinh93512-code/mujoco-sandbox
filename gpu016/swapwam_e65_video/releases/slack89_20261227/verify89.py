"""Matched comparison, no access to simulator rollout during decision making."""
from trial89 import *
import os
e85=Path(os.getenv('E85','../E85'));e87=Path(os.getenv('E87','../E87'))
def get(folder):return sum([list(csv.DictReader(open(str(folder)+str(id)+'.csv'))) for id in (14,16)],[])
audit=get('base/slack89audit')
signatures={r['sha'] for r in audit}
assert len(audit)==len(signatures)==36
assert all(a['finished']==a['valid']==a['receipt']==a['landed']=='True' and int(a['contact_ticks'])==151 and float(a['last2s_max_kg'])<32 and float(a['final_min_support'])>.5 for a in audit)
def source(r):
    arm=r['arm']
    return {'keep':e85/'base/control','budget':e85/'base/budget','rampcap':e87/'base/early87','bias':e87/'base/bias87runs'}.get(arm,Path('base/slack89runs'))/(r['case']+'_'+arm+'.json')
for r in sim:
    assert hashlib.sha256(source(r).read_bytes()).hexdigest()==r['sha']
    if r['arm'].endswith('89'):assert r['sha'] in signatures
    metrics=read(source(r))['metrics']
    r.update(seconds=metrics['seconds'],wh=metrics['wh'])
assert {r['case'] for r in read(e85/'choices.json')}==ids
for v in list(ref.values()):
    z=next(z for z in csv.DictReader(open('truth81.csv')) if z['case']==v['case'])
    assert abs(float(z['d'])-v['event'])<1.e-6
allq={(a['case'],a['arm']):a for a in sim}
matched_err={(a['case'],a['arm']):a for a in pairs}
rebound={a['case'] for a in matched if a['arm']=='real' and a['rebound']}
g=np.random.default_rng(89)
comparison=[]
for a in ['short89','long89']:
    for sample in ['all','no_rebound','rebound']:
        cases=sorted(t for t in ids if sample=='all' or ((t in rebound)==(sample=='rebound')))
        s=g.integers(len(cases),size=(20000,len(cases)))
        for k in ['after_z_mae','after_kg_mae','after_vz_mae','after_v_mae','wh','seconds']:
            q=allq if k in ('wh','seconds') else matched_err
            def v(arm):return np.array([q[t,arm][k] for t in cases])
            d=v(a)-v('keep')
            l,h=np.quantile(d[s].mean(axis=1),[.025,.975])
            comparison.append(dict(arm=a,sample=sample,n=len(cases),key=k,baseline=v('keep').mean(),candidate=v(a).mean(),change=d.mean(),lower=l,upper=h,smaller=sum(d<-1.e-6),larger=sum(d>1.e-6)))
write('delta89.csv',comparison)
print('timer distribution',sorted(set(r['delay'] for r in real)))
print('real flights',len(set(r['case'] for r in real)),len(real),'first scenarios',len(ids),'rebound',len(rebound))
