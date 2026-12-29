"""Recompute the two distinct panels and verify all policy actions before pairing."""
from pathlib import Path
import sys,numpy as np,json,csv,os
from collections import Counter
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
from pilot83 import predict
from fit83 import pair
read=lambda p:json.loads(Path(p).read_text())
def collect(kind,n):
    a=[z for host in ('14','16') for z in read(f'base/{kind}{host}.json')]
    m={(z['case'],z['arm']):z for z in a}
    if n:assert len(a)==len(m)==n
    return m
def write(name,rows):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
m=collect('legacy',64)
for x in m.values():assert not x['diff']
def log(i,k):
    return read(root/('extra' if k in ('back','bend') else 'test')/(i+'_'+k+'.json'))
orig={};height={}
for i,k in m:
    if k!='fast':continue
    x=log(i,'video');code=''.join(str(j['a']) for j in x['decisions'])
    arm={'':'fast','11':'fast','13':'bend','10':'back'}[code]
    assert pair(x,log(i,arm)) is None
    orig[i]=arm
    height[i]='bend' if x['decisions'] and x['decisions'][1]['z'][1]>117.63665 else 'fast'
rows=[]
def scores(pool,group,methods):
    for l,r in [('video','fast'),('video','bend'),('video','height'),('video','meter'),('still','fast'),('meter','fast'),('bend','fast'),('video','keep')]:
        if l not in methods or r not in methods:continue
        x=[(pool[i,k],pool[i,methods[r][i]]) for i,k in methods[l].items()]
        y=[(a,b) for a,b in x if not a['failed'] and not b['failed']]
        assert all(a['kg']==b['kg'] for a,b in x)
        d=dict(group=group,arm=l,ref=r,n=len(x),left=sum(not a['failed'] for a,b in x),right=sum(not b['failed'] for a,b in x),common=len(y))
        rng=np.random.default_rng(8401);idx=rng.integers(len(y),size=(20000,len(y)))
        for k in ['wh','sec','prewh','waitwh','lowerwh','holdwh','afterwh','pres','waits','lowers','holds','afters','impact','peak']:
            v=np.array([a[k]-b[k] for a,b in y])
            d[k]=float(v.mean())
            if k in ('wh','sec'):
                d[k+'_lo'],d[k+'_hi']=np.percentile(v[idx].mean(axis=1),[2.5,97.5])
                d[k+'_pct']=100*v.sum()/sum(b[k] for a,b in y)
                d[k+'_wins']=sum(v< -1e-7);d[k+'_loss']=sum(v>1e-7)
        assert abs(sum(d[k+'wh'] for k in ('pre','wait','lower','hold','after'))-d['wh'])<1e-7
        rows.append(d)
        if l=='video':print(group,l,r,d['left'],d['right'],*[round(d[k],3) for k in ('wh','wh_lo','wh_hi','sec','prewh','waitwh','lowerwh','holdwh','afterwh')])
meth={k:{i:k for i in orig} for k in ('keep','fast','bend')}
meth.update(video=orig,height=height)
scores(m,'original',meth)
def audit(data,tag):
    good=[r for r in data.values() if not r['failed']]
    print(tag,len(good),'timeout',sum(r['timeout'] for r in good),'wait>=7',sum(r['calm_timeout'] for r in good),'minsupp',min(r['min_support'] for r in good),'kgmax',max(r['max_load'] for r in good),'impact',max(r['impact'] for r in good))
    invalid=[(v['case'],v['arm']) for v in good if not(v['half'] and v['slack'] and v['min_support']>=.5 and v['max_load']<32)]
    if tag=='extra':
        assert invalid==[('R5756027654','fast')]
    else:assert not invalid,invalid
    lines=[]
    for (i,k),v in data.items():
        if not v['failed'] and (i,k) not in invalid:
            assert v['half'][0]<v['unlink'][0] and v['slack'][0]<v['unlink'][0]
        a={t:q for t,q in v.items() if t not in ('diff','z','events','changes','cmd','sha') and not isinstance(q,list)}
        for key in ['arrive','descend','touch','dwell','half','full','slack','unlink']:
            vector=v.get(key)
            a[key]=vector[0] if vector else None
        for key in ('h','vz','vxy','angle'):
            a[key]=v['arrive'][{'h':2,'vz':3,'vxy':4,'angle':7}[key]] if v.get('arrive') else None
        a['supported']=int(not v['failed'] and (i,k) not in invalid);a['video']=int(orig.get(i)==k);lines.append(a)
    lines.sort(key=lambda v:bool(v['failed']))
    write(tag,lines)
audit(m,'baseline')
if Path('base/forward16.json').exists():
    more=collect('forward',24)
    audit(more,'extra')
    combo={**m,**more};weights=read('chrono/weights.json')
    methods={k:{} for k in ('fast','bend','video','still','meter')}
    chron=read('chrono/choices.json')
    assert [z['case'] for z in chron]==weights['test'] and not set(weights['test'])&set(weights['learn'])
    for z in chron:
        i=z['case'];l=combo[i,'fast'];r=combo[i,'bend']
        assert l['z']==r['z'] and z['rise']==170 and l['cmd']==[1,1] and r['cmd']==[1,3]
        if i not in orig:
            pa=read(f'base/forward/{i}_fast.json');pb=read(f'base/forward/{i}_bend.json')
            assert pair(pa,pb)==pa['decisions'][1]['step']
            for q in (pa,pb):
                match=combo[i,q['arm']]
                assert [d['z'] for d in q['decisions']]==match['z']
                assert q['metrics']['wh']==match['wh'] and q['metrics']['seconds']==match['sec']
        for k in methods:
            if k in weights['models']:
                code=''.join(str(np.argmax(predict(weights['models'][k],j,v))) for j,v in enumerate(l['z']))
                assert z[k]==code
            methods[k][i]={'11':'fast','13':'bend'}[z[k]]
    from copy import deepcopy
    screened=deepcopy(combo)
    screened['R5756027654','fast']['failed']='no_support_before_unlink'
    scores(screened,'later_screened',methods)
    results=[]
    for k,cases in methods.items():
        vals=[combo[i,arm] for i,arm in cases.items()]
        a=dict(policy=k,n=len(vals),bend=sum(a=='bend' for a in cases.values()),wh=np.mean([v['wh'] for v in vals]),sec=np.mean([v['sec'] for v in vals]),timers=sum(r['timeout'] for r in vals))
        results.append(a)
    print('legacy endpoint, superseded')
if Path('base/guard8416.json').exists():
    sel={k:v for h in ('14','16') for k,v in read('base/selection'+h+'.json').items()}
    g=collect('guard84',None)
    assert len(sel)==64 and set(g)=={tuple(k[:-5].split('_')) for k,v in sel.items() if v not in ('standard','failed_before_gate')}
    print(Counter(sel.values()))
    adj={**m,**g}
    for (i,k),z in g.items():
        assert z['z']==m[i,k]['z']
        tag=sel[i+'_'+k+'.json']
        if tag=='control':assert not z['diff'] and not z['changes']
        if tag in ('near','halt'):assert z['changes'][0][1]==tag
    audit(adj,'guarded')
    scores(adj,'guard',meth)

if Path('base/repair8416.json').exists():
    choose={k:v for h in ('14','16') for k,v in read('base/choose'+h+'.json').items()}
    repairs=collect('repair84',None)
    stress=repairs.pop(('R5756027654','keep'))
    needed={tuple(k[:-5].split('_')) for k,v in choose.items() if v!='standard'}|{tuple(k[:-5].split('_')) for k,v in sel.items() if v=='halt'}
    assert set(repairs)==needed
    print('repair',Counter(choose.values()),'stress',stress['failed'])
    final={**combo,**g,**repairs}
    for key,v in final.items():
        if v is combo[key]:continue
        assert v['cmd']==combo[key]['cmd'] and v['z']==combo[key]['z']
        assert v['arrive']==combo[key]['arrive'] and v['descend']==combo[key]['descend']
        if v['changes']:assert v['changes'][0][0]>=v['descend'][0]
    audit(final,'verified')
    scores(final,'fixed',meth);scores(final,'later_fixed',methods)
    for n,opts in [('familiar',meth),('later',methods)]:
        results=[]
        for k,cases in opts.items():
            vals=[final[i,arm] for i,arm in cases.items()]
            valid=[v for v in vals if not v['failed']]
            a=dict(policy=k,n=len(vals),completed=len(valid),bend=sum(a=='bend' for a in cases.values()),wh=np.mean([v['wh'] for v in valid]),sec=np.mean([v['sec'] for v in valid]),long=sum(r['timeout'] for r in valid))
            results.append(a)
        write(n,results)
write('comparisons',rows)
