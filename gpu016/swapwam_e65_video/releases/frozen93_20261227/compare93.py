"""Frozen choices against equal-information rules. No result-dependent denominators for safety or utility."""
import numpy as np
from pathlib import Path
import sys,os,csv,json,hashlib,itertools
from collections import Counter
def f(n):return Path(os.environ.get('E'+str(n),'../E'+str(n)))
sys.path[:0]=[str(f(86)/'base'),str(f(86))]
from fit83 import read,check,pair
from branch86 import branch86
from pilot83 import predict
def table(p):return list(csv.DictReader(open(p)))
def save(name,data):
    with open(name+'.csv','w',newline='') as z:
        w=csv.DictWriter(z,fieldnames=list(dict.fromkeys(k for r in data for k in r)));w.writeheader();w.writerows(data)
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
ids=[r['case'] for r in read(f(85)/'choices.json')]
assert len(set(ids))==18
truth={t['case']:t for t in table(f(85)/'truth81.csv')}
ref={t['case']:np.array(t['trace'],float) for t in read(f(89)/'windows89.json') if t['leg']==1}
earlier={(t['case'],t['method']):t for t in table(f(86)/'test86_cases.csv')}
rows=read('base/audit9314.json')+read('base/audit9316.json')
reports={(q['case'],q['arm']):q for q in rows}
assert len(rows)==len(reports)==126
actors={k:read(f(86)/(k+'86.json')) for k in ['video','meter','still']}
assert hashfile(f(86)/'video86.json')=='064279a6dad25969cab1b5cc5e845b77128f684ad3dba90162495349e5c7a497'
trained=read(f(86)/'fixed86.json')
assert not set(ids)&set(trained['training'])
arms=['joint','p10','p11','p12','p13','p14','video']
def one(i,arm):
    q=reports[i,arm]
    p=(f(91)/'base/combined91runs' if arm=='joint' else Path('base/frozen93runs'))/q['path']
    assert p.name==i+'_'+arm+'.json' and hashfile(p)==q['sha']==q['release']['sha']
    r=read(p);m=r['metrics']
    assert r['case']==i and r['arm']==arm and abs(check(r)-q['score'])<1.e-8
    assert q['moves']==''.join(str(a['a']) for a in r['decisions'])
    assert q['success']==m['finished']==r['judge85']['accepted']==q['release']['valid']
    assert q['kg']==r['spec']['kg'][0] and q['initial']==r['spec']['initial_soc'] and q['wh']==m['wh'] and q['seconds']==m['seconds']
    out=dict(case=i,arm=arm,code=q['moves'],success=q['success'],failure=m['failure'],low=q['low'],score=q['score'],kg=q['kg'],initial=q['initial'])
    if not q['success']:
        assert not r['receipts']
        return r,out
    a=q['release']
    assert a['receipt'] and a['landed'] and a['contact_ticks']==151 and a['final_min_support']>=.5 and a['dwell']>=8.8 and a['low_s']>=2 and a['last2s_max_kg']<32
    assert abs(sum(q['cost'])-q['wh'])<1e-7
    for k in 'seconds wh mean100 mean20 peak ms_gt10 impact support tension max_angle clear_sample arrival arrival_wh loaded_wh wait desc post_wh duration pp'.split():out[k]=q[k]
    out['unload_wh']=sum(q['cost'][1:4]);out['after_wh']=q['wh']-q['arrival_wh']
    out['old_wh']=float(earlier[i,{'joint':'keep','video':'video'}.get(arm,q['moves'])]['wh'])
    out['calibration_change_wh']=out['wh']-out['old_wh']
    out['low_s']=a['low_s'];out['trigger']=int(q['trim']>0)
    y=truth[i]
    out['duration_mae']=abs(q['duration']-(float(y['d'])-float(y['h'])))
    out['pp_mae']=abs(q['pp']-float(y['pp']))
    for key in ('z','v','vz'):
        out[key+'_mae']=np.mean([abs(q[key+str(x)]-float(y[key+str(x)])) for x in (140,100,60,20,5)])
    out['z20_mae']=abs(q['z20']-float(y['z20']))
    z=np.array(q['near'],float)
    assert z.shape[1]==5 and np.array_equal(z[:,0],ref[i][:len(z),0])
    out['ticks']=len(z)-51
    for n in [70,75,80]:
        if len(z)<51+n:continue
        for j,k in [(1,'h'),(4,'kg')]:
            out[k+str(n)+'_mae']=np.nanmean(abs(z[51:51+n,j]-ref[i][51:51+n,j]))
    return r,out
choices=[];allrows=[];lags=Counter()
for i in ids:
    runs={}
    for a in arms:
        r,o=one(i,a);runs[a]=r;allrows.append(o)
        if a=='joint':assert o['code']=='00'
        else:
            b=runs['joint']
            assert b['spec']==r['spec'] and b['initial_hash']==r['initial_hash'] and b['records'][:2]==r['records'][:2]
            assert pair(r,b)==r['decisions'][0]['step']
            if a!='video':assert a=='p'+o['code']
    for j,k in itertools.combinations(arms[1:6],2):lags[branch86(runs[j],runs[k])]+=1
    v=runs['video'];e=v['decisions'][1]
    picks={n:int(np.argmax(predict(actor,1,e['z']))) for n,actor in actors.items()}
    assert all(int(np.argmax(predict(m,0,v['decisions'][0]['z'])))==1 for m in actors.values())
    k='p1'+str(picks['video']);assert pair(v,runs[k]) is None
    assert all(v[t]==runs[k][t] for t in ('records','decisions','log','metrics','receipts','landings','judge85'))
    assert reports[i,'video']['phys']==reports[i,k]['phys']
    policy=lambda z:int(np.argmax(predict(actors['video'],1,z)))
    choices.append(dict(case=i,**picks,fixed=trained['fixed'],image_age=e['clock']-e['image_time'] if e['image_time']>=0 else None,frames=e['z'][-1],zeroed=policy(e['z'][:14]+[0.]*9),phys=reports[i,k]['phys']))
save('cases93',allrows);save('choices93',choices)
print('same-prefix tests',lags,'predictions',[(k,Counter(c[k] for c in choices)) for k in ['meter','still','video','fixed','zeroed']])
d={(r['case'],r['arm']):r for r in allrows}
for c in choices:
    for k in ['fixed','meter','still','zeroed']:d[c['case'],k]=d[c['case'],'p1'+str(c[k])]
keys=list(dict.fromkeys(k for v in allrows for k in v if k not in ['case','arm','code','kg','initial','success','failure']))
summary=[];delta=[];pairs=[]
for a in arms+['fixed','meter','still','zeroed']:
    data=[d[i,a] for i in ids]
    g=dict(arm=a,n=len(data),ok=sum(r['success'] for r in data),low_count=sum(r['low'] for r in data))
    for k in keys:
        vals=[r[k] for r in data if k in r]
        if vals:g[k]=np.mean(vals)
    g['complete75']=sum('kg75_mae' in r for r in data)
    g['complete80']=sum('kg80_mae' in r for r in data)
    summary.append(g)
    print(a,g['ok'],*[round(float(g[k]),3) for k in ('seconds','wh','mean100','max_angle','z_mae','v_mae','duration_mae','pp_mae')])
for left,right in [('video',a) for a in arms[:-1]+['fixed','meter','still','zeroed']]+[(a,'joint') for a in arms[1:6]]:
    for i in ids:
        x,y=d[i,left],d[i,right]
        delta.append(dict(case=i,left=left,right=right,**{k:x[k]-y[k] for k in keys if k in x and k in y}))
    for k in keys:
        s=[i for i in ids if k in d[i,left] and k in d[i,right]]
        n=len(s)
        if not n:continue
        v=np.array([d[i,left][k]-d[i,right][k] for i in s],float)
        rng=np.random.default_rng(93)
        b=rng.choice(v,(20000,n)).mean(1)
        j=(rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3)).reshape(20000,-1)[:,:n]%n
        h=v[j].mean(1)
        pairs.append(dict(left=left,right=right,key=k,n=n,mean=v.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975),blocklo=np.quantile(h,.025),blockhi=np.quantile(h,.975),less=sum(v< -1.e-6),more=sum(v>1.e-6),omit575=np.mean([t for i,t in zip(s,v) if not i.startswith('R575')])))
save('summary93',summary);save('paired93',pairs);save('delta93',delta)
