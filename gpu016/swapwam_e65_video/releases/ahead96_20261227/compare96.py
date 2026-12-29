"""Summarize speed-limit intervention against its matched, unpaced original."""
import os,csv,json,hashlib
from pathlib import Path
import numpy as np
def file(n):return Path(os.getenv('E'+str(n),'../E'+str(n)))
def table(p):return list(csv.DictReader(open(p)))
def read(p):return json.loads(p.read_bytes())
def write(p,ls):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in ls for k in r)));w.writeheader();w.writerows(ls)
ids=[t['case'] for t in table(file(85)/'base/run/jobs.csv')]
truth={t['case']:t for t in table(file(85)/'truth81.csv')}
assert len(set(ids))==48
a={}
for label in ('baseline','paced','audit'):
    def path96(h):
        if label=='audit': return Path('base','audit96'+h+'.json')
        return file(95)/'base'/('baseline95'+h+'.json' if label=='baseline' else 'audit95'+h+'.json')
    rows=[r for h in ('14','16') for r in read(path96(h)) if r['arm'] in ('joint','pace00','lead00')]
    assert len(rows)==48
    for r in rows:
        i,arm=r['case'],r['arm']
        pol={'joint':'00','p11':'11','pace00':'00','lead00':'00'}[arm]
        folder=file(91)/'base/combined91runs' if arm=='joint' else file(93)/'base/frozen93runs' if arm=='p11' else file(95)/'base/runs95' if arm=='pace00' else Path('base/runs96')
        path=folder/r['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha']==r['release']['sha']
        raw=read(path);m=raw['metrics']
        assert raw['case']==i and raw['arm']==arm and m['finished']==r['success']==raw['judge85']['accepted']==r['release']['valid']
        if arm in ('pace00','lead00'):
            old=read((file(91)/'base/combined91runs'/(i+'_joint.json')) if pol=='00' else (file(93)/'base/frozen93runs'/(i+'_p11.json')))
            assert all(old[k]==raw[k] for k in ['spec','initial_hash'])
            assert old['records'][:2]==raw['records'][:2]
            first=raw['trace95' if arm=='pace00' else 'trace96']
            if first:
                n=int(first[0][0]*4)
                assert n>0 and old['log'][:n]==raw['log'][:n]
                assert len(first)==r['throttle'] and r['prefix']>5
            else:assert old['log']==raw['log'] and r['phys']==a[i,pol,'baseline']['phys']
        out=dict(case=i,pol=pol,arm=arm,group='early' if i in ids[:30] else 'late',ok=int(r['success']),failure=m['failure'],low=int(r['low']),score=r['score'],count=r.get('throttle',0),initial_range=r.get('start') if arm=='lead00' else None,phys=r['phys'])
        if r['success']:
            assert r['moves']==pol and r['detected']==1 and abs(r['wh']-sum(r['cost']))<1e-7
            u=r['release']
            assert u['receipt'] and u['landed'] and u['contact_ticks']==151 and u['dwell']>=8.8 and u['low_s']>=2 and u['final_min_support']>=.5 and u['final_peak_kg']<32.
            for k in 'wh seconds mean100 peak max_angle clear_sample arrival arrival_wh desc wait duration pp impact'.split():out[k]=r[k]
            out['unload_wh']=sum(r['cost'][1:4]);out['after_wh']=r['wh']-r['arrival_wh']
            t=truth[i]
            for k in ('z','v','vz'):
                for g in ('140','100','60','20','5'):
                    out[k+g+'_bias']=r[k+g]-float(t[k+g])
                out[k+'_mae']=np.mean([abs(out[k+g+'_bias']) for g in ('140','100','60','20','5')])
            out['z20_mae']=abs(out['z20_bias']);out['v20_mae']=abs(out['v20_bias'])
            out['t20_mae']=abs(r['t20']-float(t['t20']))
            out['duration_mae']=abs(r['duration']-(float(t['d'])-float(t['h'])))
            out['pp_mae']=abs(r['pp']-float(t['pp']))
        a[i,pol,label]=out
assert len(a)==144
write('cases96.csv',list(a.values()))
report=[]
for group,order,pol,contrast in [('all00',ids,'00',False),('early00',ids[:30],'00',False),('late00',ids[30:],'00',False),('vs95',ids,'00',True)]:
    pairs=[(a[i,'00','paced'] if contrast else a[i,pol,'baseline'],a[i,pol,'audit']) for i in order]
    print(group,len(order),'all',sum(y['ok'] for x,y in pairs),'intervened',sum(y['count']>0 for x,y in pairs))
    for k in ('ok','low','score','z20_mae','z_mae','v_mae','vz_mae','duration_mae','pp_mae','t20_mae','v20_mae','wh','seconds','mean100','peak','max_angle','clear_sample','arrival','desc','wait','arrival_wh','after_wh','unload_wh','duration','pp','impact','z20_bias','v20_bias'):
        vals=[(x[k],y[k]) for x,y in pairs if k in x and k in y]
        x,y=np.array(vals,float).T;n=len(x);v=y-x
        rng=np.random.default_rng(95);b=rng.choice(v,(20000,n)).mean(1)
        g=(rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3)).reshape(20000,-1)[:,:n]%n
        report.append(dict(group=group,key=k,n=n,old=x.mean(),new=y.mean(),delta=v.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975),blocklo=np.quantile(v[g].mean(1),.025),blockhi=np.quantile(v[g].mean(1),.975),less=sum(v< -1e-6),more=sum(v>1e-6),min_old=x.min(),min_new=y.min(),max_old=x.max(),max_new=y.max()))
        if k in ('z20_mae','v_mae','duration_mae','wh','mean100'):print(k,round(x.mean(),3),round(y.mean(),3),round(v.mean(),3))
write('paired96.csv',report)
saturation=sum([table('base/saturation96'+h+'.csv') for h in ('14','16')],[])
assert len(saturation)==len(set(r['case'] for r in saturation))==46
for r in saturation:
    i=r['case'];q=a[i,'00','audit'];b=a[i,'00','baseline']
    assert q['ok'] and q['phys']==r['phys'] and q['count']==int(r['n'])
    assert (q['phys']==b['phys'])==bool(int(r['unchanged']))
    if int(r['unchanged']):assert int(r['changed_step'])==0
for group,ss in [('same',[r for r in saturation if int(r['unchanged'])]),('late',[r for r in saturation if r['case'] in ids[30:]])]:
    print(group,len(ss),*[sum(int(r[k]) for r in ss) for k in ['n','at_limit','desired_limit','changed_step']])
