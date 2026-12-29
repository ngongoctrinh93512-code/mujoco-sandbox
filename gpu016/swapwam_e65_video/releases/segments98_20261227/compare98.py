"""Paired three rule vs baseline comparisons, simulated policy commanded before observing its outcomes."""
from pathlib import Path
import os,numpy as np,json,csv,hashlib
def f(i):return Path(os.environ.get('E'+str(i),'../E'+str(i)))
def table(p):return list(csv.DictReader(open(p)))
def write(p,rows):
    with open(p,'w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for z in rows for k in z)));w.writeheader();w.writerows(rows)
ids=[r['case'] for r in table(f(85)/'base/run/jobs.csv')]
y={r['case']:r for r in table(f(85)/'truth81.csv')}
arm='joint both early late'.split()
sections={(r['case'],r['section']):r for r in table(f(97)/'sections97.csv')}
kin={(r['case'],r['arm']):r for h in ['14','16'] for r in json.load(open('base/kin98'+h+'.json'))}
rows=[]
for h in ('14','16'):
    rows.extend(json.load(open('base/audit98'+h+'.json')))
    rows.extend(x for x in json.load(open(f(95)/('base/baseline95'+h+'.json'))) if x['arm']=='joint')
d={}
for r in rows:
    i=r['case'];k=r['arm'];old=k=='joint'
    p=(f(91)/'base/combined91runs' if old else Path('base/runs98'))/r['path']
    a=json.load(open(p));assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha']==r['release']['sha']
    assert a['case']==i and a['arm']==k and a['metrics']['finished']==r['success']==r['release']['valid']==a['judge85']['accepted']
    if not old:
        u=json.load(open(f(91)/'base/combined91runs'/(i+'_joint.json')))
        assert u['initial_hash']==a['initial_hash'] and u['spec']==a['spec'] and u['records'][:2]==a['records'][:2]
        if a['trace98']:
            n=int(a['trace98'][0][0]*4)
            assert a['log'][:n]==u['log'][:n]
        else:assert a['log']==u['log'] and a['metrics']==u['metrics']
    out=dict(case=i,arm=k,group='early' if ids.index(i)<30 else 'late',ok=int(r['success']),low=int(r['low']),failure=r['failure'],score=r['score'],changes=r.get('trigger_n',0))
    if r['success']:
        m=r['release']
        assert r['moves']=='00' and r['detected']==1 and m['receipt'] and m['landed'] and m['contact_ticks']==151 and m['final_min_support']>=.5 and m['low_s']>=2. and m['last2s_max_kg']<32 and m['dwell']>=8.8
        for key in 'seconds wh arrival_wh mean100 max_angle clear_sample desc peak'.split():out[key]=r[key]
        out['after_wh']=r['wh']-r['arrival_wh']
        if i in y:
            for k1 in ['z','v','vz']:
                out[k1+'_mae']=np.mean([abs(r[k1+str(g)]-float(y[i][k1+str(g)])) for g in (140,100,60,20,5)])
            out['z20_mae']=abs(r['z20']-float(y[i]['z20']))
            out['duration_mae']=abs(r['duration']-(float(y[i]['d'])-float(y[i]['h'])))
            out['pp_mae']=abs(r['pp']-float(y[i]['pp']))
            for tag,sec in [('initial','hook-260'),('final','140-20'),('close','60-20')]:
                s=sections[i,sec]
                if not old:assert kin[i,k]['phys']==r['phys']
                for stat in ('t','v','vz'):
                    val=float(s['sim_'+stat]) if old else kin[i,k][tag+'_'+('s' if stat=='t' else stat)]
                    out[tag+'_'+stat]=val;out[tag+'_'+stat+'_mae']=abs(val-float(s['real_'+stat]))
    d[i,k]=out
assert len(d)==len(rows)==192
write('cases98.csv',list(d.values()))
result=[]
for label,lst in [('all',ids),('early',ids[:30]),('late',ids[30:])]:
    for first,second in [('early','joint'),('late','joint'),('both','joint'),('both','early'),('both','late')]:
        for key in 'ok low score initial_t_mae final_t_mae close_t_mae z20_mae z_mae v_mae vz_mae duration_mae pp_mae wh seconds arrival_wh after_wh desc mean100 peak max_angle clear_sample initial_t final_t initial_v final_v'.split():
            names=[i for i in lst if key in d[i,first] and key in d[i,second]]
            x,z=[np.array([d[i,k][key] for i in names],float) for k in (first,second)]
            n=len(x);v=x-z;rng=np.random.default_rng(98)
            b=rng.choice(v,(20000,n)).mean(1)
            j=(rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3)).reshape(20000,-1)[:,:n]%n
            result.append(dict(group=label,left=first,right=second,key=key,n=n,left_mean=x.mean(),right_mean=z.mean(),delta=v.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975),blocklo=np.quantile(v[j].mean(1),.025),blockhi=np.quantile(v[j].mean(1),.975),less=sum(v< -1.e-6),more=sum(v>1.e-6)))
write('paired98.csv',result)
for k in arm:print(k,sum(d[i,k]['ok'] for i in ids))
for r in result:
    if r['left']=='both' and r['right']=='joint' and r['key'] in ['initial_t_mae','final_t_mae','z20_mae','wh','duration_mae','pp_mae','mean100']:
        print(r['group'],r['key'],*[round(r[k],3) for k in ('right_mean','left_mean','delta','lo','hi')])
