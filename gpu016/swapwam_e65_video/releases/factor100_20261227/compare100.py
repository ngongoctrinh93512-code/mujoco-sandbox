"""Paired terrain, navigation and combined vs baseline comparisons, simulated policy commanded before observing its outcomes."""
from pathlib import Path
import os,numpy as np,json,csv,hashlib
def f(i):return Path(os.environ.get('E'+str(i),'../E'+str(i)))
def table(p):return list(csv.DictReader(open(p)))
def write(p,rows):
    with open(p,'w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for z in rows for k in z)));w.writeheader();w.writerows(rows)
ids=[r['case'] for r in table(f(85)/'base/run/jobs.csv')]
y={r['case']:r for r in table(f(85)/'truth81.csv')}
arm='joint surface nav double'.split()
sections={(r['case'],r['section']):r for r in table(f(97)/'sections97.csv')}
kin={(r['case'],r['arm']):r for h in ['14','16'] for r in json.load(open('base/kin100'+h+'.json'))}
prior=json.load(open('inputs100.json'))
truth={r['case']:r for r in table(f(99)/'prediction99.csv')}
start={r['case']:r for r in table(f(97)/'onset97.csv')}
rows=[]
for h in ('14','16'):
    rows.extend(json.load(open('base/audit100'+h+'.json')))
    rows.extend(x for x in json.load(open(f(95)/('base/baseline95'+h+'.json'))) if x['arm']=='joint')
d={}
for r in rows:
    i=r['case'];k=r['arm'];old=k=='joint'
    p=(f(91)/'base/combined91runs' if old else Path('base/runs100'))/r['path']
    a=json.load(open(p));assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha']==r['release']['sha']
    assert a['case']==i and a['arm']==k and a['metrics']['finished']==r['success']==r['release']['valid']==a['judge85']['accepted']
    if not old:
        u=json.load(open(f(91)/'base/combined91runs'/(i+'_joint.json')))
        v,w=a['records'][0],u['records'][0]
        assert v[:7]==w[:7] and v[8:]==w[8:] and abs(v[7]-w[7])<1.e-5 and u['spec']==a['spec']
        assert a['world']['A']==u['world']['A'] and a['world']['B'][:2]==u['world']['B'][:2]
        assert abs(a['world']['B'][2]-u['world']['B'][2]-r['shift'])<.0001
        assert r['nav']==(k!='surface' and bool(prior[i]['nav'])) and r['shift']==(0 if k=='nav' else prior[i]['delta'])
        if not r['nav'] and not r['shift']:assert a['log']==u['log'] and a['metrics']==u['metrics']
    out=dict(case=i,arm=k,group='early' if ids.index(i)<30 else 'late',ok=int(r['success']),low=int(r['low']),failure=r['failure'],score=r['score'],nav=int(r.get('nav',False)),shift=r.get('shift',0),both_eligible=int(bool(prior[i]['nav'])))
    if r['success']:
        m=r['release']
        assert r['moves']=='00' and r['detected']==1 and m['receipt'] and m['landed'] and m['contact_ticks']==151 and m['final_min_support']>=.5 and m['low_s']>=2. and m['last2s_max_kg']<32 and m['dwell']>=8.8
        for key in 'seconds wh arrival_wh mean100 max_angle clear_sample desc peak'.split():out[key]=r[key]
        out['after_wh']=r['wh']-r['arrival_wh']
        out['before_wh']=r['before_wh'];out['loaded_wh']=r['loaded_wh'];out['post_wh']=r['post_wh']
        out['flight_wh']=r['wh']-r['before_wh']-r['post_wh']
        out['hook_time']=a['records'][1][0];out['sim_pp']=r['pp'];out['duration']=r['duration']
        value=float(start[i]['sim_start_z']) if old else kin[i,k]['start_z']
        out['hook_delta']=value-float(truth[i]['actual'])
        out['hook_mae']=abs(out['hook_delta'])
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
write('cases100.csv',list(d.values()))
result=[]
for label,lst in [('all',ids),('early',ids[:30]),('late',ids[30:]),('eligible',[i for i in ids if prior[i]['nav']])]:
    for first,second in [('surface','joint'),('nav','joint'),('double','joint'),('double','surface'),('double','nav')]:
        for key in 'ok low score hook_delta hook_mae initial_t_mae final_t_mae close_t_mae z20_mae z_mae v_mae vz_mae duration_mae pp_mae wh seconds arrival_wh after_wh before_wh loaded_wh flight_wh post_wh desc mean100 peak max_angle clear_sample initial_t final_t initial_v final_v'.split():
            names=[i for i in lst if key in d[i,first] and key in d[i,second]]
            x,z=[np.array([d[i,k][key] for i in names],float) for k in (first,second)]
            n=len(x)
            if n==0:continue
            v=x-z;rng=np.random.default_rng(100)
            b=rng.choice(v,(20000,n)).mean(1)
            j=(rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3)).reshape(20000,-1)[:,:n]%n
            result.append(dict(group=label,left=first,right=second,key=key,n=n,left_mean=x.mean(),right_mean=z.mean(),delta=v.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975),blocklo=np.quantile(v[j].mean(1),.025),blockhi=np.quantile(v[j].mean(1),.975),less=sum(v< -1.e-6),more=sum(v>1.e-6)))
write('paired100.csv',result)
for k in arm:print(k,sum(d[i,k]['ok'] for i in ids))
for r in result:
    if r['left']=='double' and r['right']=='joint' and r['key'] in ['hook_mae','initial_t_mae','final_t_mae','z20_mae','wh','duration_mae','pp_mae','mean100']:
        print(r['group'],r['key'],*[round(r[k],3) for k in ('right_mean','left_mean','delta','lo','hi')])
