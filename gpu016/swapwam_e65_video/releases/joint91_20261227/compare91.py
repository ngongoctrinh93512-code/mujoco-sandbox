from pathlib import Path
import hashlib,os,csv,json
import numpy as np
def read(p):return json.loads(Path(p).read_bytes())
def write(file,rows):
    with open(file,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
e85=Path(os.getenv('E85','../E85'));e89=Path(os.getenv('E89','../E89'))
audit=sum([list(csv.DictReader(open('base/audit91'+str(i)+'.csv'))) for i in (14,16)],[])
windows=sum([read('base/pulse91'+str(i)+'.json') for i in (14,16)],[])
active={r['sha']:r for r in windows}
ref={r['case']:r for r in read(e89/'windows89.json') if r['leg']==1}
tasks=[r['case'] for r in csv.DictReader(open(e85/'base/run/jobs.csv'))]
assert len(tasks)==len(set(tasks))==48
assert len(audit)==len(set((r['arm'],r['case'])for r in audit))==96
assert len(windows)==len(active)==sum(r['finished']=='True'for r in audit)
for a in audit:
    i=a['case'];old=a['arm']=='keep';late=tasks.index(i)>=30
    assert late==(a['late']=='True')
    p=(e85/'base/control' if late and old else Path('base/combined91runs'))/(i+'_'+a['arm']+'.json')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==a['sha']
    r=read(p);assert r['case']==i and r['arm']==a['arm'] and all(b['a']==0 for b in r['decisions'])
    for key in ('wh','seconds'):assert abs(float(a[key])-r['metrics'][key])<1e-6
    assert str(r['metrics']['finished'])==a['finished'] and str(r['judge85']['accepted'])==a['valid']
    a.update(ticks='',z80='',kg80='',z_mae='',v_mae='',vz_mae='',kg_mae='',z5_mae='',dip_mae='',lower_force_and_energy='')
    if a['finished']=='True':
        assert a['receipt']==a['valid']==a['landed']=='True' and int(a['contact_ticks'])==151 and float(a['dwell'])>=8.8 and float(a['low_s'])>=2 and float(a['final_min_support'])>=.5 and float(a['final_peak_kg'])<32
        q=active[a['sha']];assert q['case']==i and q['arm']==a['arm']
        x=np.array(q['trace'],float);y=np.array(ref[i]['trace'],float)
        assert y.shape==(131,5) and 126<=len(x)<=131 and np.array_equal(x[:,0],y[:len(x),0])
        a['ticks']=len(x)-51
        if len(x)==131:
            a['z80']=np.mean(np.abs(x[51:,1]-y[51:,1]))
            a['kg80']=np.nanmean(np.abs(x[51:,4]-y[51:,4]))
        x=x[:126];y=y[:126]
        for j,k in enumerate(('z','v','vz','kg'),1):
            a[k+'_mae']=np.nanmean(np.abs(x[51:,j]-y[51:,j]))
        a['z5_mae']=abs(x[100,1]-y[100,1])
        a['dip_mae']=abs(np.min(x[50:,1])-np.min(y[50:,1]))
    else:assert a['receipt']=='False'
d={(a['case'],a['arm']):a for a in audit}
for i in tasks:
    b=d[i,'keep'];c=d[i,'joint']
    if b['finished']==c['finished']=='True':
        c['lower_force_and_energy']=int(all(float(c[k])<float(b[k])-1e-6 for k in ('mean100','wh')))
results=[]
for label,index in [('all',tasks),('early',tasks[:30]),('late',tasks[30:])]:
    paired=[i for i in index if d[i,'keep']['finished']==d[i,'joint']['finished']=='True']
    print(label,len(index),'common',len(paired),'jointly lower',sum(d[i,'joint']['lower_force_and_energy'] for i in paired))
    for k in ('score','z80','kg80','mean100','mean20','peak_support_ratio','impact','wh','seconds','z_mae','v_mae','vz_mae','kg_mae','z5_mae','dip_mae','max_swing','low_s','final_peak_kg'):
        scope=index if k=='score' else [i for i in paired if all(d[i,a][k]!='' for a in ['keep','joint'])]
        arr=lambda arm:np.array([float(d[i,arm][k]) for i in scope])
        a,b=arr('keep'),arr('joint')
        n=len(a);delta=b-a;rng=np.random.default_rng(91)
        samples=rng.choice(delta,(20000,n)).mean(axis=1)
        blocks=delta[(rng.integers(0,n,(20000,(n+2)//3,1))+np.arange(3)).reshape(20000,-1)[:,:n]%n].mean(axis=1)
        r=dict(group=label,key=k,n=n,old=a.mean(),new=b.mean(),peak_old=a.max(),peak_new=b.max(),delta=delta.mean(),lower=np.quantile(samples,.025),upper=np.quantile(samples,.975),blocklo=np.quantile(blocks,.025),blockhi=np.quantile(blocks,.975),less=sum(delta< -1.e-6),more=sum(delta>1.e-6))
        results.append(r)
        if k in ('mean100','peak_support_ratio','wh','seconds','z_mae','kg_mae'):print(k,*[round(float(r[u]),4) for u in ('old','new','delta','lower','upper','less','more')])
write('results91.csv',results);write('all91.csv',audit)
print('failures',[(a['case'],a['arm'],a['error']) for a in audit if a['finished']!='True'])
