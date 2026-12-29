import csv,json,hashlib
from pathlib import Path
import numpy as np
def read(p):return json.loads(Path(p).read_bytes())
def write(p,rows):
    with open(p,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def first(v,n):
    b=np.flatnonzero(np.convolve(v.astype(int),np.ones(n),'valid')==n)
    return float(b[0]/10) if len(b) else None
def measure(r):
    a=np.array(r['trace'],float)
    assert np.array_equal(a[:,0],np.arange(-50,81)) and np.isfinite(a[:,:4]).all()
    x=a[50:];q=x[:,4];assert 0<=q[0]<=32 and np.nanmax(q[:21])<40
    return dict(case=r['case'],arm=r['arm'],leg=r.get('leg',1),day=r.get('day','2026-12-25'),vz0=x[0,3],v0=x[0,2],kg0=x[0,4],min_m=-min(x[:,1]),min_t=np.argmin(x[:,1])/10,z2=x[20,1],z5=x[50,1],z8=x[80,1],kg2=x[20,4],kg5=x[50,4],kg8=x[80,4],valid=sum(np.isfinite(q)),empty_s=first(q<=10.,11),rebound=first(q>=40.,6) is not None,strict=bool(np.all(q[:21]<32)),down=bool(-min(x[:,1])>=1.),end5=bool(x[50,1]<=-1.),max2=max(x[:21,2]))
def summary(key,g):
    a=dict(group=key,n=len(g))
    for k in ['vz0','v0','kg0','min_m','min_t','z2','z5','z8','kg2','kg5','kg8','empty_s','max2']:
        y=np.array([v[k] for v in g],float)
        a[k]=round(float(np.nanmedian(y)),4)
    for k in ['strict','rebound','down','end5']:a[k]=sum(int(v[k]) for v in g)
    a['no_empty']=sum(v['empty_s'] is None for v in g)
    a['missing']=sum(v['valid']<81 for v in g)
    return a
real=read('windows89.json')
sim=read('base/trace8914.json')+read('base/trace8916.json')
assert len(real)==666 and len(sim)==72
for host in (14,16):
    out=read('base/slack89pulse'+str(host)+'.json')
    assert len(out)==18
    sim+=out
ids={r['case'] for r in sim}
ref={r['case']:r for r in real if r['leg']==1 and r['case'] in ids}
assert len(ref)==len(ids)==18
obs=[measure(r) for r in real]
arms=['keep','budget','rampcap','bias','short89','long89']
byday=[summary(day+'_'+leg,[r for r in obs if r['day']==day and (r['leg']==1)==(leg=='first')]) for day in sorted(set(v['day'] for v in obs)) for leg in ('first','later')]
matched=[measure(r) for r in list(ref.values())+sim]
bygroup=[summary(k,[x for x in matched if x['arm']==k]) for k in ['real']+arms]
write('events89.csv',obs);write('byday89.csv',byday);write('paired89.csv',matched);write('groups89.csv',bygroup)
pairs=[]
for row in sim:
    y=np.asarray(ref[row['case']]['trace'],float);x=np.array(row['trace'],float)
    a=dict(case=row['case'],arm=row['arm'])
    for label,sl in [('before',slice(0,50)),('after',slice(51,None))]:
        for j,key in enumerate(('z','v','vz','kg'),1):
            d=x[sl,j]-y[sl,j]
            a[label+'_'+key+'_mae']=np.nanmean(abs(d))
    a['min_bias']=min(y[50:,1])-min(x[50:,1])
    pairs.append(a)
write('errors89.csv',pairs)
print('delay',min(r['delay'] for r in real),max(r['delay'] for r in real),'missing',sum(r['valid']<81 for r in obs))
for g in bygroup:print(g)
for k in arms:
    arr=np.array([q['min_bias'] for q in pairs if q['arm']==k])
    print(k,'min bias',arr.mean(),'smaller',sum(arr<0),'max',max(arr))

