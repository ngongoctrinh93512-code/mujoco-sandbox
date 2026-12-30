"""Rebuild release bank from contact logs. No training on landing positions or flight spacing."""
import numpy as np, json,sys,os,itertools as it,pandas as pd,hashlib
from pathlib import Path
d=Path(__file__).resolve().parent;os.chdir(d)
sys.path.insert(0,str(d.parent/'sim'))
from kernel import stats,propagate
p=json.load(open('../physics.json'));Q=p['Q'];N=p['rpm'];M=p['materials'];primary=list(it.product(range(2),range(len(Q)),range(len(N))))
a=np.zeros((2,len(Q),len(N),1024,7))
def read(k,i,j,g):
 s=('contrast/' if g in ['twin','free'] else 'results/')+'%d_%d_%d_%s'%(k,i,j,g)
 L=np.loadtxt(s+'.log')
 n,o,r,mi,mo,mr,e,pk,ct,re,mt,last=L
 assert n==o+r and abs(mi-mr-mo)<1.e-6 and e<1.e-6 and mi>=mt
 x=pd.read_csv(s+'.csv').values
 assert len(x)==o and len(np.unique(x[:,0]))==o and abs(x[:,10].sum()-mo)<1.e-6 and np.isfinite(x).all()
 assert np.allclose(np.hypot(x[:,3],x[:,4]),p['disc_R_m'],atol=.00025)
 return x,L
for k,i,j in primary:
 x,_=read(k,i,j,'full')
 u=np.cumsum(x[:,10]);u/=u[-1]
 rng=np.random.default_rng(7600+k*100+i*10+j)
 ids=np.searchsorted(u,(np.arange(1024)+rng.uniform())/1024);rng.shuffle(ids)
 a[k,i,j]=x[ids,3:10]
np.savez('new.npz',Q=Q,rpm=N,samples=a,synthetic_interface=False,materials=M,units='x y z vx vy vz d SI forward left up')
os.replace('new.npz','response.npz')
print('RESPONSE',a.shape,hashlib.sha256(open('response.npz','rb').read()).hexdigest(),flush=True)
if '--bank' in sys.argv:sys.exit()
rows=[]
for f in sorted(list(Path('results').glob('*.log'))+list(Path('contrast').glob('*.log'))):
 k,i,j,g=f.stem.split('_');k,i,j=map(int,(k,i,j))
 x,L=read(k,i,j,g)
 n,o,r,mi,mo,mr,e,pk,ct,re,mt,last=L
 w=x[:,10]/x[:,10].sum();v=x[:,6:9];vh=np.linalg.norm(v[:,:2],axis=1)
 out=propagate(x[:,3:10],p['height_m'][0],p['benchmark_v_m_s'],p['density_kg_m3'][k])
 score=stats(np.c_[out[:,:2],w])
 theta=np.rad2deg(np.arctan2(v[:,2],vh));y=x[:,4]
 rows.append(dict(material=M[k],Q=mt/p['feed_duration_s'] if g=='free' else Q[i],screw_basis_rpm=[40,80,120][i] if g=='free' else (80 if g=='fixed' else [40,40,80,120,120][i]),rpm=N[j],variant=g,n_in=int(n),n_exit=int(o),n_resid=int(r),input_kg=mi,exit_kg=mo,resid_kg=mr,target_kg=mt,last_feed_s=last,actual_Q=mi/last,err_kg=max(e,abs(mi-mo-mr)),peak_overlap=pk,pair_steps=int(ct),retries=int(re),speed_ms=np.linalg.norm(v,axis=1)@w,horizontal_ms=vh@w,elevation_deg=theta@w,right_exit_pct=100*w[y<0].sum(),right_velocity_pct=100*w[v[:,1]<0].sum(),exit_time_s=(x[:,2]-x[:,1])@w,**score))
df=pd.DataFrame(rows);df.to_csv('contacts.csv',index=False)
assert len(df)==110,len(df)
s=df[df.variant=='full'];s.to_csv('surface.csv',index=False)
key=['material','Q','rpm'];I=df.set_index(key+['variant'])
c=[]
for k,i,j in it.product(range(2),[1,3],[0,2]):
 for b,g in [('full','coarse'),('full','half'),('band','coarse'),('band','bandhalf')]:
  idx=(M[k],Q[i],N[j]);x=I.loc[idx+(b,)];y=I.loc[idx+(g,)]
  changes={h+'_pct':100*abs(x[h]-y[h])/(y[h] if g=='coarse' else x[h]) for h in ['speed_ms','horizontal_ms','width_m']}
  c.append(dict(zip(key,idx),base=b,check=g,**changes,meet5=max(changes.values())<=5))
cv=pd.DataFrame(c);cv.to_csv('convergence.csv',index=False)
print(cv.groupby(['base','check']).agg({'speed_ms_pct':'max','horizontal_ms_pct':'max','width_m_pct':'max','meet5':'sum'}))
cols=['speed_ms','horizontal_ms','elevation_deg','right_exit_pct','right_pct','width_m','centroid_m']
out=[]
for m,r in it.product(M,N):
 x=I.loc[m,Q[1],r,'full'];y=I.loc[m,Q[3],r,'full']
 out.append(dict(material=m,rpm=r,**{h+t:v[h] for h in cols for t,v in [('_20',x),('_40',y),('_diff',y-x)]}))
pd.DataFrame(out).to_csv('interaction.csv',index=False)
print(pd.DataFrame(out)[['material','rpm','horizontal_ms_diff','width_m_diff','right_pct_diff']])
print('max err, peak, residual',df.err_kg.max(),df.peak_overlap.max(),(df.resid_kg/df.input_kg).max())
df[df.variant.isin(['eccP','eccM','fixed','rep','full','twin']) & (df.rpm==900)&df.Q.isin([Q[1],Q[3]])][key+['variant']+cols].to_csv('sensitivity.csv',index=False)
df[df.variant=='free'].to_csv('auger_disc.csv',index=False)
assert len(df[df.variant=='free'])==18
assert np.max(abs(s.actual_Q/s.Q-1))<.01,'Q off target'
print('Q maximum relative departure',np.max(abs(s.actual_Q/s.Q-1)),flush=True)
