from pathlib import Path
import numpy as np,ctypes as ct,json,sys,os,subprocess,base64,itertools,hashlib
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent;R=D.parents[1];os.chdir(D)
sys.path.insert(0,str(R/'sim'))
import kernel as K
C=K.CFG
for path in ['meta','checks','data','audit']:Path(path).mkdir(exist_ok=True)
def save(path,obj,prefix=''):
 path=Path(path);tmp=path.with_suffix('.partial')
 tmp.write_text(prefix+json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False)+(';' if prefix else ''));tmp.replace(path)
def build():
 s=(R/'sim/flight.cpp').read_text()
 for a,b in [('double wake) {','double wake,double* pos,int stride,double* stop_time) {'),('double w=wind','if(j%10==0){double* vec=pos+3*(i*stride+j/10);vec[0]=x;vec[1]=-y;vec[2]=z;}\n            double w=wind'),('result[0]=x+','stop_time[i]=j*dt+h;result[0]=x+')]:
  assert s.count(a)==1;s=s.replace(a,b)
 Path('flight_trace.cpp').write_text(s)
 mj=Path(K.mj.__file__).parent
 subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-I'+str(mj/'include'),'flight_trace.cpp',*map(str,mj.glob('libmujoco.so.*')),'-Wl,-rpath,'+str(mj),'-o','flight_trace.so'],check=True)
@lru_cache(1)
def engine():
 f=ct.CDLL(str(D/'flight_trace.so')).fly
 f.argtypes=K.engine().argtypes+[ct.c_void_p,ct.c_int,ct.c_void_p];f.restype=ct.c_int;return f
def run(p,h,v,rho,wind=0,wake=4):
 p=np.ascontiguousarray(p,dtype=np.float64);n=len(p)
 ref=K.propagate(p,h,v,rho,(0.,wind),wake=wake)
 m=K.carrier(.002);d=K.mj.MjData(m);d.qpos[2]=h;d.qvel[0]=v;d.qfrc_applied[2]=m.body_mass[1]*C['gravity_m_s2']
 xyz=np.zeros((n,400,3));stop=np.zeros(n);out=np.empty_like(ref)
 steps=engine()(m._address,d._address,n,p.ctypes.data,out.ctypes.data,rho,0.,wind,1.,.12,wake,xyz.ctypes.data,400,stop.ctypes.data)
 err=np.max(abs(ref-out));assert steps==4000 and err<=1e-9 and (stop>=ref[:,4]).all() and np.isfinite(xyz).all(),err
 length=int(np.floor(stop.max()/.02))+1
 return xyz[:,:length].copy(),stop,out,err
@lru_cache(10)
def source(k,i,j,g):
 root=R
 if j>=4:root=R/'out/waterfall/historical'
 elif g in ('coarse','band') and j in (1,3):root=R/'out/evidence/size/rerun'
 path=root/f'dem/results/{k}_{i}_{j}_{g}.csv'
 a=np.loadtxt(path,delimiter=',',skiprows=1)
 return a,hashlib.sha256(path.read_bytes()).hexdigest()
def publish(meta,xyz,t,stop,first,m,d,x,y,feed,extra=None):
 key=meta['id'];n=len(t);typ='<i4' if extra else '<i2'
 raw=np.rint(xyz*1000)
 assert np.abs(raw).max()<=np.iinfo(typ).max and np.isfinite(raw).all()
 vals=dict(n=n,len=xyz.shape[1],xyz=base64.b64encode(raw.astype(typ).tobytes()).decode())
 for name,arr in zip('t land first m d x y feed'.split(),[t,stop,first,m,d,x,y,feed]):vals[name]=arr.tolist()
 if extra:vals.update(extra)
 meta.update(n=n,end=float(max(stop)),total=float(m.sum()))
 if extra:meta['end']=max(meta['end'],extra['frames'][-1]['t'])
 save(f'data/{key}.js',vals,'window.VIZ["'+key+'"]=')
 save(f'meta/{key}.json',meta)
def one(job):
 k,i,j,h,v,kind,disc,air,wind,wake,offset,drag=job
 rpm=(C['rpm']+[400,500,600])[j];q=C['Q'][i];mat=C['materials'][k]
 key=f'g{v}_{k}{i}{j}_{int(h*10)}'
 if kind!='grid':key=f'{kind}_{key}_{disc}_{air}_{wind}_{offset}'
 g='eccP' if offset>0 else 'eccM' if offset<0 else 'band' if disc=='fine' else disc
 a,sha=source(k,i,j,g);mass=a[:,10].sum();w=a[:,10]/mass;p=a[:,3:10].copy()
 if air=='coarse':p[:,6]=.005
 if air=='fine' and disc=='coarse':
  b,_=source(k,i,j,'band');ds=np.unique(b[:,9]);assert len(ds)==3
  pw=[b[b[:,9]==d,10].sum()/b[:,10].sum() for d in ds]
  a=np.tile(a,(3,1));p=np.tile(p,(3,1));p[:,6]=np.repeat(ds,len(p)//3);w=np.kron(pw,w)
 assert abs(w.sum()-1)<1e-10
 ix=np.searchsorted(w.cumsum(),(np.arange(2000)+.5)/2000)
 rho=C['density_kg_m3'][k]/drag
 xyz,stop,out,err=run(p[ix],h,v,rho,wind,wake)
 t=a[ix,2];xyz[:,:,0]+=v*t[:,None]
 stats=K.stats(np.c_[out[:,:2],np.ones(len(ix))/len(ix)])
 check=dict(id=key,n=len(ix),max_abs_5_columns=err,source_sha256=sha,units='m,s',sample=stats)
 if kind=='factor':
  full=K.propagate(p,h,v,rho)
  check.update(full=K.stats(np.c_[full[:,:2],w]),full_n=len(p))
  assert np.max(abs(full[ix]-out))<=1e-9
 meta=dict(id=key,kind=kind,mat=mat,q=q,rpm=rpm,h=h,v=v,wind=wind,disc=disc,air=air,drag=drag,wake=wake,offset=offset,open=0,close=.19,width=stats['width_m'],center=stats['centroid_m'],right=stats['right_pct'],discFile=f'disc/{rpm}.js' if k==0 and i==1 and j in (1,3) and g=='full' else None,label=key)
 save('audit/'+key+'.json',check)
 publish(meta,xyz,t,stop+t,out[:,4]+t,np.full(len(ix),mass/len(ix)),p[ix,6]*1000,out[:,0]+v*t,out[:,1],a[ix,1])
 return key
def catalog():
 rows=[json.loads(f.read_text()) for f in sorted(Path('meta').glob('*.json'))]
 checks=[json.loads(Path('audit/'+r['id']+'.json').read_text()) for r in rows]
 save('catalog.js',rows,'window.CATALOG=')
 result=dict(count=len(rows),particles=sum(r['n'] for r in rows),max_abs=max(r['max_abs_5_columns'] for r in checks),tolerance=1e-9)
 print(result,flush=True);save('checks/trace_equivalence.json',dict(**result,checks=checks))
def task(k,i,j,h,v,kind='grid',disc='full',air='native',wind=0,wake=4,offset=0,drag=1):return (k,i,j,h,v,kind,disc,air,wind,wake,offset,drag)
if __name__=='__main__':
 stage=sys.argv[1];jobs=[]
 if stage=='six':
  build();jobs=[task(0,1,j,h,6) for j in [1,3] for h in C['height_m']]
 if stage in ('84','other'):
  jobs=[task(*a) for a in itertools.product(range(2),[1,3],range(7),C['height_m'],[6] if stage=='84' else [4,5,7])]
 if stage=='factor':
  jobs=[task(k,i,j,h,6,'factor',d,a) for k,i,j,h,d,a in itertools.product(range(2),[1,3],range(4),C['height_m'],['fine','coarse'],['fine','coarse'])]
 if stage=='more':
  for k,i,h in itertools.product(range(2),[1,3],C['height_m']):
   for kind,args in [('wind',dict(wind=2)),('wind',dict(wind=-2)),('wake',dict(wake=0)),('rough',dict(drag=1.2)),('offset',dict(offset=12)),('offset',dict(offset=-12))]:jobs.append(task(k,i,1,h,6,kind,**args))
 with ProcessPoolExecutor(int(os.environ.get('N_WORKERS',10))) as pool:
  for i,key in enumerate(pool.map(one,jobs)):
   if i%12==0:print(i+1,'/',len(jobs),key,flush=True)
 catalog()
