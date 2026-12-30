"""Add contact observers to the pinned V6 solver, building only in temporary space.
Run with python3 observe.py /path/to/spread_v6_t100s > runs.zip
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,tempfile,hashlib,json,math,csv,os,io,sys,zipfile,struct,zlib
base=Path(sys.argv[1]).resolve()
for file,digest in [('dem/solver.cpp','e12212c6242fa201196285852c320730316aa1bd2810b183a1cb00c384f93033'),
                    ('physics.json','765180edc3e549d7330a4260e920cabba06362472a44f21fd866a4347efcf1bd'),
                    ('dem/inlet/0_40.txt','82ff80e1c6ec22e8074c153691aaf0d64673f4d07010deaf6bbd0edf200d1a2a'),
                    ('dem/inlet/1_40.txt','128225ccc88b82d76d08bad1d8155a1ed09f9883260943397349b75b987f671e')]:
 assert hashlib.sha256((base/file).read_bytes()).hexdigest()==digest
p=json.loads((base/'physics.json').read_text())
src=(base/'dem/solver.cpp').read_text()
def swap(a,b):
 global src
 assert src.count(a)==1,a
 src=src.replace(a,b)

swap('if(argc!=2)return 2;', '''if(argc!=2)return 2;
 bool off=string(argv[1])=="off";
 ofstream save; ifstream replay;
 int next=-1;
 if(off){replay.open("feed"); replay>>next;}else{save.open("feed"); save<<setprecision(17);}
''')
swap('if(d2<rr*rr)', 'if(!off && d2<rr*rr)')
swap('if(injected<target && injected<=Q*t){', '''if(off){
 if(it==next){
 V p,v; double r,m;
 if(!(replay>>p.x>>p.y>>p.z>>v.x>>v.y>>v.z>>r>>m)) return 18;
 b.push_back({p,v,{},{0,0,-g*m},{},r,m,t,id++,-1});injected+=m;last=t;
 if(!(replay>>next))next=-1;
 }
 }else if(injected<target && injected<=Q*t){''')
swap('b.push_back({p,v,{},{0,0,-g*m},{},r,m,t,id++,-1});injected+=m;last=t;nextD=0;', '''save<<it<<" "<<p.x<<" "<<p.y<<" "<<p.z<<" "<<v.x<<" "<<v.y<<" "<<v.z<<" "<<r<<" "<<m<<endl;
 b.push_back({p,v,{},{0,0,-g*m},{},r,m,t,id++,-1});injected+=m;last=t;nextD=0;''')
swap('inline void contact',r'''
struct Obs {
 double minz=1, maxv2=0, minouter=1, z55=-1,v55=-1,vz55=-100,z80=-1, v80=-1, zlast=-1,rlast=-1;
 double lasttime=-1, peakvz=-100, lastRailR=-1, lastRailZ=-1,firstRailT=-1,lastRailT=-1;
 int kind=-1, steps[5]={}, peakKind=-1, lastTouch=-1;
 V forces[5]; double work[5]={},up[5]={}, outerPairWork=0;
};
Obs tr[10000];
int wallKind,tick; double now;
inline void add(P &p,int k,V f){
 auto &h=tr[p.id]; h.steps[k]++; h.forces[k]=h.forces[k]+f;
 h.lastTouch=tick; h.kind=k;h.zlast=p.p.z; h.rlast=sqrt(p.p.x*p.p.x+p.p.y*p.p.y);h.lasttime=now;
 if(k==4){h.lastRailR=h.rlast;h.lastRailZ=h.zlast;h.lastRailT=now;if(h.firstRailT<0)h.firstRailT=now;}
}
inline void contact''')
swap('a.F=a.F+f;', '''if(fn>0.){add(a,b?0:wallKind,f);if(b)add(*b,0,f*(-1));}
 a.F=a.F+f;''')
swap('double t=it*dt;', 'double t=it*dt; now=t; tick=it;')
swap('contact(a,{0,0,1}', 'wallKind=1;contact(a,{0,0,1}')
swap('contact(a,{p.x/L', 'wallKind=2;contact(a,{p.x/L')
swap('if(p.z>bottom-a.r)', 'wallKind=3;if(p.z>bottom-a.r)')
swap('if(p.z<height+a.r+th/2)', 'wallKind=4;if(p.z<height+a.r+th/2)')
swap('double cell=coarse', '''ofstream obs("obs",ios::binary),path("path",ios::binary);
 double cell=coarse''')
swap('a.v=a.v+a.F*(dt/a.m);a.p=a.p+a.v*dt;', '''V v0=a.v;
   a.v=a.v+a.F*(dt/a.m);a.p=a.p+a.v*dt;
   auto &h=tr[a.id];double r2=a.p.x*a.p.x+a.p.y*a.p.y;
   h.minz=min(h.minz,a.p.z);h.maxv2=max(h.maxv2,a.v.sq());
   if(r2>=.055*.055){
    h.minouter=min(h.minouter,a.p.z);
    if(h.z55<0){h.z55=a.p.z;h.v55=sqrt(a.v.sq());h.vz55=a.v.z;}
    if(r2>=.08*.08 && h.z80<0){h.z80=a.p.z;h.v80=sqrt(a.v.sq());}
   }
   if(h.lastTouch==it){
    double maxup=0;int who=-1;
    for(int k=0;k<5;k++){
     V dv=h.forces[k]*(dt/a.m);double work=dv.dot((a.v+v0)*.5);
     h.work[k]+=work;if(k==0 && r2>=.055*.055)h.outerPairWork+=work;
     if(dv.z>0)h.up[k]+=dv.z;
     if(dv.z>maxup){maxup=dv.z;who=k;}
     h.forces[k]={};
    }
    if(a.v.z>h.peakvz){h.peakvz=a.v.z;h.peakKind=who;}
   }
   if(seed==9775 && mat==0 && a.id%32==0 && it%100==0){
    double vals[]={double(a.id),t+dt,a.p.x,a.p.y,a.p.z,a.v.x,a.v.y,a.v.z,double(h.steps[0]),double(h.steps[4])};
    for(double x:vals){float y=x;path.write((char*)&y,4);}
   }''')
swap('ejected+=a.m;', '''auto &h=tr[a.id];
   double vals[]={double(a.id),a.t,t+dt,p.x,p.y,p.z,a.v.x,a.v.y,a.v.z,h.minz,sqrt(h.maxv2),h.minouter,h.z55,h.v55,h.vz55,h.z80,h.v80,h.zlast,h.rlast,h.lasttime,h.peakvz,h.lastRailR,h.lastRailZ,h.firstRailT,h.lastRailT,double(h.kind),double(h.peakKind),h.outerPairWork};
   auto emit=[&](double x){float y=x;obs.write((char*)&y,4);};
   for(double x:vals)emit(x);
   for(int x:h.steps)emit(x);
   for(double x:h.work)emit(x);
   for(double x:h.up)emit(x);
   ejected+=a.m;''')

def run(case):
 mat,seed=case
 with tempfile.TemporaryDirectory(prefix='v6_obs_') as tmp:
  root=Path(tmp)
  (root/'inlet').symlink_to(base/'dem/inlet',target_is_directory=True)
  args=[p[key] for key in ('disc_R_m','shaft_R_m','feed_radius_m','chute_offset_m','vane_height_m','vane_thickness_m','disc_feed_z_m','bottom_z_m')]
  args+=[1600.,1000,.55,3.5e-6,p['feed_duration_s'],.0025,seed,40,p['contact_time_s'],p['friction'],mat,p['screw_shaft_m'],p['screw_R_m'],p['screw_test_diameter_m'],p['inlet_drop_m'],p['gravity_m_s2']]
  for a,b in zip(p['size_mm'],p['number_fraction'][mat]):args+=[a*.001,b]
  result={}
  for mode in ['on','off']:
   x=subprocess.run([str(exe),mode],cwd=tmp,input=' '.join(map(str,args)),capture_output=True,text=True,timeout=500,check=True)
   label=f'{mat}_{seed}_{mode}'
   rows=list(csv.DictReader((root/(mode+'.csv')).open()))
   log=x.stderr.split()
   assert len(rows)==int(log[1])==len(set(z['id'] for z in rows))
   assert abs(float(log[6]))<1e-8 and int(log[0])==7984==len(rows)+int(log[2]) and bool(int(log[8]))==(mode=='on')
   vs=[math.hypot(*[float(a[k]) for k in ('vx','vy','vz')]) for a in rows]
   result[label+'.speed']=struct.pack('<%dd'%len(vs),*vs)
   result[label+'.bin']=(root/'obs').read_bytes()
   if (root/'path').stat().st_size:result[label+'.path']=(root/'path').read_bytes()
   result[label+'.log']=x.stderr.encode()
   if mode=='on':
    result[f'{mat}_{seed}.feed']=(root/'feed').read_bytes()
  print('finished',mat,seed,file=sys.stderr,flush=True)
  return result

with tempfile.TemporaryDirectory(prefix='v6_trace_') as d:
 exe=Path(d)/'trial'
 subprocess.run(['g++','-x','c++','-std=c++17','-O3','-','-o',str(exe)],input=src,text=True,check=True,timeout=60)
 with ThreadPoolExecutor(6) as pool, zipfile.ZipFile(sys.stdout.buffer,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
  for bundle in pool.map(run,[(m,s) for m in [0,1] for s in [9775,10076,10377]]):
   for name,b in bundle.items():z.writestr(name,b)
