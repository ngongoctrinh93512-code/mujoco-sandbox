"""Linux diagnostic only. Compile instrumentation in a temporary directory.
Do not change the production solver. Each stdout line is one paired comparison.
The first arm uses solver.cpp with event logging. The second arm replays
the same events with only particle-particle contact forces switched off.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,tempfile,hashlib,json,math,csv,os,statistics
base=Path(__file__).resolve().parent
p=json.loads((base/"physics.json").read_text())
src=(base/"dem/solver.cpp").read_text()
assert hashlib.sha256(src.encode()).hexdigest()=='e12212c6242fa201196285852c320730316aa1bd2810b183a1cb00c384f93033'
def swap(a,b):
 global src
 assert src.count(a)==1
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
def run(case):
 label,mat,seed,native=case
 with tempfile.TemporaryDirectory(prefix='t100s_ab_') as tmp:
  root=Path(tmp)
  (root/'inlet').symlink_to(base/'dem/inlet',target_is_directory=True)
  args=[p[key] for key in ('disc_R_m','shaft_R_m','feed_radius_m','chute_offset_m','vane_height_m','vane_thickness_m','disc_feed_z_m','bottom_z_m')]
  args+=[p['density_kg_m3'][mat] if native else 1600.,1000,.55,3.5e-6,p['feed_duration_s'],0 if native else .0025,seed,40,p['contact_time_s'],p['friction'],mat,p['screw_shaft_m'],p['screw_R_m'],p['screw_test_diameter_m'],p['inlet_drop_m'],p['gravity_m_s2']]
  for a,b in zip(p['size_mm'],p['number_fraction'][mat]):args+=[a*.001,b]
  res=dict(label=label,seed=seed)
  for mode in ['on','off']:
   x=subprocess.run([str(exe),mode],cwd=tmp,input=' '.join(map(str,args)),capture_output=True,text=True,timeout=270,check=True)
   data=list(csv.DictReader((root/(mode+'.csv')).open()))
   log=x.stderr.split()
   assert len(data)==int(log[1])==len(set(z['id'] for z in data))
   assert abs(float(log[6]))<1e-8 and int(log[0])==len(data)+int(log[2]) and bool(int(log[8]))==(mode=='on')
   if mode=='on':stamp=[log[i] for i in [0,3,11]]
   assert stamp==[log[i] for i in [0,3,11]]
   seq=sorted((math.hypot(*[float(a[k]) for k in ('vx','vy','vz')]),float(a['m'])) for a in data)
   mass=sum(w for v,w in seq)
   def q(p):
    t=0.
    for v,w in seq:
     t+=w
     if t>=p*mass:return round(v,6)
   res[mode]=dict(n_in=int(log[0]),n_exit=len(seq),n_res=int(log[2]),mean=round(sum(v*w for v,w in seq)/mass,6),median=q(.5),p95=q(.95),slow=round(sum(w for v,w in seq if v<5)/mass*100,6),gt15=round(sum(w for v,w in seq if v>15)/mass*100,6),pair_steps=int(log[8]),mass_err=float(log[6]))
  print(json.dumps(res),flush=True)
  return res
with tempfile.TemporaryDirectory(prefix='t100s_compare_') as build:
 exe=Path(build)/'trial'
 subprocess.run(['g++','-x','c++','-std=c++17','-O3','-','-o',str(exe)],input=src,text=True,check=True,timeout=60)
 with ThreadPoolExecutor(3) as pool:
  list(pool.map(run,[(label,mat,seed,False) for seed in [9775,10076,10377] for mat,label in enumerate(['urea_inlet','compound_inlet'])]))
