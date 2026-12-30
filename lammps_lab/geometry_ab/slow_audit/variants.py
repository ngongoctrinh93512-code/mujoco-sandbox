"""Diagnostic changes in fresh temp dirs. No modifications to the reference solver files."""
import sys,statistics
from pathlib import Path
base=Path(sys.argv[1])
exec(Path(__file__).with_name("observe.py").read_text().split('def run(case):')[0])
swap('int main(int argc,char**argv){','int main(int argc,char**argv){ bool straight=getenv("STRAIGHT_DROP")!=nullptr;')
swap('save<<it<<','if(straight)v={0,0,-1.5}; if(layout=="onlyZ")v.z=-1.5; if(layout=="noXY"){v.x=0;v.y=0;} save<<it<<')
swap('if(seed==9775 && mat==0','if(false && seed==9775 && mat==0')

# Independent stream for trial positions. Preserve speed samples and original
# radial proposal for angle-only. Re-test the same no-overlap criterion.
swap('mt19937_64 rng(seed);','mt19937_64 rng(seed),aux(seed+9047);string layout=getenv("LAYOUT");')
swap('V p={xc+rad*cos(phi)', '''if(layout=="angle" || layout=="area")phi=2*M_PI*U(aux);
    if(layout=="radius" || layout=="area"){
     double lo=hub+r+.0001,hi=rc-r-.0001;
     rad=sqrt(lo*lo+U(aux)*(hi*hi-lo*lo));
    }
    V p={xc+rad*cos(phi)''')

def run(case):
 mat,seed,variant=case
 with tempfile.TemporaryDirectory(prefix='v6_sens_') as tmp:
  root=Path(tmp)
  (root/'inlet').symlink_to(base/'dem/inlet',target_is_directory=True)
  args=[p[key] for key in ('disc_R_m','shaft_R_m','feed_radius_m','chute_offset_m','vane_height_m','vane_thickness_m','disc_feed_z_m','bottom_z_m')]
  if variant=='lip26':args[7]=.026
  q={'half':.275,'quarter':.1375}.get(variant,.55)
  args+=[1600.,1000,q,3.5e-6,p['feed_duration_s'],.0025,seed,40,p['contact_time_s'],p['friction'],mat,p['screw_shaft_m'],p['screw_R_m'],p['screw_test_diameter_m'],p['inlet_drop_m'],p['gravity_m_s2']]
  for a,b in zip(p['size_mm'],p['number_fraction'][mat]):args+=[a*.001,b]
  env=os.environ.copy()
  env['LAYOUT']='area' if variant=='combined' else variant
  if variant in ('straight','combined'):env['STRAIGHT_DROP']='1'
  x=subprocess.run([str(exe),'on'],cwd=tmp,input=' '.join(map(str,args)),capture_output=True,text=True,timeout=500,env=env)
  if x.returncode:raise RuntimeError((case,x.stderr))
  obs=list(struct.iter_unpack('<43f',(root/'obs').read_bytes()))
  rows=list(csv.DictReader((root/'on.csv').open()))
  log=x.stderr.split()
  assert len(rows)==len(obs)==int(log[1])==len(set(z['id'] for z in rows))
  assert abs(float(log[6]))<1e-8 and int(log[0])==len(rows)+int(log[2]) and int(log[8])>0
  vs=[math.hypot(*[float(a[k]) for k in ('vx','vy','vz')]) for a in rows]
  n=len(rows)
  for a,b in zip(rows,obs):assert int(a['id'])==b[0]
  # Field 32 is number of positive rail-contact force evaluations.
  stable=[(a,b) for a,b in zip(obs,vs) if .06<=a[1]<.16]
  print('finished',case,file=sys.stderr,flush=True)
  return dict(inlet=['urea','compound'][mat],seed=seed,variant=variant,flow=q,lip_mm=args[7]*1000,
              injected=int(log[0]),exited=n,retained=int(log[2]),mean=statistics.mean(vs),
              slow_pct=100*sum(v<5 for v in vs)/n,no_rail_pct=100*sum(b[32]==0 for b in obs)/n,
              outer_clear_pct=100*sum(b[11]>.0225 for b in obs)/n,above55_pct=100*sum(b[12]>.0225 for b in obs)/n,
              middle_slow_pct=100*sum(v<5 for a,v in stable)/len(stable),middle_n=len(stable),
              low_no_rail=sum(v<5 and a[32]==0 for a,v in zip(obs,vs)),slow=sum(v<5 for v in vs),
              overlap=float(log[7]),retry=int(log[9]),last_feed=float(log[11]))

with tempfile.TemporaryDirectory(prefix='v6_probe_') as d:
 exe=Path(d)/'trial'
 subprocess.run(['g++','-x','c++','-std=c++17','-O3','-','-o',str(exe)],input=src,text=True,check=True,timeout=60)
 jobs=[(m,s,v) for v in (sys.argv[2:] or ['lip26','straight','half','quarter','angle','radius','area','onlyZ','noXY','combined']) for m in [0,1] for s in [9775,10076,10377]]
 with ThreadPoolExecutor(12) as pool:
  for record in pool.map(run,jobs):print(json.dumps(record),flush=True)
