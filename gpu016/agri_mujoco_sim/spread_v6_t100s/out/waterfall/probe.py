from pathlib import Path
import json,sys,subprocess,os,shutil,itertools
from concurrent.futures import ProcessPoolExecutor
d=Path(__file__).resolve().parent
r=d.parents[1];p=json.loads((r/'physics.json').read_text())
w=d/'probe';w.mkdir()
os.chdir(w);shutil.copytree(r/'dem/inlet','inlet')
# Hypothesis: ring underside 24 mm above the disc from radius 0.8R to R. Another: azimuth broadening by uniform ±90°. Never force a literature width.
s=(r/'dem/solver.cpp').read_text()
def swap(a,b):
 global s
 assert s.count(a)==1
 s=s.replace(a,b)
swap('bool twin=', '''string test=argv[1];
 bool lid=test.find("_lid")!=string::npos ||test.find("_both")!=string::npos;
 bool fan=test.find("_fan")!=string::npos ||test.find("_both")!=string::npos;
 mt19937_64 rng2(seed+730);
 long long roofcount=0;
 bool twin=''')
swap('if(twin &&','double ang=fan?(U(rng2)-.5)*M_PI:0.; phi+=ang; if(twin &&')
swap('V v={w[2],w[3],','V v={cos(ang)*w[2]-sin(ang)*w[3],sin(ang)*w[2]+cos(ang)*w[3],')
swap('contact(a,{0,0,1},a.r-p.z,vw);','''contact(a,{0,0,1},a.r-p.z,vw);
   if(lid && abs(p.z-.024)<a.r){
    double rr=hypot(p.x,p.y),rad=clamp(rr,.80*R,R);
    V n={p.x*(1-rad/max(rr,1e-12)),p.y*(1-rad/max(rr,1e-12)),p.z-.024};
    double L=sqrt(n.sq());if(L<a.r){contact(a,n*(1/max(L,1e-12)),a.r-L);roofcount++;}
   }''')
swap('<<last<<"\\n"','<<last<<" "<<roofcount<<"\\n"')
Path('test.cpp').write_text(s)
subprocess.run(['g++','-O3','-std=c++17','test.cpp','-o','probe'],check=True)
def run(t):
 rpm,q,k,n=t
 vals=[p[key] for key in ('disc_R_m','shaft_R_m','feed_radius_m','chute_offset_m','vane_height_m','vane_thickness_m','disc_feed_z_m','bottom_z_m')]
 seed=8765+10+([700,900,1100,1200].index(rpm) if rpm in p['rpm'] else rpm)
 vals+=[p['density_kg_m3'][0],rpm,q,3.5e-6,p['feed_duration_s'],0,seed+301*n,40,p['contact_time_s'],p['friction'],0,p['screw_shaft_m'],p['screw_R_m'],p['screw_test_diameter_m'],p['inlet_drop_m'],p['gravity_m_s2']]
 for a,b in zip(p['size_mm'],p['number_fraction'][0]):vals+=[a*.001,b]
 key=f'{rpm}_{q}_{n}_{k}'
 res=subprocess.run(['./probe',key],input=' '.join(map(str,vals)),text=True,stderr=subprocess.PIPE,check=True)
 Path(key+'.log').write_text(res.stderr);print(key,res.stderr.strip(),flush=True)
if __name__=='__main__':
 jobs=[(rpm,.75,'base',0) for rpm in [400,600,800,1000,1200]]+list(itertools.product([900,1200],[.9],['base','fan','lid','both'],[0,1]))
 with ProcessPoolExecutor(int(os.environ.get('N_WORKERS','10'))) as pool:list(pool.map(run,jobs))
 for rpm,j in [(900,1),(1200,3)]: assert Path(f'{rpm}_0.9_0_base.csv').read_bytes()==(r/f'dem/results/0_1_{j}_full.csv').read_bytes()
 print('DONE',flush=True)
