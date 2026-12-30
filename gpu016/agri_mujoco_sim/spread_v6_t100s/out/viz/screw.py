from pathlib import Path
import numpy as np,ast,json,subprocess as sp,os,hashlib,base64
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent;R=D.parents[1];os.chdir(D)
p=json.loads((R/'physics.json').read_text())
def work(k):
 os.chdir(D/'screw_work')
 ctx=dict(p=p,np=np,sp=sp,Path=Path)
 f=[n for n in ast.parse((R/'dem/auger.py').read_text()).body if isinstance(n,ast.FunctionDef)]
 exec(compile(ast.Module(body=f,type_ignores=[]),'auger.py','exec'),ctx)
 ctx['run']((0,k));key=f'inlet/0_{k}.dat'
 assert Path(key).read_bytes()==(R/'dem'/key).read_bytes()
 dat=np.loadtxt(key);m=np.pi*(.003**3)*1320/6
 frames=[]
 for line in open(f'{k}.snap'):
  t,angle,n,*points=map(float,line.split())
  vals=np.rint(np.array(points)*1e5).astype('<i2')
  frames.append([t,angle,int(n),base64.b64encode(vals.tobytes()).decode()])
 mass=round(len(dat)*m*1000,3)
 print(k,len(frames),mass,flush=True)
 return dict(k=k,m=m*1000,n=len(dat),sha=hashlib.sha256(Path(key).read_bytes()).hexdigest(),frames=frames,events=dat[:,0].tolist(),flow=float((dat[:,0]>.06).sum()*m/.2))
if __name__=='__main__':
 w=D/'screw_work';(w/'inlet').mkdir(parents=True,exist_ok=True)
 s=(R/'dem/auger.cpp').read_text().replace('if(screw){','ofstream snap(string(argv[2])+".snap");snap<<setprecision(12); if(screw){')
 assert s.count('double t=i*dt;pairs();')==1
 s=s.replace('double t=i*dt;pairs();',r"""double t=i*dt;
   if(i%458==0){snap<<t<<" "<<phase-omega*t<<" "<<out;for(auto &a:b)if(a.id%9==0)snap<<" "<<a.p.x<<" "<<a.p.y<<" "<<a.p.z;snap<<'\n';}pairs();""")
 Path('screw_trace.cpp').write_text(s)
 sp.run(['g++','-O3','-std=c++17','screw_trace.cpp','-o',str(w/'auger')],check=True)
 with ProcessPoolExecutor(3) as pool:rows=list(pool.map(work,[40,80,120]))
 Path('screw.js').write_text('window.SCREW='+json.dumps(rows,separators=(',',':'))+';')
 Path('checks/screw.json').write_text(json.dumps([{k:v for k,v in r.items() if k not in ('frames','events')}|dict(n_frames=len(r['frames']),events_identical=True) for r in rows],indent=2))
