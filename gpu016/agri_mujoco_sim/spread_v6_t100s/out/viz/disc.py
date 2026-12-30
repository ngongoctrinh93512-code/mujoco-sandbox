from pathlib import Path
import numpy as np,ast,json,subprocess,shutil,os,hashlib
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent;R=D.parents[1]
os.chdir(D);(D/'disc').mkdir(exist_ok=True);(D/'checks').mkdir(exist_ok=True)
def run(rpm):
 ctx=dict(p=json.loads((R/'physics.json').read_text()),subprocess=subprocess,Path=Path)
 fn=next(n for n in ast.parse((R/'out/waterfall/probe.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='run')
 exec(compile(ast.Module(body=[fn],type_ignores=[]),'probe.py','exec'),ctx)
 src=R/f'dem/results/0_1_{1 if rpm==900 else 3}_full.csv'
 a=np.loadtxt(src,delimiter=',',skiprows=1);w=a[:,10];ix=np.searchsorted((w/w.sum()).cumsum(),(np.arange(2000)+.5)/2000)
 key=f'{rpm}_0.9_0_base'
 np.savetxt(key+'.pick',a[ix,0],fmt='%d')
 ctx['run']((rpm,.9,'base',0))
 assert Path(key+'.csv').read_bytes()==src.read_bytes()
 frames=[]
 for line in open(key+'.snap'):
  t,b,*ys=map(float,line.split())
  frames.append(dict(t=t,angle=b,xyz=ys))
 path=f'disc/{rpm}.js'
 Path(path).write_text('window.DISC["'+path+'"]='+json.dumps(dict(frames=frames),separators=(',',':'))+';')
 return dict(rpm=rpm,n=len(a),csv_identical=True,sha256=hashlib.sha256(src.read_bytes()).hexdigest(),frames=len(frames),selected=len(np.unique(a[ix,0])))
if __name__=='__main__':
 shutil.copytree(R/'dem/inlet','inlet',dirs_exist_ok=True)
 s=(R/'dem/solver.cpp').read_text()
 old='\n }\n for(auto &a:b)spill'
 assert s.count(old)==1
 s=s.replace('double target=Q*T',"""ofstream tr(string(argv[1])+".snap"); tr<<setprecision(12); ifstream pick(string(argv[1])+".pick"); set<int> selected;int ix;while(pick>>ix)selected.insert(ix);
 double target=Q*T""").replace(old,r"""
  if(it%571==0){tr<<t+dt<<' '<<phase+omega*(t+dt);for(auto &a:b)if(selected.count(a.id))tr<<' '<<a.p.x<<' '<<-a.p.y<<' '<<a.p.z<<' '<<a.r*2000;tr<<'\n';}"""+old)
 Path('disc_trace.cpp').write_text(s);subprocess.run(['g++','-O3','-std=c++17','disc_trace.cpp','-o','probe'],check=True)
 with ProcessPoolExecutor(2) as p: results=list(p.map(run,[900,1200]))
 Path('checks/disc.json').write_text(json.dumps(results,indent=2));print(results)
