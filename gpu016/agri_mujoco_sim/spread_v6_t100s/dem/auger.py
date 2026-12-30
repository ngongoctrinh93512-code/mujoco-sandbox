import numpy as np,json,subprocess as sp,os,concurrent.futures as cf,itertools as it
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
p=json.load(open('../physics.json'))
Path('inlet').mkdir(exist_ok=True)
def run(x):
 k,a=x
 L=p['screw_pitch_m']
 args=['./auger','screw',a,5431+k,p['screw_test_diameter_m'],p['density_kg_m3'][k],5500,p['friction'],.15,p['screw_R_m'],p['screw_shaft_m'],L,1,.0025,p['disc_R_m'],p['vane_height_m'],p['chute_offset_m'],p['disc_feed_z_m'],1,'-',p['shaft_R_m'],p['feed_radius_m'],p['bottom_z_m'],.02]
 f=Path(f'inlet/{k}_{a}')
 with f.with_suffix('.dat').open('w') as out:r=sp.run(list(map(str,args)),stdout=out,stderr=sp.PIPE,text=True,check=True)
 f.with_suffix('.log').write_text(r.stderr)
 t=np.loadtxt(f.with_suffix('.dat'))[:,0]
 to_txt(k,a,f)
 print(k,a,r.stderr.strip(),len(t[t>.06])*float(r.stderr.split()[7])/.2,flush=True)
def to_txt(k,a,f):
 data=np.loadtxt(f.with_suffix('.dat'))
 np.savetxt(f.with_suffix('.txt'),data[data[:,0]>.06][:,[4,3,7,6,5]],fmt='%.9g')
import sys
if 'convert' in sys.argv:
 for k,a in it.product([0,1],[40,80,120]):to_txt(k,a,Path(f'inlet/{k}_{a}'))
 sys.exit()
with cf.ThreadPoolExecutor(int(os.getenv('N_WORKERS',10))) as pool:list(pool.map(run,it.product([0,1],[40,80,120])))
