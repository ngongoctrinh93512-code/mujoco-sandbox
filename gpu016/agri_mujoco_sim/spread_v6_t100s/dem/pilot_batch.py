from pathlib import Path
import numpy as np,os,json,subprocess as sp,time,itertools as it,sys
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent;os.chdir(D)
p=json.load(open('../physics.json'));Q=p['Q'];N=p['rpm'];M=p['materials']
def run(job):
 k,i,j,g=job
 name=f'raw/{k}_{i}_{j}_{g}';f=Path(name+'.log')
 if f.exists() and 'force' not in sys.argv:return
 start=time.time()
 seed=8765+100*k+10*i+j+(301 if g=="rep" else 0)
 vals=[p[key] for key in ('disc_R_m','shaft_R_m','feed_radius_m','chute_offset_m','vane_height_m','vane_thickness_m','disc_feed_z_m','bottom_z_m')]
 if g.startswith('ecc'):vals[3]=.012 if g=='eccP' else -.012
 vals+=[p['density_kg_m3'][k],N[j],Q[i],1.75e-6 if g in ['half','bandhalf'] else 3.5e-6,.19,.005 if g=='coarse' else 0,seed,80 if g=="fixed" else [40,40,80,120,120][i],.000020,.35]
 for size,w in zip(p['size_mm'],p['number_fraction'][k]):vals.extend([size*.001,0 if g.startswith("band") and size<2.5 else w])
 r=sp.run(['./rotor',name],input=' '.join(map(str,vals)),text=True,stderr=sp.PIPE)
 print(name,round(time.time()-start,1),r.stderr[:180].strip(),flush=True);r.check_returncode();f.write_text(r.stderr)
if __name__=='__main__':
 Path('raw').mkdir(exist_ok=True)
 base=list(it.product(range(2),range(len(Q)),range(len(N)),['full']))
 chk=list(it.product(range(2),[1,3],[0,2],['coarse','half']))
 jobs=sorted(base+chk,key=lambda a:Q[a[1]]*(2 if a[-1]=='half' else .18 if a[-1]=='coarse' else 1)*(1.5 if not a[0] else 1),reverse=True)
 if 'extra' in sys.argv:jobs=list(it.product(range(2),[1,3],[0,2],['bandhalf','band']))+list(it.product(range(2),[1,3],[1],['eccP','eccM','fixed','rep']))
 if 'smoke' in sys.argv:jobs=[(1,1,1,'full'),(0,4,3,'full'),(1,1,0,'coarse'),(0,0,0,'full')]
 with ProcessPoolExecutor(int(os.getenv('N_WORKERS',10))) as e:list(e.map(run,jobs))
