from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from io import BytesIO
root=Path(__file__).resolve().parent
COLS='id t0 t x y z vx vy vz minz vmax minouter z55 v55 vz55 z80 v80 zlast rlast tlast peakvz rrail zrail firstRailT lastRailT lastKind peakKind outerPairWork'.split()
kinds='pair floor hub tube rail'.split()
COLS += [pre+k for pre in ('n_','W_','up_') for k in kinds]
PATH='id t x y z vx vy vz n_pair n_rail'.split()


def load():
 parts=[]
 with ZipFile(root/'runs.zip') as z, np.load(root.parent/'speed_filter/native.npz') as ref:
  for mat,label in enumerate(['urea','compound']):
   for seed in [9775,10076,10377]:
    feed=np.loadtxt(BytesIO(z.read(f'{mat}_{seed}.feed')))
    assert len(feed)==7984
    for mode in ('on','off'):
     name=f'{mat}_{seed}_{mode}'
     a=pd.DataFrame(np.frombuffer(z.read(name+'.bin'),dtype='<f4').reshape(-1,len(COLS)).astype(float),columns=COLS)
     a['id']=a.id.astype(int)
     v=np.frombuffer(z.read(name+'.speed'),dtype='<f8')
     baseline=ref[f'{label}_inlet_{seed}_{mode}']
     np.testing.assert_allclose(np.sort(v),baseline,rtol=0,atol=1.e-10)
     assert a.id.is_unique and np.allclose(v,np.linalg.norm(a[['vx','vy','vz']],axis=1),rtol=1.e-6)
     a['speed']=v
     a['inlet']=label
     a['seed']=seed
     a['mode']=mode
     f=feed[a.id]
     assert np.allclose(a.t0,f[:,0]*3.5e-6,atol=1e-8)
     a['r0']=np.hypot(f[:,1],f[:,2])
     a['v0']=np.linalg.norm(f[:,4:7],axis=1)
     a['vz0']=f[:,6]
     a['dt_ms']=1000*(a.t-a.t0)
     a['flight_ms']=1000*(a.t-a.tlast)
     a['dK']=.5*(v*v-a.v0**2)
     a['work_error']=a.dK-a[['W_'+k for k in kinds]].sum(axis=1)+9.81*(a.z-.047-.5*3.5e-6*(a.vz-a.vz0))
     assert a.work_error.abs().max()<.0001
     assert (a.n_pair.eq(0).all())==(mode=='off')
     a['slow']=a.speed<5
     a['above']=a.z>.0225
     a['outer_clear']=a.minouter>.0225
     a['hit']=a.n_rail>0
     a['peak5']=a.vmax>=5
     parts.append(a)
 return pd.concat(parts,ignore_index=True)


def paths():
 with ZipFile(root/'runs.zip') as z:
  return {mode:pd.DataFrame(np.frombuffer(z.read('0_9775_'+mode+'.path'),dtype='<f4').reshape(-1,len(PATH)),columns=PATH) for mode in ('on','off')}


if __name__=='__main__':
 d=load()
 print(d.groupby(['mode','slow'])[['speed','vmax','v55','v80','z','minz','z55','vz55','z80','above','outer_clear','hit','peak5','dt_ms','flight_ms','n_pair','n_rail']].mean().round(4).T)
 a=d[d['mode']=='on']
 print(a.groupby(['slow','hit','above']).size())
 print(a.groupby(['slow','hit'])[['W_pair','W_floor','W_tube','W_hub','W_rail','outerPairWork','zlast','rlast','rrail','zrail','up_pair','up_rail','peakvz','vmax']].mean().round(3).T)
 print(pd.crosstab(a.slow,a.lastKind),pd.crosstab(a.slow,a.peakKind))
 print(a[a.slow][['z','vmax','z55','v55','v80','vz55','z80','minouter','zlast','rlast','rrail','dt_ms','flight_ms']].quantile([.1,.5,.9]).round(4).T)
