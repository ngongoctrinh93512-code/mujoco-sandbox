"""Quick independent check of loaded physics against the intended height field."""
import sys,os
from pathlib import Path
import numpy as np,json
from concurrent.futures import ProcessPoolExecutor
from joint91 import roster
def check(i):
    from env84 import Visual84
    h=Visual84(i)
    try:
        h.reset(seed=42)
        env=h.env;m=env.e._model;z=np.load(env.dir/'z_grid.npy')
        v=m.hfield_data.reshape(z.shape)*m.hfield_size[0,2]
        r=json.loads((Path('combined91runs')/(i+'_joint.json')).read_text())
        a=env.records[0];b=r['records'][0]
        assert list(a[:7])==b[:7] and list(a[8:])==b[8:] and abs(a[7]-b[7])<1e-5,(i,a,b)
        return i,float(np.max(abs(z-v))),float(abs(a[7]-b[7]))
    finally:h.close()
if __name__=='__main__':
    host=int(sys.argv[1]);jobs=[i for i,g in roster(host)]
    for arm in ('joint91','alt100_surface'):
        sys.path.insert(0,str(Path(arm).resolve()))
        with ProcessPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:rows=list(pool.map(check,jobs))
        sys.path.pop(0)
        assert len(rows)==24 and max(w for i,w,d in rows)<.0001
        print(arm,len(rows),max(w for i,w,d in rows),max(d for i,w,d in rows),flush=True)
        Path('reset100_'+arm+'_'+str(host)+'.json').write_text(json.dumps(rows))
