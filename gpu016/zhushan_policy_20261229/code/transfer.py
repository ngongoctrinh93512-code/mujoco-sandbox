"""Same numerical target on the first nominal loaded return; diagnostic only."""
from pathlib import Path
import sys,json,os,numpy as np
sys.path.insert(0,os.environ['BASE']+'/src/scene_builder_pkg')
from terrain_v26 import TerrainV26
if __name__=='__main__':
    out={}
    for p in sorted(Path('render').glob('A*')):
        s=p.name
        t=json.load(open(p/'req.json'))['t0']
        a=json.load(open('results/bank/'+s+'_0_0.json'))
        rows=[r for r in a['trace'] if t-.3<=r[0]<=t+8.3]
        t1=np.array([r[0] for r in rows])
        assert np.max(np.diff(t1))<.21 and t1[-1]>=t+8
        xy=[np.interp(t+np.arange(1,81)*.1,t1,[r[k] for r in rows]) for k in (2,3)]
        surf=TerrainV26(p/'terrain.npz').sample_all(*xy)
        assert surf['in_box'].all()
        out[s]=dict(H=float(max(surf['z_top_v26']-surf['z_cop'])),phase_change=any(r[1]!='CLIMB_CRUISE_TO_A' for r in rows))
    Path('results/transfer.json').write_text(json.dumps(out))
