"""Read only at agent boundaries. Record shape, position, actual contact and tension."""
from pathlib import Path
import sys,numpy as np,json
arm,case=sys.argv[1:3];p=Path(arm);sys.path.insert(0,str(p.resolve()))
from fix_env import Shift
cfg=json.loads((p/'homes.json').read_text())[case]
e=Shift(case,home=cfg['home'],first_wait=cfg['first_wait'],orders=1,known=True,camera=False,capture=True)
try:
    o,_=e.reset(seed=42)
    x=e.e;m=x._model;d=x._data
    ids=[m.geom('sling_seg_geom_'+str(k)).id for k in range(8)]+[m.geom('sling_hook_geom').id]
    out=[]
    for i in range(1100):
        o,r,t,c,info=e.step(0)
        xyz=d.geom_xpos[ids]-x._pad_B_pos
        pos=x._get_uav_state()[0]-x._pad_B_pos
        links=np.diff(xyz,axis=0); unit=links/np.maximum(1e-8,np.linalg.norm(links,axis=1,keepdims=True))
        turn=np.degrees(np.arccos(np.clip((unit[1:]*unit[:-1]).sum(1),-1,1)))
        contact=[[m.geom(g).name for g in con.geom] for con in d.contact if con.efc_address>=0 and set(con.geom).intersection(ids)]
        out.append(dict(t=x._t_s,phase=x._phase,lap=x._lap_idx,pos=pos.tolist(),chain=xyz.tolist(),angle=turn.max(),reach=np.linalg.norm(pos-xyz[-1]),contact=contact,tension=x._last_tension_N))
        if x._is_loaded or t or c:break
    Path('shapes',arm+'_'+case+'.json').write_text(json.dumps(out))
    print(case,out[-1]['phase'],out[-1]['t'],out[-1]['reach'],out[-1]['contact'])
finally:e.close()

