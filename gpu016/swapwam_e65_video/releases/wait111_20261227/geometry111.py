"""Replay E110 only. Observe the first active cargo/terrain contact at the solver, after cruise."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,json,shutil,sys,os,subprocess
from joint91 import roster
P=Path('geometry111_double')
def setup():
    if P.exists():
        assert (P/'geometry111.py').read_bytes()==Path(__file__).read_bytes()
        return
    shutil.copytree('pace110_double',P,symlinks=True)
    p=P/'observe81.py';assert not p.is_symlink()
    s=p.read_text();a='            n+=1'
    assert s.count(a)==1
    insert="""
            if k>=3 and link and not hasattr(self,'geom111'):
                bid=j if i==e._floor else i
                cpos=c.pos.copy()
                center=e._data.geom_xpos[bid]
                direction=e._data.geom_xmat[bid].reshape(3,3)[:,2]
                v=cpos-center
                self.geom111=dict(t=e._t_s,phase=k,distance=float(c.dist),name=e._model.geom(bid).name,
                    radius=e._model.geom_size[bid,0],half=e._model.geom_size[bid,1],
                    axis=float(v@direction),tilt_deg=float(np.degrees(np.arcsin(np.clip(direction[2],-1.,1.)))),
                    offset=cpos-bp,cargo_center_above=agl,local_ground=e._ground_z(*bp[:2]),point_ground=e._ground_z(*cpos[:2]),
                    pad_offset=bp-e._judgeA,contact_offset=cpos-e._judgeA,
                    vertical_speed=bv[2],position_gap=np.linalg.norm(pos[:2]-e._pad_A_pos[:2]),body_height=pos[2]-e._pad_A_pos[2])
"""
    p.write_text(s.replace(a,a+insert))
    p=P/'verify91.py';assert not p.is_symlink()
    s=p.read_text();a='a.update(edits110=';assert s.count(a)==1
    p.write_text(s.replace(a,"a.update(geom111=getattr(meter,'geom111',None),edits110="))
    shutil.copyfile(__file__,P/'geometry111.py')
def one(i):
    a=Path('runs110')/(i+'_pace.json');p=Path('geom111')/a.name
    if not p.exists():subprocess.run([sys.executable,'-Bu',str(P/'verify91.py'),i,'pace','00','geom111'],check=True)
    x=json.load(open(p));q=x.pop('geom111');y=json.load(open(a))
    assert x==y and np.array_equal(np.load(a.with_suffix('.npz'))['rows'],np.load(p.with_suffix('.npz'))['rows'])
    assert q['phase']==3 and q['name'].startswith('bundle_col')
    print(i,q['name'],round(q['axis'],3),round(q['tilt_deg'],2),round(q['point_ground']-q['local_ground'],3),flush=True)
    return dict(case=i,**q)
if __name__=='__main__':
    host=int(sys.argv[1]);setup()
    ids=[i for i,_ in roster(host) if i in ['R2196200444','R2736796899','R2685526252']]
    assert len(ids)==(1 if host==16 else 2)
    with ThreadPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:rows=list(pool.map(one,ids))
    Path('geom111_'+str(host)+'.json').write_text(json.dumps(rows,allow_nan=False))
    print('checked',len(rows))
