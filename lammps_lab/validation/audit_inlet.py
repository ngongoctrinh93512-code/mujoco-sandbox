"""Track original V3.4 inlet conflicts and observe stock at the end of drainage."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from t100s_rotor.coaxial import lammps_disc as disc
from t100s_rotor.coaxial.paired import load
from t100s_rotor.coaxial.inlet import inject

OUT = Path(__file__).resolve().parent/"local"/"energy_v34"


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    lmp = disc.engine()
    conflicts, stock = [],[]
    def probe(grid,start,count,g,residents):
        pos = inject(grid,start,count,g,residents)
        targets = grid[np.arange(start,start+count)%len(grid)]
        mask = np.flatnonzero(np.any(pos[:,:2]!=targets,axis=1))
        if len(mask):
            v = lmp.numpy.extract_atom("v")
            ids = lmp.numpy.extract_atom("id")
            for i in mask:
                p = np.array([*targets[i],g["feed_z"]])
                dist = np.linalg.norm(residents-p,axis=1)
                j = np.argmin(dist)
                conflicts.append([start+i,ids[j]-1,*p,*residents[j],*v[j],dist[j]])
        return pos
    machine = disc._machine
    def record(*args):
        machine(*args)
        step,ids,xyz = args[:3]
        if step==180000:
            inside = args[10][ids-1,0]==-1
            stock.extend(np.column_stack((ids[inside]-1,xyz[inside])).tolist())
    with patch.object(disc,"engine",lambda:lmp),patch.object(disc,"_machine",record):
        e,s = disc.simulate(supply=probe)
    np.testing.assert_array_equal(e,load(1000,.55,"on")[0])
    assert len(conflicts)==s["repositioned"] and len(stock)==len(s["retained_ids"])
    np.savetxt(OUT/"inlet_conflicts.csv",conflicts,delimiter=",",header="new_id,resident_id,target_x,target_y,target_z,x,y,z,vx,vy,vz,distance",comments="")
    np.savetxt(OUT/"stock.csv",stock,delimiter=",",header="id,x,y,z",comments="")
    a,b = np.asarray(conflicts),np.asarray(stock)
    print("conflicts, ascending, unique ids",len(a),sum(a[:,10]>0),len(np.unique(a[:,1])))
    print("retained by radius",np.histogram(np.hypot(b[:,1],b[:,2]),bins=[0,.018,.05,.099,.11]))


if __name__=="__main__":
    run()
