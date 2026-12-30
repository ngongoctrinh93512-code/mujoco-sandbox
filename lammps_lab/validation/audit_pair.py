"""Unforced two-sphere checks of the exact V3.4 pair settings, SI units."""
import math
import numpy as np
from t100s_rotor.coaxial.lammps_disc import engine,PAIR,rotor_kwargs,_parameters
from pathlib import Path
import csv


def collide(speed,offset,dt):
    g = rotor_kwargs()
    mass,params = _parameters(g)
    d = g["diameter"]
    I = .4*mass*(d/2)**2
    # Start just before contact, in the centre-of-mass frame.
    y = d*offset
    x = math.sqrt(d*d-y*y)+speed*dt*5.25
    pos = [-x/2,-y/2,0., x/2,y/2,0.]
    vel = [speed/2,0.,0.,-speed/2,0.,0.]
    lmp = engine()
    try:
        lmp.commands_string("""units si
atom_style sphere
atom_modify sort 0 0
boundary f f f
region box block -.025 .025 -.025 .025 -.025 .025 units box
create_box 1 box""")
        if lmp.create_atoms(2,[1,2],[1,1],pos,vel)!=2:
            raise RuntimeError("Could not insert the two test spheres")
        lmp.commands_string(f"""set type 1 diameter {d} density {g['density']}
comm_modify vel yes
pair_style granular
pair_coeff * * {PAIR}
neighbor 0.00075 bin
neigh_modify delay 0 every 1 check yes binsize 0.008
fix integrator all nve/sphere
timestep {dt}
run {round(.0006/dt)} post no""")
        p,v,w = [lmp.numpy.extract_atom(k)[:2].copy() for k in ("x","v","omega")]
        assert np.linalg.norm(p[0]-p[1])>d
        k0 = mass*speed**2/4
        translation = .5*mass*np.sum(v**2)
        spin = .5*I*np.sum(w**2)
        assert np.linalg.norm(v.sum(axis=0)) < 1e-10
        assert translation+spin <= k0+1.e-13
        return dict(dt_us=dt*1e6,relative_ms=speed,offset_D=offset,
                    e_measured=(v[1,0]-v[0,0])/speed if not offset else "",
                    translation_fraction=translation/k0,rotation_fraction=spin/k0,
                    total_fraction=(translation+spin)/k0)
    finally:
        lmp.close()


if __name__=="__main__":
    rows = [collide(v,offset,dt) for dt in (2e-6,1e-6,.5e-6)
            for offset in (0.,.5) for v in (1.,5.,10.,15.)]
    dest = Path(__file__).resolve().parent/"local"/"energy_v34"
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/"pair.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows[0:8]:
        print(row)
