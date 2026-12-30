"""Isolated contacts using the actual sphere-pair engine and moving vane callback."""
import csv
import math
from pathlib import Path
import numpy as np
from t100s_rotor.coaxial import lammps_disc as disc

OUT = Path(__file__).resolve().parent / "local"
g = disc.rotor_kwargs()
mass, params = disc._parameters(g)
rad, kn, cn, ct, mu = params
d = 2*rad
inertia_per_kg = .4*rad**2
omega = 1000*math.pi/30
segments = disc.sections(g)
shaft = np.array([*g["hub_steps"],g["fixed_axle"]])
line = segments[0]
axis = np.r_[line[2:4],0.]
axis /= np.linalg.norm(axis)
normal = np.array([-axis[1],axis[0],0.])
point = np.r_[line[:2]+.6*line[2:4],.010]+normal*(rad+.5*g["blade_thickness"])
wall_speed = np.dot(omega*np.array([-point[1],point[0],0.]),normal)


def rotate(x,angle):
    c,s = math.cos(angle),math.sin(angle)
    return np.array([x[0]*c-x[1]*s,x[1]*c+x[0]*s,x[2]])


def experiment(case,dt,offset=20.37e-6,duration=.00025):
    blade = case in ("one","two")
    count = 1 if case=="one" else 2
    if blade:
        pos = np.array([rotate(point+i*normal*(d+.000012),omega*offset) for i in range(count)])
        vel = np.zeros_like(pos)
    else:
        vel = np.array([[2.,0.,0.],[-2.,0.,0.]])
        if case=="inclined":
            vel[:,1]=[1.,-1.]
        pos = np.array([[-rad,0.,.06],[rad,0.,.06]])-vel*offset
    spec=(dt,g["radius"],g["blade_height"],g["blade_thickness"],g["hub_radius"],
          *g["hood"],omega,0.,mass)
    lmp = disc.engine()
    try:
        lmp.commands_string(f"""units si
atom_style sphere
boundary f f f
atom_modify sort 0 0
region box block -0.114 0.114 -0.114 0.114 -0.01 0.09 units box
create_box 1 box
comm_modify vel yes
pair_style granular
pair_coeff * * {disc.PAIR}
neighbor 0.00075 bin
neigh_modify delay 0 every 1 check yes binsize 0.008
fix integrator all nve/sphere
fix machine all external pf/callback 1 1
thermo 1000000
thermo_modify lost error
timestep {dt}""")
        made=lmp.create_atoms(count,list(range(1,count+1)),[1]*count,pos.ravel().tolist(),vel.ravel().tolist())
        if made!=count:
            raise RuntimeError("insertion failed")
        def at(name):
            return lmp.numpy.extract_atom(name)[:count]
        at("radius")[:]=rad
        at("rmass")[:]=mass
        v,spin,torque,f=[at(k) for k in ["v","omega","torque","f"]]
        ticks=np.zeros(count,dtype=np.int64)
        prev=pos.copy()
        events=np.full((count,7),-1.)
        stats=np.zeros(7)
        end=round(duration/dt)
        rec=np.zeros((end+1,count,3,7))
        errors=[]

        def forces(_,tick,size,tags,x,out):
            try:
                if size!=count or not np.array_equal(tags,np.arange(1,count+1)):
                    raise RuntimeError("atom order changed")
                r=rec[tick]
                r[:,:,0],r[:,:,1],r[:,:,2],r[:,:,3],r[:,:,4]=x,v,spin,f,torque
                if blade:
                    disc._machine(tick,tags,x,out,v,spin,torque,f,ticks,prev,events,stats,
                                  segments,params,spec,shaft,tick==0)
                else:
                    out[:]=0.
                r[:,:,5],r[:,:,6]=out,torque-r[:,:,4]
            except Exception as exc:
                errors.append(exc)

        lmp.set_fix_external_callback("machine",forces)
        lmp.command(f"run {end} post no")
        if errors:
            raise errors[0]
        final,sp=v.copy(),spin.copy()
    finally:
        lmp.close()
    x,v0,s0,pair,qpair,ext,qwall=np.moveaxis(rec,3,0)
    delta=np.full((end+1,1,1),dt)
    delta[[0,-1]]*=.5
    vm=v0+.5*delta*(pair+ext)/mass
    sm=s0+.5*delta*(qpair+qwall)/(mass*inertia_per_kg)
    wall=ext.copy()
    if blade:
        wall[:,:,2]+=mass*9.81

    def integral(a):
        return (delta*a).sum()/mass/count

    wp=integral(pair*vm+qpair*sm)
    ww=integral(wall*vm+qwall*sm)
    grav=integral((ext-wall)*vm)
    drive=integral(omega*(x[:,:,0:1]*wall[:,:,1:2]-x[:,:,1:2]*wall[:,:,0:1]+qwall[:,:,2:3]))
    k0=.5*(vel**2).sum()/count
    k1=.5*((final**2).sum()+inertia_per_kg*(sp**2).sum())/count
    err=k1-k0-grav-ww-wp
    a=np.linalg.norm(wall,axis=2).max(1)>1e-10
    b=np.linalg.norm(pair,axis=2).max(1)>1e-10
    vn=final@rotate(normal,omega*offset) if blade else final[:,0]
    momentum=np.linalg.norm((final-vel).sum(0)-(ext*delta).sum((0,1))/mass)
    assert abs(err)<1.e-9 and momentum<1.e-9 and not (a[-1] or b[-1])
    assert a.any()==blade and b.any()==(count==2) and wp<=1e-9
    if case=="head":
        assert abs((vn[1]-vn[0])/4-.5)<.015
    if case=="one":
        assert abs(vn[0]-1.5*wall_speed)<.20
    return dict(case=case,dt_us=dt*1e6,offset_us=offset*1e6,
                e_head=(vn[1]-vn[0])/4 if case=="head" else "",
                single_local_approx_m_s=1.5*wall_speed if case=="one" else "",
                v1_m_s=vn[0],v2_m_s=vn[-1] if count==2 else "",
                k0=k0,k1=k1,pair=wp,vane=ww,drive=drive,gravity=grav,residual=err,
                momentum_error_m_s=momentum,vane_us=a.sum()*dt*1e6,pair_us=b.sum()*dt*1e6,
                simultaneous_us=(a&b).sum()*dt*1e6,
                vane_runs=int(np.sum(a[1:]&~a[:-1])),pair_runs=int(np.sum(b[1:]&~b[:-1])))


def save(name,rows):
    with (OUT/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(name,len(rows),max(abs(r["residual"]) for r in rows))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    save("micro.csv",[experiment(case,dt) for case in ("head","inclined","one","two")
                      for dt in (2e-6,1e-6,.5e-6,.25e-6)])
    save("alignment.csv",[experiment(case,dt,20e-6+(i+.5)*dt/12,.00015)
                          for case in ("head","one","two") for dt in (2e-6,1e-6,.5e-6)
                          for i in range(12)])
