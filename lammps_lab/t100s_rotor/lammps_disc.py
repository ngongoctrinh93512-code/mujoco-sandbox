"""LAMMPS owns sphere-sphere forces, angular dynamics and integration.
The callback supplies only gravity and analytical moving/fixed machine walls.
One serial LAMMPS instance per process. All quantities are SI.
"""
import math
import os
from pathlib import Path
import sys
import numpy as np
from numba import njit

from .geometry import rotor_kwargs
from .inlet import _feed, _geometry

PAIR = ("hertz/material 2.6e8 0.5 0.3 tangential mindlin NULL 1.0 0.4 "
        "damping coeff_restitution")
DT = 2.e-6
DURATION = .32
N = 192
PHASES = 6
TOP = 0.085  # m above the disc, absorbing boundary at the assumed auger


@njit(inline="always")
def _wall(i, nx, ny, nz, depth, wx, wy, v, spin, force, torque, params):
    # Linear spring/dashpot and Coulomb-limited slip for machine contacts.
    # Unlike V3.2, forces are in newtons and moments in N m for LAMMPS.
    rad, kn, cn, ct, mu = params
    ux = v[i, 0] - wx - rad*(spin[i, 1]*nz - spin[i, 2]*ny)
    uy = v[i, 1] - wy - rad*(spin[i, 2]*nx - spin[i, 0]*nz)
    uz = v[i, 2] - rad*(spin[i, 0]*ny - spin[i, 1]*nx)
    vn = ux*nx + uy*ny + uz*nz
    fn = kn*depth - cn*vn
    if fn <= 0.:
        return
    ux -= vn*nx
    uy -= vn*ny
    uz -= vn*nz
    drag = min(ct, mu*fn/math.sqrt(ux*ux+uy*uy+uz*uz+1e-30))
    fx, fy, fz = fn*nx-drag*ux, fn*ny-drag*uy, fn*nz-drag*uz
    force[i, 0] += fx
    force[i, 1] += fy
    force[i, 2] += fz
    torque[i, 0] += rad*(nz*fy-ny*fz)
    torque[i, 1] += rad*(nx*fz-nz*fx)
    torque[i, 2] += rad*(ny*fx-nx*fy)


@njit(cache=True)
def _machine(step, ids, xyz, out, v, spin, torque, pair_force, ticks, prev, events,
             stats, segments, params, spec):
    dt, R, h, thick, hub, throat, entry, edge, omega, phase, mass = spec
    rad = params[0]
    cs, sn = math.cos(phase+omega*step*dt), math.sin(phase+omega*step*dt)
    for i in range(len(ids)):
        j = ids[i]-1
        x, y, z = xyz[i,0], xyz[i,1], xyz[i,2]
        out[i,0] = out[i,1] = out[i,2] = 0.
        if events[j,0] != -1.:
            continue
        active = (pair_force[i,0]**2+pair_force[i,1]**2+pair_force[i,2]**2) > 1.e-24
        if step < ticks[j]:
            if active:
                stats[4] += 1
            continue
        if active:
            stats[0] += 1
        r = math.sqrt(x*x+y*y)
        if r >= R:
            # Interpolate first crossing along this Verlet drift. v is the
            # half-step velocity used for the drift. Keep the outflow open.
            x0, y0, z0 = prev[j,0], prev[j,1], prev[j,2]
            dx, dy = x-x0, y-y0
            dot = x0*dx+y0*dy
            gap = R*R-x0*x0-y0*y0
            q = gap/(dot+math.sqrt(dot*dot+gap*(dx*dx+dy*dy)))
            events[j,0] = (step-1+q-ticks[j])*dt
            events[j,1],events[j,2],events[j,3] = x0+q*dx,y0+q*dy,z0+q*(z-z0)
            events[j,4],events[j,5],events[j,6] = v[i,0],v[i,1],v[i,2]
            stats[1] += 1
            continue
        prev[j,0],prev[j,1],prev[j,2] = x,y,z
        out[i,2] = -9.81*mass
        # LAMMPS may remove a sphere during migration, before the next
        # force callback. Predict the next Verlet drift above all walls.
        # Mark such IDs separately. They can never generate rim events.
        if z > TOP-.005:
            vz_next = v[i,2]+dt*(pair_force[i,2]/mass-9.81)
            if z >= TOP or z+dt*vz_next >= TOP:
                events[j,0] = -2.
                stats[5] += 1
            continue
        if z > edge-rad:
            dr, dh = r-throat, z-entry
            slope = (entry-edge)/(R-throat)
            if dr-slope*dh > 0:
                inv = 1/math.sqrt(1+slope*slope)
                gap, nr, nz = -(slope*dr+dh)*inv, -slope*inv, -inv
            elif dh >= 0:
                gap, nr, nz = -dr, -1., 0.
            else:
                gap = math.sqrt(dr*dr+dh*dh)
                nr, nz = dr/gap, dh/gap
            if gap < rad:
                stats[2] = max(stats[2],rad-gap)
                _wall(i,nr*x/r,nr*y/r,nz,rad-gap,0.,0.,v,spin,out,torque,params)
        if z < rad:
            stats[2] = max(stats[2],rad-z)
            _wall(i,0.,0.,1.,rad-z,-omega*y,omega*x,v,spin,out,torque,params)
        if z >= h+rad:
            continue
        u,b = x*cs+y*sn,y*cs-x*sn
        zl = max(0.,z-(h-.5*thick))
        rr = rad+.5*thick
        best = rr*rr
        bx = by = 0.
        for k in range(len(segments)):
            dx,dy = u-segments[k,0],b-segments[k,1]
            ax,ay = segments[k,2],segments[k,3]
            frac = max(0.,min(1.,(dx*ax+dy*ay)*segments[k,4]))
            dx -= frac*ax
            dy -= frac*ay
            d2 = dx*dx+dy*dy+zl*zl
            if d2 < best:
                best,bx,by = d2,dx,dy
        if best < rr*rr:
            dist = math.sqrt(max(1e-30,best))
            nx,ny,nz = (cs*bx-sn*by)/dist,(sn*bx+cs*by)/dist,zl/dist
            stats[2] = max(stats[2],rr-dist)
            stats[3] += 1
            _wall(i,nx,ny,nz,rr-dist,-omega*(y-rad*ny),omega*(x-rad*nx),
                  v,spin,out,torque,params)
        if r < hub+rad:
            rh,zh = max(r-hub,0.),max(z-h,0.)
            dist = math.sqrt(rh*rh+zh*zh)
            if dist < rad:
                stats[2] = max(stats[2],rad-dist)
                if dist > 0. and r > 0.:
                    nx,ny,nz = x/r*rh/dist,y/r*rh/dist,zh/dist
                    _wall(i,nx,ny,nz,rad-dist,-omega*(y-rad*ny),omega*(x-rad*nx),
                          v,spin,out,torque,params)


def _parameters(g):
    rad = .5*g['diameter']
    mass = math.pi/6*g['diameter']**3*g['density']
    kn, lo, hi = 80000., 0., .999999
    for _ in range(48):
        b = (lo+hi)*.5
        if math.exp(-2*b*math.acos(b)/math.sqrt(1-b*b)) > g['restitution']:
            lo = b
        else:
            hi = b
    return mass, (rad, kn, 2*b*math.sqrt(kn*mass), .25*math.sqrt(kn*mass), g['mu'])


def engine():
    # Allow the matching wheel's Python wrapper + native library in a separate environment.
    if os.environ.get("LAMMPS_SITE"):
        sys.path.append(str(Path(os.environ["LAMMPS_SITE"]).resolve()))
    from lammps import lammps
    return lammps(cmdargs=["-log","none","-screen","none"])


def pulse(rpm, flow, phase_id, *, contacts=True, dt=DT, frames=None):
    g = rotor_kwargs()
    R, d = g["radius"], g["diameter"]
    mass, params = _parameters(g)
    omega,phase = rpm*math.pi/30,phase_id*math.pi/PHASES
    spec = (dt,R,g['blade_height'],g['blade_thickness'],g['hub_radius'],
            *g["hood"],omega,phase,mass)
    segments = _geometry(g['blade_segments'],g['blades'],R)
    xy,ticks,speed,_ = _feed(N,100+phase_id,d,g["feed_x"],0.,g["feed_radius"],
                             flow,mass,1.5,dt)
    # Pre-space the train along z, coasting to the inlet with identical
    # positions and release times. Reject any interaction before injection.
    pos = np.column_stack((xy,g["feed_z"]+ticks*dt*speed))
    vel = np.zeros_like(pos)
    vel[:,2] = -speed
    events = np.full((N,7),-1.)
    prev = pos.copy()
    stats = np.zeros(6)
    errors = []
    lmp = engine()
    try:
        if lmp.extract_setting("world_size") != 1:
            raise RuntimeError("Use one MPI rank per pulse")
        lmp.commands_string(f"""units si
atom_style sphere
boundary f f f
atom_modify sort 0 0
region box block -0.114 0.114 -0.114 0.114 -0.01 {TOP} units box
create_box 1 box""")
        made = lmp.create_atoms(N,list(range(1,N+1)),[1]*N,pos.ravel().tolist(),vel.ravel().tolist())
        if made != N:
            raise ArithmeticError("Invalid injection layout")
        interaction = ("pair_style granular\npair_coeff * * "+PAIR if contacts
                       else "pair_style zero 0.0025\npair_coeff * *")
        lmp.commands_string(f"""set type 1 diameter {d} density {g['density']}
comm_modify vel yes
{interaction}
neighbor 0.00075 bin
neigh_modify delay 0 every 1 check yes binsize 0.008
fix integrator all nve/sphere
fix machine all external pf/callback 1 1
thermo 1000000
thermo_modify lost ignore
timestep {dt}""")
        arrays = []
        def forces(_, step, count, tags, coords, ext):
            try:
                if not count:
                    return
                if not arrays:
                    arrays.extend(lmp.numpy.extract_atom(name) for name in ("v","omega","torque","f"))
                _machine(step,tags,coords,ext,*arrays,ticks,prev,events,stats,segments,params,spec)
                if frames is not None and step % 150 == 0:
                    active = (ticks[tags-1] <= step) & (events[tags-1,0] == -1.)
                    frames.append([round(step*dt*1000,4),np.round(coords[active]*1000,3).ravel().tolist()])
            except Exception as exc:
                ext[:] = 0
                if not errors:
                    errors.append(exc)

        lmp.set_fix_external_callback("machine",forces)
        end = round(DURATION/dt)
        step = 0
        while step < end and stats[1]+stats[5] < N:
            length = min(2000,end-step)
            lmp.command(f"run {length} pre {'yes' if not step else 'no'} post no")
            if errors:
                raise errors[0]
            step += length
            if any(arr.ctypes.data != lmp.numpy.extract_atom(name).ctypes.data
                   for arr,name in zip(arrays,("v","omega","torque","f"))):
                raise RuntimeError("Atom storage changed")
        ids = np.flatnonzero(events[:,0]>=0)
        top_ids = np.flatnonzero(events[:,0]==-2)
        retained = np.flatnonzero(events[:,0]==-1)
        remaining = lmp.numpy.extract_atom("id")[:int(lmp.extract_global("nlocal"))].copy()
        if not set(retained).issubset(set(remaining-1)):
            missing = sorted(set(retained).difference(remaining-1))
            raise ArithmeticError(f"Premature loss {rpm=} {flow=} {phase_id=}: {prev[missing]} {stats}")
        if len(ids)+len(retained)+len(top_ids)!=N or len(top_ids)!=int(stats[5]):
            raise ArithmeticError("Incomplete outlet ledger")
        version = lmp.version()
    finally:
        lmp.close()
    ev = np.column_stack((np.full(len(ids),phase_id),ids,events[ids]))
    if (not len(ev) or not np.isfinite(ev).all() or stats[2] >= .2*d or stats[4]
            or not np.allclose(np.hypot(ev[:,3],ev[:,4]),R,atol=1e-9,rtol=0)
            or bool(stats[0]) != contacts or not stats[3]):
        raise ArithmeticError(f"Invalid pulse {rpm} {flow} {phase_id}: {stats}, exits={len(ids)}")
    return ev,dict(phase=phase_id,engine=version,exited=len(ev),retained=len(retained),
                   top_m=TOP,top_ids=top_ids.tolist(),retained_ids=retained.tolist(),
                   pair_force_particle_steps=int(stats[0]),wall_overlap_ratio=stats[2]/d,
                   vane_particle_steps=int(stats[3]),early_contacts=int(stats[4]),dt=dt)
