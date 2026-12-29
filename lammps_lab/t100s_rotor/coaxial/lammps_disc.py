"""V3.3 LAMMPS solver with open vanes, a stepped hub and replenished feed."""
import math
import numpy as np
from numba import njit
from ..lammps_disc import _wall, _parameters, engine, PAIR, DT, PHASES, TOP
from .geometry import rotor_kwargs
from .inlet import layout, schedule, inject
from .slots import sections


@njit(cache=True)
def _machine(step, ids, xyz, out, v, spin, torque, pair_force, ticks, prev, events,
             stats, segments, params, spec, shaft, repeat):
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
        if active and not repeat:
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
        # The box extends beyond the absorber. Mark actual crossings
        # before LAMMPS migrates outflow, without predicting accelerations.
        if z >= TOP:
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
        # Three closed cylinders approximate the boss, shaft and cap.
        # The centreline is a valid impact point: its normal is vertical.
        if r < hub+rad:
            for k in range(len(shaft)):
                radius,lo,hi = shaft[k]
                speed = 0. if k==len(shaft)-1 else omega
                dr, dz = max(r-radius,0.), z-min(hi,max(lo,z))
                dist = math.hypot(dr,dz)
                if dist < rad:
                    stats[2] = max(stats[2],rad-dist)
                    if dist > 0.:
                        scale = dr/(max(r,1.e-30)*dist)
                        nx,ny,nz = x*scale,y*scale,dz/dist
                        _wall(i,nx,ny,nz,rad-dist,-speed*(y-rad*ny),speed*(x-rad*nx),
                              v,spin,out,torque,params)
        if z >= h+rad:
            continue
        u,b = x*cs+y*sn,y*cs-x*sn
        upper = max(0.,z-(h-.5*thick))
        rr = rad+.5*thick
        best = rr*rr
        bx = by = zl = 0.
        for k in range(len(segments)):
            dx,dy = u-segments[k,0],b-segments[k,1]
            ax,ay = segments[k,2],segments[k,3]
            frac = max(0.,min(1.,(dx*ax+dy*ay)*segments[k,4]))
            dx -= frac*ax
            dy -= frac*ay
            low = segments[k,5]
            dz = upper + (min(z-low-.5*thick,0.) if low else 0.)
            d2 = dx*dx+dy*dy+dz*dz
            if d2 < best:
                best,bx,by,zl = d2,dx,dy,dz
        if best < rr*rr:
            dist = math.sqrt(max(1e-30,best))
            nx,ny,nz = (cs*bx-sn*by)/dist,(sn*bx+cs*by)/dist,zl/dist
            stats[2] = max(stats[2],rr-dist)
            fx,fy,fz = out[i,0],out[i,1],out[i,2]
            _wall(i,nx,ny,nz,rr-dist,-omega*(y-rad*ny),omega*(x-rad*nx),
                  v,spin,out,torque,params)
            if not repeat:
                stats[3] += 1
                # Net work on grains at the point of contact, including spin.
                ux = v[i,0]-rad*(spin[i,1]*nz-spin[i,2]*ny)
                uy = v[i,1]-rad*(spin[i,2]*nx-spin[i,0]*nz)
                uz = v[i,2]-rad*(spin[i,0]*ny-spin[i,1]*nx)
                stats[6] += dt*((out[i,0]-fx)*ux+(out[i,1]-fy)*uy+(out[i,2]-fz)*uz)


def simulate(rpm=1000, flow=.55, phase_id=0, *, contacts=True, dt=DT,
             duration=.24, limit=None, g=None, tail=.12, batch=.0005, frames=None, supply=inject):
    """Feed for duration, then drain. Times in seconds, mass in kg."""
    g = rotor_kwargs() if g is None else g
    R, d = g["radius"], g["diameter"]
    mass, params = _parameters(g)
    spec = (dt,R,g["blade_height"],g["blade_thickness"],g["hub_radius"],
            *g["hood"],rpm*math.pi/30,phase_id*math.pi/PHASES,mass)
    segments, shaft = sections(g), np.array([*g["hub_steps"],g["fixed_axle"]])
    grid = layout(g,100+phase_id)
    due = schedule(flow,mass,dt,duration,limit)
    stride = max(1,round(batch/dt))
    # Round up to a batch boundary. The number at every such boundary is
    # floor(flow*time/mass), independent of the opening area.
    ticks = ((due+stride-1)//stride)*stride
    n = len(ticks)
    events = np.full((n,7),-1.)
    prev = np.zeros((n,3))
    stats = np.zeros(7)
    errors, arrays, ledger = [], [], []
    names = ("v","omega","torque","f")
    step = made = skipped = 0
    end = max(round(duration/dt),int(ticks[-1])) + round(tail/dt)
    window = max(1,round(.02/dt))
    last = (0,0,0,0)
    lmp = engine()
    try:
        if lmp.extract_setting("world_size") != 1:
            raise RuntimeError("Use one MPI rank per job")
        interaction = ("pair_style granular\npair_coeff * * "+PAIR if contacts
                       else f"pair_style zero {d}\npair_coeff * *")
        lmp.commands_string(f"""units si
atom_style sphere
boundary f f f
atom_modify sort 0 0
region box block -0.114 0.114 -0.114 0.114 -0.01 {TOP+.005} units box
create_box 1 box
comm_modify vel yes
{interaction}
neighbor 0.00075 bin
neigh_modify delay 0 every 1 check yes binsize 0.008
fix integrator all nve/sphere
fix machine all external pf/callback 1 1
thermo 1000000
thermo_modify lost ignore
timestep {dt}""")

        def forces(_, tick, count, tags, coords, ext):
            try:
                if frames is not None and tick%150==0 and tick!=step:
                    active = events[tags-1,0]==-1.
                    frames.append([round(tick*dt*1000,4),np.round(coords[active]*1000,3).ravel().tolist()])
                if count:
                    _machine(tick,tags,coords,ext,*arrays,ticks,prev,events,stats,
                             segments,params,spec,shaft,tick==step)
            except Exception as exc:
                ext[:] = 0
                if not errors:
                    errors.append(exc)

        lmp.set_fix_external_callback("machine",forces)
        while step < end:
            stop = int(np.searchsorted(ticks,step,side="right"))
            add = stop-made
            if add:
                size = int(lmp.extract_global("nlocal"))
                current = lmp.numpy.extract_atom("x")[:size] if size else np.empty((0,3))
                pos = supply(grid,made,add,g,current)
                skipped += int(np.count_nonzero(np.any(pos[:,:2]!=grid[np.arange(made,stop)%len(grid)],axis=1)))
                prev[made:stop] = pos
                vel = np.zeros_like(pos)
                vel[:,2] = -1.5
                if lmp.create_atoms(add,list(range(made+1,stop+1)),[1]*add,
                                    pos.ravel().tolist(),vel.ravel().tolist()) != add:
                    raise ArithmeticError("Failed to insert batch")
                lmp.numpy.extract_atom("radius")[size:size+add] = d/2
                lmp.numpy.extract_atom("rmass")[size:size+add] = mass
                made = stop
                # create_atoms can reallocate the underlying C++ storage.
                arrays[:] = [lmp.numpy.extract_atom(name) for name in names]
            if step%window == 0 or (made==n and stats[1]+stats[5]==n):
                ids = lmp.numpy.extract_atom("id")[:int(lmp.extract_global("nlocal"))] if made else np.array([],int)
                stock = int(np.count_nonzero(events[ids-1,0]==-1))
                now = (made,int(stats[1]),int(stats[5]),stock)
                delta = [a-b for a,b in zip(now,last)]
                if delta[0] != sum(delta[1:]):
                    lost = np.setdiff1d(np.flatnonzero(events[:made,0]==-1),ids-1)
                    raise ArithmeticError(f"Unbalanced {rpm=} {flow=} {step=} {delta=} {lost=} {prev[lost]}")
                ledger.append([step*dt,*delta,stock])
                last = now
                if made==n and stock==0:
                    break
            if not made:
                step = int(ticks[0])
                lmp.command(f"reset_timestep {step}")
                continue
            next_tick = min(end,(step//window+1)*window,int(ticks[made]) if made<n else end)
            lmp.command(f"run {next_tick-step} pre {'yes' if add else 'no'} post no")
            if errors:
                raise errors[0]
            step = next_tick
            if any(a.ctypes.data != lmp.numpy.extract_atom(k).ctypes.data for a,k in zip(arrays,names)):
                raise RuntimeError("Atom storage changed during integration")
        ids = np.flatnonzero(events[:,0]>=0)
        top_ids = np.flatnonzero(events[:,0]==-2)
        retained = np.flatnonzero(events[:,0]==-1)
        remaining = lmp.numpy.extract_atom("id")[:int(lmp.extract_global("nlocal"))]
        if made != n or not np.isin(retained,remaining-1).all() or len(top_ids)!=stats[5]:
            raise ArithmeticError("Incomplete outlet ledger")
        if ledger[-1][0] != step*dt:
            now = (made,len(ids),len(top_ids),len(retained))
            ledger.append([step*dt,*[a-b for a,b in zip(now,last)],len(retained)])
        version = lmp.version()
    finally:
        lmp.close()
    # phase, particle, release time, crossing time, x,y,z,vx,vy,vz
    release = ticks[ids]*dt
    ev = np.column_stack((np.full(len(ids),phase_id),ids,release,release+events[ids,0],events[ids,1:]))
    if stats[1]!=len(ids) or sum(row[1]-sum(row[2:5])!=0 for row in ledger):
        raise ArithmeticError("Invalid final mass ledger")
    if (not len(ev) or not np.isfinite(ev).all() or stats[2]>=.2*d or stats[4]
            or not np.allclose(np.hypot(ev[:,4],ev[:,5]),R,atol=1e-9,rtol=0)
            or bool(stats[0])!=contacts or not stats[3]):
        raise ArithmeticError(f"Invalid run {rpm} {flow} {phase_id}: {stats}, exits={len(ids)}")
    return ev,dict(phase=phase_id,engine=version,injected=n,exited=len(ev),mass=mass,
                   top_ids=top_ids.tolist(),retained_ids=retained.tolist(),repositioned=skipped,
                   pair_steps=int(stats[0]),wall_overlap_ratio=stats[2]/d,vane_steps=int(stats[3]),
                   net_vane_J_kg=stats[6]/(n*mass),dt=dt,ledger=ledger)
