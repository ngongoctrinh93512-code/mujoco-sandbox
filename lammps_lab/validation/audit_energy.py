"""V3.4 diagnostic only. Each worker observes a private, unmodified V3.4 solver."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import argparse
import json
import math
import numpy as np
from numba import njit
from t100s_rotor.coaxial import lammps_disc as disc
from t100s_rotor.coaxial.lammps_disc import _machine, _wall
from t100s_rotor.coaxial.inlet import inject
from t100s_rotor.coaxial.slots import sections
from t100s_rotor.coaxial.paired import load

OUT = Path(__file__).resolve().parent/"local"/"energy_v34"
FIELDS = ("terminal", "translation", "spin", "gravity", "pair", "plate", "vane",
          "hub", "fixed", "vane_drive", "vane_outer", "vane_first_ms",
          "first_vane_s", "first_plate_s", "first_pair_s", "first_other_s",
          "first_vane_r", "last_vane_r", "vane_bursts", "last_vane_tick",
          "upcross", "rim_time", "after_exit_pair_ticks", "pair_positive", "pair_negative",
          "vane_long", "vane_inner", "vane_outer_short", "first_vane_work")


def rounded(g):
    """Round the original bent guide near its root, leave both cutouts alone."""
    walls = []
    for i,seg in enumerate(sections(g)):
        if i%5:
            walls.append(seg)
            continue
        a = seg[:2]
        b = a+seg[2:4]
        corner = g["radius"]*np.array([.485,-.305])*(1 if i==0 else -1)
        p = corner+.65*(a-corner)
        q = corner+.22*(b-corner)
        t = np.linspace(0,1,7)[:,None]
        arc = (1-t)**2*p + 2*t*(1-t)*corner + t*t*q
        path = np.vstack((a,arc,b))
        for x,d in zip(path,np.diff(path,axis=0)):
            walls.append([*x,*d,1/(d@d),0.])
    return np.array(walls)


@njit(cache=True)
def observe(step, ids, xyz, out, v, spin, torque, pair, ticks, prev, events,
            stats, segments, params, spec, shaft, repeat, log, stride, end, zfeed):
    # Pair force/torque are evaluated before the external machine callback.
    raw = torque[:len(ids)].copy()
    _machine(step,ids,xyz,out,v,spin,torque,pair,ticks,prev,events,
             stats,segments,params,spec,shaft,repeat)
    dt,R,h,thick,hub,throat,entry,edge,omega,phase,mass = spec
    rad = params[0]
    inertia = .4*mass*rad**2
    # At an insertion boundary the last and the next run each own half a kick.
    half = repeat or step==end or (step<=ticks[-1] and step%stride==0)
    delta = dt*.5 if half else dt
    cs,sn = math.cos(phase+omega*step*dt),math.sin(phase+omega*step*dt)
    temp = np.zeros((1,3))
    moment = np.zeros((1,3))
    for i in range(len(ids)):
        j = ids[i]-1
        a = log[j]
        if events[j,0]!=-1:
            if a[0]==0:
                a[0] = 1 if events[j,0]>=0 else 2
                a[1] = .5*(v[i,0]**2+v[i,1]**2+v[i,2]**2)
                a[2] = .5*inertia/mass*(spin[i,0]**2+spin[i,1]**2+spin[i,2]**2)
            if pair[i,0] or pair[i,1] or pair[i,2]:
                a[22] += 1
            continue
        x,y,z = xyz[i,0],xyz[i,1],xyz[i,2]
        if z>=zfeed and v[i,2]>0 and not repeat:
            a[20] = 1
        if x*x+y*y > (.9*R)**2:
            a[21] += delta
        # Use the kinetic energy identity dK = impulse dot midpoint velocity.
        # This also includes work of contact torques on particle rotation.
        vz = v[i,2]+.5*delta*(pair[i,2]+out[i,2])/mass
        a[3] -= delta*9.81*vz
        if (out[i,0]==0 and out[i,1]==0 and out[i,2]==-9.81*mass
                and pair[i,0]==0 and pair[i,1]==0 and pair[i,2]==0
                and torque[i,0]==0 and torque[i,1]==0 and torque[i,2]==0):
            continue
        vel = (v[i,0]+.5*delta*(pair[i,0]+out[i,0])/mass,
               v[i,1]+.5*delta*(pair[i,1]+out[i,1])/mass,vz)
        w = (spin[i,0]+.5*delta*torque[i,0]/inertia,spin[i,1]+.5*delta*torque[i,1]/inertia,
             spin[i,2]+.5*delta*torque[i,2]/inertia)
        wp = ww = 0.
        for k in range(3):
            wp += pair[i,k]*vel[k]+raw[i,k]*w[k]
            ww += (out[i,k]+(9.81*mass if k==2 else 0.))*vel[k]+(torque[i,k]-raw[i,k])*w[k]
        wp *= delta/mass
        ww *= delta/mass
        a[4] += wp
        a[23 if wp>0 else 24] += wp
        age = (step-ticks[j])*dt
        if wp and a[14]==0:
            a[14] = age
        if not ww:
            continue
        # Remove the plate and fixed axle explicitly, including simultaneous
        # floor/blade and shaft/cap contacts. The other zones are disjoint.
        r = math.hypot(x,y)
        drive = omega*(x*out[i,1]-y*out[i,0]+torque[i,2]-raw[i,2])*delta/mass
        if z<rad or (r<shaft[-1,0]+rad and z>shaft[-1,1]-rad):
            floor = z<rad
            temp[0,:] = 0.
            moment[0,:] = 0.
            if floor:
                _wall(0,0.,0.,1.,rad-z,-omega*y,omega*x,v[i:i+1],spin[i:i+1],temp,moment,params)
            else:
                dr = max(r-shaft[-1,0],0.)
                dz = z-min(shaft[-1,2],max(shaft[-1,1],z))
                dist = math.hypot(dr,dz)
                if 0.<dist<rad:
                    factor = dr/(max(r,1.e-30)*dist)
                    _wall(0,x*factor,y*factor,dz/dist,rad-dist,0.,0.,v[i:i+1],spin[i:i+1],temp,moment,params)
            work = 0.
            for k in range(3):
                work += temp[0,k]*vel[k]+moment[0,k]*w[k]
            work *= delta/mass
            a[5 if floor else 8] += work
            if work and a[13 if floor else 15]==0:
                a[13 if floor else 15] = age
            ww -= work
            drive -= omega*(x*temp[0,1]-y*temp[0,0]+moment[0,2])*delta/mass
        if abs(ww)<1e-13:
            continue
        if r<hub+rad or z>edge-rad:
            a[7 if r<hub+rad else 8] += ww
            if a[15]==0:
                a[15] = age
            continue
        a[6] += ww
        a[9] += drive
        if r>.8*R:
            a[10] += ww
        if not a[12]:
            a[12] = age
            a[16] = r
        a[17] = r
        if age-a[12]<.001:
            a[11] += ww
        if not a[18] or (step-a[19])*dt>=.001:
            a[18] += 1
        a[19] = step
        if a[18]==1:
            a[28] += ww
        u,b = x*cs+y*sn,y*cs-x*sn
        best = 1.e9
        winner = -1
        for k in range(len(segments)):
            dx,dy = u-segments[k,0],b-segments[k,1]
            ax,ay = segments[k,2],segments[k,3]
            frac = max(0.,min(1.,(dx*ax+dy*ay)*segments[k,4]))
            low = segments[k,5]
            dz = max(0.,z-(h-.5*thick)) + (min(z-low-.5*thick,0.) if low else 0.)
            d2 = (dx-frac*ax)**2+(dy-frac*ay)**2+dz*dz
            if d2<best:
                winner,best = k,d2
        n = len(segments)//2
        m = winner%n
        a[25 if m<n-4 else (26 if m<n-2 else 27)] += ww


def run(case):
    bend = case.startswith("bend")
    contacts = "off" not in case
    fixed = case.endswith("matched")
    duration = .24
    dt = 2.e-6
    batch = .0005
    tail = .12
    g = disc.rotor_kwargs()
    log = None
    positions = []
    if fixed:
        with np.load(OUT/("bend.npz" if bend else "straight.npz")) as f:
            fixed_pos = f["positions"]
    def supply(grid,start,count,g,residents):
        pos = fixed_pos[start:start+count] if fixed else inject(grid,start,count,g,residents)
        positions.append(pos.copy())
        return pos
    def callback(*args):
        nonlocal log
        if log is None:
            log = np.zeros((len(args[8]),len(FIELDS)))
        observe(*args,log,round(batch/dt),round((duration+tail)/dt),g["feed_z"])
    # Patches are scoped to a single worker process. Physics code, original
    # archive and its fingerprint are intentionally not changed.
    with patch.object(disc,"_machine",callback), \
         patch.object(disc,"sections",rounded if bend else sections):
        e,s = disc.simulate(g=g,duration=duration,contacts=contacts,dt=dt,batch=batch,tail=tail,supply=supply)
    if case in ("straight","off_matched"):
        expected,_,_ = load(1000,.55,"on" if contacts else "off")
        np.testing.assert_array_equal(e,expected)
    ids = e[:,1].astype(int)
    err = log[ids,1:3].sum(axis=1)-1.125-log[ids,3:9].sum(axis=1)
    np.savez_compressed(OUT/(case+".npz"),events=e,stats=json.dumps(s),work=log,
                        fields=np.array(FIELDS),positions=np.vstack(positions))
    print(case,len(e),np.linalg.norm(e[:,7:],axis=1).mean(),np.max(abs(err)),flush=True)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run,["straight","off","bend"]))
        list(pool.map(run,["off_matched","bend_off_matched"]))
