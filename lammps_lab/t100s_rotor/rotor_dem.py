"""Local rotating-disc soft-sphere DEM. SI units, +z upwards, +rpm CCW viewed from above.

Numba required for regeneration only. No LAMMPS
dependency: the blades are finite kinematic segments rotating in the lab frame.
Contact law is a unilateral linear spring/dashpot with sliding Coulomb cap,
viscous tangential damping and spin. No adhesive forces or static tangential
history. The prescribed-speed rotor is rigid, perfectly flat, optionally under a smooth hood
and open at the edge. The screw outlet is represented by a fixed injection
patch. Neither screw interior nor airflow or other rotor
is modelled. This is a geometric sensitivity model, NOT a calibrated T100S.
"""
import math
import numpy as np
from numba import njit

SEGMENTS = (((.34,-.29),(.48,-.28),(.998,.045)),
            ((.105,.205),(.35,.28)), ((.54,.185),(.96,.255)))

def _geometry(groups, n, radius):
    result=[]
    for j in range(n):
        c,s=math.cos(2*math.pi*j/n),math.sin(2*math.pi*j/n)
        for group in groups:
            pts=[(radius*(x*c-y*s), radius*(x*s+y*c)) for x,y in group]
            for (x,y),(u,v) in zip(pts,pts[1:]):
                dx,dy=u-x,v-y
                result.append([x,y,dx,dy,1./(dx*dx+dy*dy)])
    return np.array(result,dtype=float).reshape(-1,5)

def _feed(n, seed, d, x, y, r, flow, mass, speed, dt):
    rng=np.random.default_rng(seed)
    pitch=d*1.035
    grid=[]
    m=math.ceil(1.4*r/pitch)
    for j in range(-m,m+1):
        for i in range(-m,m+1):
            a,b=pitch*(i+.5*(j%2)),pitch*j*math.sqrt(.75)
            if a*a+b*b <= (r-.5*d)**2:
                grid.append([a,b])
    if not grid:
        raise ValueError("Feed opening smaller than a particle")
    angle=rng.uniform(-math.pi,math.pi)
    c,s=math.cos(angle),math.sin(angle)
    xy=np.array(grid) @ np.array([[c,s],[-s,c]]) + [x,y]
    rng.shuffle(xy)
    # Each column supplies one grain per cycle. A common phase sequence
    # prevents two particles from sharing an inlet point at the same time.
    cycle=len(grid)*mass/flow
    if cycle<=dt:
        raise ValueError("Inlet rate too high")
    v=max(speed,pitch/(cycle-dt))
    releases=np.floor(np.arange(n)*(mass/flow/dt)).astype(np.int64)
    return np.ascontiguousarray(xy[np.arange(n)%len(grid)]),releases,v,len(grid)

@njit(inline="always")
def _touch(i,j,nx,ny,nz,delta,v,w,acc,tau,rad,k,dam,beta,mu,wx,wy):
    # normal points from counterpart towards ball i; w stored as r*angular_velocity
    ax,ay,az=w[i,0],w[i,1],w[i,2]
    ux,uy,uz=v[i,0]-wx,v[i,1]-wy,v[i,2]
    scale=1.
    if j>=0:
        ux-=v[j,0]
        uy-=v[j,1]
        uz-=v[j,2]
        ax+=w[j,0]
        ay+=w[j,1]
        az+=w[j,2]
        scale=0.7071067811865476
    ux-=ay*nz-az*ny
    uy-=az*nx-ax*nz
    uz-=ax*ny-ay*nx
    vn=ux*nx+uy*ny+uz*nz
    fn=k*delta-dam*scale*vn
    if fn<=0:
        return
    ux-=vn*nx
    uy-=vn*ny
    uz-=vn*nz
    ft=min(beta*scale,mu*fn/math.sqrt(ux*ux+uy*uy+uz*uz+1e-30))
    fx,fy,fz=fn*nx-ft*ux,fn*ny-ft*uy,fn*nz-ft*uz
    tx,ty,tz=2.5*(nz*fy-ny*fz),2.5*(nx*fz-nz*fx),2.5*(ny*fx-nx*fy)
    acc[i,0]+=fx;acc[i,1]+=fy;acc[i,2]+=fz
    tau[i,0]+=tx;tau[i,1]+=ty;tau[i,2]+=tz
    if j>=0:
        acc[j,0]-=fx;acc[j,1]-=fy;acc[j,2]-=fz
        tau[j,0]+=tx;tau[j,1]+=ty;tau[j,2]+=tz

@njit
def _solve(xy, release, feedz, inlet_v, rad, R, segments, h, thick, hub,
           omega, phase, dt, nsteps, k, gamma, beta, mu, pairs, stride, hood):
    n=len(release)
    p=np.zeros((n,3))
    v=np.zeros((n,3))
    w=np.zeros((n,3))
    acc=np.zeros((n,3))
    tau=np.zeros((n,3))
    live=np.empty(n,np.int64)
    nxt=np.empty(n,np.int64)
    d=2.*rad
    cell=1.35*d
    side=math.ceil(2*R/cell)+4
    # z bins hashed modulo 32. Aliases are rejected by Euclidean distance.
    head=np.full(side*side*32,-1,np.int64)
    oldcell=np.empty(n,np.int64)
    events=np.empty((n,8))
    enter=np.full(n,-1.)
    out_trace=np.empty((n*(1+nsteps//stride) if stride else 0,8))
    frame=active=exited=created=0
    max_overlap=0.
    npp=nblade=ndisk=nhub=nhood=0
    hoodflag=np.zeros(n,np.bool_)
    bladeflag=np.zeros(n,np.bool_)
    floorflag=np.zeros(n,np.bool_)
    hubflag=np.zeros(n,np.bool_)
    had=np.zeros((n,n),np.bool_)
    # Detect contact initiations, including separation and re-contact.
    previous=np.empty((n*32,2),np.int64)
    current=np.empty((n*32,2),np.int64)
    prevcount=0
    for step in range(nsteps):
        t=step*dt
        while created<n and release[created]<=step:
            i=created
            x,y=xy[i,0],xy[i,1]
            blocked=False
            for li in range(active):
                j=live[li]
                dist=(p[j,0]-x)**2+(p[j,1]-y)**2+(p[j,2]-feedz)**2
                if dist<d*d:
                    blocked=True
                    break
            if blocked:
                break
            p[i,0],p[i,1],p[i,2]=x,y,feedz
            v[i,2]=-inlet_v
            enter[i]=t
            live[active]=i
            active+=1
            created+=1
        if not active:
            if created==n:
                break
            continue
        c,s=math.cos(phase+omega*t),math.sin(phase+omega*t)
        npairs=0
        for li in range(active):
            i=live[li]
            x,y,z=p[i,0],p[i,1],p[i,2]
            if stride>0 and step%stride==0:
                out_trace[frame,0]=i;out_trace[frame,1]=t
                for j in range(3):
                    out_trace[frame,2+j]=p[i,j]
                    out_trace[frame,5+j]=v[i,j]
                frame+=1
            acc[i,0]=0.;acc[i,1]=0.;acc[i,2]=-9.81
            tau[i,0]=0.;tau[i,1]=0.;tau[i,2]=0.
            # Smooth stationary funnel, conical inner face with an upper cylindrical bore.
            if hood[0] > 0 and z > hood[2]-rad:
                r=math.sqrt(x*x+y*y)
                dr=r-hood[0]; dh=z-hood[1]
                slope=(hood[1]-hood[2])/(R-hood[0])
                if dr-slope*dh>0:
                    inv=1/math.sqrt(1+slope*slope)
                    gap=-(slope*dr+dh)*inv
                    nr,nz=-slope*inv,-inv
                elif dh>=0:
                    gap=-dr
                    nr,nz=-1.,0.
                else:
                    gap=math.sqrt(dr*dr+dh*dh)
                    nr,nz=dr/gap,dh/gap
                if gap<rad:
                    if not hoodflag[i]:nhood+=1
                    hoodflag[i]=True
                    max_overlap=max(max_overlap,rad-gap)
                    _touch(i,-1,nr*x/r,nr*y/r,nz,rad-gap,v,w,acc,tau,rad,k,gamma,beta,mu,0.,0.)
                else:
                    hoodflag[i]=False
            else:
                hoodflag[i]=False
            if z < rad:
                if not floorflag[i]:
                    ndisk+=1
                floorflag[i]=True
                max_overlap=max(max_overlap,rad-z)
                _touch(i,-1,0.,0.,1.,rad-z,v,w,acc,tau,rad,k,gamma,beta,mu,-omega*y,omega*x)
            else:
                floorflag[i]=False
            bladehit=hubhit=False
            if z<h+rad:
                # Rounded upper edge and end caps, nearest surface normal in body coordinates.
                u,b=x*c+y*s,-x*s+y*c
                zl=max(0., z-(h-thick*.5))
                rr=rad+thick*.5
                best=rr*rr
                bx=by=0.
                for si in range(len(segments)):
                    dx,dy=u-segments[si,0],b-segments[si,1]
                    a,e=segments[si,2],segments[si,3]
                    frac=max(0.,min(1.,(dx*a+dy*e)*segments[si,4]))
                    dx-=frac*a
                    dy-=frac*e
                    ds=dx*dx+dy*dy+zl*zl
                    if ds<best:
                        best=ds
                        bx,by=dx,dy
                        bladehit=True
                if bladehit:
                    dist=math.sqrt(max(1e-30,best))
                    nx,ny,nz=(c*bx-s*by)/dist,(s*bx+c*by)/dist,zl/dist
                    if not bladeflag[i]:
                        nblade+=1
                    max_overlap=max(max_overlap,rr-dist)
                    _touch(i,-1,nx,ny,nz,rr-dist,v,w,acc,tau,rad,k,gamma,beta,mu,
                           -omega*(y-rad*ny),omega*(x-rad*nx))
                if hub>0 and x*x+y*y<(hub+rad)**2:
                    r=math.sqrt(max(x*x+y*y,1e-28))
                    rh=max(r-hub,0.)
                    zh=max(z-h,0.)
                    dist=math.sqrt(rh*rh+zh*zh)
                    if dist<rad:
                        if dist<=0.:
                            raise ValueError("Hub penetration; reduce dt")
                        nx,ny,nz=x/r*rh/dist,y/r*rh/dist,zh/dist
                        hubhit=True
                        if not hubflag[i]:
                            nhub+=1
                        max_overlap=max(max_overlap,rad-dist)
                        _touch(i,-1,nx,ny,nz,rad-dist,v,w,acc,tau,rad,k,gamma,beta,mu,
                               -omega*(y-rad*ny),omega*(x-rad*nx))
            bladeflag[i]=bladehit
            hubflag[i]=hubhit
            if pairs:
                ix=int((x+R)/cell)+2
                iy=int((y+R)/cell)+2
                iz=math.floor(z/cell)
                for oz in range(iz-1,iz+2):
                    for oy in range(iy-1,iy+2):
                        base=((oz%32)*side+oy)*side+ix
                        for entry in range(base-1,base+2):
                            j=head[entry]
                            while j>=0:
                                dx=x-p[j,0]
                                dy=y-p[j,1]
                                dz=z-p[j,2]
                                ds=dx*dx+dy*dy+dz*dz
                                if ds<d*d:
                                    dist=math.sqrt(max(ds,1e-30))
                                    max_overlap=max(max_overlap,d-dist)
                                    _touch(i,j,dx/dist,dy/dist,dz/dist,d-dist,v,w,acc,tau,rad,k,gamma,beta,mu,0.,0.)
                                    if not had[i,j]:
                                        npp+=1
                                    if npairs>=len(current):
                                        raise ValueError('Over-compressed packing: reduce dt or inlet flux')
                                    current[npairs,0]=i;current[npairs,1]=j
                                    npairs+=1
                                j=nxt[j]
                key=((iz%32)*side+iy)*side+ix
                nxt[i]=head[key]
                head[key]=i
                oldcell[li]=key
        if pairs:
            for li in range(active):
                head[oldcell[li]]=-1
            for ni in range(prevcount):
                had[previous[ni,0],previous[ni,1]]=False
            for ni in range(npairs):
                had[current[ni,0],current[ni,1]]=True
            previous,current=current,previous
            prevcount=npairs
        keep=0
        for li in range(active):
            i=live[li]
            for j in range(3):
                v[i,j]+=acc[i,j]*dt
                w[i,j]+=tau[i,j]*dt
            x,y,z=p[i,0],p[i,1],p[i,2]
            vx,vy,vz=v[i,0],v[i,1],v[i,2]
            p[i,0]+=dt*vx;p[i,1]+=dt*vy;p[i,2]+=dt*vz
            if p[i,0]**2+p[i,1]**2 >= R*R:
                b=x*vx+y*vy
                a=vx*vx+vy*vy
                q=R*R-x*x-y*y
                elapsed=q/(b+math.sqrt(b*b+a*q))
                events[exited,0]=i;events[exited,1]=t+elapsed
                for j in range(3):
                    events[exited,2+j]=p[i,j]-(dt-elapsed)*v[i,j]
                    events[exited,5+j]=v[i,j]
                exited+=1
            else:
                live[keep]=i
                keep+=1
        active=keep
    return events[:exited].copy(),out_trace[:frame].copy(),enter,npp,nblade,ndisk,nhub,nhood,max_overlap/d

def simulate(rpm=1000., radius=.11, blades=2, flow=1., diameter=.0025, density=1600.,
             particle_contact=True, seed=42, n=384, dt=2.e-6, feed_x=None, feed_y=0.,
             feed_z=.03, feed_radius=None, blade_height=None, blade_start=None,
             blade_thickness=None, phase=0., trace_stride=100, blade_segments=SEGMENTS,
             hub_radius=None, feed_speed=1.5, stiffness=8.e4, restitution=.5, mu=.4, duration=.15, hood=(0.,0.,0.)):
    """Return events and trace with columns [id,t,x,y,z,vx,vy,vz], plus stats and birth times.

    Feed position fixed in lab coordinates. Geometry is specified as polylines
    on a unit-radius disc, repeated 'blades' times. For straight vanes use
    blade_segments=None. Trace samples stored every trace_stride time steps
    (set zero to disable). Exit time is the interpolated first crossing of R.
    """
    if not (n>=1 and radius>0 and density>0 and diameter>0 and flow>0 and dt>0 and
            0 < restitution <= 1 and stiffness>0 and feed_speed>0 and mu>=0 and duration>dt):
        raise ValueError("Invalid physical parameters")
    if not all(math.isfinite(a) for a in (rpm,radius,flow,diameter,density,dt,feed_speed,mu,stiffness,duration,phase)):
        raise ValueError("Nonfinite parameter")
    if not isinstance(n,(int,np.integer)) or not isinstance(trace_stride,(int,np.integer)):
        raise ValueError("Use integer n and trace_stride")
    if n>15000:
        raise ValueError("Use smaller pulses to limit contact bookkeeping memory")
    if restitution < math.exp(-2):
        raise ValueError("This underdamped law needs restitution >= exp(-2)")
    if feed_x is None:feed_x=.30*radius
    if feed_radius is None:feed_radius=.13*radius
    if blade_height is None:blade_height=.13*radius
    if blade_thickness is None:blade_thickness=.012*radius
    if hub_radius is None:hub_radius=.16*radius
    if blade_segments is None:
        inner=.2 if blade_start is None else blade_start/radius
        blade_segments=(((inner,0.),(1.,0.)),)
    if not all(math.isfinite(a) for a in (feed_x,feed_y,feed_z,feed_radius,hub_radius,blade_height,blade_thickness)):
        raise ValueError("Nonfinite geometry")
    if feed_radius < diameter/2 or hub_radius < 0 or hub_radius>=radius or blade_height <= 0 or not (0 <= blade_thickness < 2*blade_height):
        raise ValueError("Invalid rotor or inlet geometry")
    if math.hypot(feed_x,feed_y)+feed_radius>=radius or feed_z<=blade_height+diameter*.5:
        raise ValueError("The feed must start within the rotor and above all blades")
    if trace_stride<0 or (trace_stride>0 and n*duration/(dt*trace_stride)>4e6):
        raise ValueError("Disable tracing or increase trace_stride")
    mass=math.pi/6*diameter**3*density
    k=stiffness/mass
    if dt*math.sqrt(2*k)>.32:
        raise ValueError("Reduce dt for this stiffness and mass")
    lo=0.;hi=.999999
    for _ in range(48):
        b=.5*(lo+hi)
        if math.exp(-2*b*math.acos(b)/math.sqrt(1-b*b))>restitution:lo=b
        else:hi=b
    gamma=2*b*math.sqrt(k)
    omega=rpm*math.pi/30.
    xy,ticks,v0,ncol=_feed(n,seed,diameter,feed_x,feed_y,feed_radius,flow,mass,feed_speed,dt)
    if dt*max(v0,abs(omega)*radius)>.12*diameter:
        raise ValueError("Reduce dt or increase feed area. Too much motion in a single time step")
    geometry=_geometry(blade_segments,blades,radius)
    result=_solve(xy,ticks,feed_z,v0,.5*diameter,radius,geometry,blade_height,
                  blade_thickness,hub_radius,omega,phase,dt,int(round(duration/dt)),
                  k,gamma,.25*math.sqrt(k),mu,particle_contact,trace_stride,hood)
    events,trace,enter,npp,nb,nf,nh,nhood,ov=result
    stats=dict(n=n,exited=len(events),injected=int(np.sum(enter>=0)),
               particle_contacts=int(npp),blade_contacts=int(nb),disc_contacts=int(nf),
               hub_contacts=int(nh),hood_contacts=int(nhood),max_overlap_diameter=float(ov),feed_speed=float(v0),
               inlet_columns=ncol,mass_kg=float(mass),dt=dt,duration=duration,
               retained=int(np.sum(enter>=0))-len(events),nominal_pulse_s=n*mass/flow,
               last_injection_s=float(enter.max()),
               blade_height=blade_height,blade_thickness=blade_thickness,hub_radius=hub_radius)
    if len(events):
        speeds=np.linalg.norm(events[:,5:],axis=1)
        stats.update(speed_mean=float(np.mean(speeds)),speed_std=float(np.std(speeds)),
                     speed_p95=float(np.percentile(speeds,95)),
                     elevation_deg=float(np.mean(np.degrees(np.arctan2(events[:,7],np.hypot(events[:,5],events[:,6]))))))
    if not np.isfinite(events).all() or not math.isfinite(ov) or ov>=.20:
        raise ArithmeticError("Invalid trajectory or excessive relative overlap")
    return dict(events=events,trace=trace,stats=stats,birth=enter)
