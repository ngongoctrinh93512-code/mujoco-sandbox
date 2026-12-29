"""Shared geometry and deterministic inlet layout in SI units."""
import math
import numpy as np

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
