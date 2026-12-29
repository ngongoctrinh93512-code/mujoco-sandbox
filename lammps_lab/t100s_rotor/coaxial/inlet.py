"""Mass clock and non-overlapping circular inlet, in SI units."""
import math
import numpy as np


def layout(g, seed):
    d, r, z = g["diameter"], g["feed_radius"], g["feed_z"]
    x, y = g["feed_x"], g["feed_y"]
    throat, entry, edge = g["hood"]
    if not (math.hypot(x, y)+r <= throat and r >= d/2 and
            g["blade_height"]+d/2 < z < entry-d/2 and edge-g["blade_height"] > d):
        raise ValueError("Check inlet, cover and vane clearances")
    pitch = 1.035*d
    m = math.ceil(1.4*r/pitch)
    j, i = np.mgrid[-m:m+1, -m:m+1]
    a, b = pitch*(i+.5*(j%2)), pitch*j*math.sqrt(.75)
    keep = a*a+b*b <= (r-d/2)**2
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-math.pi, math.pi)
    c, s = math.cos(angle), math.sin(angle)
    xy = np.column_stack((a[keep], b[keep])) @ [[c,s],[-s,c]] + [x,y]
    # Exclude the shaft only where the sphere actually reaches the solid.
    for radius, lo, hi in [*g["hub_steps"],g["fixed_axle"]]:
        dz = max(0., lo-z, z-hi)
        if dz < d/2:
            xy = xy[np.linalg.norm(xy,axis=1) >= radius+math.sqrt((d/2)**2-dz**2)]
    if not len(xy):
        raise ValueError("Shaft obstructs entire feed")
    rng.shuffle(xy)
    return xy


def schedule(flow, mass, dt, duration, limit=None):
    if not all(math.isfinite(v) and v > 0 for v in (flow,mass,dt,duration)):
        raise ValueError("Invalid feed clock")
    count = math.floor(duration*flow/mass)
    if limit is not None:
        count = min(count, limit)
    if count < 1:
        raise ValueError("Feed shorter than one grain")
    return np.ceil(np.arange(1,count+1)*(mass/flow/dt)).astype(np.int64)


def inject(grid, start, count, g, residents):
    """Place a batch on distinct lattice sites, skipping incoming rebounds."""
    z, d = g["feed_z"], g["diameter"]
    near = residents[np.abs(residents[:,2]-z) < d]
    if count > len(grid):
        raise ValueError("Reduce insertion interval")
    chosen = (start+np.arange(count)) % len(grid)
    if len(near):
        free = np.ones(len(grid), dtype=bool)
        for x,y,h in near:
            free &= (grid[:,0]-x)**2+(grid[:,1]-y)**2+(z-h)**2 >= d*d
        blocked = ~free[chosen]
        free[chosen] = False
        spare = np.flatnonzero(free)
        spare = np.roll(spare,-start)
        if len(spare) < blocked.sum():
            raise ArithmeticError("Inlet blocked by returning particles")
        chosen[blocked] = spare[:blocked.sum()]
    return np.column_stack((grid[chosen], np.full(count,z)))
