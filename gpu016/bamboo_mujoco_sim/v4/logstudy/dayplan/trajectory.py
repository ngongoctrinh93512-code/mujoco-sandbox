"""Reconstruct a daily plan one round trip at a time in a local ENU frame.

A is the origin at the road. The optional terrain and cross-track profiles are
uniformly spaced from A to B. Positive cross-track is left when looking at B.
Supply only pre-task information or a previously completed demonstration.
A missing terrain profile implies a linear slope. Heights describe the aircraft
and the suspension point of the bundle, not the lowest point of a finite load.

This is a kinematic reconstruction, conditional on predicted duration and Wh.
The phase speeds, waits, curve noise, damping and power shape are modelling
assumptions. Rescaling to a requested duration can exceed nominal speeds.
No collision, flight-control or battery-limit decision is made here.
"""

from bisect import bisect_right
from math import ceil, cos, exp, fsum, hypot, isfinite, pi, sin, sqrt
from random import Random


def _profile(values, start, stop):
    if values is None:
        return (start, stop)
    p = tuple(map(float, values))
    if len(p) < 2 or not all(map(isfinite, p)):
        raise ValueError("Expected two or more finite profile values")
    # Anchor any small endpoint mismatch to the supplied A and B pad elevations.
    return (start, *(v + (start-p[0])*(1-i/(len(p)-1)) + (stop-p[-1])*i/(len(p)-1)
                     for i, v in enumerate(p[1:-1], 1)), stop)


def _interp(values, s):
    x = s*(len(values)-1)
    i = min(int(x), len(values)-2)
    return values[i] + (x-i)*(values[i+1]-values[i])


def _ramp(u, r):
    """Unit displacement and its derivative with smooth acceleration ramps."""
    if u > .5:
        x, v = _ramp(1.-u, r)
        return 1.-x, v
    if u >= r:
        return (u-r*.5)/(1.-r), 1./(1.-r)
    q = u/r
    return r*q**3*(1.-.5*q)/(1.-r), q*q*(3.-2.*q)/(1.-r)


def _spline(t, values):
    """Shape-preserving Hermite interpolation in travel-time coordinates."""
    h = [b-a for a, b in zip(t, t[1:])]
    slope = [(b-a)/dt for a, b, dt in zip(values, values[1:], h)]
    tangents = [slope[0]]
    for i, (a, b) in enumerate(zip(slope, slope[1:])):
        w, v = 2*h[i+1]+h[i], h[i+1]+2*h[i]
        tangents.append((w+v)/(w/a+v/b) if a*b > 0 else 0.)
    tangents.append(slope[-1])

    def at(s):
        i = min(bisect_right(t, s)-1, len(h)-1)
        u = (s-t[i])/h[i]
        a = tangents[i]
        b = 3*slope[i]-2*a-tangents[i+1]
        c = a+tangents[i+1]-2*slope[i]
        return values[i] + h[i]*u*(a+u*(b+u*c)), a+u*(2*b+u*3*c)
    return at


def _corridor(distance, terrain, offsets, sd, rng):
    # A shared centerline with a small, smoothly correlated per-trip variation.
    a, b = rng.gauss(0, sd), rng.gauss(0, sd)
    # Preserve measured profile knots even when their grid differs from the
    # spacing used for the random variation, e.g. a narrow crest at mid-span.
    grids = (max(12, ceil(distance/15)), len(terrain)-1, len(offsets)-1)
    knots = sorted({i/n for n in grids for i in range(1, n+1)})
    t, along, cross, ground = [0.], [0.], [0.], [0.]
    for s in knots:
        y = (_interp(offsets, s) + sin(pi*s)*(a+b*(2*s-1))) if s<1 else 0.
        z = _interp(terrain, s)
        # Time weights permit slower progress over steep sections.
        t.append(t[-1]+max(hypot(distance*s-along[-1], y-cross[-1])/12, abs(z-ground[-1])/4))
        along.append(distance*s)
        cross.append(y)
        ground.append(z)
    length = t[-1]
    t = [x/length for x in t]
    return (length, _spline(t, along),
            _spline(t, cross), _spline(t, ground))


def _sway(offset, speed, acc, dt, omega):
    """Exact damped linear pendulum update for a constant support acceleration."""
    # Small-angle relative displacement satisfies q''+2*zeta*w*q'+w²*q=-a.
    decay = .32*omega
    wd = sqrt(omega**2-decay**2)
    equilibrium = -acc/omega**2
    u = offset-equilibrium
    c, s = cos(wd*dt), sin(wd*dt)/wd
    k = exp(-decay*dt)
    return (equilibrium+k*(u*c+(speed+decay*u)*s),
            k*(speed*c-(omega**2*u+decay*speed)*s))


def trace(lap, route):
    """Return time-ordered rows at 1 Hz plus exact phase boundaries.

    Required lap fields: kg, seconds, wh, soc_start, soc_end (percentage points),
    first, last, seed. Required route fields: x_m, y_m, dz_m. Optional fields:
    terrain_m, corridor_m, sling_m, clearance_m, lateral_sd_m, empty_kg.
    For an aircraft-specific empty mass supply model in lap or route, or empty_kg.
    The average power in each interval is the mean of adjacent power_kw values.
    """
    kg, duration, energy, soc0, soc1 = (float(lap[k]) for k in
                                    ('kg', 'seconds', 'wh', 'soc_start', 'soc_end'))
    first, last = lap['first'], lap['last']
    rng = Random(int(lap['seed']))
    bx, by, dz = (float(route[k]) for k in ('x_m', 'y_m', 'dz_m'))
    length = float(route.get('sling_m', 10))
    clearance = float(route.get('clearance_m', 25))
    sd = float(route.get('lateral_sd_m', .75 if route.get('corridor_m') is not None else 1.8))
    model = lap.get('model', route.get('model'))
    # Empty masses follow the existing fleet/README.md reference configuration.
    # No model provided means a generic illustrative power profile only.
    masses = {'T100':64.9, 'T100S':54.9, None:60.}
    if model not in masses or model != route.get('model', model):
        raise ValueError("Unsupported or inconsistent airframe")
    empty = float(route.get('empty_kg', masses[model]))
    distance = hypot(bx, by)
    if not all(map(isfinite, (kg, duration, energy, soc0, soc1, distance, dz,
                              length, clearance, sd, empty))):
        raise ValueError("Non-finite lap or route parameter")
    if min(kg, duration, energy, distance, length, empty) <= 0 or sd < 0 or clearance <= length:
        raise ValueError("Positive task dimensions and clearance above sling length required")
    if soc1 > soc0:
        raise ValueError("SOC must not rise within a transport lap")
    ux, uy = bx/distance, by/distance
    terrain = _profile(route.get('terrain_m'), 0., dz)
    offsets = _profile(route.get('corridor_m'), 0., 0.)
    travel, along_at, cross_at, ground_at = _corridor(distance, terrain, offsets, sd, rng)
    height = clearance-length
    phases = [
        ('takeoff' if first else 'reclimb', (clearance if first else height)/3.5+1.5),
        ('empty_cruise', travel/.88+2.),
        ('descend_pickup', height/2.7+1.5),
        ('hook', rng.uniform(7., 13.)),
        ('lift', height/3.+1.5),
        ('loaded_cruise', travel/.82+2.),
        ('descend_drop', height/2.5+1.5),
        ('release', rng.uniform(5., 10.)),
    ]
    if last:
        phases.append(('land', length/2.+2.))
    ends, elapsed = [0.], 0.
    total = fsum(p[1] for p in phases)
    for _, weight in phases:
        elapsed += weight
        ends.append(duration*elapsed/total)
    ends[-1] = duration
    # Avoid microscopic steps between a phase edge and an almost identical tick.
    ticks = [float(i) for i in range(1, ceil(duration)) if all(abs(i-t)>1e-8 for t in ends)]
    times = sorted(ticks+ends)
    rows = []
    omega = sqrt(9.81/length)
    dx = dy = sx = sy = 0.
    for t in times:
        j = min(bisect_right(ends, t)-1, len(phases)-1)
        phase = phases[j][0]
        interval = ends[j+1]-ends[j]
        u = (t-ends[j])/interval
        cruise = phase in ('empty_cruise', 'loaded_cruise')
        f, rate = _ramp(u, .15 if cruise else .32)
        rate /= interval
        if cruise:
            if phase == 'loaded_cruise':
                f, rate = 1.-f, -rate
            a, da = along_at(f)
            b, db = cross_at(f)
            ground, dg = ground_at(f)
            x, y = ux*a-uy*b, uy*a+ux*b
            vx, vy = (ux*da-uy*db)*rate, (uy*da+ux*db)*rate
            z, vz = ground+clearance, dg*rate
        else:
            x, y, ground = (bx, by, dz) if phase in ('descend_pickup','hook','lift') else (0.,0.,0.)
            vx = vy = 0.
            start, stop = {
                'takeoff': (0., clearance), 'reclimb': (length, clearance),
                'descend_pickup': (clearance, length), 'hook': (length, length),
                'lift': (length, clearance), 'descend_drop': (clearance, length),
                'release': (length, length), 'land': (length, 0.),
            }[phase]
            z, vz = ground+start+(stop-start)*f, (stop-start)*rate
        if rows:
            prev = rows[-1]
            dt = t-prev['t_s']
            dx, sx = _sway(dx,sx,(vx-prev['vx_ms'])/dt,dt,omega)
            dy, sy = _sway(dy,sy,(vy-prev['vy_ms'])/dt,dt,omega)
        # Smooth alignment during descent and idealized settling at both pads.
        if phase in ('hook','release','land'):
            dx = sx = dy = sy = 0.
        scale = 1.-f if phase in ('descend_pickup','descend_drop') else 1.
        # Bounded projection of linearized swing onto the cable sphere.
        scale *= length/hypot(length,dx,dy)
        hx, hy = x+dx*scale, y+dy*scale
        hz = max(ground, z-sqrt(max(0.,length**2-(dx*scale)**2-(dy*scale)**2)))
        attached = phase in ('lift','loaded_cruise','descend_drop') or t == ends[7]
        mass = kg if attached else 0.
        # Relative shape only: induced lift, translational drag and climb work.
        # The daily energy estimator supplies the integral, not this shape.
        gross = empty+1.6+mass
        shape = max(.5, 1.+18.*(gross/150.)**1.5 + .00045*hypot(vx,vy)**3
                    + gross*9.81*max(vz,.32*vz)/1000.)
        rows.append(dict(t_s=t, x_m=x, y_m=y, z_m=z, vx_ms=vx, vy_ms=vy,
                         vz_ms=vz, phase=phase, power_kw=shape, payload_kg=mass,
                         hook_x_m=hx, hook_y_m=hy, hook_z_m=hz,
                         bundle_x_m=hx if attached else None,
                         bundle_y_m=hy if attached else None,
                         bundle_z_m=hz if attached else None, ground_z_m=ground))
    areas = [(b['t_s']-a['t_s'])*(a['power_kw']+b['power_kw'])/7.2
             for a,b in zip(rows,rows[1:])]
    factor = energy/fsum(areas)
    consumed = 0.
    for i,r in enumerate(rows):
        if i:
            consumed += areas[i-1]*factor
        r['power_kw'] *= factor
        r['energy_wh'] = consumed
        r['soc_pct'] = soc0+(soc1-soc0)*consumed/energy
    rows[-1].update(energy_wh=energy, soc_pct=soc1)
    return rows
