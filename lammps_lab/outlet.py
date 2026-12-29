"""Short local DEM burst at the rim, x radial, y tangential, z up (SI).

Run with .venv_dem Python: outlet.py request.json response.json.
One batch represents a local sector of the outgoing stream, not an entire
rotating assembly. No gravity, air drag or walls in this short interval.
The nominal speed already includes the RPM conversion in MuJoCo.
"""
import json
import math
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
from lammps import lammps


def simulate(req):
    d, rho, speed, flow, rpm = (float(req[k]) for k in
                               ("diameter", "density", "speed", "flow", "rpm"))
    if not all(map(math.isfinite, (d, rho, speed, flow, rpm))) or min(d,rho,speed) <= 0 or min(flow,rpm) < 0:
        raise ValueError("Expected positive d, density and speed, nonnegative flow and rpm")
    rng = random.Random(int(req["seed"]))
    # Uncalibrated proxy: denser packets at higher feed rates. The minimum
    # pitch is 1.035d and positional jitter is bounded to +/-0.01d per axis.
    pitch = d * (1.035 + 0.25 / (1 + flow / 0.25))
    cv = float(req.get("cv", 0.18))
    alpha = float(req.get("alpha_deg", 0))
    sigma = float(req.get("alpha_sigma_deg", 5))
    pos, before = [], []
    for i in range(4):
        for j in range(4):
            for k in range(2):
                pos.append([q*pitch + d*rng.uniform(-.01,.01)
                            for q in (i-1.5,j-1.5,k-.5)])
                v = speed * max(.25, min(1.75, rng.gauss(1,cv)))
                el = math.radians(rng.gauss(alpha,sigma))
                az = math.radians(rng.gauss(0,4))
                before.append([v*math.cos(el)*math.cos(az),
                               v*math.cos(el)*math.sin(az), v*math.sin(el)])
    n = len(pos)
    # Galilean translation at speed along x keeps the simulation box small.
    stepscale = float(req.get("step_scale", 1))
    if not .1 <= stepscale <= 1:
        raise ValueError("step_scale must be in [0.1,1]")
    duration = min(0.002, 2*d/speed)
    dt = min(5e-7 * (d/.0025)*math.sqrt(rho/1600), d/(300*speed))*stepscale
    stride = max(1, round(5e-6*(d/.0025)*math.sqrt(rho/1600)/dt))
    samples = math.ceil(duration/(dt*stride))
    dt = duration/(samples*stride)
    L = 12*d
    commands = ["units si", "atom_style sphere", "boundary f f f",
                f"region box block {-L} {L} {-L} {L} {-L} {L} units box",
                "create_box 1 box"]
    for p in pos:
        commands.append("create_atoms 1 single %g %g %g units box" % tuple(p))
    commands.append(f"set type 1 diameter {d} density {rho}")
    for i,(vx,vy,vz) in enumerate(before,1):
        commands.append(f"set atom {i} vx {vx-speed} vy {vy} vz {vz}")
    commands += ["comm_modify vel yes", f"neighbor {0.3*d} bin",
                 "neigh_modify delay 0 every 1 check yes", "pair_style granular",
                 "pair_coeff * * hertz/material 2.6e8 0.5 0.3 tangential mindlin NULL 1.0 0.4 damping coeff_restitution",
                 "fix integrate all nve/sphere", f"timestep {dt}", "thermo 1000000","run 0"]
    sim = lammps(cmdargs=["-log","none","-screen","none"])
    touched = set()
    try:
        if not sim.has_package("GRANULAR"):
            raise RuntimeError("Requires GRANULAR")
        sim.commands_string("\n".join(commands))
        for _ in range(samples):
            sim.command(f"run {stride} pre no post no")
            ids = sim.extract_atom("id")
            xyz = sim.extract_atom("x")
            coords = sorted((ids[i], tuple(xyz[i][a] for a in range(3))) for i in range(n))
            for j,(b,y) in enumerate(coords):
                for a,x in coords[:j]:
                    if math.dist(x,y) < d:
                        touched.add((a,b))
        v = sim.extract_atom("v")
        vel = [None]*n
        for i in range(n):
            vel[ids[i]-1] = [v[i][0]+speed, v[i][1], v[i][2]]
    finally:
        sim.close()
    error = max(abs(sum(x[a] for x in before)-sum(x[a] for x in vel))
                for a in range(3))/(n*speed)
    if error > 1e-7:
        raise RuntimeError(f"Relative momentum error {error}")
    return dict(vel=vel, before=before, contacts=len(touched), dt_s=dt,
                duration_s=duration, pitch_m=pitch, momentum_error=error,
                sphere_mass_kg=rho*math.pi*d**3/6)


if __name__ == "__main__":
    requests = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
    response = [simulate(r) for r in requests]
    Path(sys.argv[2]).write_text(json.dumps(response, allow_nan=False), encoding="utf8")
