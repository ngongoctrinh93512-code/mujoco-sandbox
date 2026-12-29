"""Run three independent SI-unit granular benchmarks in LAMMPS."""
import csv
import json
import math
import os
from pathlib import Path
from lammps import lammps
from rebound import estimate

OUT = Path(__file__).resolve().parent / "local"
OUT.mkdir(exist_ok=True)
os.environ["OMP_NUM_THREADS"] = "1"

def simulate(case, dt, rolling=0.0):
    tag = f"{case}_{rolling}_{dt:g}"
    pair = case == "pair"
    if pair:
        init = """create_atoms 1 single -0.012 0 0 units box
create_atoms 1 single 0.012 0 0 units box
group left id 1
group right id 2
velocity left set 1 0 0 units box
velocity right set -1 0 0 units box"""
    else:
        z = 0.202 if case == "impact" else 0.00201
        init = f"create_atoms 1 single 0 0 {z} units box"
    angle = math.radians(10 if case == "slope" else 0)
    contact = ("hertz/material 2.6e8 0.5 0.3 tangential mindlin NULL 1.0 0.4 "
               f"rolling sds 1000 0.001 {rolling} damping coeff_restitution")
    wall = "" if pair else f"""fix grav all gravity 9.81 vector {math.sin(angle)} 0 {-math.cos(angle)}
fix floor all wall/gran granular {contact} zplane 0 NULL"""
    duration = dict(impact=0.203, pair=0.025, slope=0.6)[case]
    deck = f"""units si
atom_style sphere
boundary f f f
region cell block -0.5 0.5 -0.05 0.05 -0.02 0.4 units box
create_box 1 cell
{init}
set type 1 diameter 0.004 density 1300
comm_modify vel yes
neighbor 0.001 bin
neigh_modify delay 0 every 1 check yes
pair_style granular
pair_coeff * * {contact}
{wall}
fix integrate all nve/sphere
timestep {dt}
thermo 1000000
run {round(duration/dt)}
"""
    (OUT / (tag+".in")).write_text(deck,encoding="ascii")
    sim = lammps(cmdargs=["-log","none","-screen","none"])
    try:
        if not sim.has_package("GRANULAR"):
            raise RuntimeError("GRANULAR missing")
        if case == "impact":
            start = 0.2017
            # Only sample the short interval containing the first impact.
            sim.commands_string(deck.rsplit("run ",1)[0] + f"run {round(start/dt)}")
            path = OUT / (tag+".csv")
            with path.open("w",newline="") as f:
                w = csv.writer(f)
                w.writerow(["time_s","vz_m_s","z_m"])
                for i in range(round((duration-start)/dt)):
                    sim.command("run 1 pre no post no")
                    w.writerow([start+(i+1)*dt,sim.extract_atom("v")[0][2],sim.extract_atom("x")[0][2]])
            return {"restitution":estimate(path)}
        sim.commands_string(deck)
        v = sim.extract_atom("v")
        if pair:
            ids = sim.extract_atom("id")
            speeds = {ids[i]:v[i][0] for i in range(2)}
            a,b = speeds[1],speeds[2]
            return {"restitution":(b-a)/2,"momentum_error":abs(a+b)/2}
        x = sim.extract_atom("x")[0][0]
        return {"travel_m":x,"speed_m_s":v[0][0],"omega_rad_s":sim.extract_atom("omega")[0][1]}
    finally:
        sim.close()

if __name__ == "__main__":
    results = {}
    for dt in (1e-6,5e-7):
        row = {"impact":simulate("impact",dt),"pair":simulate("pair",dt)}
        results[str(dt)] = row
        print(dt,row,flush=True)
    for dt in (1e-5,5e-6):
        row = {str(mu):simulate("slope",dt,mu) for mu in (0,0.02,0.05)}
        results[str(dt)] = row
        print(dt,row,flush=True)
    (OUT/"results.json").write_text(json.dumps(results,indent=2))

    for dt in (1e-6,5e-7):
        for case in ("impact","pair"):
            assert abs(results[str(dt)][case]["restitution"]-0.5) < 0.03
        assert results[str(dt)]["pair"]["momentum_error"] < 0.01
    for dt in (1e-5,5e-6):
        a,b,c = results[str(dt)].values()
        assert a["travel_m"] > b["travel_m"] > c["travel_m"]
        assert abs(a["speed_m_s"]/0.6/(5*9.81*math.sin(math.radians(10))/7)-1) < .05
    print("PASS")
