"""Offline replay of a MuJoCo discharge with an optional LAMMPS near-field solver."""
import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from model_ab.physics_v3 import SpreadMuJoCoV3
from model_ab.ballistic_kernel import GranuleCloud3D
from terrain import Terrace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

OUT = HERE / "local" / "coupled"
PAYLOAD = 1.4
SEED = 42
# 1 m footprint, 0.40 m crest. Right plot is 0.15 m above the left.
TERRAIN = Terrace([-.5, -.2, .2, .5], [0., .35, .35, .15])


def aircraft(seed=SEED, *, rotor=None):
    sim = SpreadMuJoCoV3(airframe="T100S", init_payload_kg=PAYLOAD,
                         parcels_per_step=720, seed=seed, wind_speed_ms=0., gust_amp_ms=0.,
                         rotor=rotor)
    sim.reset(pos_xyz=(-12., 0., 4.), vel_xyz=(6., 0., 0.), seed=seed)
    return sim


def step(sim, emit=True):
    return sim.step_control(vel_des=(6., 0., 0.), gate_on=True,
                            disc_rpm_cmd=1000., emit_particles=emit)


def generate(seed=SEED, output=OUT):
    sim = aircraft(seed)
    cfg = sim.granule_cfg
    requests = []
    for i in range(65):
        f = step(sim, False)
        if f["discharged_step_kg"] > 1e-9:
            rpm = f["disc_rpm"]
            requests.append(dict(speed=cfg.eta * cfg.disc_R * rpm * np.pi/30,
                                 rpm=rpm, diameter=cfg.d_p_mean_m, density=cfg.rho_fert,
                                 cv=cfg.v_exit_cv, alpha_deg=cfg.alpha_deg, alpha_sigma_deg=cfg.alpha_sigma_deg,
                                 seed=seed+i, flow=f["discharged_step_kg"]/sim.control_dt))
    if not requests or f["remain_kg"] > 1e-9:
        raise RuntimeError("Incomplete discharge")
    output.mkdir(exist_ok=True, parents=True)
    inp, out = output/"request.json", output/"response.json"
    inp.write_text(json.dumps(requests, indent=2))
    default = ROOT/".venv_dem"/("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = Path(os.environ.get("DEM_PYTHON", default)).absolute()
    if not python.is_file():
        raise FileNotFoundError("Set DEM_PYTHON to the Python executable with LAMMPS installed")
    subprocess.run([python, HERE/"outlet.py", inp.resolve(), out.resolve()],
                   cwd=HERE, check=True, timeout=180)
    replies = json.loads(out.read_text(encoding="utf8"))
    if len(replies) != len(requests) or sum(r["contacts"] for r in replies) <= 0:
        raise RuntimeError("Missing outlet batches or contacts")
    return list(zip(requests,replies))


class ReplayCloud(GranuleCloud3D):
    def __init__(self, cfg, batches, key):
        super().__init__(cfg)
        self.batches, self.key, self.index = batches, key, 0

    def emit_from_uav(self, discharged_kg, emitter_pos_world, uav_vel_world,
                      uav_R, disc_rpm, n_parcels=None):
        req, response = self.batches[self.index]
        self.index += 1
        if abs(req["rpm"]-disc_rpm)>1e-7 or abs(req["flow"]*.1-discharged_kg)>1e-9:
            raise ValueError("Discharge changed since the DEM run")
        n = super().emit_from_uav(discharged_kg, emitter_pos_world, uav_vel_world,
                                  uav_R, disc_rpm, n_parcels)
        # Only replace launch velocity. Preserve parcel masses, azimuths and live pose.
        rim = (self.pos[-n:] - emitter_pos_world) @ uav_R
        c, s = rim[:,0]/self.cfg.disc_R, rim[:,1]/self.cfg.disc_R
        samples = np.asarray(response[self.key], dtype=float)
        if samples.ndim!=2 or samples.shape[1]!=3 or not np.isfinite(samples).all():
            raise ValueError("Invalid samples")
        radial, tangent, up = samples[np.arange(n)%len(samples)].T
        local = np.column_stack([radial*c-tangent*s, radial*s+tangent*c, up])
        self.vel[-n:] = local @ uav_R.T + uav_vel_world
        return n


def run(name, batches, key, terrain):
    sim = aircraft()
    if key:
        sim.cloud = ReplayCloud(sim.granule_cfg, batches, key)
    sim.cloud.terrain = terrain
    landed = []
    for i in range(65):
        f = step(sim)
        if f["landed_m"].size:
            landed.append(np.column_stack((f["landed_xy"], f["landed_m"])))
    if key and sim.cloud.index != len(batches):
        raise RuntimeError("DEM replay length mismatch")
    v = np.vstack(landed)
    x,y,m = v.T
    z = terrain.height(v[:,:2]) if terrain else np.zeros(len(m))
    bund = abs(x)<=.5
    if not np.isfinite(v).all() or abs(m.sum()-PAYLOAD)>1e-8 or sim.cloud.n_airborne:
        raise ArithmeticError("Mass ledger incomplete")
    np.savetxt(OUT/(name+".csv"),np.column_stack([x,y,z,m,bund]),delimiter=",",
               header="x_m,y_m,z_m,mass_kg,on_bund",comments="")
    return dict(mode=name, parcels=len(m), landed_kg=float(m.sum()),
                bund_g=float(m[bund].sum()*1000), bund_pct=float(100*m[bund].sum()/m.sum()),
                left_kg=float(m[x<-.5].sum()), right_kg=float(m[x>.5].sum()))


if __name__ == "__main__":
    batches = generate()
    result = []
    for label,key in [("v31",None),("inlet","before"),("dem","vel")]:
        for terrain in (None,TERRAIN):
            row = run(label+("_terrace" if terrain else "_flat"),batches,key,terrain)
            print(row,flush=True)
            result.append(row)
    with (OUT/"summary.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=result[0].keys())
        w.writeheader()
        w.writerows(result)
    print("PASS",len(batches),"batches")
