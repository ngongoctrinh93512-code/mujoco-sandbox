"""V3.4 disc diagnostics. Run from lammps_lab with python -m validation.sweep."""
import argparse
import csv
import inspect
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numba import njit
from t100s_rotor.coaxial import lammps_disc as disc
from t100s_rotor.coaxial.lammps_disc import TOP, _wall

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "local"
CASES = {
    "base": {}, "mu_0381": dict(mu=.381), "mu_010": dict(mu=.1), "mu_070": dict(mu=.7),
    "e_0323": dict(ec=.323), "vane_035": dict(vw=.35), "vane_0453": dict(vw=.453),
    "roll": dict(roll=.173), "roll_soft": dict(roll=.173, kr=8000.),
    "mix": dict(mu=.381, ec=.323, roll=.173),
    "mix_vane": dict(mu=.381, ec=.323, roll=.173, vw=.453),
    "E_28": dict(E=28.52), "E_100": dict(E=100.),
    "mix_70": dict(mu=.381, ec=.323, roll=.173, E=70., nu=.25),
    "e_0323_p3": dict(ec=.323, phase=3), "mix_p3": dict(mu=.381, ec=.323, roll=.173, phase=3)
}
EXTRA = {"dt05": dict(dt=.5e-6), "dt1": dict(dt=1.e-6), "off": dict(contacts=False)}


def instrument():
    """Observe the actual closest segment in the original Numba loop. Fail on source drift."""
    src = inspect.getsource(disc._machine.py_func)
    src = src[src.index("def _machine"):]
    changes = [
        ("shaft, repeat):", "shaft, repeat, detail, vane_mu):"),
        ("best,bx,by,zl = d2,dx,dy,dz", "best,bx,by,zl = d2,dx,dy,dz\n                winner=k"),
        ("            fx,fy,fz = out", "            tx,ty,tz=torque[i,0],torque[i,1],torque[i,2]\n            fx,fy,fz = out"),
        ("v,spin,out,torque,params)\n            if not repeat:",
         "v,spin,out,torque,(params[0],params[1],params[2],params[3],vane_mu))\n            if not repeat:")
    ]
    for old, new in changes:
        if src.count(old) != 1:
            raise RuntimeError("Check observer against solver source: " + old)
        src = src.replace(old, new)
    # Only the two long segments (0, 5). Subtract simultaneous contact forces.
    src += """
            if winner%5==0:
                fx,fy,fz=out[i,0]-fx,out[i,1]-fy,out[i,2]-fz
                fn=fx*nx+fy*ny+fz*nz
                if fn<=0.:
                    continue
                tx,ty,tz=torque[i,0]-tx,torque[i,1]-ty,torque[i,2]-tz
                half=repeat or (step<=ticks[-1] and step%round(.0005/dt)==0) or step==round(.36/dt)
                delta=.5*dt if half else dt
                dm=delta/mass
                vx=v[i,0]+.5*dm*(pair_force[i,0]+out[i,0])
                vy=v[i,1]+.5*dm*(pair_force[i,1]+out[i,1])
                vz=v[i,2]+.5*dm*(pair_force[i,2]+out[i,2])
                power=0.
                for k in range(3):
                    power+=(tx if k==0 else (ty if k==1 else tz))*(spin[i,k]+.5*dm*torque[i,k]/(.4*rad**2))
                normal=dm*fn*(nx*vx+ny*vy+nz*vz)
                a=detail[j]
                a[0]+=normal
                a[1]+=dm*(fx*vx+fy*vy+fz*vz)-normal
                a[2]+=dm*power
                a[3]+=omega*dm*fn*(x*ny-y*nx)
                a[4]+=delta*1.e6
                gap=step-a[5]
                if not a[6] or gap>1 or a[7]!=winner:
                    a[6]+=1
                    a[8]=step
                a[9]=max(a[9],(step-a[8]+1)*dt*1.e6)
                if not a[10] or (gap-1)*dt>=.0001 or a[7]!=winner:
                    a[10]+=1
                    a[11]=step
                # Initial 40 us in first or later episode, then sustained push.
                k=12 if (step-a[11])*dt<.00004 else 14
                a[k+(0 if a[10]==1 else 1)]+=normal
                if (step-a[8])*dt>=.00004:
                    a[16]+=normal
                a[5]=step
                a[7]=winner
"""
    ns = dict(math=math, _wall=_wall, TOP=TOP)
    exec(src, ns)
    return njit(cache=False)(ns["_machine"])


kernel = instrument()


def summarize(e, a):
    speed = np.linalg.norm(e[:, 7:], axis=1)
    c = a[a[:, 4] > 0]
    np.testing.assert_allclose(a[:, 0], a[:, 12:16].sum(1), atol=1e-8, rtol=0)
    return dict(exits=len(e), mean_m_s=speed.mean(), median_m_s=np.median(speed),
                p95_m_s=np.percentile(speed,95), above15_pct=100*np.mean(speed>15),
                stay_ms=np.mean(e[:, 3]-e[:, 2])*1000, touched=len(c),
                normal=a[:,0].mean(), friction_translation=a[:,1].mean(), friction_spin=a[:,2].mean(),
                drive_normal=a[:,3].mean(), net=a[:, :3].sum(1).mean(),
                first=a[:,12].mean(), repeat=a[:,13].mean(), sustained=a[:,14:16].sum(1).mean(),
                uninterrupted_after40=a[:,16].mean(), longest_ms=np.median(c[:,9])/1000,
                over1ms_pct=100*np.mean(c[:,9]>=1000), contact_ms=np.median(c[:,4])/1000,
                runs_median=np.median(c[:,6]))


def run(key, mu=.4, ec=.5, E=260., roll=0., kr=80000., vw=.4, phase=0,
        dt=2.e-6, nu=.3, contacts=True):
    n = 10084
    detail = np.zeros((n,17))
    positions = []

    def capture(*args):
        kernel(*args, detail, float(vw))

    def supply(grid,start,count,g,residents):
        if contacts:
            pos = disc.inject(grid,start,count,g,residents)
        else:
            pos = fixed[start:start+count].copy()
        positions.append(pos.copy())
        return pos

    if not contacts:
        with np.load(OUT/"base.npz") as f:
            fixed = f["positions"]
    pair = f"hertz/material {E*1e6} {ec} {nu} tangential mindlin NULL 1.0 {mu} "
    if roll:
        pair += f"rolling sds {kr} 0.0 {roll} "
    pair += "damping coeff_restitution"
    if key == "base":
        pair = disc.PAIR
    with patch.object(disc, "_machine", capture), patch.object(disc, "PAIR", pair):
        e, s = disc.simulate(contacts=contacts, dt=dt, phase_id=phase, supply=supply)
    assert s["injected"] == n == len(e)+len(s["top_ids"])+len(s["retained_ids"])
    if key in ("base", "off"):
        name = "1000_0.55_" + ("on" if contacts else "off") + ".npz"
        with np.load(Path(disc.__file__).parent/"paired"/name) as f:
            np.testing.assert_array_equal(e, f["events"])
    ids = e[:,1].astype(int)
    result = dict(case=key, phase_id=phase, dt_us=dt*1e6, contacts=int(contacts), mu=mu,
                  restitution=ec, E_MPa=E, nu=nu, roll=roll, kr_N_m=kr if roll else 0,
                  vane_mu=vw, injected=n, top=len(s["top_ids"]), retained=len(s["retained_ids"]),
                  repositioned=s["repositioned"], **summarize(e,detail[ids]))
    np.savez_compressed(OUT/(key+".npz"), events=e, detail=detail,
                        positions=np.vstack(positions), row=json.dumps(result))
    print(key, len(e), result["mean_m_s"], flush=True)


def job(key):
    run(key, **{**CASES, **EXTRA}[key])


def save(name, rows):
    with (OUT/name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def collect():
    def row(key):
        with np.load(OUT/(key+".npz")) as f:
            return json.loads(str(f["row"]))
    save("sweep.csv", [row(k) for k in CASES])
    save("timestep.csv", [row(k) for k in ("base","dt1","dt05")])
    with np.load(OUT/"base.npz") as on, np.load(OUT/"off.npz") as off:
        np.testing.assert_array_equal(on["positions"],off["positions"])
        _, x, y = np.intersect1d(on["events"][:,1],off["events"][:,1],return_indices=True)
        rows = []
        for name, f, ix in (("off",off,y), ("on",on,x)):
            e = f["events"][ix]
            rows.append(dict(mode=name, **summarize(e,f["detail"][e[:,1].astype(int)])))
        save("matched_long.csv",rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--cases",nargs="+",choices=[*CASES,*EXTRA])
    ap.add_argument("--collect",action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if not args.collect:
        keys = args.cases or ["dt05","dt1",*CASES,"off"]
        with ProcessPoolExecutor(args.workers) as pool:
            tasks = {}
            for key in keys:
                if key == "off" and "base" in tasks:
                    tasks["base"].result()
                tasks[key] = pool.submit(job,key)
            for task in tasks.values():
                task.result()
    if args.collect or not args.cases:
        collect()
