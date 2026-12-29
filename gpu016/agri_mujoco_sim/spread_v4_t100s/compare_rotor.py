"""Run the same T100S V4 flight with three interchangeable rim sources."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from physics_v4_t100s import SpreadMuJoCoV4

MODES = ("v4","off","on")
ROOT = Path(__file__).resolve().parent


def quantile(values, weights, probs):
    order = np.argsort(values)
    cumul = np.cumsum(weights[order])
    return values[order[np.searchsorted(cumul,cumul[-1]*np.asarray(probs))]]


def flight(mode, seed):
    sim = SpreadMuJoCoV4(rotor=mode,seed=seed)
    sim.reset(pos_xyz=(0,0,5),vel_xyz=(4,0,0),seed=seed)
    cloud = sim.cloud
    original = cloud.emit_from_uav
    samples,land,trace = [],[],[]
    errors = []
    def record(dm,center,vel,rotation,rpm):
        n = original(dm,center,vel,rotation,rpm)
        if n:
            speed = np.linalg.norm(cloud.vel[-n:]-vel,axis=1)
            samples.append(np.column_stack((np.full(n,sim.step_count),speed,cloud.mass[-n:])))
        return n
    cloud.emit_from_uav = record
    for step in range(150):
        st = sim.step_control(vel_des=(4.,0.,0.),gate_on=step<100,disc_rpm_cmd=1000.,
                              auger_rpm_cmd=.55/sim.feed_cfg.k_auger_kg_s_per_rpm)
        trace.append([*sim.mj_data.qpos,*sim.mj_data.qvel,st["thrust_N"],st["energy_wh"],
                      st["V"],st["I"],st["C"],st["remain_kg"],st["auger_rpm"],
                      st["discharged_step_kg"],st["flow_kg_s"],st["disc_rpm"],st["real_mj_disc_rpm"]])
        if len(st["landed_m"]):
            land.append(np.column_stack((st["landed_xy"],st["landed_m"])))
        errors.append(st["mass_conservation_err_kg"])
    t = np.array(trace)
    np.testing.assert_allclose(t[40:100,-2],1000.,atol=.01)
    np.testing.assert_allclose(t[40:100,-3],.55,atol=.0002)
    if cloud.n_airborne or cloud.total_expired_kg or getattr(cloud,"pending_kg",0.) or max(errors)>1e-8:
        raise ArithmeticError("Unfinished flight or unbalanced mass")
    step,speed,m = np.vstack(samples).T
    stable = (step>=40)&(step<100)
    s,w = speed[stable],m[stable]
    x,y,hit = np.vstack(land).T
    low,high = quantile(y,hit,[.05,.95])
    row = dict(mode=mode,seed=seed,input_rpm=t[40:100,-2].mean(),joint_rpm=t[40:100,-1].mean(),
               flow_kg_s=t[40:100,-3].mean(),exit_m_s=np.average(s,weights=w),
               median_m_s=quantile(s,w,[.5])[0],p95_m_s=quantile(s,w,[.95])[0],
               above15_pct=100*w[s>15].sum()/w.sum(),all_exit_m_s=np.average(speed,weights=m),
               landing_y90_m=high-low,discharged_kg=st["discharged_kg"],landed_kg=hit.sum(),
               top_kg=getattr(cloud,"top_kg",0.),retained_kg=getattr(cloud,"retained_kg",0.),
               approximate_input_kg=getattr(cloud,"approx_kg",0.),max_error_kg=max(errors))
    np.testing.assert_allclose(row["discharged_kg"],row["landed_kg"]+row["top_kg"]+row["retained_kg"],
                               rtol=0,atol=1e-8)
    return row,t


def paired(seed):
    runs = [flight(m,seed) for m in MODES]
    for _,trace in runs[1:]:
        np.testing.assert_array_equal(runs[0][1],trace)
    print("Matched flight",seed,[round(r["exit_m_s"],4) for r,_ in runs],flush=True)
    return [r for r,_ in runs]


def write(path,rows):
    with path.open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k:format(x,".11g") if isinstance(x,float) else x for k,x in r.items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--output",type=Path,default=ROOT/"results")
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for group in pool.map(paired,range(42,47)) for row in group]
    summary = []
    for mode in MODES:
        group = [r for r in rows if r["mode"]==mode]
        summary.append(dict(mode=mode,seeds=len(group),
                            **{key:(max if key=="max_error_kg" else np.mean)([r[key] for r in group])
                               for key in group[0] if key not in ("mode","seed")}))
    args.output.mkdir(parents=True,exist_ok=True)
    write(args.output/"by_seed.csv",rows)
    write(args.output/"summary.csv",summary)
