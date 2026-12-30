"""Check particle accounting and report speed at first crossing (not flight velocity)."""
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from .geometry import geometry, ROOT
from .solver import DT, PAIR, schedule
from .run import OUT


def read(file):
    with np.load(file,allow_pickle=False) as store:
        s = json.loads(str(store["stats"]))
        events = store["events"]
        xyz = store["xyz"]
    assert s["law"]==PAIR and s["engine"]==20250722
    assert hashlib.sha256(xyz.tobytes()).hexdigest()==s["sites_sha256"]
    g = geometry(s["case"])
    n = len(xyz)
    assert n==s["injected"]==10084 and s["exited"]==len(events)
    assert np.isfinite(events).all() and (events[:,3]>events[:,2]).all()
    np.testing.assert_allclose(np.hypot(events[:,4],events[:,5]),g['radius'],atol=1e-9,rtol=0)
    np.testing.assert_allclose(xyz[:,2],g["feed_z"],rtol=0,atol=1e-12)
    assert (np.hypot(xyz[:,0],xyz[:,1])<=g["feed_radius"]-.00125+1.e-12).all()
    assert sorted(list(events[:,1])+s["retained_ids"]+s["top_ids"])==list(range(n))
    dt=s["dt"]
    ticks=schedule(.55,s["mass"],dt,.24)
    stride=round(.0005/dt)
    release=((ticks+stride-1)//stride)*stride*dt
    np.testing.assert_array_equal(events[:,2],release[events[:,1].astype(int)])
    assert s["wall_overlap_ratio"]<.2 and bool(s["pair_steps"])==(s["mode"]=="on")
    if s["case"]=="original" and s["phase"]==0 and dt==DT:
        baseline=ROOT.parent/"t100s_rotor/coaxial/paired"/("1000_0.55_"+s["mode"]+".npz")
        with np.load(baseline) as f:
            np.testing.assert_array_equal(events,f["events"])
    speed=np.linalg.norm(events[:,7:10],axis=1)
    radial=(events[:,4]*events[:,7]+events[:,5]*events[:,8])/g["radius"]
    tangential=(events[:,4]*events[:,8]-events[:,5]*events[:,7])/g["radius"]
    result=dict(case=s["case"],phase=s["phase"],dt_us=dt*1.e6,contacts=s["mode"],n_in=n,
                n_exit=len(speed),retained=len(s["retained_ids"]),upward=len(s["top_ids"]),
                mean_ms=speed.mean(),median_ms=np.median(speed),p95_ms=np.quantile(speed,.95),
                below5_pct=100*np.mean(speed<5),above15_pct=100*np.mean(speed>15),
                radial_ms=radial.mean(),tangential_ms=tangential.mean(),
                residence_ms=1000*np.mean(events[:,3]-events[:,2]),
                vane_work_J_per_kg=s["net_vane_J_kg"],pair_steps=s["pair_steps"],
                overlap_pct=100*s["wall_overlap_ratio"],repositioned=s["repositioned"],
                feed_hash=s["sites_sha256"])
    by_id = np.full(n,np.nan)
    by_id[events[:,1].astype(int)]=speed
    return result,by_id


def compare(a,b):
    off,x=a
    on,y=b
    assert off["feed_hash"]==on["feed_hash"] and off["n_in"]==on["n_in"]
    assert off["contacts"]=="off" and on["contacts"]=="on"
    both=np.isfinite(x)&np.isfinite(y)
    x,y=x[both],y[both]
    delta=on["mean_ms"]-off["mean_ms"]
    return dict(case=on["case"],phase=on["phase"],dt_us=on["dt_us"],off_ms=off["mean_ms"],
                on_ms=on["mean_ms"],delta_ms=delta,change_pct=100*delta/off["mean_ms"],
                matched=int(both.sum()),matched_off_ms=x.mean(),matched_on_ms=y.mean(),
                matched_delta_ms=(y-x).mean(),faster_pct=100*np.mean(y>x),
                slow_to_fast=int(((x<5)&(y>=5)).sum()),fast_to_slow=int(((x>=5)&(y<5)).sum()))


def write(file,rows):
    with (ROOT/file).open("w",newline="",encoding="utf8") as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:(f"{v:.9g}" if isinstance(v,float) else v) for k,v in row.items()})


def main():
    groups={}
    for path in sorted(OUT.glob("*.npz")):
        r,v=read(path)
        key=r["case"],r["phase"],r["dt_us"]
        groups.setdefault(key,{})[r["contacts"]]=r,v
    rows=[]
    paired=[]
    for key,p in groups.items():
        if len(p)!=2:
            print("incomplete",key)
            continue
        rows.extend([p["off"][0],p["on"][0]])
        paired.append(compare(p["off"],p["on"]))
    if paired:
        write("summary.csv",rows)
        write("paired.csv",paired)


if __name__=="__main__":
    main()
