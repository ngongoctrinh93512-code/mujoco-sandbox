"""Summarize over three starting phases, preserving the contact-pair comparison."""
from .report import ROOT, OUT, write, main
import json
from .geometry import CASES, geometry, rails
from .solver import sections
import numpy as np
import csv


def collect():
    main()
    with (ROOT/"summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (ROOT/"paired.csv").open() as f:
        pairs = list(csv.DictReader(f))
    mean_rows=[]
    for c in CASES:
        stats={"case":c}
        for mode in ("off","on"):
            runs=[r for r in rows if r["case"]==c and r["contacts"]==mode and r["dt_us"]=="2"]
            assert sorted(int(r["phase"]) for r in runs)==[0,1,2], c
            for k in ("mean_ms","below5_pct","above15_pct","p95_ms","tangential_ms","radial_ms","residence_ms","vane_work_J_per_kg"):
                stats[mode+"_"+k]=np.mean([float(r[k]) for r in runs])
            for k in ("n_in","n_exit","upward","retained"):
                stats[mode+"_"+k]=sum(int(r[k]) for r in runs)
        stats["delta_ms"]=stats["on_mean_ms"]-stats["off_mean_ms"]
        stats["change_pct"]=100*stats["delta_ms"]/stats["off_mean_ms"]
        group=[r for r in pairs if r["case"]==c and r["dt_us"]=="2"]
        stats["paired_n"]=sum(int(r["matched"]) for r in group)
        stats["paired_delta_ms"]=np.average([float(r["matched_delta_ms"]) for r in group],
                                           weights=[int(r["matched"]) for r in group])
        mean_rows.append(stats)
    write('means.csv',mean_rows)
    common=[]
    for phase in (0,1,2):
        for mode in ("off","on"):
            arrays=[]
            for case in ("original","rails"):
                with np.load(OUT/f"{case}_{phase}_2us_{mode}.npz") as f:
                    arrays.append((f["xyz"],f["events"]))
            (a,x),(b,y)=arrays
            ids,ix,iy=np.intersect1d(x[:,1],y[:,1],return_indices=True)
            same=(a[ids.astype(int)]==b[ids.astype(int)]).all(axis=1)
            assert np.all(x[ix,2]==y[iy,2])
            sx=np.linalg.norm(x[ix[same],7:],axis=1)
            sy=np.linalg.norm(y[iy[same],7:],axis=1)
            common.append(dict(phase=phase,mode=mode,n=len(sx),original_ms=sx.mean(),
                               rails_ms=sy.mean(),difference_ms=(sy-sx).mean()))
    write("same_sites.csv",common)
    result={}
    for c in ["original","rails","v6"]:
        g=geometry(c)
        result[c]=dict(radius=g["radius"],hub_radius=g["hub_radius"],
                       lines=(sections(g) if c=="original" else rails(g)).tolist())
    (ROOT/"sections.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print("Verified matched releases and rim events across all 30 runs.")


if __name__=="__main__":
    collect()
