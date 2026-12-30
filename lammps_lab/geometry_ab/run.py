"""Paired contact switches on identical inlet coordinates and times."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
from .solver import simulate, inject, DT, PAIR
from .geometry import geometry, ROOT, CASES

OUT = ROOT/"runs"


def run(job):
    case, phase, dt = job
    g = geometry(case)
    sites = []
    clock = []

    def record(grid,start,count,g,current):
        pos = inject(grid,start,count,g,current)
        sites.append(pos.copy())
        return pos

    def replay(grid,start,count,g,current):
        pos = xyz[start:start+count]
        assert len(pos)==count
        return pos.copy()

    for contacts,supply in [(True,record),(False,replay)]:
        mode = "on" if contacts else "off"
        key = f"{case}_{phase}_{dt*1e6:g}us_{mode}"
        events,s = simulate(1000,.55,phase_id=phase,contacts=contacts,dt=dt,
                            g=g,supply=supply)
        if contacts:
            xyz = np.vstack(sites)
            clock = [row[:2] for row in s["ledger"]]
        assert len(xyz)==s["injected"]==10084 and clock==[row[:2] for row in s["ledger"]]
        assert bool(s["pair_steps"])==contacts
        ids = sorted(events[:,1].tolist()+s["retained_ids"]+s["top_ids"])
        assert ids==list(range(len(xyz)))
        if case=="original" and phase==0 and dt==DT:
            ref = ROOT.parent/"t100s_rotor/coaxial/paired"/f"1000_0.55_{mode}.npz"
            with np.load(ref) as saved:
                np.testing.assert_array_equal(events,saved['events'])
        digest = hashlib.sha256(xyz.tobytes()).hexdigest()
        s.update(case=case,mode=mode,sites_sha256=digest,law=PAIR)
        path = OUT/(key+".npz")
        np.savez_compressed(path,events=events,xyz=xyz,stats=json.dumps(s))
        v=np.linalg.norm(events[:,7:10],axis=1)
        print(key,len(v),len(s["top_ids"]),round(float(v.mean()),5),
              round(float(np.mean(v<5)*100),2),round(s["net_vane_J_kg"],3),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",nargs="+",default=[f"{case}:{phase}" for case in CASES for phase in range(3)])
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--half",action="store_true")
    a=parser.parse_args()
    jobs=[(job.split(":")[0],int(job.split(":")[1]),DT/2 if a.half else DT) for job in a.jobs]
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(min(a.workers,len(jobs))) as pool:
        fs=[pool.submit(run,j) for j in jobs]
        for f in fs:
            f.result()
