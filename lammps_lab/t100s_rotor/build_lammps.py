"""Build the exact operating points used by the field and A+B experiments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import numpy as np

from .geometry import BASE, rotor_kwargs
from .lammps_disc import pulse, DT, PAIR, PHASES, DURATION, N, TOP

POINTS = [(1000,.55),(900,.55),(1000,1.)]+[(r,.2) for r in range(1000,399,-100)]
POINTS.append((1000,1.15))  # single-bund A+B peak flow is 1.13 kg/s
KEY = hashlib.sha256(b"".join((BASE/p).read_bytes().replace(b"\r\n",b"\n") for p in
                     ("geometry.json","inlet.py","lammps_disc.py","geometry.py"))).hexdigest()
LOCAL = BASE.parent/"local"/"lammps_pulses"/KEY[:12]


def job(args):
    rpm,flow,phase,mode = args
    path = LOCAL/f"{rpm}_{flow:g}_{phase}_{mode}.npz"
    if not path.exists() or os.environ.get("T100S_FORCE_REBUILD") == "1":
        frames = [] if args == (1000,.55,0,"on") else None
        data,info = pulse(rpm,flow,phase,contacts=mode!="off",dt=DT/2 if mode=="half" else DT,frames=frames)
        if frames is not None:
            (LOCAL/"frames.json").write_text(json.dumps(frames,separators=(",",":")))
        np.savez_compressed(path,events=data,info=json.dumps(info))
    with np.load(path,allow_pickle=False) as archive:
        data,info=archive["events"],json.loads(str(archive["info"]))
    print(path.name,len(data),round(np.linalg.norm(data[:,6:],axis=1).mean(),4),flush=True)
    return data,info


def build(dest, workers, controls):
    LOCAL.mkdir(exist_ok=True,parents=True)
    dest.mkdir(exist_ok=True,parents=True)
    meta=dict(solver="LAMMPS",pair=PAIR,geometry_si=rotor_kwargs(),dt=DT,source_sha256=KEY,
              duration=DURATION,phases=PHASES,n=N,top_m=TOP,files={})
    cases=[(rpm,flow,"on") for rpm,flow in POINTS]
    if controls:
        cases.extend([(1000,.55,"off"),(1000,.55,"half")])
    with ProcessPoolExecutor(workers) as pool:
        jobs=[(r,f,i,m) for r,f,m in cases for i in range(PHASES)]
        # Finish pending cases even if an unrelated phase fails validation.
        futures=[pool.submit(job,job_args) for job_args in jobs]
        results=(future.result() for future in futures)
        for rpm,flow,mode in cases:
            pulses=[next(results) for _ in range(PHASES)]
            rows=np.vstack([a for a,b in pulses])
            stats=[b for a,b in pulses]
            name=f"{rpm}_{flow:g}_{mode}.npz"
            output=dest/name
            np.savez_compressed(output,events=rows,stats=json.dumps(stats))
            meta["files"][name]=dict(sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                mean_m_s=float(np.linalg.norm(rows[:,6:],axis=1).mean()),exited=len(rows),
                top_removed=sum(len(s["top_ids"]) for s in stats),
                retained=sum(s["retained"] for s in stats),
                pair_force_particle_steps=sum(s["pair_force_particle_steps"] for s in stats))
    (dest/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--controls",action="store_true")
    args=p.parse_args()
    build(BASE.parent/"local"/"tables_85mm",args.workers,args.controls)
