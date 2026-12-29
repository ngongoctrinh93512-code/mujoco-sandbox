"""Paired V3.4 rim samples for V4. Never fall back to the eccentric archive."""
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import numpy as np

BASE = Path(__file__).resolve().parent
TABLES = BASE / "paired"
POINTS = [(1000,.55)]+[(rpm,.2) for rpm in (1000,900,700,500,400)]
SOURCES = ("geometry.json","geometry.py","inlet.py","slots.py","lammps_disc.py",
           "../inlet.py","../lammps_disc.py","build_pairs.py")
KEY = hashlib.sha256(b"".join((BASE/name).read_bytes().replace(b"\r\n",b"\n")
                              for name in SOURCES)).hexdigest()


def select(rpm,flow):
    if not (0<rpm<=1000.01 and 0<flow<=.55001):
        raise ValueError("Outside the V4 test envelope. Regenerate paired DEM cases.")
    rate = .2 if flow<=.375 else .55
    speed = min(range(400,1001,100),key=lambda x:abs(x-rpm))
    if (speed,rate) not in POINTS:
        raise ValueError(f"No paired DEM operating point for {rpm=} {flow=}")
    return speed,rate


@lru_cache(None)
def load(rpm,flow,mode):
    if (rpm,flow) not in POINTS or mode not in ("on","off"):
        raise ValueError("Unsupported V4 disc condition")
    path = TABLES/f"{rpm}_{flow:g}_{mode}.npz"
    manifest = json.loads((TABLES/"manifest.json").read_text())
    if manifest["key"]!=KEY or hashlib.sha256(path.read_bytes()).hexdigest()!=manifest["files"][path.name]:
        raise ValueError("Invalid or outdated paired DEM data")
    with np.load(path,allow_pickle=False) as f:
        e = f["events"]
        s = json.loads(str(f["stats"]))
    ids = list(e[:,1])+s["top_ids"]+s["retained_ids"]
    if (not len(e) or not np.isfinite(e).all() or (e[:,3]<e[:,2]).any()
            or sorted(ids)!=list(range(s["injected"])) or len(e)!=s["exited"]
            or not np.allclose(np.hypot(e[:,4],e[:,5]),.110,atol=1.e-9,rtol=0)
            or bool(s["pair_steps"])!=(mode=="on")):
        raise ValueError("Invalid rim data or mass balance")
    e.setflags(write=False)
    return e,len(s["top_ids"])/s["injected"],len(s["retained_ids"])/s["injected"]
