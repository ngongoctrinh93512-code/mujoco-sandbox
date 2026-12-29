"""Build fresh LAMMPS rim tables, replaying identical feed sites for the no-pair control."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import numpy as np
from .inlet import inject
from .lammps_disc import simulate
from .paired import POINTS,KEY,TABLES


def build(case):
    rpm,flow = case
    inputs = []
    def record(*args):
        pos = inject(*args)
        inputs.append(pos.copy())
        return pos

    def replay(grid,start,count,g,residents):
        return sites[start:start+count].copy()

    hashes = {}
    for mode,supply in (("on",record),("off",replay)):
        events,stats = simulate(rpm,flow,phase_id=0,contacts=(mode=='on'),supply=supply)
        if bool(stats["pair_steps"]) != (mode=="on"):
            raise ArithmeticError("Wrong contact setting")
        if mode=="on":
            sites = np.vstack(inputs)
            ticks = [row[1] for row in stats["ledger"]]
        if ticks!=[row[1] for row in stats["ledger"]] or len(sites)!=stats["injected"]:
            raise ArithmeticError("Inlet mismatch")
        stats["feed_sha256"] = hashlib.sha256(sites.tobytes()).hexdigest()
        path = TABLES/f"{rpm}_{flow:g}_{mode}.npz"
        np.savez_compressed(path,events=events,stats=json.dumps(stats))
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(path.name,len(events),round(np.linalg.norm(events[:,7:],axis=1).mean(),5),flush=True)
    return hashes


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    TABLES.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        files = {k:v for row in pool.map(build,POINTS) for k,v in row.items()}
    (TABLES/"manifest.json").write_text(json.dumps(dict(key=KEY,files=files),indent=2)+"\n")
