"""Vary only normal spring and dashpot on V6 rails. No edits to the baseline."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import inspect
import math
import json
import csv
from unittest.mock import patch
import numpy as np
from numba import njit
from .. import solver
from ..geometry import geometry, V6

ROOT=Path(__file__).resolve().parent
M,PARAMS=solver._parameters(geometry("v6"))
TC=V6["contact_time_s"]
K0,C0=PARAMS[1:3]
K1,C1=M/TC**2,.42*M/TC
CASES=dict(base=(K0,C0),stiffness=(K1,C0*math.sqrt(K1/K0)),
           rebound=(K0,C1*math.sqrt(K0/K1)),both=(K1,C1))


def run(job):
    name,phase=job
    k,c=CASES[name]
    # Substitute only the normal coefficients in the call for the nearest rail.
    src=inspect.getsource(solver._v6_machine.py_func)
    src=src[src.index("def _v6_machine"):]
    old="(params[0],params[1],params[2],params[3],vane_mu)"
    assert src.count(old)==1
    src=src.replace(old,"(params[0],k,c,params[3],vane_mu)")
    # k is already used as a segment index. Use unique variable names.
    src=src.replace("(params[0],k,c,params[3],vane_mu)","(params[0],rail_kn,rail_cn,params[3],vane_mu)")
    ns=dict(math=math,_wall=solver._wall,rail_kn=k,rail_cn=c)
    exec(src,ns)
    with patch.object(solver,"_v6_machine",njit(ns["_v6_machine"])):
        e,s=solver.simulate(g=geometry("v6"),phase_id=phase)
    assert sorted(e[:,1].tolist()+s['retained_ids']+s['top_ids'])==list(range(10084))
    if name=="base":
        with np.load(ROOT.parent/'runs'/f'v6_{phase}_2us_on.npz') as ref:
            np.testing.assert_array_equal(ref['events'],e)
    else:
        np.savez_compressed(ROOT/f"{name}_{phase}.npz",events=e,stats=json.dumps(s),kn=k,cn=c)
    print(name,phase,len(e),np.linalg.norm(e[:,7:],axis=1).mean(),flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(10) as pool:
        list(pool.map(run, [("base",0)]+[(n,i) for i in range(3) for n in CASES if n!='base']))
