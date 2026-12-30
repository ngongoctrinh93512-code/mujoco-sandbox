"""V6 rail, particle and shared friction sweeps. Run from lammps_lab."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
CASES=dict(base=(.4,.4), grain10=(.1,.4), grain381=(.381,.4),
           grain70=(.7,.4), vane35=(.4,.35), vane453=(.4,.453), all35=(.35,.35))


def run(job):
    from ..geometry import geometry
    from ..solver import simulate, PAIR
    case, phase=job
    grain,vane=CASES[case]
    pair=PAIR.replace('NULL 1.0 0.4 ',f'NULL 1.0 {grain} ')
    assert f'NULL 1.0 {grain} ' in pair
    g=geometry('v6')
    assert g['mu']==.4
    if case=="all35":
        g["mu"]=.35
    e,stats=simulate(phase_id=phase,g=g,vane_mu=vane,pair=pair)
    assert sorted(e[:,1].tolist()+stats['retained_ids']+stats['top_ids'])==list(range(10084))
    if case=='base':
        with np.load(ROOT.parent/'runs'/f'v6_{phase}_2us_on.npz') as ref:
            np.testing.assert_array_equal(ref['events'],e)
    else:
        stats.update(pair=pair,vane_mu=vane,wall_mu=g["mu"])
        np.savez_compressed(ROOT/'runs'/f'{case}_{phase}.npz',events=e,stats=json.dumps(stats))
    print(case,phase,len(e),np.linalg.norm(e[:,7:],axis=1).mean(),flush=True)


if __name__=='__main__':
    (ROOT/'runs').mkdir(exist_ok=True)
    import sys
    cases=sys.argv[1:] or CASES
    with ProcessPoolExecutor(min(8,3*len(cases))) as pool:
        list(pool.map(run, [(k,i) for i in range(3) for k in cases]))
