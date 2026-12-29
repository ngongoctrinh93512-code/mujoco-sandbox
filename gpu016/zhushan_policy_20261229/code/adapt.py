"""Second experiment. No new ranks for old holdouts. Fixed, recurring routes only."""
from learn import *
import hashlib
# Fresh four direction/speed/dispersion combinations. Ordered as speed, gust, load sd, direction.
WEATHERS=[(3.2,1.,5.,30.),(2.1,.85,4.,120.),(2.9,1.20,6.,210.),(3.4,1.30,7.,300.)]
def choose(z):
    # Probe not in fit. Each of three whole batteries for every arm is a simulation.
    rows=z['rows'][1:4]
    assert len(rows)==3
    u=np.array([[utility(r) for r in row] for row in rows])
    passed=np.array([[r['safe_pass'] for r in row] for row in rows])
    # One-step relative policy improvement. Minimize over empirical distributions
    # deleting up to one paired condition. Retain anchor if no positive robust gain.
    adv=u-u[:,:1]
    robust=(adv.sum(0)-adv.max(0))/2
    robust[~passed.all(0)]=-1.e6
    robust[0]=0.
    return dict(P0=0,P3=3,Mean=int(np.argmax(u.mean(0))),Robust=int(np.argmax(robust)),
                NoSwitch=not bool(passed.all(0).any()))
if __name__=='__main__':
    f=Path('results/test.json')
    obj=dict(cases=WEATHERS,ids=list(range(6,10)),test_digest=hashlib.sha256(f.read_bytes()).hexdigest(),
        policies={s:choose(z) for s,z in read('test')['sites'].items()})
    Path('results/adapt_policy.json').write_text(json.dumps(obj,indent=2))
    for k,v in obj['policies'].items():print(k,list(v.values()))
