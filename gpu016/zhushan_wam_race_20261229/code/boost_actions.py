"""Additional matched training conditions. Local history only. Height held above the previous safe profile floor."""
import json
from pathlib import Path
from hard_grid import HARD
def derive():
    h=json.load(open('code/height.json'))
    loc=json.load(open('sprint/local.json'))['5B_full']
    plan={}
    for s,i in sorted(loc.items()):
        if s in HARD:continue
        u=h[s][0][0] if s in h else {4:35.,5:40.,6:40.,8:35.,25:32.,28:35.}[i]
        plan[s]=[[u,u,13.5,k] for k in (68.,72.,86.,90.)]
    assert len(plan)==16
    return plan
if __name__=='__main__':
    path=Path('code/boost_actions.json')
    out=derive()
    if path.exists():assert out==json.load(open(path))
    else:path.write_text(json.dumps(out))
    print([(s,v[0][0]) for s,v in out.items()])
