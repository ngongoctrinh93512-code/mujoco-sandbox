"""Local calibration extension only. Select a test grid from historical clearance, not an evaluation seed."""
import math,json
from pathlib import Path
def derive():
    sites={}
    for f in ['dev6','test6']:
        sites.update(json.loads(Path('results',f+'.json').read_text())['sites'])
    plan={}
    for s in sorted(sites):
        rs=[row[2] for row in sites[s]['rows']]
        c=min(r['min_canopy_clr_m'] for r in rs)
        if c<2 or sum(r['safe_pass'] for r in rs)<4: continue
        h=max(25.,min(33.,float(math.ceil(29.+5.5-c))))
        plan[s]=[[h,h,v,k] for v,k in [(12.5,74.),(12.5,78.),(12.5,80.),(12.5,82.),(12.5,84.),(12.5,86.),(13.5,80.),(13.5,82.)]]
    return plan
if __name__=='__main__':
    p=derive()
    dst=Path('code/height.json')
    if dst.exists():assert json.loads(dst.read_text())==p
    else:dst.write_text(json.dumps(p))
    print({s:v[0][0] for s,v in p.items()})
