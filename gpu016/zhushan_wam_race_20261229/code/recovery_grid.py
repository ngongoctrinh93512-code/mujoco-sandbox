"""Unchanged simulator and safety conditions. One complete lap, always honor earlier battery stops."""
import json
from pathlib import Path
from hard_grid import HARD
def choices(s):
    h,v,e={'A0058_S0132':(36.,6.,13.7),'A0060_S0030':(36.,3.,6.),'A0060_S0047':(45.,4.,5.)}[s]
    return [(h,h,v,m,e,True) for m in [78.,86.]]
def plan():
    return {s:choices(s) for s in HARD[1:]}
if __name__=='__main__':
    p=dict(candidates=plan(),primary=0,additional=1,offset=12500000,reps=3,conditions=[1,2,3],
           rule='retain all failed cases; equal response for every method when prior calibration found no successful option; no fitted adjustment at the landing fault site')
    f=Path('code/recovery.json')
    if f.is_file():assert json.loads(f.read_text())==json.loads(json.dumps(p))
    else:f.write_text(json.dumps(p))
