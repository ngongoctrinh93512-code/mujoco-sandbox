"""Risk screening after a proposed Sim rollout. Do not perturb motion, physical energy or reported Wh."""
from pathlib import Path
import json,math
def soc(s0,wh):
 if not 0<=s0<=100 or not(0<=wh and math.isfinite(wh)):raise ValueError('invalid meter')
 e=18*s0+2.4*max(0,s0-55)-wh
 return max(0.,e/18 if e<990 else 55+(e-990)/20.4)
class Reserve:
 def __init__(self,route):
    m=json.loads(Path(__file__).with_name('bands.json').read_text())[route]
    self.scale=m['scale']
    self.upper=m['upper']
    assert 1<=self.upper<2 and len(self.scale)==m['n']
 def assess(self,s0,planned_wh):
    baseline=soc(s0,planned_wh)
    floor=soc(s0,planned_wh*self.upper)
    risk=sum(soc(s0,planned_wh*q)<20 for q in self.scale)/len(self.scale)
    return dict(base=baseline,stress=floor,low_share=risk,review=floor<20)

