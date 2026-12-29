"""Isolated arm. Assemble under E73 checked calibration. No shared code changes."""
from pathlib import Path
import os,subprocess,sys,shutil,hashlib
assert __debug__
b=Path('/data/swapwam_e65_video/releases')
r=Path(__file__).resolve().parent
e=b/'rate_20261227'
d=Path(sys.argv[1]).resolve()
subprocess.run([sys.executable,'-Bu',str(e/'build73.py'),str(d)],check=True)
assert (d/'frozen.sha').read_bytes()==(e/'fair/frozen.sha').read_bytes()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=d/'plant.py'
s=p.read_text()
a='    scope={}';assert s.count(a)==1
s=s.replace(a,'''    mark='            z_gap = max(0.0, z_target - float(uav_pos[2]))'
    j=s.index(mark,s.index('        elif active_phase == "CLIMB_CRUISE_TO_A":'))
    k=s.index('            self._cur_target_pos = target_pos',j)
    part=s[j:k]
    assert part.count('v_xy_ca = v_cruise *')==2
    part=part.replace('v_xy_ca = v_cruise *','v_xy_ca = cruise78 *')
    assert part.count('carrot_xy[1]+')==1
    part=part.replace('carrot_xy[1]+','guide78[1]+')
    s=s[:j]+"""            guide78=[0.,carrot_xy[1],z_target]
            cruise78=self.g78.correct(guide78,v_cruise,self.cap78,1.,rem_eff)
            z_target=guide78[2]
"""+part+s[k:]
    scope={}''')
p.write_text(s)
for n in ['guide78.py','run78.py','plan.md']:shutil.copyfile(r/n,d/n)
v=b/'choices77_20261227/repeat/clock20.py'
assert sha(v)=='ce075f421da9338b5ad96e01425e7fcebc929225ea597af881bfcec29961df92'
shutil.copyfile(v,d/'clock20.py')
(d/'run.sha').write_text(''.join(sha(f)+'  '+f.name+'\n' for f in sorted(d.iterdir()) if f.is_file()))
(d/'out').mkdir()
print('frozen',sha(d/'run.sha'))
