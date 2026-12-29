"""Second pass: reuse identical first two receipts and identical attempted lift."""
from pathlib import Path
import shutil
b=Path('dispatch');d=Path('recover')
d.mkdir(exist_ok=True);assert not (d/'pilot').exists()
for f in list(b.glob('*.py'))+[b/'homes.json',b/'missing.py.txt',b/'inputs.sha']:shutil.copyfile(f,d/f.name)
for f in ['static','scenario','cases']:
    if not (d/f).exists():(d/f).symlink_to((b/f).resolve())
p=d/'fix_env.py'
s=p.read_text().replace("        e.local.pause=self.pause","""        e.local.pause=self.pause
        e.local.delay=float(os.environ['DELAY'])
        e.local.fast=bool(int(os.environ['FAST']))
        assert e.local.delay in (0.,26.6)""")
s=s.replace("e._v_dn_active=self.params[tag]['down']","""e._v_dn_active=self.params[tag]['down']
        if e.local.mode=='fly_empty' and e.local.fast:
            e._v_dn_active=min(4.,self.params['loaded']['down'])""")
p.write_text(s)
p=d/'motion.py'
s=p.read_text().replace("retry.mode==\"climb_empty\":", """retry.mode=="climb_empty" and self._t_s-retry.return_log[0][1]<retry.delay:
                target_pos=retry.pos.copy()
                self._ref_pos,self._ref_vel,self._ref_acc=_advance_pos_vel(
                    self._ref_pos,self._ref_vel,target_pos,1.,.8,1.,-1.,1.,1.,dt)
            elif retry.mode=="climb_empty":""")
p.write_text(s)

