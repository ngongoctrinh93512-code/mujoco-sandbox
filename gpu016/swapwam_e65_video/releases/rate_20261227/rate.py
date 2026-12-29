from pathlib import Path
import os,sys,hashlib,shutil
ROOT=Path('../e72_5d2a' if str(Path.cwd()).startswith('/tmp/') else '../E72')
b=ROOT/'crest';d=Path('rate');d.mkdir()
for row in (b/'frozen.sha').read_text().splitlines():
    sha,f=row.split(None,1)
    assert hashlib.sha256((b/f).read_bytes()).hexdigest()==sha
    if not f.startswith('stress'):shutil.copyfile(b/f,d/f)
for name in ['static','cases','scenario']:(d/name).symlink_to((b/name).resolve())
p=d/'protocol.md';p.write_text(p.read_text()+Path('rate.md').read_text())
p=d/'fix_env.py';s=p.read_text();assert s.count('    scope={}')==1
s=s.replace('    scope={}',"""    put('            extra_acc_trim = hook_damp_xy','''            if self._lap_idx>=2:
                hook_damp_xy=np.clip(np.array([10.*hook_sw.theta_x-5.4*hook_sw.dtheta_x,10.*hook_sw.theta_y-5.4*hook_sw.dtheta_y]),-2.5,2.5)
            log=self.heading73
            if not log or self._lap_idx!=log[-1][1] or self._t_s-log[-1][0]>=.0999:
                log.append([self._t_s,self._lap_idx,*hook_top_pos,*hook_top_vel,*hook_tip_pos,*hook_tip_vel,*bundle_attach_pos,self._hook_dwell_timer,*hook_damp_xy,hook_sw.swing_deg,self._propulsion.energy_Wh,hook_agl,int(self._hook_substage=="ALIGN_DWELL")])
            extra_acc_trim = hook_damp_xy''')
    scope={}""").replace('e.light_clear={};','e.heading73=[];e.light_clear={};')
p.write_text(s)
p=d/'test_fix.py';s=p.read_text().replace("obs=vals,mask=masks,flight=","obs=vals,mask=masks,heading=e.e.heading73,flight=")
assert s.count('heading=')==1;p.write_text(s)
p=d/'launch.py';s=p.read_text()
h=Path('setup.py').read_text().split("jobs='")[1].split("'")[0].split()
assert len(h)==len(set(h))==10
p.write_text(s[:s.index('prior=')]+f"""pilot={h!r}
jobs=sorted(jobs,key=lambda r:(r['rid'] not in pilot,-int(r['orders']),r['rid']))
assert set(pilot).issubset(set(r['rid'] for r in jobs))
"""+s[s.index('bad=[]'):])
