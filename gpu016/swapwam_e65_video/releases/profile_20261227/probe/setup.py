from pathlib import Path
import shutil,os,sys,hashlib,subprocess,time
from concurrent.futures import ThreadPoolExecutor
R=Path('/data/swapwam_e65_video/releases')
p=Path('work');p.mkdir()
for f in (R/'motion_20261227/runtime/crest').iterdir():
    shutil.copyfile(f,p/f.name)
for name in ['cases','static']:(p/name).symlink_to(R/'mission_20261227/policy'/name)
(p/'scenario').symlink_to(R/'clearance_20261227/runtime/scenario')
for name in ['branch.py','probe.md','setup.py']:shutil.copyfile(name,p/name)
path=p/'fix_env.py';s=path.read_text()
assert s.count('    scope={}')==1
s=s.replace('    scope={}',"""    put('            extra_acc_trim = hook_damp_xy','''            if self._lap_idx==2:
                gain,rate=self.probe_gains
                hook_damp_xy=np.clip(np.array([gain*hook_sw.theta_x+rate*hook_sw.dtheta_x,gain*hook_sw.theta_y+rate*hook_sw.dtheta_y]),-2.5,2.5)
                if len(self.probe)==0 or self._t_s-self.probe[-1][0]>=.0199:
                    self.probe.append([self._t_s, self._phase_t, *hook_top_pos, *hook_top_vel, *hook_tip_pos, *hook_tip_vel, *bundle_attach_pos, self._hook_dwell_timer, *hook_damp_xy, hook_sw.swing_deg,hook_sw.theta_x,hook_sw.theta_y,hook_sw.dtheta_x,hook_sw.dtheta_y,*uav_pos,*uav_vel,self._propulsion.energy_Wh,hook_agl,float(self._hook_substage=="ALIGN_DWELL")])
            extra_acc_trim = hook_damp_xy''')
    scope={}""")
path.write_text(s)
jobs='R4727752162 R2158189861 R6259961758 R1300193718 R2046417580 R2931795831 R0920805707 R2073242555 R0116644224 R2736796899'.split()
Path('out').mkdir()
(p/'frozen.sha').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in sorted(p.iterdir()) if f.is_file()))
def work(rid):
    while os.getloadavg()[0]>35 and float(Path('/proc/pressure/cpu').read_text().split()[1].split('=')[1])>1.:time.sleep(15)
    print('RUN',rid,time.ctime(),flush=True)
    with open('out/'+rid+'.log','x') as h:
        rc=subprocess.run([sys.executable,'-Bu','branch.py',rid],cwd=p,stdout=h,stderr=subprocess.STDOUT).returncode
    print('EXIT',rid,rc,time.ctime(),flush=True);return rc
with ThreadPoolExecutor(int(os.environ.get('N_WORKERS','5'))) as pool:result=list(pool.map(work,jobs))
print('FINISHED',result,flush=True)
assert not any(result)

