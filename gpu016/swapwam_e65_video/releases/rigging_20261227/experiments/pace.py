from pathlib import Path
import shutil,csv
d=Path('pace');d.mkdir(exist_ok=True);b=Path('settle')
assert not (d/'continuous').exists()
for f in 'change.py limited.py objective.py touch_fix.py missing.py.txt dock.py topology.py inputs.sha homes.json rig.py test_fix.py fix_env.py protocol.md audit.csv launch.py'.split():shutil.copyfile(b/f,d/f)
for f in 'static scenario cases'.split():
    if not (d/f).exists():(d/f).symlink_to((b/f).resolve())
p=d/'audit.csv'
keep=set('R0995306245 R1046552264 R3722238629 R0299435788 R4511853386 R0116644224'.split())
rows=p.read_text().splitlines()
rows=[rows[0]]+[q for q in rows[1:] if q.split(',')[0] in keep]
assert len(rows)==7
p.write_text('\n'.join(rows)+'\n')
p=d/'launch.py';p.write_text(p.read_text().replace('==53','==6').replace('run 96','run 6'))
p=d/'protocol.md';p.write_text(p.read_text()+Path('pace.md').read_text())
p=d/'fix_env.py'
s=p.read_text().replace('5.-.55*max(0.,rem_eff-35.)','5.-.46*max(0.,rem_eff-65.)')
s=s.replace('                    row[6]=self._t_s\n                    break','''                    row[6]=self._t_s
                    break
            if hook_agl<COLLISION_CLEARANCE_M or row[3]>0.:
                self._failure_reason="return_clearance"
                terminated=True
                break''')
s=s.replace('    scope={}',"""    put('            target_pos = np.array([carrot_xy[0], carrot_xy[1]+(1 if active_phase=="CRUISE_TO_B" else -1)*self._edit[1]*self._fade, z_target]', '''            if active_phase=="CRUISE_TO_B":
                climb_left=self._pad_A_pos[2]+self._nominal_rise+float(self._config.sling_length_m)+5.-float(uav_pos[2])
                if climb_left>1.5:
                    pace=max(1.,max(0.,rem_eff-65.)*.90*v_up/climb_left)
                    v_xy_cb=min(v_xy_cb,pace)
            target_pos = np.array([carrot_xy[0], carrot_xy[1]+(1 if active_phase=="CRUISE_TO_B" else -1)*self._edit[1]*self._fade, z_target]''',2)
    scope={}""")
p.write_text(s)

