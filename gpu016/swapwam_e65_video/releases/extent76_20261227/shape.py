from pathlib import Path
import shutil,hashlib
d=Path('shaped');d.mkdir()
src=Path('detour')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for row in (src/'frozen.sha').read_text().splitlines():
 h,name=row.split('  ');assert sha(src/name)==h;shutil.copyfile(src/name,d/name)
for name in ['scenario','cases','static']:(d/name).symlink_to((src/name).resolve(strict=True))
p=d/'field.py';s=p.read_text()
assert s.count('    return s\n')==1
p.write_text(s.replace('    return s\n','''    anchor="            self._ref_pos, self._ref_vel, self._ref_acc = _advance_pos_vel("
    i=s.index(anchor,s.index("            if looking and (rem_path_m"))
    j=s.index("            uav_rem = ",i)
    src=s[i:j]
    assert 'v_xy_cb' in src
    ctrl="""            if looking and survey.index!=-1:
                if not hasattr(survey,"delay"):
                    # Two equal reference impulses spaced by half a pendulum period.
                    ticks=round(np.pi*np.sqrt(self._config.sling_length_m/9.81)/dt)
                    survey.raw=(self._ref_pos.copy(),self._ref_vel.copy(),self._ref_acc.copy())
                    survey.delay=[np.stack(survey.raw)[:,:2]]*ticks
                    survey.ptr=0
                survey.raw=_advance_pos_vel(*survey.raw[:2],target_pos,v_xy_cb,2.6,2.3,-v_dn,v_up,4.,dt,rem_path_m=float(np.linalg.norm(target_pos[:2]-survey.raw[0][:2])))
                current=np.stack(survey.raw)
                past=survey.delay[survey.ptr]
                survey.delay[survey.ptr]=current[:,:2].copy()
                survey.ptr=(survey.ptr+1)%len(survey.delay)
                current[:,:2]=.5*(current[:,:2]+past)
                self._ref_pos,self._ref_vel,self._ref_acc=current
            else:
"""
    s=s[:i]+ctrl+''.join('    '+line for line in src.splitlines(keepends=True))+s[j:]
    return s
'''))
(d/'frozen.sha').write_text(''.join(sha(f)+'  '+f.name+'\n' for f in sorted(d.iterdir()) if f.is_file()))
