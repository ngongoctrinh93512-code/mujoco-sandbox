"""Auxiliary diagnostics: compare fixed local sensing height vs a geometry-aware target."""
from pathlib import Path
import csv,shutil,sys
for arm in sys.argv[1:]:
    assert arm in ('monitor','ridge','level')
    b=Path('rig');d=Path(arm);d.mkdir(exist_ok=True)
    assert not (d/'continuous').exists()
    for f in 'change.py limited.py objective.py touch_fix.py missing.py.txt dock.py topology.py inputs.sha homes.json rig.py'.split():shutil.copyfile(b/f,d/f)
    for f in 'static scenario cases'.split():
        p=d/f
        if not p.exists():p.symlink_to((b/f).resolve())
        assert p.resolve()==(b/f).resolve()
    (d/'protocol.md').write_text((b/'protocol.md').read_text()+Path('long.md').read_text())
    jobs=[r for r in csv.DictReader(open(b/'audit.csv')) if r['route']=='long']
    assert len(jobs)==53
    with (d/'audit.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(jobs[0]));w.writeheader();w.writerows(jobs)
    def write(path,edits):
        s=(b/path).read_text()
        for a,z in edits:
            assert s.count(a)==1,a
            s=s.replace(a,z)
        (d/path).write_text(s)
    write('launch.py',[('==96 and','==53 and'),('))==96','))==53')])
    mon="""    put('        R_uav = quat_wxyz_to_rotmat(uav_quat)', '''        if active_phase=="CRUISE_TO_B":
            row=self.light_clear.setdefault(self._lap_idx,[1.e3,0.,0.,0.,0.,0.,0.])
            row[0]=min(row[0],hook_agl)
            row[1]+=dt*(hook_agl<1.)
            row[2]+=dt*(hook_agl<COLLISION_CLEARANCE_M)
            for c in self._data.contact:
                if c.efc_address>=0 and c.dist<=.001 and self._floor in c.geom and self.sling_ids.intersection(c.geom):
                    row[3]+=dt
                    row[4]=max(row[4],float(np.linalg.norm(hook_tip_vel)))
                    row[5]=max(row[5],float(np.linalg.norm(hook_tip_pos[:2]-self._pad_B_pos[:2])))
                    row[6]=self._t_s
                    break
        R_uav = quat_wxyz_to_rotmat(uav_quat)''')
"""
    if arm!='monitor':
        mon+="""    put('h_out = self._h_out_active','h_out = max(self._h_out_active,float(self._config.sling_length_m)+5.)')
    put('z_corr = max(z_corr,h_forecast+self._edit[2]*self._fade)', '''z_corr = max(z_corr,h_forecast+self._edit[2]*self._fade)
            # Use the known region's coarse rise and current remaining distance; no elevation lookup.
            slope_floor=self._pad_A_pos[2]+self._nominal_rise+float(self._config.sling_length_m)+5.-.55*max(0.,rem_eff-35.)
            z_corr=max(z_corr,slope_floor)''')
"""
    if arm=='level':
        mon+="""    put('v_xy_cb, 2.6, (.93 if self.near else .58 if self._lap_idx==1 else .76)', 'v_xy_cb, 2.6, .58')
"""
    write('fix_env.py',[('    scope={}',mon+'    scope={}'),('        e.mass_log=[];',"""        e.light_clear={}
        e.sling_ids={e._model.geom('sling_seg_geom_'+str(i)).id for i in range(8)}|{e._model.geom('sling_hook_geom').id}
        e.mass_log=[];""")])
    write('test_fix.py',[('result=dict(mass_log','result=dict(light_clear=e.e.light_clear,mass_log')])

