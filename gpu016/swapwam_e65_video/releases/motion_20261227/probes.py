from extend import *
import csv,json
for tag in sys.argv[1:]:
    assert tag in ('rise','syncz')
    b,d=prepare(tag,'guided' if tag=='rise' else 'speed')
    p=d/'protocol.md';p.write_text(p.read_text()+Path('probes.md').read_text())
    p=d/'fix_env.py';s=p.read_text()
    def edit(a,z):
        global s
        assert s.count(a)==1,a
        s=s.replace(a,z)
    if tag=='rise':
        origins=json.loads(Path('origins.json').read_text())
        edit('ADAPT=True','ORIGIN='+repr(origins)+'\nADAPT=True')
        edit('e.near=self.near','e.near=self.near;e.prior_origin=ORIGIN[self.case];e.shifts=[]')
        patch="""    put('                self._is_loaded = True','''                self._is_loaded = True
                    self.align_z=max(0.,float(uav_pos[2]-self._pad_B_pos[2])-self.prior_origin)
                    self.shifts.append([self._lap_idx,self._t_s,self.align_z])''')
    put('            self._terrain_guard = z_target if known else np.nan','''            z_hist+=self.align_z*np.clip(10.*(1.-(descent_s+.50*descent_v)/self.d_m),0.,1.)
            self._terrain_guard = z_target if known else np.nan''')
"""
        q=d/'test_fix.py';q.write_text(q.read_text().replace('result=dict(approach_contact','result=dict(shifts=e.e.shifts,approach_contact'))
        q=d/'launch.py';q.write_text(q.read_text().replace('bad=[]',"""jobs=[j for j in jobs if int(j['order']) in range(1,51,5)]
assert len(jobs)==10
bad=[]"""))
    else:
        patch="""    put('            _az_climb = 0.65 if self.calibrate_cable_dynamics else 4.0','''            if self.near and known and observed_range>=h_in-.5 and uav_vel[2]>1. and descent_s<.25*self.d_m:
                v_xy_ca=max(v_xy_ca,min(v_cruise*spd_scale,6.7))
            _az_climb = 0.65 if self.calibrate_cable_dynamics else 4.0''')
"""
    edit('    scope={}',patch+'    scope={}')
    p.write_text(s)

