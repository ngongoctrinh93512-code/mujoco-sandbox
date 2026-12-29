from pathlib import Path
import sys,shutil,hashlib
B=Path('../e69_5d2a' if str(Path.cwd()).startswith('/tmp/') else '../E69')
for tag in sys.argv[1:]:
    assert tag in ('strict','paced','guided','align','vector')
    b=B/('settle' if tag=='strict' else 'pace');d=Path(tag)
    d.mkdir(exist_ok=True)
    assert not (d/'continuous').exists()
    for row in (b/'frozen.sha').read_text().splitlines():
        h,k=row.split(None,1);assert hashlib.sha256((b/k).read_bytes()).hexdigest()==h,k
        if k not in ('stress.py','stress_env.py'):shutil.copyfile(b/k,d/k)
    for f in 'static scenario cases'.split():
        if not (d/f).exists():(d/f).symlink_to((b/f).resolve())
    for k in ('audit.csv','launch.py'):shutil.copyfile(B/'settle'/k,d/k)
    p=d/'protocol.md';p.write_text(p.read_text()+'\n'+Path('protocol.md').read_text())
    p=d/'fix_env.py';s=p.read_text()
    def edit(key,val):
        global s
        assert s.count(key)==1,key
        s=s.replace(key,val)
    def before(key,val):edit(key,val+key)
    if tag=='strict':
        before('        R_uav = quat_wxyz_to_rotmat(uav_quat)\'\'\'',"""            if hook_agl<COLLISION_CLEARANCE_M or row[3]>0.:
                self._failure_reason="return_clearance"
                terminated=True
                break
""")
    before('        R_uav = quat_wxyz_to_rotmat(uav_quat)\'\'\'',"""        if active_phase=="DESCEND_HOOK_B":
            ar=self.contact70.setdefault(self._lap_idx,[0.,0.,0.,1.e3,0.,0.,0.])
            ar[0]+=dt
            ar[3]=min(ar[3],hook_agl)
            if hook_agl<COLLISION_CLEARANCE_M:ar[4]+=dt
            for con in self._data.contact:
                if con.efc_address>=0 and con.dist<=.001 and self._floor in con.geom and self.sling_ids.intersection(con.geom):
                    ar[1]+=dt
                    ar[2]=max(ar[2],float(np.linalg.norm(hook_tip_vel)))
                    ar[5]=max(ar[5],float(np.linalg.norm(hook_tip_pos[:2]-self._pad_B_pos[:2])))
                    if ar[6]==0.:ar[6]=self._t_s
                    break
        if active_phase=="CLIMB_CRUISE_TO_A" and self._is_loaded:
            ar=self.heavy70.setdefault(self._lap_idx,[0.,1.e3,0.,0.])
            ar[0]+=dt
            ar[1]=min(ar[1],bundle_agl)
            if bundle_agl<1.:ar[2]+=dt
            if bundle_agl<COLLISION_CLEARANCE_M:ar[3]+=dt
""")
    edit('        e.light_clear={}', '        e.light_clear={};e.contact70={};e.heavy70={}')
    if tag not in ('strict','paced'):
        from variants import variant
        s=variant(tag,s,d)
    p.write_text(s)
    p=d/'test_fix.py';p.write_text(p.read_text().replace('result=dict(light_clear','result=dict(approach_contact=e.e.contact70,heavy_clear=e.e.heavy70,light_clear'))
    p=d/'launch.py';p.write_text(p.read_text().replace('run 96','run 53').replace("probes=['R6527326410'","probes=['R0995306245','R0299435788','R0116644224','R6527326410'"))
    print(tag,flush=True)

