from pathlib import Path
import os,sys,hashlib,shutil,csv
R=Path(__file__).resolve().parent;os.chdir(R)
B=R.parent/('e68_5d2a' if str(R).startswith('/tmp/') else 'E68')/'joint'
for name in sys.argv[1:]:
    assert name in ('rig','carry','both')
    adapt=name!='carry';carry=name!='rig'
    d=Path(name);d.mkdir(exist_ok=True)
    assert not (d/'continuous').exists()
    for f in ['change.py','limited.py','objective.py','touch_fix.py','missing.py.txt','dock.py','topology.py','inputs.sha','homes.json']:
        shutil.copyfile(B/f,d/f)
    for f in ['protocol.md','rig.py']:shutil.copyfile(f,d/f)
    for f in ['scenario','static','cases']:
        p=d/f
        if not p.exists():p.symlink_to((B/f).resolve())
        assert p.resolve()==(B/f).resolve() and p.is_dir()
    jobs=list(csv.DictReader(open(B/'audit.csv')))
    if carry:jobs=[r for r in jobs if r['route']=='short']
    assert len(jobs)==(43 if carry else 96)
    with (d/'audit.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(jobs[0]));w.writeheader();w.writerows(jobs)
    def write(path,edits):
        s=(B/path).read_text()
        for a,b in edits:
            assert s.count(a)==1,a
            s=s.replace(a,b)
        (d/path).write_text(s)
    write('fix_env.py',[
        ('import topology,dock,touch_fix','import topology,dock,touch_fix,rig\nADAPT='+str(adapt)+'\nCARRY='+str(carry)),
        ('    scope={}','    s=rig.patch(s,ADAPT,CARRY)\n    scope={}'),
        ('    _step_mujoco=install()','    _ensure_mujoco_model=rig.builder(engine,ADAPT)\n    _step_mujoco=install()'),
        ('        e.reset(seed=seed)','''        e.near=self.near
        e.reset(seed=seed)
        e.mass_log=[];e.return_mass=0.;e.mass_change=rig.change;e.hook_landed=rig.landed;e.return_clr=1e3
        e.original_inertia=e._model.body_inertia[e._hook_body_id].copy()
        assert abs(e._config.sling_length_m-((8. if e.near else 16.3) if ADAPT else 12.))<1.e-6'''),
        ('                topology.go_home(e)','''                if CARRY:rig.change(e,True,"return",engine.mujoco)
                topology.go_home(e)''')])
    write('test_fix.py',[('result=dict(approaches','result=dict(mass_log=e.e.mass_log,length=e.e._config.sling_length_m,remaining_mass=e.e.return_mass,return_clearance=e.e.return_clr,approaches')])
    write('launch.py',[('==96 and','=='+str(len(jobs))+' and'),('))==96','))=='+str(len(jobs))),("probes=['R3325345831'", "probes=['R6527326410','R7875193180','R3325345831'")])
    print(name,len(jobs))
