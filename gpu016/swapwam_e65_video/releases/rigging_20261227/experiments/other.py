"""Only change effective length, retain archived conditions. No extra weight."""
from pathlib import Path
import csv,shutil,hashlib
E=Path('../e68_5d2a' if Path.cwd().as_posix().startswith('/tmp/') else '../E68')
aug={q['rid'] for q in csv.DictReader(open(E/'vertical/audit.csv'))}
for tag,base,n in [('may8','transfer',20),('hills','vertical',31)]:
    b=E/base;d=Path(tag);d.mkdir(exist_ok=True)
    assert not (d/'continuous').exists()
    for row in (b/'frozen.sha').read_text().splitlines():
        h,f=row.split(None,1);assert hashlib.sha256((b/f).read_bytes()).hexdigest()==h
        if f not in ('stress_env.py','stress.py'):shutil.copyfile(b/f,d/f)
    for f in ['scenario','static','cases']:
        p=d/f
        if not p.exists():p.symlink_to((b/f).resolve())
        assert p.resolve()==(b/f).resolve() and p.is_dir()
    if tag=='may8':
        keep=[q for q in (b/'audit.csv').read_text().splitlines() if q.split(',')[0] not in aug]
        assert len(keep)==21;(d/'audit.csv').write_text('\n'.join(keep)+'\n')
        p=d/'launch.py';p.write_text(p.read_text().replace('==51','==20').replace('run 51','run 20'))
    p=d/'protocol.md';p.write_text(p.read_text()+'\nE69 逆时迁移诊断。仅设有效绳长 8 米。按 12 月 7 日参数，不添加返回配重，不改变各组原来的路径及对准逻辑。统计所有失败和共同完成样本。\n')
    p=d/'fix_env.py';p.write_text('import shortrope\n'+p.read_text().replace('    _step_mujoco=install()','    _ensure_mujoco_model=shortrope.builder(engine,True)\n    _step_mujoco=install()').replace('        e.reset(seed=seed)','        e.reset(seed=seed)\n        assert e._config.sling_length_m==8.'))
    (d/'shortrope.py').write_text(Path('rig.py').read_text().split('def change(')[0].replace('(8. if self.near else 16.3)','8.'))
    if E.name=='E68':
        for k in ('harvest','sync'):
            s=(E/(k+'_vertical.py')).read_text().replace('vertical',tag).replace('e68_5d2a','e69_5d2a').replace("'31'","'"+str(n)+"'").replace('==31','=='+str(n)).replace("DONE 31","DONE "+str(n))
            Path(k+'_'+tag+'.py').write_text(s)
    print(tag,n)

